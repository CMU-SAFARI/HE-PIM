/* GPU baseline for the HE-PIM paper workloads on PhantomFHE (the modified copy
   shipped with NEXUS-CUDA, the paper's GPU baseline library).

   Same workloads, parameters, and inputs as benchmarks/run_paper.cpp and
   cpu/cpu_paper.cpp: N = 2^16, the chain {60, 59 x (limbs - 2), 60} with one
   special prime (SEAL-style key switching), scale 2^50.

   Usage: gpu_phantom kernels <limbs>     warm-up, then the median of REPS runs
                                          (default 5); ONLY=<workload> runs one
          gpu_phantom tab2 <limbs>        Table 4 operations on resident operands (see
                                          the tab2 block), warm-up, then REPS runs
                                          (default 11) timed with CUDA events and REPS
                                          more timed with the host clock + device sync
   CSV on stdout: row,<workload>,limbs,gpu,ms,check
              or  tab2,<op>,limbs,gpu,median_ms,min_ms,max_ms,n,median_sync_ms,check */
#include "phantom.h"
#include "ntt.cuh"
#include "rns_bconv.cuh"
#include "util/ntt.h"
#include "util/rns.h"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace std;
using namespace phantom;
using namespace phantom::arith;
using namespace phantom::util;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    if (argc < 3 || (string(argv[1]) != "kernels" && string(argv[1]) != "tab2"))
    {
        fprintf(stderr, "usage: gpu_phantom kernels|tab2 <limbs>\n");
        return 1;
    }
    const bool tab2 = string(argv[1]) == "tab2";
    const size_t limbs = strtoul(argv[2], 0, 0), N = 65536;
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 5;
    const string only = getenv("ONLY") ? getenv("ONLY") : "";
    auto want = [&](const char *w) {
        return only.empty() || only == w;
    };
    const int img = 32, T = (img - 4) * img, t1 = (int)ceil(sqrt((double)T)), t2 = (T + t1 - 1) / t1;
    const int mid = getenv("PH_MID_BITS") ? atoi(getenv("PH_MID_BITS")) : 59; /* 59: the paper chain */
    const double scale =
        getenv("PH_SCALE_BITS") ? pow(2.0, atoi(getenv("PH_SCALE_BITS"))) : pow(2.0, mid == 59 ? 50 : mid);

    vector<int> bits{ 60 };
    for (size_t i = 0; i + 2 < limbs; i++)
        bits.push_back(mid);
    bits.push_back(60);
    vector<int> all = bits;
    for (size_t i = 0; i + 1 < limbs; i++)
        all.push_back(59);
    auto primes = CoeffModulus::Create(N, all); /* the same prime generation as the SEAL runs */
    vector<Modulus> chain(primes.begin(), primes.begin() + limbs);

    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(chain);
    PhantomContext context(parms);
    double t0 = now_ms();
    PhantomSecretKey sk(context);
    PhantomPublicKey pk = sk.gen_publickey(context);
    PhantomRelinKey rk = sk.gen_relinkey(context);
    vector<int> steps;
    const bool bsgs = !tab2 && (only.empty() || only == "conv32");
    if (bsgs)
    {
        for (int i = 1; i < t1; i++)
            steps.push_back(i);
        for (int j = 1; j < t2; j++)
            steps.push_back(j * t1);
    }
    else
        steps.push_back(1);
    PhantomGaloisKey gk = sk.create_galois_keys_from_steps(context, steps);
    cudaDeviceSynchronize();
    fprintf(stderr, "[phantom] limbs=%zu keygen %.0f ms (%zu galois keys)\n", limbs, now_ms() - t0, steps.size());

    PhantomCKKSEncoder enc(context);
    const size_t slots = enc.slot_count();
    vector<double> v(slots);
    for (size_t i = 0; i < slots; i++)
        v[i] = 0.001 * (double)(i % 997);
    PhantomPlaintext p;
    enc.encode(context, v, scale, p);
    PhantomCiphertext ct;
    pk.encrypt_asymmetric(context, p, ct);
    vector<PhantomPlaintext> pts;
    for (int d = 0; d < t1; d++)
    {
        vector<double> w(slots, 0.01 * (d + 1));
        PhantomPlaintext q;
        enc.encode(context, w, scale, q);
        pts.push_back(std::move(q));
    }

    /* Table 4 operations at the top data level (Lq = limbs - 1 primes), each on operands
       already in device memory, no ciphertext copy timed:
         ntt        nwt_2d_radix8_forward_inplace on each of the 2 polynomials (Lq limbs)
         intt       nwt_2d_radix8_backward_inplace on each of the 2 polynomials
         pmul       multiply_plain_inplace (multiply_rns_poly per polynomial), the scale is
                    reset before each call so it does not grow
         automorph  PhantomGaloisTool::apply_galois_ntt (apply_galois_ntt_permutation kernel)
                    of one polynomial (c0), rotation by one slot, out of place, no key switching
         bconv      DBaseConverter::bConv_BEHZ (bconv_mult_unroll2_kernel +
                    bconv_matmul_unroll2_kernel) of c1 in coefficient form, Q (Lq primes)
                    -> P (Lq extra primes), no NTT/INTT */
    if (tab2)
    {
        const int r = getenv("REPS") ? atoi(getenv("REPS")) : 11;
        const auto &s = global_variables::default_stream->get_stream();
        const auto &tab = context.gpu_rns_tables();
        const size_t Lq = ct.coeff_modulus_size(), rc = Lq * N;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        printf("#tab2,workload,limbs,gpu,median_ms,min_ms,max_ms,n,median_sync_ms,check\n");
        auto stats = [&](const char *w, function<void()> f, function<double()> check) {
            if (!want(w))
                return;
            f();
            cudaDeviceSynchronize();
            vector<double> te, th;
            const bool prof = getenv("NCU_REGION") != nullptr; /* profile the measured runs only */
            if (prof)
                cudaProfilerStart();
            for (int i = 0; i < r; i++)
            {
                float ms;
                cudaEventRecord(e0, s);
                f();
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                te.push_back(ms);
            }
            for (int i = 0; i < r; i++)
            {
                double t0 = now_ms();
                f();
                cudaDeviceSynchronize();
                th.push_back(now_ms() - t0);
            }
            if (prof)
                cudaProfilerStop();
            sort(te.begin(), te.end());
            sort(th.begin(), th.end());
            printf(
                "tab2,%s,%zu,A100,%.4f,%.4f,%.4f,%d,%.4f,%.2e\n", w, limbs, te[r / 2], te.front(), te.back(), r,
                th[r / 2], check ? check() : 0.0);
            fflush(stdout);
        };
        /* c: ct in coefficient form; x: a copy of ct in NTT form */
        auto c = make_cuda_auto_ptr<uint64_t>(2 * rc, s), x = make_cuda_auto_ptr<uint64_t>(2 * rc, s);
        for (size_t p = 0; p < 2; p++)
            nwt_2d_radix8_backward(c.get() + p * rc, ct.data() + p * rc, tab, Lq, 0, s);
        cudaMemcpyAsync(x.get(), ct.data(), 2 * rc * sizeof(uint64_t), cudaMemcpyDeviceToDevice, s);
        auto y = make_cuda_auto_ptr<uint64_t>(2 * rc, s);
        cudaMemcpyAsync(y.get(), c.get(), 2 * rc * sizeof(uint64_t), cudaMemcpyDeviceToDevice, s);
        stats(
            "ntt",
            [&] {
                for (size_t p = 0; p < 2; p++)
                    nwt_2d_radix8_forward_inplace(y.get() + p * rc, tab, Lq, 0, s);
            },
            nullptr);
        stats(
            "intt",
            [&] {
                for (size_t p = 0; p < 2; p++)
                    nwt_2d_radix8_backward_inplace(x.get() + p * rc, tab, Lq, 0, s);
            },
            nullptr);
        PhantomCiphertext pm = ct;
        stats(
            "pmul",
            [&] {
                pm.set_scale(scale);
                multiply_plain_inplace(context, pm, pts[0]);
            },
            nullptr);

        auto &gt = context.key_galois_tool_;
        const uint32_t elt = gt->get_elt_from_step(1);
        const auto &elts = gt->galois_elts();
        const size_t eidx = find(elts.begin(), elts.end(), elt) - elts.begin();
        auto z = make_cuda_auto_ptr<uint64_t>(rc, s);
        /* check: mismatches against the host permutation of SEAL's GaloisTool::generate_table_ntt */
        stats(
            "automorph", [&] { gt->apply_galois_ntt(ct.data(), Lq, eidx, z.get(), s); },
            [&] {
                cudaStreamSynchronize(s);
                vector<uint64_t> a(rc), b(rc);
                cudaMemcpy(a.data(), ct.data(), rc * 8, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), z.get(), rc * 8, cudaMemcpyDeviceToHost);
                int logN = 0;
                while ((size_t(1) << logN) < N)
                    logN++;
                size_t bad = 0;
                for (size_t i = 0; i < N; i++)
                {
                    const uint32_t rev = reverse_bits(uint32_t(N + i), logN + 1);
                    const uint64_t raw = ((uint64_t)elt * rev >> 1) & (N - 1);
                    const size_t j = reverse_bits(uint32_t(raw), logN);
                    for (size_t l = 0; l < Lq; l++)
                        bad += b[l * N + i] != a[l * N + j];
                }
                return (double)bad;
            });

        vector<Modulus> Q(chain.begin(), chain.begin() + Lq), Pm(primes.begin() + limbs, primes.end());
        const size_t K = Pm.size();
        RNSBase ib(Q), ob(Pm);
        BaseConverter hbc(ib, ob);
        DBaseConverter dbc(hbc, s);
        auto yb = make_cuda_auto_ptr<uint64_t>(K * N, s);
        const uint64_t *xb = c.get() + rc; /* c1, coefficient form */
        fprintf(stderr, "[phantom] tab2 Lq=%zu K=%zu reps=%d galois elt %u (index %zu)\n", Lq, K, r, elt, eidx);
        /* check: mismatches against a host reference on 64 coefficients */
        stats(
            "bconv", [&] { dbc.bConv_BEHZ(yb.get(), xb, N, s); },
            [&] {
                cudaStreamSynchronize(s);
                vector<uint64_t> xh(rc), yh(K * N);
                cudaMemcpy(xh.data(), xb, rc * 8, cudaMemcpyDeviceToHost);
                cudaMemcpy(yh.data(), yb.get(), K * N * 8, cudaMemcpyDeviceToHost);
                size_t bad = 0;
                for (size_t k = 0; k < N; k += N / 64)
                    for (size_t j = 0; j < K; j++)
                    {
                        const uint64_t p = Pm[j].value();
                        unsigned __int128 acc = 0;
                        for (size_t i = 0; i < Lq; i++)
                        {
                            const uint64_t a = (uint64_t)((unsigned __int128)xh[i * N + k] *
                                                          hbc.ibase().QHatInvModq()[i] % Q[i].value());
                            acc += (unsigned __int128)a * hbc.QHatModp(j)[i];
                        }
                        bad += (uint64_t)(acc % p) != yh[j * N + k] % p;
                    }
                return (double)bad;
            });
        return 0;
    }

    printf("#row,workload,limbs,gpu,ms,check\n");
    auto measure = [&](const char *w, function<void()> f, function<double()> check) {
        if (!want(w))
            return;
        f();
        cudaDeviceSynchronize();
        vector<double> t;
        const bool prof = getenv("NCU_REGION") != nullptr; /* ncu --profile-from-start off: measured runs only */
        if (prof)
            cudaProfilerStart();
        for (int i = 0; i < reps; i++)
        {
            double s = now_ms();
            f();
            cudaDeviceSynchronize();
            t.push_back(now_ms() - s);
        }
        if (prof)
            cudaProfilerStop();
        sort(t.begin(), t.end());
        printf("row,%s,%zu,A100,%.3f,%.2e\n", w, limbs, t[t.size() / 2], check ? check() : 0.0);
        fflush(stdout);
    };
    /* max |decode - expected| over the first 1024 slots */
    auto err = [&](const PhantomCiphertext &c, function<double(size_t)> expect) {
        PhantomPlaintext q;
        sk.decrypt(context, c, q);
        vector<double> r;
        enc.decode(context, q, r);
        double e = 0;
        for (size_t i = 0; i < 1024; i++)
            e = max(e, fabs(r[i] - expect(i)));
        return e;
    };

    PhantomCiphertext out;
    measure(
        "conv32",
        [&] {
            vector<PhantomCiphertext> baby(t1);
            baby[0] = ct;
            for (int i = 1; i < t1; i++)
            {
                baby[i] = ct;
                rotate_vector_inplace(context, baby[i], i, gk);
            }
            vector<PhantomCiphertext> giants;
            for (int j = 0; j < t2; j++)
            {
                vector<PhantomCiphertext> terms;
                for (int i = 0; i < t1 && j * t1 + i < T; i++)
                {
                    PhantomCiphertext x = baby[i];
                    multiply_plain_inplace(context, x, pts[(j * t1 + i) % pts.size()]);
                    terms.push_back(std::move(x));
                }
                PhantomCiphertext inner;
                add_many(context, terms, inner);
                if (j > 0)
                    rotate_vector_inplace(context, inner, j * t1, gk);
                giants.push_back(std::move(inner));
            }
            add_many(context, giants, out);
        },
        nullptr);

    const vector<double> ROOTS{ 0.3, -0.6, 1.1, 0.2 };
    measure(
        "evalmod",
        [&] {
            vector<PhantomCiphertext> lv;
            for (double a : ROOTS)
            {
                PhantomPlaintext pa;
                enc.encode(context, vector<double>(slots, a), ct.scale(), pa, ct.chain_index());
                PhantomCiphertext f = ct;
                sub_plain_inplace(context, f, pa);
                lv.push_back(std::move(f));
            }
            const bool dbg = getenv("DBG") != nullptr;
            vector<vector<double>> ex(lv.size(), vector<double>(1024)); /* expected values, debug only */
            for (size_t k = 0; k < lv.size(); k++)
                for (size_t i = 0; i < 1024; i++)
                    ex[k][i] = v[i] - ROOTS[k];
            if (dbg)
                for (size_t k = 0; k < lv.size(); k++)
                    fprintf(
                        stderr, "[dbg] leaf %zu chain %zu scale 2^%.2f err %.2e\n", k, lv[k].chain_index(),
                        log2(lv[k].scale()), err(lv[k], [&](size_t i) { return ex[k][i]; }));
            while (lv.size() > 1)
            {
                vector<PhantomCiphertext> nx;
                vector<vector<double>> ny;
                for (size_t k = 0; k + 1 < lv.size(); k += 2)
                {
                    PhantomCiphertext a = multiply(context, lv[k], lv[k + 1]);
                    vector<double> e(1024);
                    for (size_t i = 0; i < 1024; i++)
                        e[i] = ex[k][i] * ex[k + 1][i];
                    if (dbg)
                        fprintf(stderr, "[dbg] tensor %zu size %zu scale 2^%.2f\n", k / 2, a.size(), log2(a.scale()));
                    relinearize_inplace(context, a, rk);
                    if (dbg)
                        fprintf(stderr, "[dbg] relin %zu err %.2e\n", k / 2, err(a, [&](size_t i) { return e[i]; }));
                    rescale_to_next_inplace(context, a);
                    if (dbg)
                        fprintf(
                            stderr, "[dbg] rescaled %zu chain %zu scale 2^%.2f err %.2e\n", k / 2, a.chain_index(),
                            log2(a.scale()), err(a, [&](size_t i) { return e[i]; }));
                    ny.push_back(e);
                    nx.push_back(std::move(a));
                }
                if (lv.size() & 1)
                {
                    rescale_to_next_inplace(context, lv.back());
                    nx.push_back(lv.back());
                    ny.push_back(ex.back());
                }
                lv = std::move(nx);
                ex = std::move(ny);
            }
            out = lv[0];
        },
        [&] {
            return err(out, [&](size_t i) {
                double x = v[i];
                return (x - 0.3) * (x + 0.6) * (x - 1.1) * (x - 0.2);
            });
        });

    /* BConv as in cpu/cpu_paper.cpp: INTT of the data limbs of one polynomial, fast base
       conversion to the extra primes P, and NTT of the output limbs, with Phantom's kernels */
    if (want("bconv"))
    {
        const auto &s = global_variables::default_stream->get_stream();
        const size_t Lq = ct.coeff_modulus_size();
        vector<Modulus> Q(chain.begin(), chain.begin() + Lq), Pm(primes.begin() + limbs, primes.end());
        const size_t K = Pm.size();
        vector<Modulus> QP = Q;
        QP.insert(QP.end(), Pm.begin(), Pm.end());
        RNSNTT hn(16, QP);
        DNTTTable tab;
        tab.init(N, QP.size(), s);
        for (size_t i = 0; i < QP.size(); i++)
        {
            DModulus dm(QP[i].value(), QP[i].const_ratio()[0], QP[i].const_ratio()[1]);
            auto &t = hn.get_ntt_at(i);
            tab.set(
                &dm, t.get_from_root_powers().data(), t.get_from_root_powers_shoup().data(),
                t.get_from_inv_root_powers().data(), t.get_from_inv_root_powers_shoup().data(), t.inv_degree_modulo(),
                t.inv_degree_modulo_shoup(), i, s);
        }
        RNSBase ib(Q), ob(Pm);
        BaseConverter hbc(ib, ob);
        DBaseConverter dbc(hbc, s);
        auto xb = make_cuda_auto_ptr<uint64_t>(Lq * N, s), yb = make_cuda_auto_ptr<uint64_t>(K * N, s);
        fprintf(stderr, "[phantom] bconv %zu -> %zu limbs\n", Lq, K);
        auto run = [&](bool ntt) {
            cudaMemcpyAsync(xb.get(), ct.data() + Lq * N, Lq * N * sizeof(uint64_t), cudaMemcpyDeviceToDevice, s);
            nwt_2d_radix8_backward_inplace(xb.get(), tab, Lq, 0, s);
            dbc.bConv_BEHZ(yb.get(), xb.get(), N, s);
            if (ntt)
                nwt_2d_radix8_forward_inplace(yb.get(), tab, K, Lq, s);
        };
        /* check: mismatches of the conversion against a host reference on 64 coefficients,
           plus mismatches of NTT then INTT over P against the converted limbs */
        auto check = [&] {
            run(false);
            cudaStreamSynchronize(s);
            vector<uint64_t> xh(Lq * N), yh(K * N), zh(K * N);
            cudaMemcpy(xh.data(), xb.get(), Lq * N * 8, cudaMemcpyDeviceToHost);
            cudaMemcpy(yh.data(), yb.get(), K * N * 8, cudaMemcpyDeviceToHost);
            nwt_2d_radix8_forward_inplace(yb.get(), tab, K, Lq, s);
            nwt_2d_radix8_backward_inplace(yb.get(), tab, K, Lq, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(zh.data(), yb.get(), K * N * 8, cudaMemcpyDeviceToHost);
            size_t bad = 0;
            for (size_t c = 0; c < N; c += N / 64)
                for (size_t j = 0; j < K; j++)
                {
                    const uint64_t p = Pm[j].value();
                    unsigned __int128 acc = 0;
                    for (size_t i = 0; i < Lq; i++)
                    {
                        const uint64_t a =
                            (uint64_t)((unsigned __int128)xh[i * N + c] * hbc.ibase().QHatInvModq()[i] % Q[i].value());
                        acc += (unsigned __int128)a * hbc.QHatModp(j)[i];
                    }
                    bad += (uint64_t)(acc % p) != yh[j * N + c] % p;
                }
            for (size_t k = 0; k < K * N; k++)
                bad += yh[k] % Pm[k / N].value() != zh[k] % Pm[k / N].value();
            return (double)bad;
        };
        measure("bconv", [&] { run(true); }, check);
    }

    PhantomCiphertext m = multiply(context, ct, ct), x;
    measure(
        "prim_rotate",
        [&] {
            x = ct;
            rotate_vector_inplace(context, x, 1, gk);
        },
        [&] { return err(x, [&](size_t i) { return v[(i + 1) % slots]; }); });
    measure(
        "prim_pmul",
        [&] {
            x = ct;
            multiply_plain_inplace(context, x, pts[0]);
        },
        nullptr);
    measure(
        "prim_hadd",
        [&] {
            x = ct;
            add_inplace(context, x, ct);
        },
        nullptr);
    measure("prim_cmul", [&] { x = multiply(context, ct, ct); }, nullptr);
    measure(
        "prim_relin",
        [&] {
            x = m;
            relinearize_inplace(context, x, rk);
        },
        nullptr);
    measure(
        "prim_rescale",
        [&] {
            x = ct;
            rescale_to_next_inplace(context, x);
        },
        nullptr);
    measure(
        "prim_hmult",
        [&] {
            x = multiply(context, ct, ct);
            relinearize_inplace(context, x, rk);
            rescale_to_next_inplace(context, x);
        },
        [&] { return err(x, [&](size_t i) { return v[i] * v[i]; }); });
    return 0;
}
