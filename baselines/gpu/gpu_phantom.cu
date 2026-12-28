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
#include "evaluate.cuh"
#include "uintmodmath.cuh"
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

/* Kernels of conv32_hoist. One polynomial has `limbs` residues of N coefficients, and limb i uses modulus i. */

/* inner sum: out_p[k] = sum_i baby_i,p[k] * pt_i[k] for both polynomials p, with one reduction per sum */
__global__ static void inner_sum_kernel(
    uint64_t *out, const uint64_t *baby, const uint64_t *const *pt, const DModulus *mod, size_t n, size_t limbs,
    size_t terms)
{
    const size_t rc = limbs * n;
    for (size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < rc; k += blockDim.x * gridDim.x)
    {
        const DModulus &m = mod[k / n];
        uint128_t a0{}, a1{}, t;
        a0.hi = a0.lo = a1.hi = a1.lo = 0;
        for (size_t i = 0; i < terms; i++)
        { /* at most 32 products below 2^120 */
            const uint64_t w = pt[i][k];
            t = multiply_uint64_uint64(baby[2 * i * rc + k], w);
            add_uint128_uint128(a0, t, a0);
            t = multiply_uint64_uint64(baby[(2 * i + 1) * rc + k], w);
            add_uint128_uint128(a1, t, a1);
        }
        out[k] = barrett_reduce_uint128_uint64(a0, m.value(), m.const_ratio());
        out[rc + k] = barrett_reduce_uint128_uint64(a1, m.value(), m.const_ratio());
    }
}

/* dst = perm(a + b), or dst += perm(a) when b is null and acc is set */
__global__ static void perm_add_kernel(
    uint64_t *dst, const uint64_t *a, const uint64_t *b, const uint32_t *perm, const DModulus *mod, size_t n,
    size_t limbs, bool acc)
{
    for (size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < limbs * n; k += blockDim.x * gridDim.x)
    {
        const size_t l = k / n, j = l * n + (perm ? perm[k % n] : k % n);
        const uint64_t q = mod[l].value();
        uint64_t v = a[j];
        if (b)
            v = add_uint64_uint64_mod(v, b[j], q);
        if (acc)
            v = add_uint64_uint64_mod(v, dst[k], q);
        dst[k] = v;
    }
}

/* name of the GPU, for the CSV output */
static const char *gpu_name()
{
    static cudaDeviceProp prop;
    if (!prop.name[0])
        cudaGetDeviceProperties(&prop, 0);
    return prop.name;
}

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
    const bool bsgs = !tab2 && (only.empty() || only == "conv32" || only == "conv32_hoist");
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
         hadd       add_inplace of two ciphertexts
         cmul       multiply_inplace of two ciphertexts, into three polynomials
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
        auto stats = [&](
                         const char *w, function<void()> f, function<double()> check,
                         function<void()> prepare = [] {}) {
            if (!want(w))
                return;
            prepare(); /* not timed */
            f();
            cudaDeviceSynchronize();
            vector<double> te, th;
            const bool prof = getenv("NCU_REGION") != nullptr; /* profile the measured runs only */
            if (prof)
                cudaProfilerStart();
            for (int i = 0; i < r; i++)
            {
                float ms;
                prepare();
                cudaEventRecord(e0, s);
                f();
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                te.push_back(ms);
            }
            for (int i = 0; i < r; i++)
            {
                prepare();
                cudaDeviceSynchronize();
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
                "tab2,%s,%zu,%s,%.4f,%.4f,%.4f,%d,%.4f,%.2e\n", w, limbs, gpu_name(), te[r / 2], te.front(), te.back(),
                r, th[r / 2], check ? check() : 0.0);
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
        /* checks: mismatches against the host */
        auto host = [&](const PhantomCiphertext &a) {
            cudaStreamSynchronize(s);
            vector<uint64_t> h(a.size() * rc);
            cudaMemcpy(h.data(), a.data(), h.size() * 8, cudaMemcpyDeviceToHost);
            return h;
        };
        PhantomCiphertext sum = ct, prod;
        stats(
            "hadd", [&] { add_inplace(context, sum, ct); },
            [&] {
                const auto before = host(sum), a = host(ct);
                add_inplace(context, sum, ct);
                const auto after = host(sum);
                size_t bad = 0;
                for (size_t k = 0; k < 2 * rc; k++)
                    bad += after[k] != (before[k] + a[k]) % chain[k % rc / N].value();
                return (double)bad;
            });
        stats(
            "cmul", [&] { multiply_inplace(context, prod, ct); },
            [&] {
                const auto a = host(ct), c3 = host(prod);
                size_t bad = 0;
                for (size_t k = 0; k < rc; k++)
                {
                    const unsigned __int128 q = chain[k / N].value(), a0 = a[k], a1 = a[rc + k];
                    bad += c3[k] != (uint64_t)(a0 * a0 % q);
                    bad += c3[rc + k] != (uint64_t)(2 * (a0 * a1 % q) % q);
                    bad += c3[2 * rc + k] != (uint64_t)(a1 * a1 % q);
                }
                return (double)bad;
            },
            [&] { prod = ct; });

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
        printf("row,%s,%zu,%s,%.3f,%.2e\n", w, limbs, gpu_name(), t[t.size() / 2], check ? check() : 0.0);
        fflush(stdout);
    };
    /* max |decode - expected| over the first 1024 slots */
    auto err = [&](const PhantomCiphertext &c, function<double(size_t)> expect) {
        PhantomPlaintext q;
        /* Phantom's decoder computes with doubles, which overflow for a modulus above 1024 bits, so
           drop the limbs above the 8th first. This does not change the message. */
        PhantomCiphertext d = c;
        while (d.coeff_modulus_size() > 8)
            mod_switch_to_next_inplace(context, d);
        sk.decrypt(context, d, q);
        vector<double> r;
        enc.decode(context, q, r);
        double e = 0;
        for (size_t i = 0; i < 1024; i++)
        {
            const double d = fabs(r[i] - expect(i));
            if (!(d <= 1e300))
                return (double)INFINITY; /* NaN */
            e = max(e, d);
        }
        if (getenv("DBG"))
            fprintf(stderr, "[phantom] slot 0: %.6f, expected %.6f\n", r[0], expect(0));
        return e;
    };

    /* slot s of Conv: the sum over the T diagonals d of w_d * v[s + d] */
    auto conv_expect = [&](size_t s) {
        double e = 0;
        for (int d = 0; d < T; d++)
            e += 0.01 * (d % t1 + 1) * v[(s + d) % slots];
        return e;
    };

    /* Phantom's add_many overflows 64 bits when it adds more than 16 residues of a 60-bit prime, so
       add at most 16 ciphertexts per call. The inputs are moved, not copied. */
    auto sum_many = [&](vector<PhantomCiphertext> &in, PhantomCiphertext &sum) {
        vector<PhantomCiphertext> part;
        for (size_t i = 0; i < in.size(); i += 16)
        {
            PhantomCiphertext x;
            add_many(
                context,
                vector<PhantomCiphertext>(
                    make_move_iterator(in.begin() + i), make_move_iterator(in.begin() + min(in.size(), i + 16))),
                x);
            part.push_back(std::move(x));
        }
        sum = std::move(part[0]);
        for (size_t i = 1; i < part.size(); i++)
            add_inplace(context, sum, part[i]);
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
                sum_many(terms, inner);
                if (j > 0)
                    rotate_vector_inplace(context, inner, j * t1, gk);
                giants.push_back(std::move(inner));
            }
            sum_many(giants, out);
        },
        [&] { return err(out, conv_expect); });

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

    /* conv32_hoist: the same Conv with the algorithm of the PIM backend, built from Phantom's
       key-switching functions, because Phantom has no hoisted rotation.
         baby steps   one ModUp shared by all rotations, then a key multiplication and a ModDown each
         inner sums   one kernel per giant step
         giant steps  a ModUp and a key multiplication each, summed in basis PQ, and one ModDown
       The keys are permuted once before the measurement, so a rotation permutes only the two output
       polynomials. This changes the keys in place, so this workload runs last. */
    if (want("conv32_hoist"))
    {
        const auto &s = global_variables::default_stream->get_stream();
        const auto &tab = context.gpu_rns_tables();
        const DModulus *mod = tab.modulus();
        const auto &tool = context.get_context_data(ct.chain_index()).gpu_rns_tool();
        const size_t Lq = ct.coeff_modulus_size(), Lqp = Lq + 1, rc = Lq * N, rcp = Lqp * N;
        const size_t beta = tool.v_base_part_Ql_to_compl_part_QlP_conv().size();
        if (ct.chain_index() != 1 || Lqp != limbs || beta != Lq || t1 > 32)
        {
            fprintf(stderr, "conv32_hoist: unsupported level\n");
            return 1;
        }
        const size_t thr = (1 << (64 - (uint64_t)log2(chain.front().value()) - 1)) - 1; /* as in keyswitch_inplace */
        auto grid = [](size_t n) {
            return dim3(n / blockDimGlb.x);
        };
        auto buf = [&](size_t n) {
            return make_cuda_auto_ptr<uint64_t>(n, s);
        };

        /* permutation tables of Phantom's GaloisTool for each step and its inverse */
        int logN = 0;
        while ((size_t(1) << logN) < N)
            logN++;
        auto table = [&](uint32_t elt) {
            vector<uint32_t> h(N);
            for (size_t i = 0; i < N; i++)
            {
                const uint64_t raw = ((uint64_t)elt * reverse_bits(uint32_t(N + i), logN + 1) >> 1) & (N - 1);
                h[i] = reverse_bits(uint32_t(raw), logN);
            }
            auto d = make_cuda_auto_ptr<uint32_t>(N, s);
            cudaMemcpyAsync(
                d.get(), h.data(), N * sizeof(uint32_t), cudaMemcpyHostToDevice,
                s); /* in stream order, like the allocation */
            cudaStreamSynchronize(s);
            return d;
        };
        auto &gt = context.key_galois_tool_;
        const auto &elts = gt->galois_elts();
        vector<cuda_auto_ptr<uint32_t>> perm;
        vector<const uint64_t *const *> key;
        auto tmp = buf(rcp);
        for (int st : steps)
        {
            const uint32_t elt = gt->get_elt_from_step(st), inv = gt->get_elt_from_step((int)slots - st);
            if ((uint32_t)((uint64_t)elt * inv % (2 * N)) != 1)
            {
                fprintf(stderr, "conv32_hoist: wrong inverse\n");
                return 1;
            }
            const size_t idx = find(elts.begin(), elts.end(), elt) - elts.begin();
            uint64_t **dk = gk.get_relin_keys(idx).public_keys_ptr();
            vector<uint64_t *> hk(beta);
            cudaMemcpy(hk.data(), dk, beta * sizeof(uint64_t *), cudaMemcpyDeviceToHost);
            auto ip = table(inv);
            for (size_t b = 0; b < beta; b++)
                for (size_t p = 0; p < 2; p++)
                {
                    perm_add_kernel<<<grid(rcp), blockDimGlb, 0, s>>>(
                        tmp.get(), hk[b] + p * rcp, nullptr, ip.get(), mod, N, Lqp, false);
                    cudaMemcpyAsync(hk[b] + p * rcp, tmp.get(), rcp * 8, cudaMemcpyDeviceToDevice, s);
                }
            cudaStreamSynchronize(s);
            perm.push_back(table(elt));
            key.push_back(dk);
        }
        /* steps = {1, ..., t1 - 1, t1, 2 t1, ...}: baby step i is entry i - 1, giant step j is entry t1 + j - 2 */
        vector<const uint64_t *> hp;
        for (auto &q : pts)
            hp.push_back(q.data());
        auto dp = make_cuda_auto_ptr<const uint64_t *>(hp.size(), s);
        cudaMemcpyAsync(dp.get(), hp.data(), hp.size() * sizeof(uint64_t *), cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);

        measure(
            "conv32_hoist",
            [&] {
                auto up = buf(beta * rcp), cx = buf(2 * rcp), baby = buf(t1 * 2 * rc), inner = buf(2 * rc),
                     acc = buf(2 * rcp);
                PhantomCiphertext y = ct;
                auto keymul = [&](size_t e) {
                    key_switch_inner_prod(cx.get(), up.get(), key[e], tool, mod, thr, s);
                };
                auto moddown = [&](uint64_t *x) {
                    for (size_t p = 0; p < 2; p++)
                        tool.moddown_from_NTT(x + p * rcp, x + p * rcp, tab, scheme_type::ckks, s);
                };
                cudaMemcpyAsync(baby.get(), ct.data(), 2 * rc * 8, cudaMemcpyDeviceToDevice, s);
                tool.modup(up.get(), ct.data() + rc, tab, scheme_type::ckks, s);
                for (int i = 1; i < t1; i++)
                {
                    uint64_t *b = baby.get() + i * 2 * rc;
                    keymul(i - 1);
                    moddown(cx.get());
                    perm_add_kernel<<<grid(rc), blockDimGlb, 0, s>>>(
                        b, cx.get(), ct.data(), perm[i - 1].get(), mod, N, Lq, false);
                    perm_add_kernel<<<grid(rc), blockDimGlb, 0, s>>>(
                        b + rc, cx.get() + rcp, nullptr, perm[i - 1].get(), mod, N, Lq, false);
                }
                cudaMemsetAsync(acc.get(), 0, 2 * rcp * 8, s);
                for (int j = 0; j < t2; j++)
                {
                    const size_t terms = min(t1, T - j * t1);
                    inner_sum_kernel<<<grid(rc), blockDimGlb, 0, s>>>(
                        inner.get(), baby.get(), dp.get(), mod, N, Lq, terms);
                    if (j == 0)
                    {
                        cudaMemcpyAsync(y.data(), inner.get(), 2 * rc * 8, cudaMemcpyDeviceToDevice, s);
                        continue;
                    }
                    const size_t e = t1 + j - 2;
                    tool.modup(up.get(), inner.get() + rc, tab, scheme_type::ckks, s);
                    keymul(e);
                    for (size_t p = 0; p < 2; p++)
                        perm_add_kernel<<<grid(rcp), blockDimGlb, 0, s>>>(
                            acc.get() + p * rcp, cx.get() + p * rcp, nullptr, perm[e].get(), mod, N, Lqp, true);
                    perm_add_kernel<<<grid(rc), blockDimGlb, 0, s>>>(
                        y.data(), inner.get(), nullptr, perm[e].get(), mod, N, Lq, true);
                }
                moddown(acc.get());
                for (size_t p = 0; p < 2; p++)
                    perm_add_kernel<<<grid(rc), blockDimGlb, 0, s>>>(
                        y.data() + p * rc, acc.get() + p * rcp, nullptr, nullptr, mod, N, Lq, true);
                y.set_scale(ct.scale() * pts[0].scale());
                out = std::move(y);
            },
            [&] { return err(out, conv_expect); });
    }
    return 0;
}
