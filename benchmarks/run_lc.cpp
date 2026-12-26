/* Backend check for the split-limb layout (lc_layout.cpp).

   Runs every backend operation through the public backend entry points and
   compares the result with SEAL bit for bit: NTT and inverse NTT, HAdd, HSub,
   Negate, PMul, ScalarMul, CMul, relinearization, rotation, hoisted rotations,
   the Conv aggregation (reduce_sum) and BConv (K = 2 and K = L). Each op is
   timed in the split layout (default) and, with --lp1, in the original one
   limb per DPU layout (HEPIM_LAYOUT=LP1 code path).

   Usage: seal_lc <N> <Lprimes> [reps] [--lp1]
   CSV on stdout: op,N,L,layout,first_ms,steady_ms,ok */
#include "seal/seal.h"
#include "seal/util/ntt.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/rns.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/support/ntt_context.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace seal;
using namespace seal::util;

namespace seal { namespace upmem { namespace upmem_backend {
void perform_ntt(Ciphertext &, const SEALContext &, const ntt_direction, const size_t);
void hadd(Ciphertext &, const Ciphertext &, size_t, const SEALContext &, Ciphertext &, const size_t);
void hsub(Ciphertext &, const Ciphertext &, size_t, const SEALContext &, Ciphertext &, const size_t);
void negate(Ciphertext &, const SEALContext &, const size_t);
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void pmult(Ciphertext &, const Plaintext, size_t, const SEALContext &, Ciphertext &, const size_t);
void cmult(Ciphertext &, const uint64_t, size_t, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
void rotate_upmem(Ciphertext &, int, const GaloisKeys &, const SEALContext &);
void rotate_hoisted_upmem(
    const Ciphertext &, const vector<int> &, const GaloisKeys &, const SEALContext &, vector<Ciphertext> &);
void reduce_sum(const vector<Ciphertext> &, const SEALContext &, Ciphertext &, const size_t);
void bconv_multidpu(const uint64_t *, uint64_t *, const vector<Modulus> &, const vector<Modulus> &, size_t);
}}} // namespace seal::upmem::upmem_backend
namespace ub = seal::upmem::upmem_backend;
namespace lc = seal::upmem::upmem_backend::lc;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

static bool same(const Ciphertext &a, const Ciphertext &b)
{
    return a.size() == b.size() && a.dyn_array().size() == b.dyn_array().size() &&
           std::equal(a.data(), a.data() + a.dyn_array().size(), b.data());
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        fprintf(stderr, "usage: %s <N> <Lprimes> [reps] [--lp1]\n", argv[0]);
        return 1;
    }
    const size_t N = strtoul(argv[1], 0, 0);
    const int Lp = atoi(argv[2]);
    int reps = 3;
    bool lp1 = false;
    for (int i = 3; i < argc; i++)
    {
        if (string(argv[i]) == "--lp1")
            lp1 = true;
        else
            reps = atoi(argv[i]);
    }
    vector<int> bits{ 60 };
    for (int i = 0; i < Lp - 2; i++)
        bits.push_back(40);
    bits.push_back(60);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    uint64_t R = 1;
    while (R * R < N)
        R <<= 1;
    SEALContext ctx(parms, N / R, R, true, sec_level_type::none);
    const size_t L = ctx.first_context_data()->parms().coeff_modulus().size();
    fprintf(
        stderr, "[lc] N=%zu L=%zu slices=%u reps=%d\n", N, L,
        lc::slices(N, ctx.key_context_data()->parms().coeff_modulus().size()), reps);

    KeyGenerator kg(ctx);
    PublicKey pk;
    kg.create_public_key(pk);
    RelinKeys rk;
    kg.create_relin_keys(rk);
    GaloisKeys gk;
    kg.create_galois_keys(vector<int>{ 1, 2, 3 }, gk);
    Encryptor enc(ctx, pk);
    Decryptor dec(ctx, kg.secret_key());
    CKKSEncoder encd(ctx);
    Evaluator ev(ctx);
    const double scale = pow(2.0, 40);
    vector<double> va(encd.slot_count()), vb(encd.slot_count());
    for (size_t i = 0; i < va.size(); i++)
    {
        va[i] = 0.001 * (double)(i % 997);
        vb[i] = 0.5 - 0.0003 * (double)(i % 331);
    }
    Plaintext pa, pb;
    encd.encode(va, scale, pa);
    encd.encode(vb, scale, pb);
    Ciphertext a, b;
    enc.encrypt(pa, a);
    enc.encrypt(pb, b);
    const auto &Q = ctx.first_context_data()->parms().coeff_modulus();

    printf("#lc,op,N,L,layout,first_ms,steady_ms,ok\n");
    int fails = 0;
    /* run op on a fresh copy `reps` times; check the first result */
    const char *skip_env = getenv("SKIP_OPS"); /* comma list of op names to skip */
    const string skip = skip_env ? string(",") + skip_env + "," : "";
    auto bench = [&](const char *name, const string &layout, function<void()> setup, function<void()> op,
                     function<bool()> check) {
        if (skip.find(string(",") + name + ",") != string::npos)
            return;
        vector<double> t;
        bool ok = true;
        const int n_reps = layout == "LP-1" ? 1 : reps; /* the original layout is slow; one run */
        for (int r = 0; r < n_reps; r++)
        {
            setup();
            double t0 = now_ms();
            op();
            t.push_back(now_ms() - t0);
            if (r == 0)
                ok = check();
        }
        double first = t[0];
        vector<double> s(t.begin() + (t.size() > 1 ? 1 : 0), t.end());
        sort(s.begin(), s.end());
        printf(
            "lc,%s,%zu,%zu,%s,%.2f,%.2f,%s\n", name, N, L, layout.c_str(), first, s[s.size() / 2],
            ok ? "PASS" : "FAIL");
        fflush(stdout);
        if (!ok)
            fails++;
    };

    /* SEAL references */
    Ciphertext coeff = a;
    ev.transform_from_ntt_inplace(coeff);
    Ciphertext r_add, r_sub, r_neg, r_pm, r_cm, r_rl, r_rot;
    ev.add(a, b, r_add);
    ev.sub(a, b, r_sub);
    ev.negate(a, r_neg);
    ev.multiply_plain(a, pb, r_pm);
    ev.multiply(a, b, r_cm);
    ev.relinearize(r_cm, rk, r_rl);
    ev.rotate_vector(a, 1, gk, r_rot);
    const uint64_t scalar = 1234567;
    Ciphertext r_sm = a;
    for (size_t p = 0; p < 2; p++)
        for (size_t l = 0; l < L; l++)
            multiply_poly_scalar_coeffmod(
                ConstCoeffIter(a.data(p) + l * N), N, scalar % Q[l].value(), Q[l], CoeffIter(r_sm.data(p) + l * N));
    vector<Ciphertext> terms{ a, b, r_add, r_sub };
    Ciphertext r_red = terms[0];
    for (size_t t = 1; t < terms.size(); t++)
        ev.add_inplace(r_red, terms[t]);
    vector<int> steps{ 1, 2, 3 };
    vector<vector<double>> r_hoist;
    for (int s : steps)
    {
        Ciphertext x;
        ev.rotate_vector(a, s, gk, x);
        Plaintext p;
        dec.decrypt(x, p);
        vector<double> v;
        encd.decode(p, v);
        r_hoist.push_back(v);
    }

    vector<Ciphertext> hv_lc;
    for (int pass = 0; pass < (lp1 ? 2 : 1); pass++)
    {
        const bool use_lc = pass == 0;
        lc::set_enabled(use_lc);
        if (!use_lc)
            lc::release();
        const string lay =
            use_lc ? "LC-" + to_string(lc::slices(N, ctx.key_context_data()->parms().coeff_modulus().size())) : "LP-1";
        Ciphertext x, y;
        vector<Ciphertext> hv;
        bench(
            "ntt_inverse", lay, [&] { x = a; }, [&] { ub::perform_ntt(x, ctx, ub::inverse, 1); },
            [&] { return std::equal(x.data(), x.data() + x.dyn_array().size(), coeff.data()); });
        bench(
            "ntt_forward", lay, [&] { x = coeff; }, [&] { ub::perform_ntt(x, ctx, ub::forward, 1); },
            [&] {
                bool ok = std::equal(x.data(), x.data() + x.dyn_array().size(), a.data());
                if (!ok)
                {
                    /* diagnose: SEAL's evaluations in natural instead of bit-reversed order? */
                    size_t logN = 0;
                    while ((size_t(1) << logN) < N)
                        logN++;
                    size_t nat = 0, tot = 0;
                    for (size_t p = 0; p < 2; p++)
                        for (size_t l = 0; l < L; l++)
                            for (size_t i = 0; i < N; i++, tot++)
                                nat += x.data(p)[l * N + i] ==
                                       a.data(p)[l * N + reverse_bits<uint32_t>((uint32_t)i, (int)logN)];
                    size_t eq = 0;
                    for (size_t i = 0; i < x.dyn_array().size(); i++)
                        eq += x.data()[i] == a.data()[i];
                    fprintf(
                        stderr, "  ntt_forward mismatch: %zu/%zu equal to SEAL, %zu/%zu equal in natural order\n", eq,
                        tot, nat, tot);
                }
                return ok;
            });
        bench("hadd", lay, [&] { x = a; }, [&] { ub::hadd(x, b, 2, ctx, x, 1); }, [&] { return same(x, r_add); });
        bench("hsub", lay, [&] { x = a; }, [&] { ub::hsub(x, b, 2, ctx, x, 1); }, [&] { return same(x, r_sub); });
        bench("negate", lay, [&] { x = a; }, [&] { ub::negate(x, ctx, 1); }, [&] { return same(x, r_neg); });
        bench("pmul", lay, [&] { x = a; }, [&] { ub::pmult(x, pb, 2, ctx, y, 1); }, [&] { return same(x, r_pm); });
        bench(
            "scalarmul", lay, [&] { x = a; }, [&] { ub::cmult(x, scalar, 2, ctx, y, 1); },
            [&] { return same(x, r_sm); });
        bench(
            "cmul", lay,
            [&] {
                x = a;
                x.resize(ctx, a.parms_id(), 3);
            },
            [&] { ub::upmem_ckks_multiply_3poly(x, b, ctx, y, 1); },
            [&] { return std::equal(x.data(), x.data() + x.dyn_array().size(), r_cm.data()); });
        bench(
            "relinearize", lay, [&] { x = r_cm; }, [&] { ub::relinearize_upmem(x, rk, ctx); },
            [&] { return same(x, r_rl); });
        bench("rotate", lay, [&] { x = a; }, [&] { ub::rotate_upmem(x, 1, gk, ctx); }, [&] { return same(x, r_rot); });
        bench(
            "rotate_hoisted_x3", lay, [&] { hv.clear(); }, [&] { ub::rotate_hoisted_upmem(a, steps, gk, ctx, hv); },
            [&] {
                /* hoisting yields a noise-equivalent ciphertext, so compare decryptions */
                double err = 0;
                for (size_t s = 0; s < steps.size(); s++)
                {
                    Plaintext p;
                    dec.decrypt(hv[s], p);
                    vector<double> v;
                    encd.decode(p, v);
                    for (size_t i = 0; i < v.size(); i++)
                        err = max(err, fabs(v[i] - r_hoist[s][i]));
                }
                fprintf(stderr, "  hoisted max decode error vs SEAL rotate: %.3g\n", err);
                /* the two layouts run the same hoisting arithmetic, so their outputs must agree exactly */
                if (use_lc)
                    hv_lc = hv;
                else if (!hv_lc.empty())
                {
                    bool eq = hv_lc.size() == hv.size();
                    for (size_t s = 0; eq && s < hv.size(); s++)
                        eq = same(hv[s], hv_lc[s]);
                    fprintf(
                        stderr, "  hoisted split layout vs original layout: %s\n", eq ? "bit-identical" : "DIFFERENT");
                    if (!eq)
                        return false;
                }
                return err < 1e-3; /* a wrong result decodes to garbage, far above CKKS noise */
            });
        bench("reduce_sum_x4", lay, [&] {}, [&] { ub::reduce_sum(terms, ctx, x, 1); }, [&] { return same(x, r_red); });
        for (size_t K : { (size_t)2, L })
        {
            vector<Modulus> P = CoeffModulus::Create(N, vector<int>(K, 59));
            vector<uint64_t> in(L * N), out(K * N), ref(K * N);
            mt19937_64 g(5);
            for (size_t l = 0; l < L; l++)
                for (size_t n = 0; n < N; n++)
                    in[l * N + n] = g() % Q[l].value();
            {
                auto pool = MemoryManager::GetPool();
                RNSBase ib(Q, pool), ob(P, pool);
                BaseConverter bc(ib, ob, pool);
                bc.fast_convert_array(ConstRNSIter(in.data(), N), RNSIter(ref.data(), N), pool);
            }
            string name = "bconv_K" + to_string(K);
            bench(
                name.c_str(), lay, [&] {}, [&] { ub::bconv_multidpu(in.data(), out.data(), Q, P, N); },
                [&] { return out == ref; });
        }
        /* HMult as the workloads use it: CMul + relinearize + rescale */
        bench(
            "hmult_relin_rescale", lay,
            [&] {
                x = a;
                x.resize(ctx, a.parms_id(), 3);
            },
            [&] {
                ub::upmem_ckks_multiply_3poly(x, b, ctx, y, 1);
                ub::relinearize_upmem(x, rk, ctx);
                ev.rescale_to_next_inplace(x);
            },
            [&] {
                Ciphertext ref = r_rl;
                ev.rescale_to_next_inplace(ref);
                return same(x, ref);
            });
        if (use_lc)
        {
            auto &s = lc::stats();
            fprintf(
                stderr,
                "[lc] pool %u DPUs, alloc %.0f ms, %lu kernel loads (%.0f ms), %lu table pushes, %lu key pushes, %lu key hits\n",
                lc::pool_dpus(), s.alloc_ms, (unsigned long)s.loads, s.load_ms, (unsigned long)s.table_pushes,
                (unsigned long)s.key_pushes, (unsigned long)s.key_hits);
        }
    }
    fprintf(stderr, "[lc] %d failure(s)\n", fails);
    return fails ? 2 : 0;
}
