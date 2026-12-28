/* Correctness of every operation of the backend against SEAL.

   All results must equal SEAL bit for bit, except the hoisted rotations and the deferred rotation sum, whose noise
   differs, so their decrypted values are compared.

   Usage: seal_lc <N> <limbs> [reps]     (the last limb is the special prime, at least 4 limbs)
   Env: SKIP_OPS=op1,op2 skips operations
   CSV on stdout: lc,operation,N,data limbs,layout,first_ms,steady_ms,ok */
#include "seal/seal.h"
#include "seal/upmem/host/upmem_backend.h"
#include "seal/util/galois.h"
#include "seal/util/ntt.h"
#include "seal/util/uintcore.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/rns.h"
#include "seal/upmem/host/lc_layout.h"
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
        fprintf(stderr, "usage: %s <N> <Lprimes> [reps]\n", argv[0]);
        return 1;
    }
    const size_t N = strtoul(argv[1], 0, 0);
    const int Lp = atoi(argv[2]);
    const int reps = argc > 3 ? max(1, atoi(argv[3])) : 3;
    if (Lp < 4)
    {
        fprintf(stderr, "seal_lc needs at least 4 limbs\n");
        return 1;
    }
    vector<int> bits{ 60 };
    for (int i = 0; i < Lp - 2; i++)
        bits.push_back(40);
    bits.push_back(60);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    SEALContext ctx(parms, true, sec_level_type::none);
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
    const string layout = "LC-" + to_string(lc::slices(N, ctx.key_context_data()->parms().coeff_modulus().size()));
    auto bench = [&](const char *name, function<void()> setup, function<void()> op, function<bool()> check) {
        if (skip.find(string(",") + name + ",") != string::npos)
            return;
        vector<double> t;
        bool ok = true;
        for (int r = 0; r < reps; r++)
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

    const vector<double> roots{ 0.3, -0.6, 1.1 }; /* an odd number of factors */
    Ciphertext r_rs, r_poly;
    ev.rescale_to_next(a, r_rs);
    {
        vector<Ciphertext> f;
        for (double r : roots)
        {
            Plaintext p;
            encd.encode(r, a.parms_id(), a.scale(), p);
            Ciphertext x;
            ev.sub_plain(a, p, x);
            f.push_back(x);
        }
        Ciphertext x;
        ev.multiply(f[0], f[1], x);
        ev.relinearize_inplace(x, rk);
        ev.rescale_to_next_inplace(x);
        ev.mod_switch_to_next_inplace(f[2]);
        ev.multiply(x, f[2], r_poly);
        ev.relinearize_inplace(r_poly, rk);
        ev.rescale_to_next_inplace(r_poly);
    }
    /* largest difference between the decrypted values of two ciphertexts */
    auto distance = [&](const Ciphertext &x, const vector<double> &ref) {
        Plaintext p;
        dec.decrypt(x, p);
        vector<double> v;
        encd.decode(p, v);
        double e = 0;
        for (size_t i = 0; i < v.size(); i++)
            e = max(e, fabs(v[i] - ref[i]));
        return e;
    };
    auto raw = [](const Ciphertext &x, const Ciphertext &y) {
        return std::equal(x.data(), x.data() + x.dyn_array().size(), y.data());
    };

    Ciphertext x;
    vector<Ciphertext> hv;
    bench(
        "ntt_inverse", [&] { x = a; }, [&] { ev.transform_from_ntt_inplace_upmem(x); }, [&] { return raw(x, coeff); });
    bench("ntt_forward", [&] { x = coeff; }, [&] { ev.transform_to_ntt_inplace_upmem(x); }, [&] { return raw(x, a); });
    bench("hadd", [&] { x = a; }, [&] { ev.add_inplace_upmem(x, b); }, [&] { return same(x, r_add); });
    bench("hsub", [&] { x = a; }, [&] { ev.sub_inplace_upmem(x, b); }, [&] { return same(x, r_sub); });
    bench("negate", [&] { x = a; }, [&] { ev.negate_inplace_upmem(x); }, [&] { return same(x, r_neg); });
    bench("pmul", [&] { x = a; }, [&] { ub::pmul(x, pb, ctx); }, [&] { return same(x, r_pm); });
    bench("scalarmul", [&] { x = a; }, [&] { ub::scalar_mul(x, scalar, ctx); }, [&] { return same(x, r_sm); });
    bench("cmul", [&] { x = a; }, [&] { ub::cmul(x, b, ctx); }, [&] { return same(x, r_cm); });
    bench("rescale", [&] { x = a; }, [&] { ub::rescale_upmem(x, ctx); }, [&] { return same(x, r_rs); });
    bench("relinearize", [&] { x = r_cm; }, [&] { ub::relinearize_upmem(x, rk, ctx); }, [&] { return same(x, r_rl); });
    bench("rotate", [&] { x = a; }, [&] { ub::rotate_upmem(x, 1, gk, ctx); }, [&] { return same(x, r_rot); });
    bench("rotate_0", [&] { x = a; }, [&] { ub::rotate_upmem(x, 0, gk, ctx); }, [&] { return same(x, a); });
    bench(
        "rotate_no_key", [&] { x = a; }, [] {},
        [&] {
            try
            {
                ub::rotate_upmem(x, 5, gk, ctx);
            }
            catch (const invalid_argument &)
            {
                return true;
            }
            return false;
        });
    bench(
        "rotate_hoisted", [&] { hv.clear(); },
        [&] { ub::rotate_hoisted_upmem(a, vector<int>{ 0, 1, 2, 3 }, gk, ctx, hv); },
        [&] {
            double err = 0;
            for (size_t s = 0; s < steps.size(); s++)
                err = max(err, distance(hv[s + 1], r_hoist[s]));
            fprintf(stderr, "  hoisted rotations: largest error %.3g\n", err);
            return same(hv[0], a) && err < 1e-3; /* a wrong result decrypts to values far above the CKKS noise */
        });
    bench(
        "rotate_sum", [] {},
        [&] { ub::rotate_sum_upmem(vector<Ciphertext>{ a, a, a }, vector<int>{ 0, 1, 2 }, gk, ctx, x); },
        [&] {
            vector<double> ref(va.size());
            for (size_t i = 0; i < ref.size(); i++)
                ref[i] = va[i] + r_hoist[0][i] + r_hoist[1][i];
            const double err = distance(x, ref);
            fprintf(stderr, "  rotation sum: largest error %.3g\n", err);
            return err < 1e-3;
        });
    {
        auto tool = ctx.key_context_data()->galois_tool();
        const uint32_t elt = tool->get_elt_from_step(1);
        int logN = 0;
        while ((size_t(1) << logN) < N)
            logN++;
        vector<uint32_t> T(N);
        for (size_t i = N; i < 2 * N; i++)
        {
            const uint64_t r = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
            T[i - N] = reverse_bits<uint32_t>((uint32_t)(((elt * r) >> 1) & (N - 1)), logN);
        }
        vector<uint64_t> out(L * N), ref(L * N);
        for (size_t l = 0; l < L; l++)
            tool->apply_galois_ntt(ConstCoeffIter(a.data(0) + l * N), elt, CoeffIter(ref.data() + l * N));
        for (const char *dpu : { "0", "1" })
        {
            setenv("HEPIM_AUTO_DPU", dpu, 1);
            bench(
                *dpu == '1' ? "automorphism_dpu" : "automorphism_host", [&] { fill(out.begin(), out.end(), 0); },
                [&] { ub::automorph(a.data(0), out.data(), T.data(), N, L); }, [&] { return out == ref; });
        }
        unsetenv("HEPIM_AUTO_DPU");
    }
    bench("reduce_sum", [] {}, [&] { ub::reduce_sum(terms, ctx, x); }, [&] { return same(x, r_red); });
    {
        /* two inner sums of a linear transform, one with an absent diagonal */
        Ciphertext t1, r0, r1;
        ev.multiply_plain(b, pa, t1);
        ev.add(r_pm, t1, r0);
        r1 = t1;
        vector<Ciphertext> out(2, a);
        bench(
            "inner_sum", [] {},
            [&] { lc::bsgs_inner({ &a, &b }, { { pb.data(), pa.data() }, { nullptr, pa.data() } }, out, ctx); },
            [&] { return raw(out[0], r0) && raw(out[1], r1); });
    }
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
        bench(
            K == 2 ? "bconv_K2" : "bconv_KL", [] {}, [&] { ub::bconv(in.data(), out.data(), Q, P, N); },
            [&] { return out == ref; });
    }
    bench("polyeval", [] {}, [&] { ub::evalpoly_upmem(a, roots, rk, ctx, x); }, [&] { return same(x, r_poly); });
    bench(
        "hmult", [&] { x = a; },
        [&] {
            ub::cmul(x, b, ctx);
            ub::relinearize_upmem(x, rk, ctx);
            ub::rescale_upmem(x, ctx);
        },
        [&] {
            Ciphertext ref = r_rl;
            ev.rescale_to_next_inplace(ref);
            return same(x, ref);
        });
    {
        auto &s = lc::stats();
        fprintf(
            stderr, "[lc] %u DPUs, %lu kernel loads, %lu table pushes, %lu key pushes, %lu key hits\n", lc::pool_dpus(),
            (unsigned long)s.loads, (unsigned long)s.table_pushes, (unsigned long)s.key_pushes,
            (unsigned long)s.key_hits);
    }
    fprintf(stderr, "[lc] %d failure(s)\n", fails);
    return fails ? 1 : 0;
}
