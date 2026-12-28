/* Latency of single operations at a given N and number of limbs.

   Usage: seal_timing [N] [limbs] [reps]     (default 65536 26 1, the last limb is the special prime)
   Env: ONLY=<operation>   runs one of ntt hadd pmul cmul bconv relin rotate conv reduce automorph evalmod
        CONV_NROT=<n>      number of rotations of conv
        INNER_BITS=<b>     size of the inner primes (default 40, the paper uses 59)
        SCALE_BITS=<b>     scale of the plaintexts (default 40, the paper uses 50)
        NO_WARMUP=1        skips the run that allocates the DPUs and loads the tables and keys
   CSV on stdout, in ms, mean over reps:
     <operation>,N,data limbs,DPUs,parameter,total
     brk,<operation>,N,data limbs,total,CPU-DPU transfer,DPU computation,CPU rearrangement,MRAM bytes
   The total of an in-place operation includes the copy of its operand in host memory. */
#include "seal/seal.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/upmem_backend.h"
#include "seal/util/uintcore.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <string>
#include <cstdlib>
#include <sys/time.h>
using namespace std;
using namespace seal;

using namespace seal::upmem::upmem_backend;

static double now_s()
{
    struct timeval t;
    gettimeofday(&t, 0);
    return t.tv_sec + t.tv_usec * 1e-6;
}

/* one untimed call first: it makes keys, tables and Shoup factors resident, so the
   reported time is the steady state of repeated use */
#define TIME(...)                         \
    ({                                    \
        {                                 \
            __VA_ARGS__;                  \
        }                                 \
        bench_reset();                    \
        double s = now_s();               \
        for (int _i = 0; _i < reps; _i++) \
        {                                 \
            __VA_ARGS__;                  \
        }                                 \
        (now_s() - s) / reps * 1e3;       \
    })

int main(int argc, char **argv)
{
    size_t N = argc > 1 ? strtoul(argv[1], 0, 0) : 65536;
    int Lp = argc > 2 ? atoi(argv[2]) : 26;
    int reps = argc > 3 ? atoi(argv[3]) : 1;
    const char *only = getenv("ONLY");
    if (Lp < 4 && (!only || string(only) == "evalmod"))
    {
        fprintf(stderr, "seal_timing: evalmod needs at least 4 limbs, or select another operation with ONLY\n");
        return 1;
    }
    auto want = [&](const string &k) {
        return !only || string(only) == k;
    };

    /* INNER_BITS (default 40) sets the inner primes; 59 gives the paper chain {60, 59 x (Lp-2), 60} */
    const int inner = getenv("INNER_BITS") ? atoi(getenv("INNER_BITS")) : 40;
    vector<int> bits;
    bits.push_back(60);
    for (int i = 0; i < Lp - 2; i++)
        bits.push_back(inner);
    bits.push_back(60);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    SEALContext context(parms, true, sec_level_type::none);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    RelinKeys rk;
    keygen.create_relin_keys(rk);
    vector<int> gsteps;
    for (int s = 1; s <= 32; s++)
        gsteps.push_back(s);
    GaloisKeys gk;
    keygen.create_galois_keys(gsteps, gk);
    Encryptor enc(context, pk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, getenv("SCALE_BITS") ? atoi(getenv("SCALE_BITS")) : 40);
    size_t slots = encoder.slot_count();
    vector<double> v(slots, 0.5);
    Plaintext pv;
    encoder.encode(v, scale, pv);
    Ciphertext ca;
    enc.encrypt(pv, ca);
    Ciphertext cb = ca;
    size_t L = ca.coeff_modulus_size();
    int logN = 0;
    while ((size_t(1) << logN) < N)
        logN++;
    double ms;
    int failures = 0;
    auto brk = [&](const char *k) {
        printf(
            "brk,%s,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.0f\n", k, N, L, ms, g_xfer_ms / reps, g_dpu_ms / reps,
            ms - (g_xfer_ms + g_dpu_ms) / reps, (double)g_mram_bytes / reps);
    };
    /* warm-up: first call allocates the DPU set and pushes tables/keys once */
    if (!getenv("NO_WARMUP"))
    {
        Ciphertext w = ca;
        perform_ntt(w, context, seal::upmem::upmem_backend::forward);
        perform_ntt(w, context, seal::upmem::upmem_backend::inverse);
        Ciphertext a = ca;
        a.resize(context, ca.parms_id(), 3);
        relinearize_upmem(a, rk, context);
        Ciphertext b = ca;
        rotate_upmem(b, 1, gk, context);
    }
    if (want("ntt"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            perform_ntt(a, context, seal::upmem::upmem_backend::inverse);
        });
        printf("intt,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("intt");
        Ciphertext c = ca;
        perform_ntt(c, context, seal::upmem::upmem_backend::inverse);
        bench_reset();
        ms = TIME({
            Ciphertext a = c;
            perform_ntt(a, context, seal::upmem::upmem_backend::forward);
        });
        printf("ntt,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("ntt");
    }

    if (want("hadd"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            hadd(a, cb, 2, context);
        });
        printf("hadd,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("hadd");
    }
    if (want("pmul"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            pmul(a, pv, context);
        });
        printf("pmul,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("pmul");
    }
    if (want("cmul"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            a.resize(context, ca.parms_id(), 3);
            cmul(a, cb, context);
        });
        printf("cmul,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("cmul");
    }
    if (want("bconv"))
    {
        /* output primes that differ from the input primes, and random input */
        vector<Modulus> ib(context.first_context_data()->parms().coeff_modulus());
        vector<int> all = bits;
        all.insert(all.end(), L, 59);
        auto primes = CoeffModulus::Create(N, all);
        vector<Modulus> obL(primes.end() - L, primes.end()), ob(obL.begin(), obL.begin() + min<size_t>(2, L));
        vector<uint64_t> in(L * N), out(ob.size() * N), outL(L * N);
        mt19937_64 g(1);
        for (size_t l = 0; l < L; l++)
            for (size_t n = 0; n < N; n++)
                in[l * N + n] = g() % ib[l].value();
        bench_reset();
        ms = TIME({ bconv(in.data(), out.data(), ib, ob, N); });
        printf("bconv,%zu,%zu,%u,K=2,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("bconv");
        bench_reset();
        ms = TIME({ bconv(in.data(), outL.data(), ib, obL, N); });
        printf("bconv_KL,%zu,%zu,%u,K=L,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("bconv_KL");
    }
    if (want("relin"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            a.resize(context, ca.parms_id(), 3);
            relinearize_upmem(a, rk, context);
        });
        printf("relin,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("relin");
    }
    if (want("rotate"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            rotate_upmem(a, 1, gk, context);
        });
        printf("rotate,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("rotate");
    }
    if (want("conv"))
    {
        const char *cs = getenv("CONV_NROT");
        vector<int> cset;
        if (cs)
            cset.push_back(atoi(cs));
        else
            cset = { 4, 8, 16, 32 };
        for (int nrot : cset)
        {
            vector<int> steps;
            vector<Plaintext> diags;
            for (int r = 0; r < nrot; r++)
            {
                steps.push_back(r);
                diags.push_back(pv);
            }
            ms = TIME({
                Ciphertext r2;
                conv_upmem(ca, steps, diags, gk, context, r2);
            });
            printf("conv,%zu,%zu,%u,nrot=%d,%.3f\n", N, L, lc::pool_dpus(), nrot, ms);
        }
    }
    if (want("reduce"))
    {
        vector<Ciphertext> cts(6, ca);
        bench_reset();
        ms = TIME({
            Ciphertext r;
            reduce_sum(cts, context, r);
        });
        printf("reduce,%zu,%zu,%u,T=6,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("reduce");
    }
    if (want("automorph"))
    {
        auto gt = context.key_context_data()->galois_tool();
        uint32_t elt = gt->get_elt_from_step(1);
        vector<uint32_t> T(N);
        uint32_t ccm1 = (uint32_t)N - 1;
        for (size_t i = N; i < (N << 1); i++)
        {
            uint32_t r = util::reverse_bits<uint32_t>((uint32_t)i, logN + 1);
            uint64_t ir = ((uint64_t)elt * (uint64_t)r) >> 1;
            ir &= (uint64_t)ccm1;
            T[i - N] = util::reverse_bits<uint32_t>((uint32_t)ir, logN);
        }
        vector<uint64_t> outb(L * N);
        bench_reset();
        ms = TIME({ automorph(ca.data(0), outb.data(), T.data(), N, L); });
        printf("automorph,%zu,%zu,%u,-,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("automorph");
        /* check: the backend result equals the host permutation for several steps */
        size_t bad = 0;
        for (int st : { 1, 2, 5, 32 })
        {
            uint32_t e = gt->get_elt_from_step(st);
            vector<uint32_t> Ts(N);
            for (size_t i = N; i < (N << 1); i++)
            {
                uint32_t r = util::reverse_bits<uint32_t>((uint32_t)i, logN + 1);
                uint64_t ir = ((uint64_t)e * (uint64_t)r) >> 1;
                ir &= (uint64_t)ccm1;
                Ts[i - N] = util::reverse_bits<uint32_t>((uint32_t)ir, logN);
            }
            automorph(ca.data(0), outb.data(), Ts.data(), N, L);
            for (size_t l = 0; l < L; l++)
                for (size_t i = 0; i < N; i++)
                    bad += outb[l * N + i] != ca.data(0)[l * N + Ts[i]];
        }
        printf("check,automorph,%zu,%zu,%s,%zu\n", N, L, bad ? "FAIL" : "PASS", bad);
        failures += bad != 0;
    }
    if (want("evalmod"))
    {
        vector<double> roots = { 0.3, -0.6, 1.1, 0.2 };
        bench_reset();
        ms = TIME({
            Ciphertext o;
            evalpoly_upmem(ca, roots, rk, context, o);
        });
        printf("evalmod,%zu,%zu,%u,deg4,%.3f\n", N, L, lc::pool_dpus(), ms);
        brk("evalmod");
    }
    return failures ? 1 : 0;
}
