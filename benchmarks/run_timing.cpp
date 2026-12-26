/* Timing sweep: build one CKKS context per (N,L) so that all operations share its keys, then time
   the selected kernels. Prints CSV: kernel,N,Ldata,dpus,param,ms_avg
   Usage: run_timing <N> <Lprimes> [reps]   (Ldata = Lprimes-1, special peeled)
   Env: ONLY=<kernel> runs just that one; CONV_NROT=<n> sets Conv rotations.
   kernels: ntt hadd pmul cmul bconv relin rotate conv reduce automorph evalmod bootstrap
   brk rows: kernel,N,L,total_ms,xfer_ms,dpu_ms,host_ms. A warm-up (skip with NO_WARMUP=1)
   allocates the DPU set and makes tables and keys resident before timing. */
#include "seal/seal.h"
#include "seal/util/uintcore.h"
#include "seal/upmem/support/ntt_context.h"
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <sys/time.h>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void hadd(Ciphertext &, const Ciphertext &, size_t, const SEALContext &, Ciphertext &, size_t);
void pmult(Ciphertext &, const Plaintext, size_t, const SEALContext &, Ciphertext &, size_t);
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, size_t);
void bconv(const uint64_t *, uint64_t *, const vector<Modulus> &, const vector<Modulus> &, size_t);
void bconv_multidpu(const uint64_t *, uint64_t *, const vector<Modulus> &, const vector<Modulus> &, size_t);
void perform_ntt(Ciphertext &, const SEALContext &, const ntt_direction, const size_t);
void conv_upmem(
    const Ciphertext &, const vector<int> &, const vector<Plaintext> &, const GaloisKeys &, const SEALContext &,
    Ciphertext &);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
void rotate_upmem(Ciphertext &, int, const GaloisKeys &, const SEALContext &);
void reduce_sum(const vector<Ciphertext> &, const SEALContext &, Ciphertext &, size_t);
void automorph(const uint64_t *, uint64_t *, const uint32_t *, size_t, size_t);
void evalpoly_upmem(Ciphertext, const vector<double> &, double, const RelinKeys &, const SEALContext &, Ciphertext &);
extern double g_xfer_ms, g_dpu_ms;
extern unsigned long long g_mram_bytes;
void bench_reset();
void bootstrap_upmem(
    const Ciphertext &, const vector<int> &, const vector<Plaintext> &, const vector<int> &, const vector<Plaintext> &,
    const GaloisKeys &, const RelinKeys &, const SEALContext &, Ciphertext &);
}}} // namespace seal::upmem::upmem_backend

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
    if (Lp < 7 && !only)
    {
        fprintf(
            stderr,
            "seal_timing: EvalMod and bootstrapping need at least 7 limbs, or select one operation with ONLY\n");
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
    auto brk = [&](const char *k) {
        printf(
            "brk,%s,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.0f\n", k, N, L, ms, g_xfer_ms / reps, g_dpu_ms / reps,
            ms - (g_xfer_ms + g_dpu_ms) / reps, (double)g_mram_bytes / reps);
    };
    /* warm-up: first call allocates the DPU set and pushes tables/keys once */
    if (!getenv("NO_WARMUP"))
    {
        Ciphertext w = ca;
        perform_ntt(w, context, seal::upmem::upmem_backend::forward, 1);
        perform_ntt(w, context, seal::upmem::upmem_backend::inverse, 1);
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
            perform_ntt(a, context, seal::upmem::upmem_backend::inverse, 1);
        });
        printf("intt,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
        brk("intt");
        Ciphertext c = ca;
        perform_ntt(c, context, seal::upmem::upmem_backend::inverse, 1);
        bench_reset();
        ms = TIME({
            Ciphertext a = c;
            perform_ntt(a, context, seal::upmem::upmem_backend::forward, 1);
        });
        printf("ntt,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
        brk("ntt");
    }

    if (want("hadd"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca, r;
            hadd(a, cb, 2, context, r, 1);
        });
        printf("hadd,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
        brk("hadd");
    }
    if (want("pmul"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca, u;
            pmult(a, pv, 0, context, u, 1);
        });
        printf("pmul,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
        brk("pmul");
    }
    if (want("cmul"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            a.resize(context, ca.parms_id(), 3);
            Ciphertext u;
            upmem_ckks_multiply_3poly(a, cb, context, u, 1);
        });
        printf("cmul,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
        brk("cmul");
    }
    if (want("bconv"))
    {
        vector<Modulus> ib(context.get_context_data(ca.parms_id())->parms().coeff_modulus());
        auto ob = CoeffModulus::Create(N, { 59, 59 });
        vector<uint64_t> in(ib.size() * N, 1), out(ob.size() * N);
        bench_reset();
        ms = TIME({ bconv_multidpu(in.data(), out.data(), ib, ob, N); });
        printf("bconv,%zu,%zu,%zu,K=2,%.3f\n", N, L, ib.size(), ms);
        brk("bconv");
        auto obL = CoeffModulus::Create(N, vector<int>(ib.size(), 59));
        vector<uint64_t> outL(obL.size() * N);
        bench_reset();
        ms = TIME({ bconv_multidpu(in.data(), outL.data(), ib, obL, N); });
        printf("bconv_KL,%zu,%zu,%zu,K=L,%.3f\n", N, L, ib.size(), ms);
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
        printf("relin,%zu,%zu,%zu,-,%.3f\n", N, L, L + 1, ms);
        brk("relin");
    }
    if (want("rotate"))
    {
        bench_reset();
        ms = TIME({
            Ciphertext a = ca;
            rotate_upmem(a, 1, gk, context);
        });
        printf("rotate,%zu,%zu,%zu,-,%.3f\n", N, L, L + 1, ms);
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
            printf("conv,%zu,%zu,%zu,nrot=%d,%.3f\n", N, L, L, nrot, ms);
        }
    }
    if (want("reduce"))
    {
        vector<Ciphertext> cts(6, ca);
        bench_reset();
        ms = TIME({
            Ciphertext r;
            reduce_sum(cts, context, r, 1);
        });
        printf("reduce,%zu,%zu,%zu,T=6,%.3f\n", N, L, L, ms);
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
        printf("automorph,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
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
    }
    if (want("evalmod"))
    {
        vector<double> roots = { 0.3, -0.6, 1.1, 0.2 };
        bench_reset();
        ms = TIME({
            Ciphertext o;
            evalpoly_upmem(ca, roots, scale, rk, context, o);
        });
        printf("evalmod,%zu,%zu,%zu,deg4,%.3f\n", N, L, L, ms);
        brk("evalmod");
    }
    if (want("bootstrap"))
    {
        vector<int> steps = { 0, 1, 2 };
        auto pid1 = context.get_context_data(ca.parms_id())->next_context_data()->parms_id();
        auto pid2 = context.get_context_data(pid1)->next_context_data()->parms_id();
        Plaintext ps;
        encoder.encode(v, scale, ps);
        Plaintext pc;
        encoder.encode(v, pid2, scale, pc);
        vector<Plaintext> s2c = { ps, ps, ps }, c2s = { pc, pc, pc };
        bench_reset();
        ms = TIME({
            Ciphertext o;
            bootstrap_upmem(ca, steps, s2c, steps, c2s, gk, rk, context, o);
        });
        printf("bootstrap,%zu,%zu,%zu,-,%.3f\n", N, L, L, ms);
        brk("bootstrap");
    }
    return 0;
}
