/* Layout sweep: for each operation, vary the data layout across DPUs and time it,
   to justify the chosen layout per operation.

   Axis 1 (limb-packing): limbs_per_dpu in the divisors of L. limbs_per_dpu=1 is
   one RNS limb per DPU (max limb-level parallelism); limbs_per_dpu=L packs the
   whole ciphertext onto a single DPU (serial across limbs). Swept for the
   element-wise / dyadic ops: hadd, pmult, scalarmul (cmult), CMul (3-poly).

   Axis 2 (cross-limb partition): BConv as a single DPU holding all L input limbs
   vs one input limb per DPU (L DPUs, host aggregates). One gather/scatter either way.

   Prints CSV: layout,<op>,<N>,<L>,<lpd|variant>,<dpus>,<ms>
   Usage: run_layout <N> <Lprimes> [reps]     (default N=65536, Lprimes=26, reps=1) */
#include "seal/seal.h"
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <cstdio>
#include <sys/time.h>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void hadd(Ciphertext &, const Ciphertext &, size_t, const SEALContext &, Ciphertext &, size_t);
void pmult(Ciphertext &, const Plaintext, size_t, const SEALContext &, Ciphertext &, const size_t);
void cmult(Ciphertext &, const uint64_t, size_t, const SEALContext &, Ciphertext &, const size_t);
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void bconv(const uint64_t *, uint64_t *, const vector<Modulus> &, const vector<Modulus> &, size_t);
void bconv_multidpu(const uint64_t *, uint64_t *, const vector<Modulus> &, const vector<Modulus> &, size_t);
}}} // namespace seal::upmem::upmem_backend

using namespace seal::upmem::upmem_backend;

static double now_s()
{
    struct timeval t;
    gettimeofday(&t, 0);
    return t.tv_sec + t.tv_usec * 1e-6;
}

#define TIME(...)                         \
    ({                                    \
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

    vector<int> bits;
    bits.push_back(60);
    for (int i = 0; i < Lp - 2; i++)
        bits.push_back(40);
    bits.push_back(60);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    SEALContext context(parms, true, sec_level_type::none);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    Encryptor enc(context, pk);
    CKKSEncoder encoder(context);
    double scale = pow(2.0, 40);
    size_t slots = encoder.slot_count();
    vector<double> v(slots, 0.5);
    Plaintext pv;
    encoder.encode(v, scale, pv);
    Ciphertext ca;
    enc.encrypt(pv, ca);
    Ciphertext cb = ca;
    size_t L = ca.coeff_modulus_size();

    // divisors of L (the valid limb-packing factors for pmult/cmult; cmul/hadd accept these too)
    vector<size_t> divs;
    for (size_t d = 1; d <= L; d++)
        if (L % d == 0)
            divs.push_back(d);

    fprintf(stderr, "[layout] N=%zu Lprimes=%d L=%zu reps=%d divisors={", N, Lp, L, reps);
    for (size_t d : divs)
        fprintf(stderr, "%zu ", d);
    fprintf(stderr, "}\n");
    fflush(stderr);
    printf("layout,op,N,L,lpd,dpus,ms\n");
    fflush(stdout);
    double ms;

    // Axis 1: limb-packing sweep
    for (size_t d : divs)
    {
        try
        {
            Ciphertext a = ca, r;
            ms = TIME({
                Ciphertext x = ca, y;
                hadd(x, cb, 2, context, y, d);
            });
            printf("layout,hadd,%zu,%zu,%zu,%zu,%.3f\n", N, L, d, (2 * L) / d, ms);
            fflush(stdout);
        }
        catch (std::exception &e)
        {
            printf("layout,hadd,%zu,%zu,%zu,-,ERR:%s\n", N, L, d, e.what());
            fflush(stdout);
        }
    }
    for (size_t d : divs)
    {
        try
        {
            ms = TIME({
                Ciphertext x = ca, u;
                pmult(x, pv, 0, context, u, d);
            });
            printf("layout,pmult,%zu,%zu,%zu,%zu,%.3f\n", N, L, d, L / d, ms);
            fflush(stdout);
        }
        catch (std::exception &e)
        {
            printf("layout,pmult,%zu,%zu,%zu,-,ERR:%s\n", N, L, d, e.what());
            fflush(stdout);
        }
    }
    for (size_t d : divs)
    {
        try
        {
            ms = TIME({
                Ciphertext x = ca, u;
                cmult(x, (uint64_t)1234567, 0, context, u, d);
            });
            printf("layout,scalarmul,%zu,%zu,%zu,%zu,%.3f\n", N, L, d, L / d, ms);
            fflush(stdout);
        }
        catch (std::exception &e)
        {
            printf("layout,scalarmul,%zu,%zu,%zu,-,ERR:%s\n", N, L, d, e.what());
            fflush(stdout);
        }
    }
    for (size_t d : divs)
    {
        try
        {
            ms = TIME({
                Ciphertext a = ca;
                a.resize(context, ca.parms_id(), 3);
                Ciphertext u;
                upmem_ckks_multiply_3poly(a, cb, context, u, d);
            });
            printf("layout,cmul,%zu,%zu,%zu,%zu,%.3f\n", N, L, d, L / d, ms);
            fflush(stdout);
        }
        catch (std::exception &e)
        {
            printf("layout,cmul,%zu,%zu,%zu,-,ERR:%s\n", N, L, d, e.what());
            fflush(stdout);
        }
    }

    // Axis 2: BConv cross-limb partition (1 DPU vs one-input-limb-per-DPU)
    // ModUp-style Q->P with |P| = |Q| = L; both variants do one gather + one scatter.
    {
        vector<Modulus> ibase(context.get_context_data(ca.parms_id())->parms().coeff_modulus());
        vector<Modulus> obase = CoeffModulus::Create(N, vector<int>(L, 59));
        vector<uint64_t> in((size_t)L * N, 1), out((size_t)obase.size() * N);
        try
        {
            ms = TIME({ bconv(in.data(), out.data(), ibase, obase, N); });
            printf("layout,bconv,%zu,%zu,1dpu,1,%.3f\n", N, L, ms);
            fflush(stdout);
        }
        catch (std::exception &e)
        {
            printf("layout,bconv,%zu,%zu,1dpu,1,ERR:%s\n", N, L, e.what());
            fflush(stdout);
        }
        try
        {
            ms = TIME({ bconv_multidpu(in.data(), out.data(), ibase, obase, N); });
            printf("layout,bconv,%zu,%zu,Ldpu,%zu,%.3f\n", N, L, L, ms);
            fflush(stdout);
        }
        catch (std::exception &e)
        {
            printf("layout,bconv,%zu,%zu,Ldpu,%zu,ERR:%s\n", N, L, L, e.what());
            fflush(stdout);
        }
    }
    fprintf(stderr, "[layout] done N=%zu L=%zu\n", N, L);
    fflush(stderr);
    return 0;
}
