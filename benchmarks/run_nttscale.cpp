/* NTT throughput against DPU count in the split-limb layout (Figure 4(d) of the paper).

   A batch of limb polynomials is transformed with the backend NTT
   (lc::ntt, bit-exact with SEAL) on a DPU set of G limb groups x k slices.
   Each DPU budget is run with k = 1, 8 and 64 slices per limb. Every batch fills
   four rounds of the DPU set, and the first result is checked against SEAL.

   Usage: seal_nttscale <N> [reps]
   CSV on stdout: nttscale,N,dpus,k,groups,limb_ntts,ms,ntt_per_s,ok */
#include "seal/seal.h"
#include "seal/util/ntt.h"
#include "seal/upmem/host/lc_layout.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace seal;
using namespace seal::util;
namespace lc = seal::upmem::upmem_backend::lc;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    const size_t N = argc > 1 ? strtoul(argv[1], 0, 0) : 4096;
    const int reps = argc > 2 ? atoi(argv[2]) : 3;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 60 }));
    SEALContext ctx(parms, true, sec_level_type::none);
    auto tabs = ctx.first_context_data()->small_ntt_tables();
    const Modulus &q = tabs[0].modulus();
    printf("#nttscale,N,dpus,k,groups,limb_ntts,ms,ntt_per_s,ok\n");

    struct Row
    {
        uint32_t k, G;
    };

    vector<Row> rows{ Row{ 1, 1 } };
    for (uint32_t D : { 512u, 1024u, 2048u })
        for (uint32_t k : { 1u, 8u, 64u })
            rows.push_back(Row{ k, D / k });
    int failures = 0;
    for (Row r : rows)
    {
        setenv("HEPIM_LC_K", to_string(r.k).c_str(), 1);
        if (lc::slices(N) != r.k)
        {
            fprintf(stderr, "k=%u unsupported at N=%zu\n", r.k, N);
            continue;
        }
        lc::release();
        const size_t J = 2ull * r.G * 4; /* four rounds of G groups, two limb polys per group */
        vector<vector<uint64_t>> x(J, vector<uint64_t>(N)), ref;
        mt19937_64 g(9);
        for (auto &v : x)
            for (auto &c : v)
                c = g() % q.value();
        ref = x;
        for (auto &v : ref)
            ntt_negacyclic_harvey(CoeffIter(v.data()), tabs[0]);
        vector<uint64_t *> polys(J);
        vector<const NTTTables *> t(J, &tabs[0]);
        bool ok = true;
        vector<double> ms;
        for (int rep = 0; rep <= reps; rep++)
        {
            auto y = x;
            for (size_t j = 0; j < J; j++)
                polys[j] = y[j].data();
            double t0 = now_ms();
            lc::ntt(polys, t, false, r.G);
            double dt = now_ms() - t0;
            if (rep == 0)
                ok = (y == ref); /* first call also allocates and pushes tables */
            else
                ms.push_back(dt);
        }
        failures += !ok;
        sort(ms.begin(), ms.end());
        const double m = ms[ms.size() / 2];
        printf(
            "nttscale,%zu,%u,%u,%u,%zu,%.2f,%.1f,%s\n", N, lc::pool_dpus(), r.k, r.G, J, m, J / (m / 1e3),
            ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    return failures ? 1 : 0;
}
