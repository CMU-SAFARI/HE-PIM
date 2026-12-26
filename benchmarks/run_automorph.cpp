/* Automorphism correctness: UPMEM NTT-domain Galois permute vs SEAL GaloisTool. */
#include "seal/seal.h"
#include "seal/util/galois.h"
#include "seal/util/iterator.h"
#include "seal/util/uintcore.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;
using namespace seal::util;

namespace seal { namespace upmem { namespace upmem_backend {
void automorph(const uint64_t *, uint64_t *, const uint32_t *, size_t, size_t);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 4096;
    int logN = 12;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40 }));
    SEALContext context(parms, 64, 64);
    auto cd = context.key_context_data();
    auto galois_tool = cd->galois_tool();
    auto &mods = cd->parms().coeff_modulus();
    size_t L = mods.size();
    uint32_t galois_elt = 3;

    vector<uint64_t> in(L * N), ref(L * N, 0), dpu(L * N, 0);
    srand(999);
    for (size_t i = 0; i < L; i++)
    {
        uint64_t q = mods[i].value();
        for (size_t n = 0; n < N; n++)
            in[i * N + n] = (((uint64_t)rand() << 32) ^ (uint64_t)rand()) % q;
    }

    // SEAL reference, per limb
    for (size_t i = 0; i < L; i++)
        galois_tool->apply_galois_ntt(ConstCoeffIter(in.data() + i * N), galois_elt, CoeffIter(ref.data() + i * N));

    // Build permutation table T with SEAL's exact formula
    vector<uint32_t> T(N);
    uint32_t ccm1 = (uint32_t)N - 1;
    for (size_t i = N; i < (N << 1); i++)
    {
        uint32_t reversed = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
        uint64_t index_raw = ((uint64_t)galois_elt * (uint64_t)reversed) >> 1;
        index_raw &= (uint64_t)ccm1;
        T[i - N] = reverse_bits<uint32_t>((uint32_t)index_raw, logN);
    }
    seal::upmem::upmem_backend::automorph(in.data(), dpu.data(), T.data(), N, L);

    size_t total = L * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; i++)
        if (dpu[i] != ref[i])
        {
            if (!mism)
                firsti = i;
            mism++;
        }
    cout << "Automorphism (Galois " << galois_elt << ", NTT domain) vs SEAL over " << total
         << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " bad, first @" << firsti << ": dpu " << dpu[firsti] << " seal " << ref[firsti] << ")";
    cout << endl;
    return mism ? 2 : 0;
}
