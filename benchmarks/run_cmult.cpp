/* ScalarMul correctness: UPMEM scalar-ciphertext multiply vs a direct per-limb
   reference (coeff * (scalar mod qi) mod qi) computed from the raw data. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
#include <cstdint>

using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void cmult(
    Ciphertext &encrypted, const uint64_t scalar, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t poly_modulus_degree = 4096;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { 60, 40 }));

    SEALContext context(parms, 64, 64);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    Encryptor encryptor(context, pk);
    CKKSEncoder encoder(context);

    double scale = pow(2.0, 40);
    vector<double> va = { 1.5, -2.25, 3.0, 0.75 };
    Plaintext pa;
    encoder.encode(va, scale, pa);
    Ciphertext ca;
    encryptor.encrypt(pa, ca);

    auto &parms2 = context.get_context_data(ca.parms_id())->parms();
    auto &mods = parms2.coeff_modulus();
    size_t L = ca.coeff_modulus_size();
    size_t N = ca.poly_modulus_degree();
    uint64_t scalar = 1234567ULL;

    // Reference on raw coefficients.
    vector<uint64_t> ref(ca.data(), ca.data() + 2 * L * N);
    for (size_t comp = 0; comp < 2; comp++)
        for (size_t l = 0; l < L; l++)
        {
            uint64_t q = mods[l].value();
            uint64_t s = scalar % q;
            for (size_t n = 0; n < N; n++)
            {
                size_t idx = comp * L * N + l * N + n;
                ref[idx] = (uint64_t)(((unsigned __int128)ref[idx] * s) % q);
            }
        }

    Ciphertext dpu = ca;
    Ciphertext unused;
    seal::upmem::upmem_backend::cmult(dpu, scalar, 0, context, unused, 1);

    size_t total = 2 * L * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; ++i)
        if (dpu.data()[i] != ref[i])
        {
            if (!mism)
                firsti = i;
            ++mism;
        }

    cout << "ScalarMul (s x ct) vs reference over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " mismatches, first @" << firsti << ": dpu " << dpu.data()[firsti] << " ref "
             << ref[firsti] << ")";
    cout << endl;
    return mism ? 2 : 0;
}
