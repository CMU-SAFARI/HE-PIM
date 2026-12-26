/* PMul correctness test: UPMEM plaintext-ciphertext multiply vs SEAL CPU
   multiply_plain (both size-2, NTT domain). */
#include "seal/seal.h"
#include <iostream>
#include <vector>
#include <cstdint>

using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void pmult(
    Ciphertext &encrypted, const Plaintext plaintext, std::size_t size, const SEALContext &context, Ciphertext &result,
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
    Evaluator evaluator(context);

    double scale = pow(2.0, 20); // the product must fit the single 60-bit data limb
    vector<double> va = { 1.5, -2.25, 3.0, 0.75 };
    vector<double> vp = { 2.0, 0.5, -3.0, 1.25 };
    Plaintext pa, pp;
    encoder.encode(va, scale, pa);
    encoder.encode(vp, scale, pp);
    Ciphertext ca;
    encryptor.encrypt(pa, ca);

    // Reference: SEAL CPU plaintext multiply (size-2).
    Ciphertext ref = ca;
    evaluator.multiply_plain_inplace(ref, pp);

    // DPU PMul in place.
    Ciphertext dpu = ca;
    Ciphertext unused;
    seal::upmem::upmem_backend::pmult(dpu, pp, 0, context, unused, 1);

    size_t L = ca.coeff_modulus_size();
    size_t N = ca.poly_modulus_degree();
    size_t total = 2 * L * N;

    size_t mism = 0, firsti = 0;
    for (size_t i = 0; i < total; ++i)
        if (dpu.data()[i] != ref.data()[i])
        {
            if (!mism)
                firsti = i;
            ++mism;
        }

    cout << "PMul (pt x ct) vs SEAL CPU over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " mismatches, first @" << firsti << ": dpu " << dpu.data()[firsti] << " cpu "
             << ref.data()[firsti] << ")";
    cout << endl;
    return mism ? 2 : 0;
}
