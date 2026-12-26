/* CMul correctness test: compare the UPMEM DPU 3-component ciphertext product
   against SEAL's own CPU multiply (both size-3, NTT domain). */
#include "seal/seal.h"
#include <iostream>
#include <vector>
#include <cstdint>

using namespace std;
using namespace seal;

// Backend entry (defined in libseal via upmem/host/multiplication.cpp).
namespace seal { namespace upmem { namespace upmem_backend {
void upmem_ckks_multiply_3poly(
    Ciphertext &encrypted1, const Ciphertext &encrypted2, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t poly_modulus_degree = 4096;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { 60, 40 }));

    SEALContext context(parms, 64, 64); // UPMEM 2D-NTT layout
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    Encryptor encryptor(context, pk);
    CKKSEncoder encoder(context);
    Evaluator evaluator(context);

    double scale = pow(2.0, 20); // the product must fit the single 60-bit data limb
    vector<double> va = { 1.5, -2.25, 3.0, 0.75 };
    vector<double> vb = { 0.5, 4.0, -1.5, 2.0 };
    Plaintext pa, pb;
    encoder.encode(va, scale, pa);
    encoder.encode(vb, scale, pb);
    Ciphertext ca, cb;
    encryptor.encrypt(pa, ca);
    encryptor.encrypt(pb, cb);

    // Reference: SEAL CPU tensor product (size-3, no relinearization).
    Ciphertext ref = ca;
    evaluator.multiply_inplace(ref, cb);

    // DPU: resize a copy of ca to 3 components, run the UPMEM CMul in place.
    Ciphertext dpu = ca;
    dpu.resize(context, dpu.parms_id(), 3);
    Ciphertext unused;
    seal::upmem::upmem_backend::upmem_ckks_multiply_3poly(dpu, cb, context, unused, 1);

    size_t L = ca.coeff_modulus_size();
    size_t N = ca.poly_modulus_degree();
    size_t total = 3 * L * N;

    size_t mism = 0, firsti = 0;
    for (size_t i = 0; i < total; ++i)
        if (dpu.data()[i] != ref.data()[i])
        {
            if (!mism)
                firsti = i;
            ++mism;
        }

    cout << "CMul (ct x ct -> d0,d1,d2) vs SEAL CPU over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " mismatches, first @" << firsti << ": dpu " << dpu.data()[firsti] << " cpu "
             << ref.data()[firsti] << ")";
    cout << endl;
    return mism ? 2 : 0;
}
