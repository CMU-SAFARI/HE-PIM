/* reduce_sum correctness: UPMEM aggregation of T ciphertexts vs SEAL CPU add chain. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void reduce_sum(
    const std::vector<Ciphertext> &cts, const SEALContext &context, Ciphertext &result, const size_t limbs_per_dpu);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t n = 4096;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(n);
    parms.set_coeff_modulus(CoeffModulus::Create(n, { 60, 40 }));
    SEALContext context(parms, 64, 64);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    Encryptor encryptor(context, pk);
    CKKSEncoder encoder(context);
    Evaluator evaluator(context);
    double scale = pow(2.0, 40);
    const size_t T = 6;
    vector<Ciphertext> cts(T);
    for (size_t k = 0; k < T; k++)
    {
        vector<double> v = { 0.1 * k, 1.0 + k, -2.0 * k, 0.5 };
        Plaintext p;
        encoder.encode(v, scale, p);
        encryptor.encrypt(p, cts[k]);
    }
    // reference: CPU add chain
    Ciphertext ref = cts[0];
    for (size_t k = 1; k < T; k++)
        evaluator.add_inplace(ref, cts[k]);
    // DPU
    Ciphertext dpu;
    seal::upmem::upmem_backend::reduce_sum(cts, context, dpu, 1);
    size_t L = cts[0].coeff_modulus_size(), N = cts[0].poly_modulus_degree(), total = 2 * L * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; i++)
        if (dpu.data()[i] != ref.data()[i])
        {
            if (!mism)
                firsti = i;
            mism++;
        }
    cout << "reduce_sum (sum of " << T << " ct) vs SEAL CPU over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " bad, first @" << firsti << ": dpu " << dpu.data()[firsti] << " cpu "
             << ref.data()[firsti] << ")";
    cout << endl;
    return mism ? 2 : 0;
}
