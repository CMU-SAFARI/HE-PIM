/* UPMEM-backed NTT round-trip correctness test.
   Builds a SEALContext with the UPMEM 2D-NTT layout (R*C=N), encrypts a CKKS
   vector (ciphertext is in NTT form), then runs inverse (from_ntt) followed by
   forward (to_ntt) on the DPUs. That composition must return the identical
   coefficients, so we compare the raw ciphertext data before/after. */
#include "seal/seal.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <iomanip>

using namespace std;
using namespace seal;

int main()
{
#ifndef USE_UPMEM
    std::cout << "UPMEM support not enabled at compile time; skipping test." << std::endl;
    return 0;
#endif

    size_t poly_modulus_degree = 4096;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { 60, 40 }));

    // UPMEM 2D-NTT layout: n_rows * n_columns = N (valid layout for N=4096).
    SEALContext context(parms, 64, 64);
    KeyGenerator keygen(context);
    PublicKey public_key;
    keygen.create_public_key(public_key);
    auto secret_key = keygen.secret_key();
    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, secret_key);
    CKKSEncoder encoder(context);
    Evaluator evaluator(context);

    vector<double> input = { 1.234, 2.0, -3.5, 4.125 };
    double scale = pow(2.0, 40);
    Plaintext plain;
    encoder.encode(input, scale, plain);

    Ciphertext encrypted;
    encryptor.encrypt(plain, encrypted);

    // CKKS ct is in NTT form after encrypt. inverse then forward = identity.
    size_t L = encrypted.coeff_modulus_size();
    size_t Np = encrypted.poly_modulus_degree();
    size_t total = encrypted.size() * L * Np;
    std::vector<uint64_t> before(encrypted.data(), encrypted.data() + total);

    std::cout << "from_ntt (inverse) on DPUs...\n";
    evaluator.transform_from_ntt_inplace_upmem(encrypted, 1);
    size_t changed = 0;
    for (size_t i = 0; i < total; ++i)
        if (encrypted.data()[i] != before[i])
            ++changed;
    std::cout << "After inverse pass, " << changed << "/" << total << " coeffs changed (must not be zero)\n";
    std::cout << "to_ntt (forward) on DPUs...\n";
    evaluator.transform_to_ntt_inplace_upmem(encrypted, 1);

    size_t mism = 0, firsti = 0;
    for (size_t i = 0; i < total; ++i)
        if (encrypted.data()[i] != before[i])
        {
            if (!mism)
                firsti = i;
            ++mism;
        }

    std::cout << "Raw round-trip over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        std::cout << "  (" << mism << " mismatches, first @" << firsti << ": got " << encrypted.data()[firsti]
                  << " want " << before[firsti] << ")";
    std::cout << std::endl;

    return mism ? 2 : 0;
}
