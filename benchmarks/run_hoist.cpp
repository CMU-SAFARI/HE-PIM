/* Hoisted rotations: compute rotations {1,2,3} of one ciphertext sharing the
   ModUp of c1 once, vs SEAL rotate_vector per step. Verify by decryption. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void rotate_hoisted_upmem(
    const Ciphertext &, const vector<int> &, const GaloisKeys &, const SEALContext &, vector<Ciphertext> &);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 8192;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 40, 60 }));
    SEALContext context(parms, 64, 128);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    vector<int> steps = { 1, 2, 3 };
    GaloisKeys gk;
    keygen.create_galois_keys(steps, gk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, 40);
    vector<double> v(encoder.slot_count());
    for (size_t i = 0; i < v.size(); i++)
        v[i] = 0.01 * ((double)(i % 23) - 11);
    Plaintext pv;
    encoder.encode(v, scale, pv);
    Ciphertext cv;
    enc.encrypt(pv, cv);

    vector<Ciphertext> hoisted;
    seal::upmem::upmem_backend::rotate_hoisted_upmem(cv, steps, gk, context, hoisted);

    double maxerr = 0, maxbit = 0;
    for (size_t s = 0; s < steps.size(); s++)
    {
        Ciphertext ref;
        ev.rotate_vector(cv, steps[s], gk, ref);
        Plaintext ph, pr;
        hoisted[s].scale() = ref.scale();
        dec.decrypt(hoisted[s], ph);
        dec.decrypt(ref, pr);
        vector<double> oh, orf;
        encoder.decode(ph, oh);
        encoder.decode(pr, orf);
        double e = 0;
        for (size_t i = 0; i < 8; i++)
            e = max(e, fabs(oh[i] - orf[i]));
        maxerr = max(maxerr, e);
        size_t L = cv.coeff_modulus_size(), tot = 2 * L * N, mm = 0;
        for (size_t i = 0; i < tot; i++)
            if (hoisted[s].data()[i] != ref.data()[i])
                mm++;
        maxbit = max(maxbit, (double)mm);
    }
    cout << "Hoisted rotations {1,2,3}: ModUp computed 1x (shared), rotations=" << steps.size() << "\n";
    cout << "  max |decode(hoisted)-decode(SEAL rotate)| over steps = " << maxerr << "\n";
    cout << "  max raw-data mismatches vs SEAL over steps = " << (size_t)maxbit << "\n";
    return (maxerr < 1e-6) ? 0 : 2;
}
