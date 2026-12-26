/* HRot: UPMEM rotate vs SEAL rotate_vector (bit-exact) + functional decrypt. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void rotate_upmem(Ciphertext &, int, const GaloisKeys &, const SEALContext &);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 8192;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 40 }));
    SEALContext context(parms, 64, 128);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    GaloisKeys gk;
    keygen.create_galois_keys(vector<int>{ 1 }, gk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, 40);
    vector<double> va = { 1.5, -2.0, 3.25, 0.5, 7.0, -1.0, 2.5, 4.0 };
    Plaintext pa;
    encoder.encode(va, scale, pa);
    Ciphertext ca;
    enc.encrypt(pa, ca);
    Ciphertext ref;
    ev.rotate_vector(ca, 1, gk, ref);
    Ciphertext pim = ca;
    seal::upmem::upmem_backend::rotate_upmem(pim, 1, gk, context);
    size_t L = ca.coeff_modulus_size(), total = 2 * L * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; i++)
        if (pim.data()[i] != ref.data()[i])
        {
            if (!mism)
                firsti = i;
            mism++;
        }
    cout << "HRot (rotate 1) vs SEAL rotate_vector over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " bad, first @" << firsti << ": pim " << pim.data()[firsti] << " seal "
             << ref.data()[firsti] << ")";
    cout << endl;
    Plaintext po;
    dec.decrypt(pim, po);
    vector<double> out;
    encoder.decode(po, out);
    cout << "decoded[0..3]: ";
    for (int i = 0; i < 4; i++)
        cout << out[i] << " ";
    cout << " expect(rot1): ";
    for (int i = 0; i < 4; i++)
        cout << va[(i + 1) % va.size()] << " ";
    cout << "\n";
    return mism ? 2 : 0;
}
