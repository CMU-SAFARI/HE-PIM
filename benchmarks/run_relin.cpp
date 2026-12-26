/* Relinearization: UPMEM key-switch vs SEAL relinearize_inplace (bit-exact),
   plus a functional decrypt check. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 8192;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 40 }));
    SEALContext context(parms, 64, 128);
    cout << "using_keyswitching=" << context.using_keyswitching() << "\n";
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    RelinKeys rk;
    keygen.create_relin_keys(rk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, 40);
    vector<double> va = { 1.5, -2.0, 3.25, 0.5 }, vb = { 2.0, 1.0, -1.5, 4.0 };
    Plaintext pa, pb;
    encoder.encode(va, scale, pa);
    encoder.encode(vb, scale, pb);
    Ciphertext ca, cb;
    enc.encrypt(pa, ca);
    enc.encrypt(pb, cb);
    Ciphertext prod;
    ev.multiply(ca, cb, prod);
    cout << "prod size=" << prod.size() << " L=" << prod.coeff_modulus_size() << "\n";
    Ciphertext ref = prod;
    ev.relinearize_inplace(ref, rk);
    Ciphertext pim = prod;
    seal::upmem::upmem_backend::relinearize_upmem(pim, rk, context);
    size_t L = ref.coeff_modulus_size(), total = 2 * L * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; i++)
        if (pim.data()[i] != ref.data()[i])
        {
            if (!mism)
                firsti = i;
            mism++;
        }
    cout << "Relinearize vs SEAL over " << total << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " bad, first @" << firsti << ": pim " << pim.data()[firsti] << " seal "
             << ref.data()[firsti] << ")";
    cout << endl;
    Plaintext pout;
    dec.decrypt(pim, pout);
    vector<double> out;
    encoder.decode(pout, out);
    cout << "decoded: ";
    for (int i = 0; i < 4; i++)
        cout << out[i] << " ";
    cout << " expect: ";
    for (int i = 0; i < 4; i++)
        cout << va[i] * vb[i] << " ";
    cout << "\n";
    return mism ? 2 : 0;
}
