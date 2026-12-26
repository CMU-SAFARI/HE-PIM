/* Deferred scale-down: sum_k (x * w_k) with (1) eager rescale after each PMul,
   vs (2) accumulate at high scale then rescale once. Same result, n rescales -> 1. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void pmult(Ciphertext &, const Plaintext, std::size_t, const SEALContext &, Ciphertext &, const size_t);
void rescale_upmem(Ciphertext &, const SEALContext &);
}}} // namespace seal::upmem::upmem_backend

using namespace seal::upmem::upmem_backend;

int main()
{
    size_t N = 8192;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 40, 40 }));
    SEALContext context(parms, 64, 128);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, 40);
    const int n = 3;
    vector<double> xv = { 0.5, 1.0, -1.5, 2.0 };
    Plaintext px;
    encoder.encode(xv, scale, px);
    Ciphertext cx;
    enc.encrypt(px, cx);
    vector<Plaintext> W(n);
    for (int k = 0; k < n; k++)
    {
        vector<double> w = { 0.2 * (k + 1), 0.1, -0.3, 0.15 };
        encoder.encode(w, scale, W[k]);
    }

    // Eager: PMul, rescale each, then add  (n rescales)
    int eager_rs = 0;
    Ciphertext se;
    for (int k = 0; k < n; k++)
    {
        Ciphertext t = cx;
        Ciphertext u;
        pmult(t, W[k], 0, context, u, 1);
        t.scale() = cx.scale() * W[k].scale();
        rescale_upmem(t, context);
        eager_rs++;
        if (k == 0)
            se = t;
        else
            ev.add_inplace(se, t);
    }

    // Deferred: PMul, accumulate at high scale, rescale once  (1 rescale)
    int def_rs = 0;
    Ciphertext sd;
    for (int k = 0; k < n; k++)
    {
        Ciphertext t = cx;
        Ciphertext u;
        pmult(t, W[k], 0, context, u, 1);
        t.scale() = cx.scale() * W[k].scale();
        if (k == 0)
            sd = t;
        else
            ev.add_inplace(sd, t);
    }
    rescale_upmem(sd, context);
    def_rs++;

    Plaintext pe, pd;
    dec.decrypt(se, pe);
    dec.decrypt(sd, pd);
    vector<double> oe, od;
    encoder.decode(pe, oe);
    encoder.decode(pd, od);
    double d = 0;
    for (int i = 0; i < 4; i++)
        d = max(d, fabs(oe[i] - od[i]));
    cout << "Deferred scale-down: eager_rescales=" << eager_rs << " deferred_rescales=" << def_rs
         << "  |decode(eager)-decode(deferred)|=" << d << "\n";
    cout << "sample slot0: eager=" << oe[0] << " deferred=" << od[0] << "\n";
    return (d < 1e-2) ? 0 : 2;
}
