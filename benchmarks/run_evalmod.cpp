/* EvalMod: homomorphic degree-4 polynomial f(x)=prod(x-root_k) via CMul+relin+
   rescale on PIM, vs plaintext f(x) and a SEAL reference (decode). */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void rescale_upmem(Ciphertext &, const SEALContext &);
void evalpoly_upmem(Ciphertext, const vector<double> &, double, const RelinKeys &, const SEALContext &, Ciphertext &);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 8192;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 40, 40 }));
    SEALContext context(parms, 64, 128);
    cout << "keyswitch=" << context.using_keyswitching() << "\n";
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
    vector<double> xv = { 0.5, 1.0, -1.5, 2.0, 0.25, -0.75, 3.0, 1.25 };
    vector<double> roots = { 0.3, -0.6, 1.1, 0.2 };
    Plaintext px;
    encoder.encode(xv, scale, px);
    Ciphertext cx;
    enc.encrypt(px, cx);

    // UPMEM eval
    Ciphertext pim;
    seal::upmem::upmem_backend::evalpoly_upmem(cx, roots, scale, rk, context, pim);
    Plaintext ppim;
    dec.decrypt(pim, ppim);
    vector<double> outm;
    encoder.decode(ppim, outm);

    // SEAL reference (same tree)
    auto seal_leaf = [&](double a) {
        Plaintext pa;
        encoder.encode(a, cx.parms_id(), cx.scale(), pa);
        Ciphertext f = cx;
        ev.sub_plain_inplace(f, pa);
        return f;
    };
    vector<Ciphertext> lv;
    for (double a : roots)
        lv.push_back(seal_leaf(a));
    while (lv.size() > 1)
    {
        vector<Ciphertext> nx;
        for (size_t k = 0; k + 1 < lv.size(); k += 2)
        {
            Ciphertext a;
            ev.multiply(lv[k], lv[k + 1], a);
            ev.relinearize_inplace(a, rk);
            ev.rescale_to_next_inplace(a);
            nx.push_back(a);
        }
        if (lv.size() & 1)
        {
            ev.rescale_to_next_inplace(lv.back());
            nx.push_back(lv.back());
        }
        lv = nx;
    }
    Plaintext pr;
    dec.decrypt(lv[0], pr);
    vector<double> outr;
    encoder.decode(pr, outr);

    double err_true = 0, err_seal = 0;
    for (size_t i = 0; i < xv.size(); i++)
    {
        double f = 1;
        for (double a : roots)
            f *= (xv[i] - a);
        err_true = max(err_true, fabs(f - outm[i]));
        err_seal = max(err_seal, fabs(outr[i] - outm[i]));
    }
    cout << "EvalMod decode vs true f(x): maxerr=" << err_true << "\n";
    cout << "EvalMod decode vs SEAL:  maxerr=" << err_seal << "\n";
    cout << "sample: pim[0]=" << outm[0]
         << " true=" << ((xv[0] - roots[0]) * (xv[0] - roots[1]) * (xv[0] - roots[2]) * (xv[0] - roots[3])) << "\n";
    return (err_true < 1e-2) ? 0 : 2;
}
