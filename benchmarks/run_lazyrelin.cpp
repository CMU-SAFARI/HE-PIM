/* Lazy relinearization: sum(a_k*b_k) computed as (1) eager - relin each product
   then add, vs (2) lazy - add the size-3 products then relinearize once.
   Same decrypted result, but 1 key-switch instead of n. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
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
    RelinKeys rk;
    keygen.create_relin_keys(rk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, 40);
    const int n = 3;
    vector<Ciphertext> A(n), B(n);
    for (int k = 0; k < n; k++)
    {
        vector<double> a = { 0.5 + k, 1.0, -1.0, 2.0 }, b = { 2.0, 0.5, 1.5, -1.0 + k };
        Plaintext pa, pb;
        encoder.encode(a, scale, pa);
        encoder.encode(b, scale, pb);
        enc.encrypt(pa, A[k]);
        enc.encrypt(pb, B[k]);
    }

    auto cmul3 = [&](const Ciphertext &x, const Ciphertext &y) {
        Ciphertext p = x;
        p.resize(context, x.parms_id(), 3);
        Ciphertext u;
        upmem_ckks_multiply_3poly(p, y, context, u, 1);
        p.scale() = x.scale() * y.scale();
        return p;
    };

    // Eager: relin each product then add  (n relins)
    int eager_relins = 0;
    Ciphertext se = cmul3(A[0], B[0]);
    relinearize_upmem(se, rk, context);
    eager_relins++;
    for (int k = 1; k < n; k++)
    {
        Ciphertext p = cmul3(A[k], B[k]);
        relinearize_upmem(p, rk, context);
        eager_relins++;
        ev.add_inplace(se, p);
    }

    // Lazy: add size-3 products, relinearize once  (1 relin)
    int lazy_relins = 0;
    Ciphertext sl = cmul3(A[0], B[0]);
    for (int k = 1; k < n; k++)
    {
        Ciphertext p = cmul3(A[k], B[k]);
        ev.add_inplace(sl, p);
    } // size-3 accumulate
    relinearize_upmem(sl, rk, context);
    lazy_relins++;

    Plaintext pe, pl;
    dec.decrypt(se, pe);
    dec.decrypt(sl, pl);
    vector<double> oe, ol;
    encoder.decode(pe, oe);
    encoder.decode(pl, ol);
    double d = 0;
    for (int i = 0; i < 4; i++)
        d = max(d, fabs(oe[i] - ol[i]));
    cout << "Lazy relinearization: eager_relins=" << eager_relins << " lazy_relins=" << lazy_relins
         << "  |decode(eager)-decode(lazy)|=" << d << "\n";
    cout << "sample sum a*b slot0: eager=" << oe[0] << " lazy=" << ol[0] << "\n";
    return (d < 1e-2) ? 0 : 2;
}
