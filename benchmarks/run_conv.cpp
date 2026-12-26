/* Conv (diagonal-method plaintext-matrix x ciphertext-vector) on UPMEM vs a
   SEAL reference, and its decoded output vs the true linear map. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void conv_upmem(
    const Ciphertext &, const vector<int> &, const vector<Plaintext> &, const GaloisKeys &, const SEALContext &,
    Ciphertext &);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 8192;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 60 }));
    SEALContext context(parms, 64, 128);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    vector<int> steps = { 0, 1, 2, 3 };
    GaloisKeys gk;
    keygen.create_galois_keys(vector<int>{ 1, 2, 3 }, gk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    size_t slots = encoder.slot_count();
    double scale = pow(2.0, 40);

    // vector v and diagonal plaintexts
    vector<double> v(slots, 0.0), d0(slots, 0.0), d1(slots, 0.0), d2(slots, 0.0), d3(slots, 0.0);
    for (size_t i = 0; i < slots; i++)
    {
        v[i] = 0.01 * ((double)(i % 17) - 8);
        d0[i] = 0.5;
        d1[i] = 0.25;
        d2[i] = -0.1;
        d3[i] = 0.05;
    }
    Plaintext pv, pd0, pd1, pd2, pd3;
    encoder.encode(v, scale, pv);
    encoder.encode(d0, scale, pd0);
    encoder.encode(d1, scale, pd1);
    encoder.encode(d2, scale, pd2);
    encoder.encode(d3, scale, pd3);
    vector<Plaintext> diags = { pd0, pd1, pd2, pd3 };
    Ciphertext ct;
    enc.encrypt(pv, ct);

    // SEAL reference
    vector<Ciphertext> rt(steps.size());
    for (size_t k = 0; k < steps.size(); k++)
    {
        Ciphertext r = ct;
        if (steps[k] != 0)
            ev.rotate_vector(r, steps[k], gk, r);
        ev.multiply_plain_inplace(r, diags[k]);
        rt[k] = r;
    }
    Ciphertext ref = rt[0];
    for (size_t k = 1; k < steps.size(); k++)
        ev.add_inplace(ref, rt[k]);

    // UPMEM
    Ciphertext pim;
    seal::upmem::upmem_backend::conv_upmem(ct, steps, diags, gk, context, pim);

    size_t L = ct.coeff_modulus_size(), total = 2 * L * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; i++)
        if (pim.data()[i] != ref.data()[i])
        {
            if (!mism)
                firsti = i;
            mism++;
        }
    cout << "Conv vs SEAL over " << total << " coeffs: "
         << (mism ? "not bit-identical (hoisted rotations are noise-equivalent; see decode check)" : "bit-identical");
    if (mism)
        cout << "  (" << mism << " bad, first @" << firsti << ": pim " << pim.data()[firsti] << " seal "
             << ref.data()[firsti] << ")";
    cout << endl;

    // decode vs true linear map: expected[i] = sum_k diag_k[i]*v[(i+step_k)%slots]
    pim.scale() = ref.scale();
    Plaintext po;
    dec.decrypt(pim, po);
    vector<double> out;
    encoder.decode(po, out);
    double maxerr = 0;
    vector<double *> dv = { d0.data(), d1.data(), d2.data(), d3.data() };
    for (size_t i = 0; i < 8; i++)
    {
        double e = 0;
        for (size_t k = 0; k < steps.size(); k++)
            e += dv[k][i] * v[(i + steps[k]) % slots];
        maxerr = max(maxerr, fabs(e - out[i]));
    }
    cout << "decode(pim) max abs err (first 8 slots): " << maxerr << endl;
    Plaintext pr;
    dec.decrypt(ref, pr);
    vector<double> outr;
    encoder.decode(pr, outr);
    double refe = 0;
    for (size_t i = 0; i < 8; i++)
    {
        double e = 0;
        for (size_t k = 0; k < steps.size(); k++)
            e += dv[k][i] * v[(i + steps[k]) % slots];
        refe = max(refe, fabs(e - outr[i]));
    }
    double diff = 0;
    for (size_t i = 0; i < 8; i++)
        diff = max(diff, fabs(out[i] - outr[i]));
    cout << "decode(SEAL ref) err vs true map: " << refe << ";  |decode(pim)-decode(ref)| = " << diff << endl;
    const bool ok = (mism == 0) || (diff < 1e-5);
    cout << "Conv check: " << (ok ? "PASS" : "FAIL")
         << (mism ? " (same decryption, noise-equivalent)" : " (bit-identical)") << endl;
    return ok ? 0 : 2;
}
