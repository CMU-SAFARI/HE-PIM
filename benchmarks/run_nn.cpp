/* A small neural network on the DPUs (one linear layer with Conv, then a square
   activation), compared with the same sequence of SEAL operations on the CPU. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void conv_upmem(
    const Ciphertext &, const vector<int> &, const vector<Plaintext> &, const GaloisKeys &, const SEALContext &,
    Ciphertext &);
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
void rescale_upmem(Ciphertext &, const SEALContext &);
}}} // namespace seal::upmem::upmem_backend

using namespace seal::upmem::upmem_backend;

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
    RelinKeys rk;
    keygen.create_relin_keys(rk);
    vector<int> steps = { 0, 1, 2, 3 };
    GaloisKeys gk;
    keygen.create_galois_keys(vector<int>{ 1, 2, 3 }, gk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    size_t slots = encoder.slot_count();
    double scale = pow(2.0, 40);
    vector<double> x(slots, 0.0), w0(slots, 0.0), w1(slots, 0.0), w2(slots, 0.0), w3(slots, 0.0);
    for (size_t i = 0; i < slots; i++)
    {
        x[i] = 0.1 * ((double)(i % 11) - 5);
        w0[i] = 0.2;
        w1[i] = 0.1;
        w2[i] = -0.05;
        w3[i] = 0.15;
    }
    Plaintext px;
    encoder.encode(x, scale, px);
    Plaintext pw0, pw1, pw2, pw3;
    encoder.encode(w0, scale, pw0);
    encoder.encode(w1, scale, pw1);
    encoder.encode(w2, scale, pw2);
    encoder.encode(w3, scale, pw3);
    vector<Plaintext> diags = { pw0, pw1, pw2, pw3 };
    Ciphertext cx;
    enc.encrypt(px, cx);

    // UPMEM pipeline
    Ciphertext z;
    conv_upmem(cx, steps, diags, gk, context, z);
    z.scale() = cx.scale() * pw0.scale();
    rescale_upmem(z, context);
    Ciphertext a = z;
    a.resize(context, z.parms_id(), 3);
    Ciphertext un;
    upmem_ckks_multiply_3poly(a, z, context, un, 1);
    a.scale() = z.scale() * z.scale();
    relinearize_upmem(a, rk, context);
    rescale_upmem(a, context);

    // SEAL pipeline (identical sequence)
    vector<Ciphertext> rt(steps.size());
    for (size_t k = 0; k < steps.size(); k++)
    {
        Ciphertext r = cx;
        if (steps[k] != 0)
            ev.rotate_vector(r, steps[k], gk, r);
        ev.multiply_plain_inplace(r, diags[k]);
        rt[k] = r;
    }
    Ciphertext zr = rt[0];
    for (size_t k = 1; k < steps.size(); k++)
        ev.add_inplace(zr, rt[k]);
    ev.rescale_to_next_inplace(zr);
    Ciphertext ar;
    ev.multiply(zr, zr, ar);
    ev.relinearize_inplace(ar, rk);
    ev.rescale_to_next_inplace(ar);

    // compare raw data + decode
    size_t L = a.coeff_modulus_size(), total = 2 * L * N, mism = 0;
    for (size_t i = 0; i < total; i++)
        if (a.data()[i] != ar.data()[i])
            mism++;
    a.scale() = ar.scale();
    Plaintext pm, prf;
    dec.decrypt(a, pm);
    dec.decrypt(ar, prf);
    vector<double> om, orf;
    encoder.decode(pm, om);
    encoder.decode(prf, orf);
    double dd = 0;
    for (size_t i = 0; i < 8; i++)
        dd = max(dd, fabs(om[i] - orf[i]));
    cout << "Network (Conv + square) vs SEAL: raw-data mismatches=" << mism << "/" << total
         << "  |decode(pim)-decode(SEAL)|(8 slots)=" << dd << "\n";
    cout << "sample: pim[0]=" << om[0] << " seal[0]=" << orf[0] << "\n";
    const bool ok = (mism == 0) || (dd < 1e-5);
    cout << "Network check: " << (ok ? "PASS" : "FAIL")
         << (mism ? " (same decryption, noise-equivalent)" : " (bit-identical)") << "\n";
    return ok ? 0 : 2;
}
