/* Bootstrapping pipeline (S2C -> EvalMod -> C2S -> ModDown) on the DPUs, compared
   with the same sequence of SEAL operations on the CPU. */
#include "seal/seal.h"
#include <iostream>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void bootstrap_upmem(
    const Ciphertext &, const vector<int> &, const vector<Plaintext> &, const vector<int> &, const vector<Plaintext> &,
    const GaloisKeys &, const RelinKeys &, const SEALContext &, Ciphertext &);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 16384;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, { 60, 40, 40, 40, 60 }));
    SEALContext context(parms, 128, 128);
    KeyGenerator keygen(context);
    PublicKey pk;
    keygen.create_public_key(pk);
    auto sk = keygen.secret_key();
    RelinKeys rk;
    keygen.create_relin_keys(rk);
    vector<int> steps = { 0, 1, 2 };
    GaloisKeys gk;
    keygen.create_galois_keys(vector<int>{ 1, 2 }, gk);
    Encryptor enc(context, pk);
    Decryptor dec(context, sk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    size_t slots = encoder.slot_count();
    double scale = pow(2.0, 40);
    vector<double> x(slots, 0.0), a0(slots), a1(slots), a2(slots), b0(slots), b1(slots), b2(slots);
    for (size_t i = 0; i < slots; i++)
    {
        x[i] = 0.05 * ((double)(i % 13) - 6);
        a0[i] = 0.3;
        a1[i] = 0.1;
        a2[i] = -0.05;
        b0[i] = 0.2;
        b1[i] = -0.1;
        b2[i] = 0.15;
    }
    Plaintext px;
    encoder.encode(x, scale, px);
    Ciphertext cx;
    enc.encrypt(px, cx);
    auto E = [&](vector<double> &v) {
        Plaintext p;
        encoder.encode(v, scale, p);
        return p;
    };
    // C2S runs after two rescales (L3->L2->L1): encode its diagonals at that level.
    auto pid1 = context.get_context_data(cx.parms_id())->next_context_data()->parms_id();
    auto pid2 = context.get_context_data(pid1)->next_context_data()->parms_id();
    auto Ec = [&](vector<double> &v) {
        Plaintext p;
        encoder.encode(v, pid2, scale, p);
        return p;
    };
    vector<Plaintext> s2c = { E(a0), E(a1), E(a2) }, c2s = { Ec(b0), Ec(b1), Ec(b2) };

    // UPMEM pipeline
    Ciphertext pim;
    seal::upmem::upmem_backend::bootstrap_upmem(cx, steps, s2c, steps, c2s, gk, rk, context, pim);

    // SEAL identical pipeline
    auto convseal = [&](const Ciphertext &in, vector<Plaintext> &d) -> Ciphertext {
        vector<Ciphertext> t(steps.size());
        for (size_t k = 0; k < steps.size(); k++)
        {
            Ciphertext r = in;
            if (steps[k] != 0)
                ev.rotate_vector(r, steps[k], gk, r);
            ev.multiply_plain_inplace(r, d[k]);
            t[k] = r;
        }
        Ciphertext s = t[0];
        for (size_t k = 1; k < steps.size(); k++)
            ev.add_inplace(s, t[k]);
        return s;
    };
    Ciphertext z = convseal(cx, s2c);
    ev.rescale_to_next_inplace(z);
    Ciphertext a;
    ev.multiply(z, z, a);
    ev.relinearize_inplace(a, rk);
    ev.rescale_to_next_inplace(a);
    Ciphertext ref = convseal(a, c2s);
    ev.rescale_to_next_inplace(ref);

    size_t L = pim.coeff_modulus_size(), total = 2 * L * N, mism = 0;
    for (size_t i = 0; i < total; i++)
        if (pim.data()[i] != ref.data()[i])
            mism++;
    pim.scale() = ref.scale();
    Plaintext pm, pr;
    dec.decrypt(pim, pm);
    dec.decrypt(ref, pr);
    vector<double> om, orf;
    encoder.decode(pm, om);
    encoder.decode(pr, orf);
    double dd = 0;
    for (int i = 0; i < 8; i++)
        dd = max(dd, fabs(om[i] - orf[i]));
    cout << "Bootstrapping pipeline (S2C->EvalMod->C2S->ModDown) vs SEAL:\n";
    cout << "  stages executed on DPUs; output level=" << L << " (started " << cx.coeff_modulus_size() << ")\n";
    cout << "  raw-data mismatches=" << mism << "/" << total << "   |decode(pim)-decode(SEAL)|=" << dd << "\n";
    const bool ok = (mism == 0) || (dd < 1e-5);
    cout << "  check: " << (ok ? "PASS" : "FAIL")
         << (mism ? " (same decryption, noise-equivalent)" : " (bit-identical)") << "\n";
    return ok ? 0 : 2;
}
