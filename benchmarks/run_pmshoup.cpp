#include "seal/seal.h"
#include <iostream>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
extern uint64_t g_barrett_cyc, g_shoup_cyc;
void pmult_barrett_cyc(Ciphertext &, const Plaintext &, const SEALContext &);
void pmult_shoup(Ciphertext &, const Plaintext &, const SEALContext &);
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
    Encryptor enc(context, pk);
    CKKSEncoder encoder(context);
    Evaluator ev(context);
    double scale = pow(2.0, 40);
    vector<double> va = { 1.5, -2.0, 3.0, 0.5 }, vp = { 2.0, 0.5, -1.0, 1.5 };
    Plaintext pa, pp;
    encoder.encode(va, scale, pa);
    encoder.encode(vp, scale, pp);
    Ciphertext ca;
    enc.encrypt(pa, ca);
    Ciphertext ref = ca;
    ev.multiply_plain_inplace(ref, pp);
    size_t L = ca.coeff_modulus_size(), total = 2 * L * N;
    Ciphertext b = ca;
    pmult_barrett_cyc(b, pp, context);
    Ciphertext s = ca;
    pmult_shoup(s, pp, context);
    size_t mb = 0, ms = 0;
    for (size_t i = 0; i < total; i++)
    {
        if (b.data()[i] != ref.data()[i])
            mb++;
        if (s.data()[i] != ref.data()[i])
            ms++;
    }
    cout << "PMul Barrett vs SEAL: " << (mb ? "FAIL" : "PASS") << "  (" << mb << ")\n";
    cout << "PMul Shoup   vs SEAL: " << (ms ? "FAIL" : "PASS") << "  (" << ms << ")\n";
    cout << "DPU cycles: Barrett=" << g_barrett_cyc << "  Shoup=" << g_shoup_cyc
         << "  speedup=" << (double)g_barrett_cyc / (double)g_shoup_cyc << "x\n";
    return (mb || ms) ? 2 : 0;
}
