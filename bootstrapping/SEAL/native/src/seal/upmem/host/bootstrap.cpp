#include "seal/upmem/host/bootstrap.h"

namespace seal { namespace upmem { namespace upmem_backend {
void conv_upmem(
    const Ciphertext &, const std::vector<int> &, const std::vector<Plaintext> &, const GaloisKeys &,
    const SEALContext &, Ciphertext &);
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
void rescale_upmem(Ciphertext &, const SEALContext &);

void bootstrap_upmem(
    const Ciphertext &ct, const std::vector<int> &s2c_steps, const std::vector<Plaintext> &s2c_diags,
    const std::vector<int> &c2s_steps, const std::vector<Plaintext> &c2s_diags, const GaloisKeys &gk,
    const RelinKeys &rk, const SEALContext &context, Ciphertext &out)
{
    // Stage S2C: homomorphic linear transform (slot->coeff) via Conv.
    Ciphertext z;
    conv_upmem(ct, s2c_steps, s2c_diags, gk, context, z);
    z.scale() = ct.scale() * s2c_diags[0].scale();
    rescale_upmem(z, context); // ModDown / level mgmt

    // Stage EvalMod: homomorphic polynomial (here degree-2 = square).
    Ciphertext a = z;
    a.resize(context, z.parms_id(), 3);
    Ciphertext u;
    upmem_ckks_multiply_3poly(a, z, context, u, 1);
    a.scale() = z.scale() * z.scale();
    relinearize_upmem(a, rk, context);
    rescale_upmem(a, context);

    // Stage C2S: homomorphic linear transform (coeff->slot) via Conv.
    conv_upmem(a, c2s_steps, c2s_diags, gk, context, out);
    out.scale() = a.scale() * c2s_diags[0].scale();
    rescale_upmem(out, context); // final ModDown
}
}}} // namespace seal::upmem::upmem_backend
