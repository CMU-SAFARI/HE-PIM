#include <cstdint>
#include <vector>
extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}
#include "seal/ciphertext.h"
#include "seal/plaintext.h"
#include "seal/context.h"
#include "seal/galoiskeys.h"
#include "seal/relinkeys.h"

namespace seal { namespace upmem { namespace upmem_backend {
// Compute pipeline of bootstrapping, built from the PIM kernels:
//   S2C (Conv) -> EvalMod (square) -> C2S (Conv), with rescale (ModDown)
//   for level management. It does not refresh a ciphertext, which also needs
//   ModRaise, the homomorphic DFT matrices, and the sine approximation.
//   The branch `bootstrapping` contains a complete bootstrapping.
void bootstrap_upmem(
    const Ciphertext &ct, const std::vector<int> &s2c_steps, const std::vector<Plaintext> &s2c_diags,
    const std::vector<int> &c2s_steps, const std::vector<Plaintext> &c2s_diags, const GaloisKeys &gk,
    const RelinKeys &rk, const SEALContext &context, Ciphertext &out);
}}} // namespace seal::upmem::upmem_backend
