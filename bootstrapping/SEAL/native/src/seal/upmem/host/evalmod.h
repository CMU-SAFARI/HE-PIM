#include <cstdint>
#include <vector>
extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}
#include "seal/ciphertext.h"
#include "seal/context.h"
#include "seal/relinkeys.h"

namespace seal { namespace upmem { namespace upmem_backend {
// CKKS rescale (divide by last prime, drop a level) mirroring SEAL.
void rescale_upmem(Ciphertext &ct, const SEALContext &context);
// Evaluate f(x) = prod_k (x - roots[k]) homomorphically via a balanced
// multiply tree: CMul (PIM) + relinearize (PIM) + rescale between levels.
void evalpoly_upmem(
    Ciphertext x, const std::vector<double> &roots, double scale, const RelinKeys &rk, const SEALContext &context,
    Ciphertext &result);
}}} // namespace seal::upmem::upmem_backend
