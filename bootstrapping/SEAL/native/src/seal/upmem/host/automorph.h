#include <cstdint>
#include <vector>
extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}
#include "seal/upmem/support/automorph_context.h"

namespace seal { namespace upmem { namespace upmem_backend {
// NTT-domain Galois automorphism: out[limb*N+i] = in[limb*N + T[i]].
// Caller supplies the SEAL permutation table T (length N). L limbs.
void automorph(const std::uint64_t *in, std::uint64_t *out, const std::uint32_t *T, std::size_t N, std::size_t L);
}}} // namespace seal::upmem::upmem_backend
