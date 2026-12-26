#include <cstdint>
#include <vector>
extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}
#include "seal/modulus.h"
#include "seal/upmem/support/bconv_context.h"

namespace seal { namespace upmem { namespace upmem_backend {
// Fast RNS base conversion in <- base Q (ibase) -> out base P (obase).
// in/out are residue arrays: in[i*N+n], out[j*N+n]. Runs on one DPU.
void bconv(
    const std::uint64_t *in, std::uint64_t *out, const std::vector<Modulus> &ibase, const std::vector<Modulus> &obase,
    std::size_t N);
void bconv_multidpu(
    const std::uint64_t *in, std::uint64_t *out, const std::vector<Modulus> &ibase, const std::vector<Modulus> &obase,
    std::size_t N);
}}} // namespace seal::upmem::upmem_backend
