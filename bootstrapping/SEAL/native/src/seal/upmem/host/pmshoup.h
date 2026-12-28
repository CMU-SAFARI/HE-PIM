#include <cstdint>
extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}
#include "seal/ciphertext.h"
#include "seal/plaintext.h"
#include "seal/context.h"
#include "seal/upmem/support/multiplication_context.h"

namespace seal { namespace upmem { namespace upmem_backend {
extern uint64_t g_barrett_cyc, g_shoup_cyc;
void pmult_barrett_cyc(Ciphertext &, const Plaintext &, const SEALContext &);
void pmult_shoup(Ciphertext &, const Plaintext &, const SEALContext &);
}}} // namespace seal::upmem::upmem_backend
