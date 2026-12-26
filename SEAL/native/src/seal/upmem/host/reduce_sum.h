#include <stdio.h>
#include <stdlib.h>
#include <vector>

extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}

#include "seal/ciphertext.h"
#include "seal/context.h"
#include "seal/upmem/support/reduce_context.h"
#include "seal/upmem/support/utils.h"

namespace seal { namespace upmem { namespace upmem_backend {
void reduce_sum(
    const std::vector<Ciphertext> &cts, const SEALContext &context, Ciphertext &result, const size_t limbs_per_dpu = 1);
}}} // namespace seal::upmem::upmem_backend
