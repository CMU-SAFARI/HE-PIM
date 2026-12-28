#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>
#include <getopt.h>
#include <assert.h>
#include <math.h>
#include <time.h>

extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}

#include "seal/ciphertext.h"
#include "seal/context.h"

#include "seal/upmem/support/negate_context.h"
#include "seal/upmem/support/utils.h"

namespace seal { namespace upmem { namespace upmem_backend {
void negate(Ciphertext &encrypted, const SEALContext &context, const size_t limbs_per_dpu = 1);
}}} // namespace seal::upmem::upmem_backend
