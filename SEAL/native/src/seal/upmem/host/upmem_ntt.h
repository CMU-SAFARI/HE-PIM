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
#include "seal/upmem/support/ntt_context.h"

namespace seal { namespace upmem { namespace upmem_backend {
void perform_ntt(
    Ciphertext &encrypted1, const SEALContext &context, const ntt_direction ntt_type, const size_t limbs_per_dpu = 1);
}}} // namespace seal::upmem::upmem_backend
