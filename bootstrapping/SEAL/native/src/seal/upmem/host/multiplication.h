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

#include "seal/upmem/support/multiplication_context.h"
#include "seal/upmem/support/utils.h"

namespace seal { namespace upmem { namespace upmem_backend {
void upmem_ckks_multiply_3poly(
    Ciphertext &encrypted1, const Ciphertext &encrypted2, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu = 1);

void pmult(
    Ciphertext &encrypted, const Plaintext &plaintext, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu = 1);

void cmult(
    Ciphertext &encrypted, const uint64_t scalar, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu = 1);
}}} // namespace seal::upmem::upmem_backend
