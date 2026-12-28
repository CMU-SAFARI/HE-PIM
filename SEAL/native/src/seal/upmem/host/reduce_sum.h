#pragma once
#include <vector>
#include "seal/ciphertext.h"
#include "seal/context.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            /* result = sum of ciphertexts of two polynomials each */
            void reduce_sum(const std::vector<Ciphertext> &cts, const SEALContext &context, Ciphertext &result);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
