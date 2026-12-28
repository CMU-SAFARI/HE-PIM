#pragma once
#include <cstdint>
#include <vector>
#include "seal/ciphertext.h"
#include "seal/plaintext.h"
#include "seal/context.h"
#include "seal/galoiskeys.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            // Homomorphic plaintext-matrix x ciphertext-vector (Conv via diagonal method):
            // result = sum_k PMul(HRot(ct, steps[k]), diags[k]).  All on PIM.
            void conv_upmem(
                const Ciphertext &ct, const std::vector<int> &steps, const std::vector<Plaintext> &diags,
                const GaloisKeys &gk, const SEALContext &context, Ciphertext &result);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
