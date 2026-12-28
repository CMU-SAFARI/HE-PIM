#pragma once
#include <cstdint>
#include <vector>
#include "seal/ciphertext.h"
#include "seal/context.h"
#include "seal/relinkeys.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            // CKKS rescale (divide by last prime, drop a level) mirroring SEAL.
            void rescale_upmem(Ciphertext &ct, const SEALContext &context);
            // Evaluate f(x) = prod_k (x - roots[k]) homomorphically via a balanced
            // multiply tree: CMul (PIM) + relinearize (PIM) + rescale between levels.
            void evalpoly_upmem(
                Ciphertext x, const std::vector<double> &roots, const RelinKeys &rk, const SEALContext &context,
                Ciphertext &result);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
