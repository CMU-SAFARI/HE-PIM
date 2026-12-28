#pragma once

#include <cstdint>
#include "seal/modulus.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            /* the values and the Barrett constants (3 words each) of `count` moduli */
            void extract_qi_and_const_ratios(
                const Modulus *moduli, std::uint64_t count, std::uint64_t *qis, std::uint64_t *ratios);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
