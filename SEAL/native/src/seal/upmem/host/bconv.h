#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "seal/modulus.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            /* Fast base conversion from the primes `ibase` to the primes `obase`. in[i * N + n] and out[j * N + n] are
               in coefficient form. */
            void bconv(
                const std::uint64_t *in, std::uint64_t *out, const std::vector<Modulus> &ibase,
                const std::vector<Modulus> &obase, std::size_t N);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
