#pragma once
#include <cstddef>
#include <cstdint>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            /* Automorphism of L limbs in NTT form: out[l * N + i] = in[l * N + T[i]], where T is the permutation
               table of SEAL with N entries. HEPIM_AUTO_DPU=1 runs it on the DPUs. */
            void automorph(
                const std::uint64_t *in, std::uint64_t *out, const std::uint32_t *T, std::size_t N, std::size_t L);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
