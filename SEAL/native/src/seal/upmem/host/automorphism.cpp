#include "seal/upmem/host/automorph.h"
#include "seal/upmem/host/lc_layout.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            void automorph(const uint64_t *in, uint64_t *out, const uint32_t *T, size_t N, size_t L)
            {
                lc::prepare(N);
                if (lc::automorph_on_dpus())
                {
                    lc::automorph(in, out, T, N, L, L + 1); /* L + 1: the key-level modulus count */
                    return;
                }
                /* The host permutes by default. The permutation has no arithmetic, and moving the data to the DPUs
                   takes longer than permuting it on the host. */
#pragma omp parallel for
                for (size_t l = 0; l < L; l++)
                    for (size_t i = 0; i < N; i++)
                        out[l * N + i] = in[l * N + T[i]];
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
