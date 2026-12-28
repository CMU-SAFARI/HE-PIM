#pragma once
#include <sys/time.h>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            extern double g_xfer_ms, g_dpu_ms;
            extern unsigned long long g_mram_bytes; /* summed DPU MRAM traffic, only with HEPIM_COUNT_MRAM=1 */

            inline double bench_now()
            {
                struct timeval t;
                gettimeofday(&t, 0);
                return t.tv_sec * 1000.0 + t.tv_usec / 1000.0;
            }

            void bench_reset();
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
