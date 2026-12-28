#include "seal/upmem/host/bench.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            double g_xfer_ms = 0, g_dpu_ms = 0;
            unsigned long long g_mram_bytes = 0;

            void bench_reset()
            {
                g_xfer_ms = 0;
                g_dpu_ms = 0;
                g_mram_bytes = 0;
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
