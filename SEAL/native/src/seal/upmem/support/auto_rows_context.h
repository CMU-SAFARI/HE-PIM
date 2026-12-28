#pragma once
/* Layout-study automorphism kernel (dpu/auto_rows.c): R rows of one coefficient
   slice each, all permuted with the same local table. */
#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif
#ifdef __cplusplus
namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
#endif
            typedef struct
            {
                uint32_t M; /* coefficients per slice */
                uint32_t rows; /* rows on this DPU */
                uint64_t off_in; /* [rows][M] */
                uint64_t off_out; /* [rows][M] */
                uint64_t off_t; /* local table (uint32 [M]) */
            } auto_rows_context;
#ifdef __cplusplus
        }
    }
}
#endif
