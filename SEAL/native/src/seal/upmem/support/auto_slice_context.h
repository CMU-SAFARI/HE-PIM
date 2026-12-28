#pragma once
/* Context of the split-limb automorphism kernel (dpu/auto_slice.c). */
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
                uint32_t pad;
                uint64_t off_in; /* MRAM heap offsets: input slice, output slice, local table (u32) */
                uint64_t off_out;
                uint64_t off_t;
            } auto_slice_context;
#ifdef __cplusplus
        }
    }
}
#endif
