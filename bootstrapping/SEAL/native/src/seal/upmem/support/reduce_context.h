#pragma once

#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

#define REDUCE_BLOCK_SIZE 64

#ifdef __cplusplus
namespace seal {
namespace upmem {
namespace upmem_backend {
#endif
typedef struct
{
    uint64_t limb_count; /* limbs handled by this DPU */
    uint32_t N; /* polynomial degree */
    uint32_t size_in_bytes; /* IS = limb_count*N*8 (one polynomial) */
    uint64_t count; /* T: number of ciphertexts to sum */
} reduce_context;
#ifdef __cplusplus
}
}
}
#endif
