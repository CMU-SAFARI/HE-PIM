#pragma once

#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

// Structures used by both the host and the dpu to communicate information

#define MULTIPLICATION_BLOCK_SIZE 64

#ifdef __cplusplus
namespace seal {
namespace upmem {
namespace upmem_backend {
#endif
typedef struct
{
    uint64_t limb_count; // limbs per DPU
    uint32_t N; // Degree of the polynomial
    uint32_t size_in_bytes; // Size of the data in bytes
} multiplication_context; // Input arguments
#ifdef __cplusplus
}
}
}
#endif
