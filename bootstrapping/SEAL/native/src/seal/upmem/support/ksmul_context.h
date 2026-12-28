#pragma once
#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif
#ifdef __cplusplus
namespace seal {
namespace upmem {
namespace upmem_backend {
#endif
typedef struct
{
    uint32_t N;
    uint32_t L; /* number of decomposition digits */
    uint64_t modulus; /* q_{key_index} for this output modulus */
    uint64_t const_ratio[3]; /* Barrett */
} ksmul_context;
#ifdef __cplusplus
}
}
}
#endif
