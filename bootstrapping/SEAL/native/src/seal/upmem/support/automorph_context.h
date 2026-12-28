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
    uint32_t L;
} automorph_context;
#ifdef __cplusplus
}
}
}
#endif
