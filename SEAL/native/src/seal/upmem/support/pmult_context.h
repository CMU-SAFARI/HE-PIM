#pragma once
#include <stdint.h>

/* arguments of the kernels pmult_cyc.c and pmult_shoup.c */
#define PMULT_BLOCK_SIZE 64

typedef struct
{
    uint64_t limb_count; /* limbs per DPU */
    uint32_t N; /* polynomial degree */
    uint32_t size_in_bytes; /* bytes of one polynomial on the DPU */
} pmult_context;
