#pragma once

#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

// Structures used by both the host and the dpu to communicate information

#ifdef __cplusplus
namespace seal {
namespace upmem {
namespace upmem_backend {
#endif
typedef enum
{
    forward = 0,
    inverse = 1
} ntt_direction;

typedef struct
{
    uint64_t limb_count;
    uint32_t N;
    uint32_t size_in_bytes;
    uint8_t R;
    uint8_t C;
    ntt_direction ntt_type;
    uint64_t col_size;
    uint64_t row_size;
    uint64_t col_dist;
    uint64_t row_dist;
    uint64_t limb_size_in_bytes;
    uint64_t twf_size_in_bytes_PER_row;
    uint64_t twf_size_in_bytes_PER_col;
    uint64_t twf_size_in_bytes_FOR_rows;
    uint64_t twf_size_in_bytes_FOR_cols;
    uint64_t outer_twf_offset;
    uint64_t inner_row_twf_offset;
    uint64_t inner_col_twf_offset;
    uint64_t modulus_offset;
    uint64_t const_ratio_offset;
    uint64_t wram_alloc_size;
} ntt_context;

typedef struct
{
    uint64_t encrypted_size;
    uint64_t outer_twf_size;
    uint64_t inner_row_twf_size;
    uint64_t inner_col_twf_size;
    uint64_t qis_size;
    uint64_t const_ratios_size;
} ntt_transfer_sizes;

#ifdef __cplusplus
}
}
}
#endif
