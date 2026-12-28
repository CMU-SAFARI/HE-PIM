#pragma once
#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

/* Element-wise tile kernel: one DPU holds `rows` row segments of M coefficients,
   row r reduced mod q[r]. Any data layout maps onto this (one limb per DPU,
   several limbs per DPU, a slice of one limb, or a coefficient slice of all
   limbs), so layouts are compared with identical arithmetic. */
#define EW_BS 64
#define EW_ADD 0 /* (a0+b0, a1+b1)                     */
#define EW_PMUL 1 /* (a0*b0, a1*b0)       b0 = plaintext (constant: Shoup) */
#define EW_SMUL 2 /* (a0*s[r], a1*s[r])   scalar per row */
#define EW_CMUL3 3 /* (a0b0, a0b1+a1b0, a1b1)             */
#define EW_SUB 4 /* (a0-b0, a1-b1)                     */
#define EW_NEG 5 /* (-a0, -a1)                         */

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
                uint32_t mode;
                uint32_t rows; /* row segments on this DPU */
                uint32_t M; /* coefficients per row, multiple of EW_BS */
                uint32_t shoup; /* 1: PMUL/SMUL use Shoup factors of the constant operand */
                /* MRAM heap byte offsets */
                uint64_t off_a0, off_a1, off_b0, off_b1;
                uint64_t off_o0, off_o1, off_o2;
                uint64_t off_q, off_cr, off_s;
                uint64_t off_bs; /* PMUL with shoup: Shoup factors of b0, [rows][M] */
                uint64_t off_ss; /* SMUL with shoup: Shoup factor of s, one per row */
            } ew_tile_context;
#ifdef __cplusplus
        }
    }
}
#endif
