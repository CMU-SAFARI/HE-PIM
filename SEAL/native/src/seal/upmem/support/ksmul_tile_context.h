#pragma once
#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

/* Key-switch multiply-accumulate on one coefficient slice of one output modulus
   (split-limb layout). A DPU holds, at the MRAM heap offsets below,
     op[L][M], K0[L][M], K1[L][M]  ->  out[2][M]
   out[0][n] = sum_J op[J][n]*K0[J][n] mod q,  out[1][n] = sum_J op[J][n]*K1[J][n] mod q.
   The key offsets are free so that keys can stay resident in MRAM across calls.

   Shoup multiplication: when one side is a constant known in advance (the
   key-switching keys, or the plaintext diagonals of a linear transform), the
   host precomputes floor(y * 2^64 / q) for it, and the DPU replaces the Barrett
   reduction by one high and two low 64-bit products. Products stay in [0, 2q)
   (lazy reduction) and the sum is reduced once at the end.
     KST_BARRETT   Barrett on every product (no precomputation)
     KST_SHOUP_K   K0, K1 are the constants; Shoup factors at off_k0s, off_k1s
     KST_SHOUP_OP  op is the constant; Shoup factors at off_ops */
#define KST_BS 32 /* elements per DMA block */
#define KST_BARRETT 0
#define KST_SHOUP_K 1
#define KST_SHOUP_OP 2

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
                uint32_t M; /* coefficients in this slice, multiple of KST_BS */
                uint32_t L; /* decomposition digits */
                uint64_t modulus;
                uint64_t const_ratio[3];
                uint64_t off_op, off_k0, off_k1, off_out;
                uint32_t mode;
                uint32_t _pad;
                uint64_t off_ops, off_k0s, off_k1s;
            } ksmul_tile_context;
#ifdef __cplusplus
        }
    }
}
#endif
