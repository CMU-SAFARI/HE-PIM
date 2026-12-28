#pragma once
/* Layout-study variant of the key-switch multiply-accumulate (dpu/ksmul_tile_s.c):
   one launch handles R output moduli on a DPU, each with its own row record in
   MRAM at off_rows + r * sizeof(kst_s_row). Per row, as ksmul_tile_context.h:
     out[0][n] = sum_J op[J][n] * K0[J][n] mod q,  out[1][n] = sum_J op[J][n] * K1[J][n] mod q. */
#include "seal/upmem/support/ksmul_tile_context.h"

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
                uint64_t modulus;
                uint64_t const_ratio[3];
                uint64_t off_op, off_k0, off_k0s, off_k1, off_k1s, off_out;
            } kst_s_row;

            typedef struct
            {
                uint32_t R; /* output moduli on this DPU */
                uint32_t M; /* coefficients per slice, multiple of KST_BS */
                uint32_t L; /* decomposition digits */
                uint32_t mode; /* KST_BARRETT or KST_SHOUP_K */
                uint64_t off_rows;
            } ksmul_tile_s_context;
#ifdef __cplusplus
        }
    }
}
#endif
