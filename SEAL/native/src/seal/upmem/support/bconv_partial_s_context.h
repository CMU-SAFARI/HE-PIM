#pragma once
/* Layout-study BConv kernel (dpu/bconv_partial_s.c): a DPU holds R input-limb
   slices x[R][M] and accumulates their contributions to all K output moduli,
     out[j][n] = sum_i ((x_i[n] * qiHatInv_i mod q_i) * QHat_i mod p_j) mod p_j,
   so a coefficient-slice layout (all input limbs on one DPU) needs no partial
   sums across DPUs. Row record i at off_rc + i * (6 + 2K) * 8:
     q_i, qiHatInv_i, Shoup(qiHatInv_i), cr_q[3], M[0..K) (QHat_i mod p_j), Shoup(M)[0..K)
   Output constants: p[K] at off_p, cr_p[3K] at off_crp. */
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
                uint32_t M, K, R, shoup;
                uint64_t off_x, off_out, off_rc, off_p, off_crp;
            } bconv_partial_s_context;
#ifdef __cplusplus
        }
    }
}
#endif
