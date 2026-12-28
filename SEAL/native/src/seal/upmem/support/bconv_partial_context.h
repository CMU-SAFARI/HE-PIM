#pragma once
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
                uint32_t N;
                uint32_t K; /* number of output moduli */
                uint64_t qi; /* this DPU's input modulus */
                uint64_t qiHatInv; /* (QHat_i)^{-1} mod q_i */
                uint64_t cr_q[3]; /* Barrett const_ratio for q_i */
                uint64_t qiHatInv_shoup; /* Shoup factor of qiHatInv (used when shoup = 1) */
                uint32_t shoup; /* 1: constants carry Shoup factors, Mcol_shoup after crp */
                uint32_t _pad;
            } bconv_partial_context;
#ifdef __cplusplus
        }
    }
}
#endif
