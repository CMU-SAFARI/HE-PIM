#pragma once
/* Layout-study variant of the batched four-step NTT (dpu/ntt_batch_s.c).
   Same steps as ntt_batch_context.h, but the twiddle tables, row roots, q and
   Barrett ratios are indexed by a per-limb table id, so that many limbs that
   share a modulus (for example all limbs of a coefficient-slice layout) use one
   resident table entry:
     tid[l]          table of limb l (uint32, MRAM at off_tid)
     tw  of table t  at off_tw + t * rows * m * 8   (one limb slice of tables)
     w   of table t  at off_w  + t * (m / 2) * 8
     q, cr           q[t] at off_q, cr[3 t] at off_cr */
#include "seal/upmem/support/ntt_batch_context.h"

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
                uint32_t limbs;
                uint32_t nsteps; /* low 16 bits: steps; bit 16: shoup */
                uint32_t ntab; /* tables */
                uint32_t _pad;
                uint64_t off_q; /* q[ntab] */
                uint64_t off_cr; /* cr[3 * ntab] */
                uint64_t off_tid; /* tid[limbs] (uint32, 8-byte padded) */
                ntb_step step[NTB_MAX_STEPS];
            } ntt_batch_s_context;
#ifdef __cplusplus
        }
    }
}
#endif
