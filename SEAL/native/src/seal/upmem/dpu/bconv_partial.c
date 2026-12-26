/* BConv scale-out: one input RNS limb i per DPU.
   Computes t_i[n]=x_i[n]*qiHatInv_i mod q_i, then the partial contribution to
   every output modulus j: partial[j][n]=t_i[n]*M[j][i] mod p_j, where
   M[j][i]=QHat_i mod p_j (the i-th column of the BConv matrix). The host sums
   these partials across the L DPUs to form the converted output.
   MRAM: x_i[N] | out[K*N] | Mcol[K] | pj[K] | crp[3K] | Mcol_shoup[K] (shoup = 1) */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/bconv_partial_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"
__host bconv_partial_context BCONV_P_CONTEXT;
__host uint64_t BCP_MRAM_BYTES[NR_TASKLETS]; /* MRAM<->WRAM bytes moved by each tasklet */
BARRIER_INIT(bp_bar, NR_TASKLETS);
extern int bp_main(void);

int main(void) { return bp_main(); }

int bp_main()
{
    unsigned int tid = me();
    if (tid == 0)
        mem_reset();
    barrier_wait(&bp_bar);
    const uint32_t N = BCONV_P_CONTEXT.N, K = BCONV_P_CONTEXT.K;
    const uint64_t qi = BCONV_P_CONTEXT.qi, qhi = BCONV_P_CONTEXT.qiHatInv;
    uint64_t crq[3] = { BCONV_P_CONTEXT.cr_q[0], BCONV_P_CONTEXT.cr_q[1], BCONV_P_CONTEXT.cr_q[2] };
    const uint64_t base_x = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_out = base_x + (uint64_t)N * sizeof(uint64_t);
    const uint64_t base_M = base_out + (uint64_t)K * N * sizeof(uint64_t);
    const uint64_t base_pj = base_M + (uint64_t)K * sizeof(uint64_t);
    const uint64_t base_crp = base_pj + (uint64_t)K * sizeof(uint64_t);
    const uint32_t sh = BCONV_P_CONTEXT.shoup;
    const uint64_t qhis = BCONV_P_CONTEXT.qiHatInv_shoup;
    const uint64_t base_ms = base_crp + (uint64_t)K * 24;
    uint64_t *Mcol = mem_alloc(K * 8), *pj = mem_alloc(K * 8), *crp = mem_alloc(K * 24), *Ms = mem_alloc(K * 8);
    mram_read((__mram_ptr void const *)base_M, Mcol, K * 8);
    mram_read((__mram_ptr void const *)base_pj, pj, K * 8);
    mram_read((__mram_ptr void const *)base_crp, crp, K * 24);
    if (sh)
        mram_read((__mram_ptr void const *)base_ms, Ms, K * 8);
    uint64_t bytes = (uint64_t)K * 40 + (sh ? (uint64_t)K * 8 : 0);
    for (uint32_t n = tid; n < N; n += NR_TASKLETS)
    {
        uint64_t x;
        mram_read((__mram_ptr void const *)(base_x + (uint64_t)n * 8), &x, 8);
        bytes += 8 + (uint64_t)K * 8;
        if (sh)
        {
            /* Shoup: every multiplier here is a constant known in advance */
            uint64_t t = multiply_uint_mod_shoup(x, qhi, qhis, qi);
            for (uint32_t j = 0; j < K; j++)
            {
                uint64_t v = multiply_uint_mod_shoup(t, Mcol[j], Ms[j], pj[j]);
                mram_write(&v, (__mram_ptr void *)(base_out + ((uint64_t)j * N + n) * 8), 8);
            }
            continue;
        }
        uint64_t t = multiply_uint_mod(x, qhi, qi, crq);
        for (uint32_t j = 0; j < K; j++)
        {
            uint64_t v = multiply_uint_mod(t, Mcol[j], pj[j], &crp[3 * j]);
            mram_write(&v, (__mram_ptr void *)(base_out + ((uint64_t)j * N + n) * 8), 8);
        }
    }
    BCP_MRAM_BYTES[tid] = bytes;
    barrier_wait(&bp_bar);
    return 0;
}
