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
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/bconv_partial_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"
__host bconv_partial_context BCONV_P_CONTEXT;
__host uint64_t BCP_MRAM_BYTES[NR_TASKLETS]; /* MRAM<->WRAM bytes moved by each tasklet */
BARRIER_INIT(bp_bar, NR_TASKLETS);
#define BCP_BS 64 /* coefficients per tasklet block (2 x 512 B of WRAM) */
extern int bp_main(void);

int main(void)
{
    return bp_main();
}

int bp_main()
{
    KCYC_BEGIN();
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
    const uint32_t sh = HEPIM_HWMUL ? 0 : BCONV_P_CONTEXT.shoup;
    const uint64_t qhis = BCONV_P_CONTEXT.qiHatInv_shoup;
    const uint64_t base_ms = base_crp + (uint64_t)K * 24;
    uint64_t *Mcol = mem_alloc(K * 8), *pj = mem_alloc(K * 8), *crp = mem_alloc(K * 24), *Ms = mem_alloc(K * 8);
    mram_read((__mram_ptr void const *)base_M, Mcol, K * 8);
    mram_read((__mram_ptr void const *)base_pj, pj, K * 8);
    mram_read((__mram_ptr void const *)base_crp, crp, K * 24);
    if (sh)
        mram_read((__mram_ptr void const *)base_ms, Ms, K * 8);
    uint64_t bytes = (uint64_t)K * 40 + (sh ? (uint64_t)K * 8 : 0);
    /* blocks of BCP_BS coefficients per tasklet: one DMA for the input block and one
       per output modulus, instead of one 8-byte DMA per coefficient and output */
    uint64_t *tb = mem_alloc(BCP_BS * 8), *ob = mem_alloc(BCP_BS * 8);
    for (uint32_t n0 = tid * BCP_BS; n0 < N; n0 += NR_TASKLETS * BCP_BS)
    {
        const uint32_t nb = (N - n0 < BCP_BS) ? N - n0 : BCP_BS;
        mram_read((__mram_ptr void const *)(base_x + (uint64_t)n0 * 8), tb, nb * 8);
        bytes += (uint64_t)nb * 8 * (1 + K);
        if (sh)
            for (uint32_t i = 0; i < nb; i++)
                tb[i] = multiply_uint_mod_shoup(tb[i], qhi, qhis, qi);
        else
            for (uint32_t i = 0; i < nb; i++)
                tb[i] = multiply_uint_mod(tb[i], qhi, qi, crq);
        uint64_t o = base_out + (uint64_t)n0 * 8;
        for (uint32_t j = 0; j < K; j++, o += (uint64_t)N * 8)
        {
            const uint64_t mj = Mcol[j], p = pj[j];
            if (sh)
            {
                const uint64_t msj = Ms[j];
                for (uint32_t i = 0; i < nb; i++)
                    ob[i] = multiply_uint_mod_shoup(tb[i], mj, msj, p);
            }
            else
                for (uint32_t i = 0; i < nb; i++)
                    ob[i] = multiply_uint_mod(tb[i], mj, p, &crp[3 * j]);
            mram_write(ob, (__mram_ptr void *)o, nb * 8);
        }
    }
    BCP_MRAM_BYTES[tid] = bytes;
    barrier_wait(&bp_bar);
    KCYC_END();
    return 0;
}
