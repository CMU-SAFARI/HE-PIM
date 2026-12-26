/*
 * RNS basis conversion (BConv) on a UPMEM DPU, the ModUp/ModDown core of
 * key-switching and relinearization. Converts a polynomial
 * from input base Q = {q_0..q_{L-1}} to output base P = {p_0..p_{K-1}} using
 * SEAL's fast base conversion:
 *     t_i     = in_i * qiHatInv_i        mod q_i        (qiHatInv_i = (QHat_i)^{-1} mod q_i)
 *     out_j   = sum_i t_i * (QHat_i mod p_j)  mod p_j
 * where QHat_i = prod_{k!=i} q_k. One DPU holds all L input limbs and produces
 * all K output limbs. bconv_partial.c distributes the limbs across DPUs.
 *
 * MRAM heap layout (u64 counts): x[L*N] | y[K*N] | qiHatInv[L] | M[K*L]
 *   | qi[L] | pj[K] | crq[3L] | crp[3K]   (M row-major: M[j*L+i] = QHat_i mod p_j)
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>

#include "seal/upmem/support/bconv_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host bconv_context BCONV_CONTEXT;
BARRIER_INIT(bconv_barrier, NR_TASKLETS);

extern int bconv_main(void);

int main(void) { return bconv_main(); }

int bconv_main()
{
    unsigned int tid = me();
    if (tid == 0)
        mem_reset();
    barrier_wait(&bconv_barrier);

    const uint32_t N = BCONV_CONTEXT.N;
    const uint32_t L = BCONV_CONTEXT.L;
    const uint32_t K = BCONV_CONTEXT.K;

    const uint64_t base = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_x = base;
    const uint64_t base_y = base_x + (uint64_t)L * N * sizeof(uint64_t);
    const uint64_t base_qhi = base_y + (uint64_t)K * N * sizeof(uint64_t);
    const uint64_t base_M = base_qhi + (uint64_t)L * sizeof(uint64_t);
    const uint64_t base_qi = base_M + (uint64_t)K * L * sizeof(uint64_t);
    const uint64_t base_pj = base_qi + (uint64_t)L * sizeof(uint64_t);
    const uint64_t base_crq = base_pj + (uint64_t)K * sizeof(uint64_t);
    const uint64_t base_crp = base_crq + (uint64_t)3 * L * sizeof(uint64_t);

    /* load small tables into WRAM (per tasklet) */
    uint64_t *qhi = (uint64_t *)mem_alloc(L * sizeof(uint64_t));
    uint64_t *M = (uint64_t *)mem_alloc(K * L * sizeof(uint64_t));
    uint64_t *qi = (uint64_t *)mem_alloc(L * sizeof(uint64_t));
    uint64_t *pj = (uint64_t *)mem_alloc(K * sizeof(uint64_t));
    uint64_t *crq = (uint64_t *)mem_alloc(3 * L * sizeof(uint64_t));
    uint64_t *crp = (uint64_t *)mem_alloc(3 * K * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_qhi, qhi, L * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_M, M, K * L * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_qi, qi, L * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_pj, pj, K * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_crq, crq, 3 * L * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_crp, crp, 3 * K * sizeof(uint64_t));

    uint64_t *t = (uint64_t *)mem_alloc(L * sizeof(uint64_t));

    /* partition coefficient positions n across tasklets */
    for (uint32_t n = tid; n < N; n += NR_TASKLETS)
    {
        for (uint32_t i = 0; i < L; i++)
        {
            uint64_t xi;
            mram_read(
                (__mram_ptr void const *)(base_x + ((uint64_t)i * N + n) * sizeof(uint64_t)), &xi, sizeof(uint64_t));
            t[i] = multiply_uint_mod(xi, qhi[i], qi[i], &crq[3 * i]);
        }
        for (uint32_t j = 0; j < K; j++)
        {
            uint64_t p = pj[j];
            uint64_t *crpj = &crp[3 * j];
            uint64_t acc = 0;
            for (uint32_t i = 0; i < L; i++)
                acc = add_uint_mod(acc, multiply_uint_mod(t[i], M[j * L + i], p, crpj), p);
            mram_write(&acc, (__mram_ptr void *)(base_y + ((uint64_t)j * N + n) * sizeof(uint64_t)), sizeof(uint64_t));
        }
    }
    barrier_wait(&bconv_barrier);
    return 0;
}
