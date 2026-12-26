/*
 * BConv on a coefficient slice holding all L input limbs (the layout in which
 * base conversion needs no inter-DPU data). Same arithmetic and MRAM layout as
 * bconv.c, but the conversion tables are loaded once into shared WRAM instead
 * of once per tasklet, so the K x L matrix fits for K = L = 30.
 * MRAM (u64): x[L*N] | y[K*N] | qiHatInv[L] | M[K*L] | qi[L] | pj[K] | crq[3L] | crp[3K]
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/bconv_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host bconv_context BCONV_CONTEXT;
BARRIER_INIT(bt_barrier, NR_TASKLETS);

static uint64_t *s_qhi, *s_M, *s_qi, *s_pj, *s_crq, *s_crp;

static void load(uint64_t src, uint64_t *dst, uint32_t bytes)
{
    for (uint32_t o = 0; o < bytes; o += 2048)
    {
        const uint32_t n = (bytes - o < 2048) ? bytes - o : 2048;
        mram_read((__mram_ptr void const *)(src + o), (uint8_t *)dst + o, n);
    }
}

int main(void)
{
    const unsigned tid = me();
    const uint32_t N = BCONV_CONTEXT.N, L = BCONV_CONTEXT.L, K = BCONV_CONTEXT.K;
    const uint64_t base_x = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_y = base_x + (uint64_t)L * N * 8;
    const uint64_t base_qhi = base_y + (uint64_t)K * N * 8;
    const uint64_t base_M = base_qhi + (uint64_t)L * 8;
    const uint64_t base_qi = base_M + (uint64_t)K * L * 8;
    const uint64_t base_pj = base_qi + (uint64_t)L * 8;
    const uint64_t base_crq = base_pj + (uint64_t)K * 8;
    const uint64_t base_crp = base_crq + (uint64_t)3 * L * 8;

    if (tid == 0)
    {
        mem_reset();
        s_qhi = (uint64_t *)mem_alloc(L * 8);
        s_M = (uint64_t *)mem_alloc(K * L * 8);
        s_qi = (uint64_t *)mem_alloc(L * 8);
        s_pj = (uint64_t *)mem_alloc(K * 8);
        s_crq = (uint64_t *)mem_alloc(3 * L * 8);
        s_crp = (uint64_t *)mem_alloc(3 * K * 8);
        load(base_qhi, s_qhi, L * 8);
        load(base_M, s_M, K * L * 8);
        load(base_qi, s_qi, L * 8);
        load(base_pj, s_pj, K * 8);
        load(base_crq, s_crq, 3 * L * 8);
        load(base_crp, s_crp, 3 * K * 8);
    }
    barrier_wait(&bt_barrier);
    uint64_t *t = (uint64_t *)mem_alloc(L * 8);

    for (uint32_t n = tid; n < N; n += NR_TASKLETS)
    {
        for (uint32_t i = 0; i < L; i++)
        {
            uint64_t xi;
            mram_read((__mram_ptr void const *)(base_x + ((uint64_t)i * N + n) * 8), &xi, 8);
            t[i] = multiply_uint_mod(xi, s_qhi[i], s_qi[i], &s_crq[3 * i]);
        }
        for (uint32_t j = 0; j < K; j++)
        {
            const uint64_t p = s_pj[j];
            const uint64_t *crpj = &s_crp[3 * j];
            uint64_t acc = 0;
            for (uint32_t i = 0; i < L; i++)
                acc = add_uint_mod(acc, multiply_uint_mod(t[i], s_M[j * L + i], p, crpj), p);
            mram_write(&acc, (__mram_ptr void *)(base_y + ((uint64_t)j * N + n) * 8), 8);
        }
    }
    barrier_wait(&bt_barrier);
    return 0;
}
