/*
 * Layout-study copy of auto_slice.c: the same per-slice permutation
 * out[r][i] = in[r][T[i]], over the R rows (limb slices) that a DPU holds.
 * AUTOR_MRAM_BYTES[t] reports the MRAM<->WRAM bytes moved by tasklet t.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/auto_rows_context.h"

__host auto_rows_context AUTOR_CTX;
__host uint64_t AUTOR_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(ar_barrier, NR_TASKLETS);

#define BLK 128
#define WIN 2048

static __dma_aligned uint32_t g_t[NR_TASKLETS][BLK];
static __dma_aligned uint64_t g_o[NR_TASKLETS][BLK];
static uint64_t *g_in;

int main(void)
{
    KCYC_BEGIN();
    const unsigned tid = me();
    const uint32_t M = AUTOR_CTX.M, rows = AUTOR_CTX.rows;
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t TT = H + AUTOR_CTX.off_t;
    uint64_t bytes = 0;
    if (tid == 0)
    {
        mem_reset();
        g_in = M <= WIN ? (uint64_t *)mem_alloc(M * sizeof(uint64_t)) : 0;
    }
    barrier_wait(&ar_barrier);
    uint32_t *t = g_t[tid];
    uint64_t *o = g_o[tid];
    for (uint32_t r = 0; r < rows; r++)
    {
        const uint64_t IN = H + AUTOR_CTX.off_in + (uint64_t)r * M * 8,
                       OUT = H + AUTOR_CTX.off_out + (uint64_t)r * M * 8;
        if (g_in)
        {
            for (uint32_t c = tid * 256; c < M; c += NR_TASKLETS * 256)
            {
                const uint32_t n = M - c < 256 ? M - c : 256;
                mram_read((__mram_ptr void const *)(IN + (uint64_t)c * 8), g_in + c, n * 8);
                bytes += n * 8;
            }
            barrier_wait(&ar_barrier);
            for (uint32_t b = tid * BLK; b < M; b += NR_TASKLETS * BLK)
            {
                const uint32_t n = M - b < BLK ? M - b : BLK;
                mram_read((__mram_ptr void const *)(TT + (uint64_t)b * 4), t, n * 4);
                for (uint32_t i = 0; i < n; i++)
                    o[i] = g_in[t[i]];
                mram_write(o, (__mram_ptr void *)(OUT + (uint64_t)b * 8), n * 8);
                bytes += n * 12;
            }
            barrier_wait(&ar_barrier);
        }
        else
        {
            for (uint32_t b = tid * BLK; b < M; b += NR_TASKLETS * BLK)
            {
                const uint32_t n = M - b < BLK ? M - b : BLK;
                mram_read((__mram_ptr void const *)(TT + (uint64_t)b * 4), t, n * 4);
                for (uint32_t i = 0; i < n; i++)
                {
                    __dma_aligned uint64_t v;
                    mram_read((__mram_ptr void const *)(IN + (uint64_t)t[i] * 8), &v, 8);
                    o[i] = v;
                }
                mram_write(o, (__mram_ptr void *)(OUT + (uint64_t)b * 8), n * 8);
                bytes += n * 20;
            }
        }
    }
    AUTOR_MRAM_BYTES[tid] = bytes;
    barrier_wait(&ar_barrier);
    KCYC_END();
    return 0;
}
