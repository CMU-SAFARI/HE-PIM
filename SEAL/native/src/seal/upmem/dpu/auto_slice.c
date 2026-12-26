/*
 * Galois automorphism in the split-limb layout (LC-k), one slice per DPU.
 * In NTT form the Galois map sends every slice of M = N/k coefficients as a
 * whole to one other slice of the same limb, so each DPU permutes its own
 * slice, out[r] = in[T[r]] for r < M, with a per-DPU local table T, and the
 * host routes the permuted slice to its destination slice when it returns it.
 * MRAM (offsets from the heap): in at off_in, out at off_out, T (u32) at off_t.
 * AUTOS_MRAM_BYTES[t] reports the MRAM<->WRAM bytes moved by tasklet t.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/auto_slice_context.h"

__host auto_slice_context AUTOS_CTX;
__host uint64_t AUTOS_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(as_barrier, NR_TASKLETS);

#define BLK 128 /* output coefficients per block */
#define WIN 2048 /* largest slice staged whole in WRAM (16 KB) */
/* index into the staged slice; the DMA-free stand-in bounds it (its table is not read) */
#ifndef AUTOS_IDX
#define AUTOS_IDX(x) (x)
#endif

static __dma_aligned uint32_t g_t[NR_TASKLETS][BLK];
static __dma_aligned uint64_t g_o[NR_TASKLETS][BLK];
static uint64_t *g_in;

int main(void)
{
    KCYC_BEGIN();
    const unsigned tid = me();
    const uint32_t M = AUTOS_CTX.M;
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t IN = H + AUTOS_CTX.off_in, OUT = H + AUTOS_CTX.off_out, TT = H + AUTOS_CTX.off_t;
    uint64_t bytes = 0;
    if (tid == 0)
    {
        mem_reset();
        g_in = M <= WIN ? (uint64_t *)mem_alloc(M * sizeof(uint64_t)) : 0;
    }
    barrier_wait(&as_barrier);
    uint32_t *t = g_t[tid];
    uint64_t *o = g_o[tid];
    if (g_in)
    {
        /* stage the input slice in WRAM, 2 KB per DMA */
        for (uint32_t c = tid * 256; c < M; c += NR_TASKLETS * 256)
        {
            const uint32_t n = M - c < 256 ? M - c : 256;
            mram_read((__mram_ptr void const *)(IN + (uint64_t)c * 8), g_in + c, n * 8);
            bytes += n * 8;
        }
        barrier_wait(&as_barrier);
        for (uint32_t b = tid * BLK; b < M; b += NR_TASKLETS * BLK)
        {
            const uint32_t n = M - b < BLK ? M - b : BLK;
            mram_read((__mram_ptr void const *)(TT + (uint64_t)b * 4), t, n * 4);
            for (uint32_t r = 0; r < n; r++)
                o[r] = g_in[AUTOS_IDX(t[r])];
            mram_write(o, (__mram_ptr void *)(OUT + (uint64_t)b * 8), n * 8);
            bytes += n * 12;
        }
    }
    else
    {
        /* slice larger than the WRAM window: gather each coefficient from MRAM */
        for (uint32_t b = tid * BLK; b < M; b += NR_TASKLETS * BLK)
        {
            const uint32_t n = M - b < BLK ? M - b : BLK;
            mram_read((__mram_ptr void const *)(TT + (uint64_t)b * 4), t, n * 4);
            for (uint32_t r = 0; r < n; r++)
            {
                __dma_aligned uint64_t v;
                mram_read((__mram_ptr void const *)(IN + (uint64_t)t[r] * 8), &v, 8);
                o[r] = v;
            }
            mram_write(o, (__mram_ptr void *)(OUT + (uint64_t)b * 8), n * 8);
            bytes += n * 20;
        }
    }
    AUTOS_MRAM_BYTES[tid] = bytes;
    barrier_wait(&as_barrier);
    KCYC_END();
    return 0;
}
