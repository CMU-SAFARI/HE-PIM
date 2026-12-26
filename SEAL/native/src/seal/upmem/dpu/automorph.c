/*
 * Galois automorphism (rotation core) on a UPMEM DPU, NTT domain, one RNS limb
 * per DPU. result[i] = operand[T[i]]. The permutation table T lives in MRAM and
 * is read per output coefficient (8-byte-aligned uint32 pairs), so it works for
 * any N without a large WRAM table.
 * MRAM: in[L*N] (u64) | out[L*N] (u64) | T[N] (u32)
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/automorph_context.h"

__host automorph_context AUTOMORPH_CONTEXT;
BARRIER_INIT(auto_barrier, NR_TASKLETS);

extern int automorph_main(void);

int main(void) { return automorph_main(); }

int automorph_main()
{
    unsigned int tid = me();
    if (tid == 0)
        mem_reset();
    barrier_wait(&auto_barrier);

    const uint32_t N = AUTOMORPH_CONTEXT.N;
    const uint32_t L = AUTOMORPH_CONTEXT.L;
    const uint64_t base_in = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_out = base_in + (uint64_t)L * N * sizeof(uint64_t);
    const uint64_t base_T = base_out + (uint64_t)L * N * sizeof(uint64_t);

    for (uint32_t limb = 0; limb < L; limb++)
    {
        uint64_t lin = base_in + (uint64_t)limb * N * sizeof(uint64_t);
        uint64_t lout = base_out + (uint64_t)limb * N * sizeof(uint64_t);
        for (uint32_t i = tid; i < N; i += NR_TASKLETS)
        {
            /* read T[i] via an 8-byte aligned read of the (i & ~1) pair */
            __dma_aligned uint64_t tpair;
            mram_read(
                (__mram_ptr void const *)(base_T + (uint64_t)(i & ~1u) * sizeof(uint32_t)), &tpair, sizeof(uint64_t));
            uint32_t Ti = (i & 1u) ? (uint32_t)(tpair >> 32) : (uint32_t)tpair;
            uint64_t v;
            mram_read((__mram_ptr void const *)(lin + (uint64_t)Ti * sizeof(uint64_t)), &v, sizeof(uint64_t));
            mram_write(&v, (__mram_ptr void *)(lout + (uint64_t)i * sizeof(uint64_t)), sizeof(uint64_t));
        }
    }
    barrier_wait(&auto_barrier);
    return 0;
}
