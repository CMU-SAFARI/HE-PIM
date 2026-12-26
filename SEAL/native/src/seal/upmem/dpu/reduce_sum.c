/*
 * Ciphertext aggregation (reduce_sum) on a UPMEM DPU. Sums T ciphertexts
 * element-wise mod q_limb -- the accumulation phase that dominates Conv
 * (rotated/plaintext-multiplied ciphertexts are summed together).
 *
 * MRAM heap layout (bytes), IS = limb_count*N*8, T = count:
 *   c0 stack: [k*IS]           for k in [0,T)
 *   c1 stack: [(T+k)*IS]       for k in [0,T)
 *   qis:      [2*T*IS]                       (limb_count)
 *   crs:      [2*T*IS + limb_count*8]        (unused here, kept for symmetry)
 * Outputs: sum(c0) -> [0], sum(c1) -> [T*IS].
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>

#include "seal/upmem/support/reduce_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host reduce_context REDUCE_CONTEXT;
BARRIER_INIT(reduce_barrier, NR_TASKLETS);

extern int reduce_main(void);

int main(void) { return reduce_main(); }

int reduce_main()
{
    unsigned int tid = me();
    if (tid == 0)
        mem_reset();
    barrier_wait(&reduce_barrier);

    const uint32_t N = REDUCE_CONTEXT.N;
    const uint64_t limb_count = REDUCE_CONTEXT.limb_count;
    const uint64_t IS = REDUCE_CONTEXT.size_in_bytes;
    const uint64_t T = REDUCE_CONTEXT.count;

    const size_t ele_per_dpu = limb_count * N;
    const size_t ele_per_tasklet = ele_per_dpu / NR_TASKLETS;
    const size_t coeff_base = tid * ele_per_tasklet;

    const uint64_t base = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_c1 = base + T * IS; /* c1 stack start */
    const uint64_t base_qis = base + 2 * T * IS;

    uint64_t *qis = (uint64_t *)mem_alloc(limb_count * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_qis, qis, limb_count * sizeof(uint64_t));

    const uint32_t BS = REDUCE_BLOCK_SIZE;
    uint32_t nblocks = ele_per_tasklet / BS;
    if (ele_per_tasklet % BS)
        nblocks++;

    uint64_t *acc0 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *acc1 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));

    for (uint32_t b = 0; b < nblocks; b++)
    {
        uint32_t cur = BS;
        if (b == nblocks - 1 && (ele_per_tasklet % BS))
            cur = ele_per_tasklet % BS;
        size_t g0 = coeff_base + (size_t)b * BS;
        uint64_t q = qis[g0 / N];
        uint64_t off = (uint64_t)g0 * sizeof(uint64_t);

        for (uint32_t i = 0; i < cur; i++)
        {
            acc0[i] = 0;
            acc1[i] = 0;
        }
        for (uint64_t k = 0; k < T; k++)
        {
            mram_read((__mram_ptr void const *)(base + k * IS + off), tmp, cur * sizeof(uint64_t));
            for (uint32_t i = 0; i < cur; i++)
                acc0[i] = add_uint_mod(acc0[i], tmp[i], q);
            mram_read((__mram_ptr void const *)(base_c1 + k * IS + off), tmp, cur * sizeof(uint64_t));
            for (uint32_t i = 0; i < cur; i++)
                acc1[i] = add_uint_mod(acc1[i], tmp[i], q);
        }
        mram_write(acc0, (__mram_ptr void *)(base + off), cur * sizeof(uint64_t));
        mram_write(acc1, (__mram_ptr void *)(base_c1 + off), cur * sizeof(uint64_t));
    }
    barrier_wait(&reduce_barrier);
    return 0;
}
