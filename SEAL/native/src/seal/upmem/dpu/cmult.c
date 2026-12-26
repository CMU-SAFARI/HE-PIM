/*
 * Scalar-ciphertext multiplication (ScalarMul) on a UPMEM DPU.
 * ct = (c0, c1), scalar broadcast. Result: (c0*s_limb, c1*s_limb) mod q_limb,
 * where s_limb = scalar mod q_limb is precomputed per limb on the host.
 *
 * MRAM heap layout (bytes), IS = limb_count*N*8:
 *   [0*IS] c0   [1*IS] c1
 *   [2*IS] scalars[limb_count]
 *   [2*IS + limb_count*8] qis[limb_count]
 *   [2*IS + 2*limb_count*8] const_ratios[3*limb_count]
 * Outputs in place: c0*s -> 0*IS, c1*s -> 1*IS.
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>

#include "seal/upmem/support/multiplication_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host multiplication_context MULTIPLICATION_CONTEXT;
BARRIER_INIT(cmult_barrier, NR_TASKLETS);

extern int cmult_main(void);

int main(void) { return cmult_main(); }

int cmult_main()
{
    unsigned int tid = me();
    if (tid == 0)
        mem_reset();
    barrier_wait(&cmult_barrier);

    const uint32_t N = MULTIPLICATION_CONTEXT.N;
    const uint64_t limb_count = MULTIPLICATION_CONTEXT.limb_count;
    const uint64_t IS = MULTIPLICATION_CONTEXT.size_in_bytes;

    const size_t ele_per_dpu = limb_count * N;
    const size_t ele_per_tasklet = ele_per_dpu / NR_TASKLETS;
    const size_t coeff_base = tid * ele_per_tasklet;

    const uint64_t base_c0 = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_c1 = base_c0 + IS;
    const uint64_t base_sc = base_c0 + 2 * IS;
    const uint64_t base_qis = base_c0 + 2 * IS + limb_count * sizeof(uint64_t);
    const uint64_t base_cr = base_c0 + 2 * IS + 2 * limb_count * sizeof(uint64_t);

    uint64_t *sc = (uint64_t *)mem_alloc(limb_count * sizeof(uint64_t));
    uint64_t *qis = (uint64_t *)mem_alloc(limb_count * sizeof(uint64_t));
    uint64_t *crs = (uint64_t *)mem_alloc(limb_count * 3 * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_sc, sc, limb_count * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_qis, qis, limb_count * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_cr, crs, limb_count * 3 * sizeof(uint64_t));

    const uint32_t BS = MULTIPLICATION_BLOCK_SIZE;
    uint32_t nblocks = ele_per_tasklet / BS;
    if (ele_per_tasklet % BS)
        nblocks++;
    uint64_t *c0 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *c1 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));

    for (uint32_t b = 0; b < nblocks; b++)
    {
        uint32_t cur = BS;
        if (b == nblocks - 1 && (ele_per_tasklet % BS))
            cur = ele_per_tasklet % BS;
        size_t g0 = coeff_base + (size_t)b * BS;
        uint64_t limb = g0 / N;
        uint64_t q = qis[limb], s = sc[limb];
        uint64_t *cr = &crs[3 * limb];
        uint64_t off = (uint64_t)g0 * sizeof(uint64_t);
        mram_read((__mram_ptr void const *)(base_c0 + off), c0, cur * sizeof(uint64_t));
        mram_read((__mram_ptr void const *)(base_c1 + off), c1, cur * sizeof(uint64_t));
        for (uint32_t i = 0; i < cur; i++)
        {
            c0[i] = multiply_uint_mod(c0[i], s, q, cr);
            c1[i] = multiply_uint_mod(c1[i], s, q, cr);
        }
        mram_write(c0, (__mram_ptr void *)(base_c0 + off), cur * sizeof(uint64_t));
        mram_write(c1, (__mram_ptr void *)(base_c1 + off), cur * sizeof(uint64_t));
    }
    barrier_wait(&cmult_barrier);
    return 0;
}
