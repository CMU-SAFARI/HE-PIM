/*
 * Ciphertext-ciphertext multiplication (CMul) on a UPMEM DPU, NTT (dyadic)
 * domain. Given ct1 = (c0, c1) and ct2 = (c0', c1') laid out per RNS limb in
 * MRAM, produce the three-component product
 *      d0 = c0*c0'
 *      d1 = c0*c1' + c1*c0'
 *      d2 = c1*c1'
 * coefficient-wise mod q_limb (SEAL keeps CKKS ciphertexts in NTT form, so the
 * polynomial product is an element-wise Hadamard product). Barrett reduction is
 * the same as the other HE-PIM kernels; the 64x64->128 product is emulated from
 * 32-bit partials (no 64-bit DPU multiplier).
 *
 * MRAM heap layout (bytes), IS = limb_count*N*8:
 *   [0*IS] c0   [1*IS] c1   [2*IS] c0'   [3*IS] c1'
 *   [4*IS] qis[limb_count]   [4*IS + limb_count*8] const_ratios[3*limb_count]
 * Outputs written in place: d0 -> 0*IS, d1 -> 1*IS, d2 -> 2*IS.
 */
#include <stdint.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <perfcounter.h>
#include <barrier.h>

#include "seal/upmem/support/multiplication_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host multiplication_context MULTIPLICATION_CONTEXT;

BARRIER_INIT(my_barrier, NR_TASKLETS);

extern int multiplication(void);

int main(void) { return multiplication(); }

int multiplication()
{
    unsigned int tasklet_id = me();
    if (tasklet_id == 0)
        mem_reset();
    barrier_wait(&my_barrier);

    const uint32_t N = MULTIPLICATION_CONTEXT.N;
    const uint64_t limb_count = MULTIPLICATION_CONTEXT.limb_count;
    const uint64_t IS = MULTIPLICATION_CONTEXT.size_in_bytes; /* limb_count*N*8 */

    const size_t ele_per_dpu = limb_count * N;
    const size_t ele_per_tasklet = ele_per_dpu / NR_TASKLETS;
    const size_t coeff_base = tasklet_id * ele_per_tasklet; /* first coeff idx */

    /* base MRAM addresses */
    const uint64_t base_c0 = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_c1 = base_c0 + IS;
    const uint64_t base_c0p = base_c0 + 2 * IS;
    const uint64_t base_c1p = base_c0 + 3 * IS;
    const uint64_t base_qis = base_c0 + 4 * IS;
    const uint64_t base_cr = base_c0 + 4 * IS + limb_count * sizeof(uint64_t);

    /* load per-limb modulus + Barrett const_ratio (3 words) into WRAM once */
    uint64_t *qis = (uint64_t *)mem_alloc(limb_count * sizeof(uint64_t));
    uint64_t *crs = (uint64_t *)mem_alloc(limb_count * 3 * sizeof(uint64_t));
    if (tasklet_id == 0)
    {
        mram_read((__mram_ptr void const *)base_qis, qis, limb_count * sizeof(uint64_t));
        mram_read((__mram_ptr void const *)base_cr, crs, limb_count * 3 * sizeof(uint64_t));
    }
    barrier_wait(&my_barrier);
    /* every tasklet needs its own copy; re-read (small) */
    mram_read((__mram_ptr void const *)base_qis, qis, limb_count * sizeof(uint64_t));
    mram_read((__mram_ptr void const *)base_cr, crs, limb_count * 3 * sizeof(uint64_t));

    const uint32_t BS = MULTIPLICATION_BLOCK_SIZE;
    uint32_t nblocks = ele_per_tasklet / BS;
    if (ele_per_tasklet % BS)
        nblocks++;

    uint64_t *c0 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *c1 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *c0p = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *c1p = (uint64_t *)mem_alloc(BS * sizeof(uint64_t));
    uint64_t *d1 = (uint64_t *)mem_alloc(BS * sizeof(uint64_t)); /* d0->c0, d2->c1 in place */

    for (uint32_t b = 0; b < nblocks; b++)
    {
        uint32_t cur = BS;
        if (b == nblocks - 1 && (ele_per_tasklet % BS))
            cur = ele_per_tasklet % BS;

        size_t g0 = coeff_base + (size_t)b * BS; /* global coeff index of block */
        uint64_t limb = g0 / N; /* BS divides N, so block stays in one limb */
        uint64_t q = qis[limb];
        uint64_t *cr = &crs[3 * limb];

        uint64_t off = (uint64_t)(coeff_base + (size_t)b * BS) * sizeof(uint64_t);
        mram_read((__mram_ptr void const *)(base_c0 + off), c0, cur * sizeof(uint64_t));
        mram_read((__mram_ptr void const *)(base_c1 + off), c1, cur * sizeof(uint64_t));
        mram_read((__mram_ptr void const *)(base_c0p + off), c0p, cur * sizeof(uint64_t));
        mram_read((__mram_ptr void const *)(base_c1p + off), c1p, cur * sizeof(uint64_t));

        for (uint32_t i = 0; i < cur; i++)
        {
            uint64_t a0 = c0[i], a1 = c1[i], b0 = c0p[i], b1 = c1p[i];
            d1[i] = add_uint_mod(multiply_uint_mod(a0, b1, q, cr), multiply_uint_mod(a1, b0, q, cr), q);
            c0[i] = multiply_uint_mod(a0, b0, q, cr); /* d0 */
            c1[i] = multiply_uint_mod(a1, b1, q, cr); /* d2 */
        }

        mram_write(c0, (__mram_ptr void *)(base_c0 + off), cur * sizeof(uint64_t)); /* d0 -> 0*IS */
        mram_write(d1, (__mram_ptr void *)(base_c1 + off), cur * sizeof(uint64_t)); /* d1 -> 1*IS */
        mram_write(c1, (__mram_ptr void *)(base_c0p + off), cur * sizeof(uint64_t)); /* d2 -> 2*IS */
    }

    barrier_wait(&my_barrier);
    return 0;
}
