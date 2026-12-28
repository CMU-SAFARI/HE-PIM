/* PMul with Shoup multiplication (no Barrett): plaintext operand + precomputed
   Shoup factor pt_shoup[i]=floor(pt[i]*2^64/q). DPU cycle counting. */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <perfcounter.h>
#include <barrier.h>
#include "seal/upmem/support/multiplication_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"
__host multiplication_context MULTIPLICATION_CONTEXT;
__host uint64_t DPU_CYCLES;
BARRIER_INIT(b_sh, NR_TASKLETS);
extern int m(void);

int main(void) { return m(); }

int m()
{
    unsigned int tid = me();
    if (tid == 0)
    {
        mem_reset();
        perfcounter_config(COUNT_CYCLES, true);
    }
    barrier_wait(&b_sh);
    const uint32_t N = MULTIPLICATION_CONTEXT.N;
    const uint64_t Lc = MULTIPLICATION_CONTEXT.limb_count, IS = MULTIPLICATION_CONTEXT.size_in_bytes;
    const size_t ept = (Lc * N) / NR_TASKLETS, cb = tid * ept;
    // layout: c0|c1|pt|pt_shoup|qis
    const uint64_t b0 = (uint64_t)DPU_MRAM_HEAP_POINTER, b1 = b0 + IS, bp = b0 + 2 * IS, bsh = b0 + 3 * IS,
                   bq = b0 + 4 * IS;
    uint64_t *qis = mem_alloc(Lc * 8);
    mram_read((__mram_ptr void const *)bq, qis, Lc * 8);
    const uint32_t BS = MULTIPLICATION_BLOCK_SIZE;
    uint32_t nb = ept / BS;
    if (ept % BS)
        nb++;
    uint64_t *c0 = mem_alloc(BS * 8), *c1 = mem_alloc(BS * 8), *pt = mem_alloc(BS * 8), *ps = mem_alloc(BS * 8);
    for (uint32_t b = 0; b < nb; b++)
    {
        uint32_t cur = BS;
        if (b == nb - 1 && (ept % BS))
            cur = ept % BS;
        size_t g0 = cb + (size_t)b * BS;
        uint64_t q = qis[g0 / N];
        uint64_t off = (uint64_t)g0 * 8;
        mram_read((__mram_ptr void const *)(b0 + off), c0, cur * 8);
        mram_read((__mram_ptr void const *)(b1 + off), c1, cur * 8);
        mram_read((__mram_ptr void const *)(bp + off), pt, cur * 8);
        mram_read((__mram_ptr void const *)(bsh + off), ps, cur * 8);
        for (uint32_t i = 0; i < cur; i++)
        {
            c0[i] = multiply_uint_mod_shoup(c0[i], pt[i], ps[i], q);
            c1[i] = multiply_uint_mod_shoup(c1[i], pt[i], ps[i], q);
        }
        mram_write(c0, (__mram_ptr void *)(b0 + off), cur * 8);
        mram_write(c1, (__mram_ptr void *)(b1 + off), cur * 8);
    }
    barrier_wait(&b_sh);
    if (tid == 0)
        DPU_CYCLES = perfcounter_get();
    return 0;
}
