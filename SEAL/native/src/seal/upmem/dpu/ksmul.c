/*
 * Key-switch multiply-accumulate on a UPMEM DPU (the parallel multiply the
 * paper offloads in key-switching). For one output modulus q, given L digit
 * operands (NTT form) and the L key polynomials for each of the two key
 * components, compute:
 *     acc0[n] = sum_{J} op[J][n] * K0[J][n]  mod q
 *     acc1[n] = sum_{J} op[J][n] * K1[J][n]  mod q
 * MRAM: op[L*N] | K0[L*N] | K1[L*N] | out[2*N] (acc0 at [0], acc1 at [N])
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/ksmul_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ksmul_context KSMUL_CONTEXT;
BARRIER_INIT(ks_barrier, NR_TASKLETS);
extern int ksmul_main(void);

int main(void) { return ksmul_main(); }

int ksmul_main()
{
    unsigned int tid = me();
    if (tid == 0)
        mem_reset();
    barrier_wait(&ks_barrier);
    const uint32_t N = KSMUL_CONTEXT.N, L = KSMUL_CONTEXT.L;
    const uint64_t q = KSMUL_CONTEXT.modulus;
    uint64_t cr[3] = { KSMUL_CONTEXT.const_ratio[0], KSMUL_CONTEXT.const_ratio[1], KSMUL_CONTEXT.const_ratio[2] };
    const uint64_t base_op = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint64_t base_k0 = base_op + (uint64_t)L * N * sizeof(uint64_t);
    const uint64_t base_k1 = base_k0 + (uint64_t)L * N * sizeof(uint64_t);
    const uint64_t base_out = base_k1 + (uint64_t)L * N * sizeof(uint64_t);
    for (uint32_t n = tid; n < N; n += NR_TASKLETS)
    {
        uint64_t a0 = 0, a1 = 0;
        for (uint32_t J = 0; J < L; J++)
        {
            uint64_t o, k0, k1;
            uint64_t off = ((uint64_t)J * N + n) * sizeof(uint64_t);
            mram_read((__mram_ptr void const *)(base_op + off), &o, sizeof(uint64_t));
            mram_read((__mram_ptr void const *)(base_k0 + off), &k0, sizeof(uint64_t));
            mram_read((__mram_ptr void const *)(base_k1 + off), &k1, sizeof(uint64_t));
            a0 = add_uint_mod(a0, multiply_uint_mod(o, k0, q, cr), q);
            a1 = add_uint_mod(a1, multiply_uint_mod(o, k1, q, cr), q);
        }
        mram_write(&a0, (__mram_ptr void *)(base_out + (uint64_t)n * sizeof(uint64_t)), sizeof(uint64_t));
        mram_write(&a1, (__mram_ptr void *)(base_out + (uint64_t)(N + n) * sizeof(uint64_t)), sizeof(uint64_t));
    }
    barrier_wait(&ks_barrier);
    return 0;
}
