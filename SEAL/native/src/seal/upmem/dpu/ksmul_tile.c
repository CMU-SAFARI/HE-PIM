/*
 * Key-switch multiply-accumulate over one coefficient slice (see
 * support/ksmul_tile_context.h). The M coefficients are cut into KST_BS-element
 * blocks; each tasklet takes a contiguous range of blocks and, per block,
 * streams the L digit operands and key blocks MRAM -> WRAM.
 * The mode is tested with if/else, not a switch: a switch jump table faults
 * the DPU in these PIE binaries (see ew_tile.c).
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/ksmul_tile_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ksmul_tile_context KST_CTX;
__host uint64_t KST_MRAM_BYTES[NR_TASKLETS]; /* MRAM<->WRAM bytes moved by each tasklet */
BARRIER_INIT(kst_barrier, NR_TASKLETS);

#define RD(off, buf) mram_read((__mram_ptr void const *)(H + (off) + boff), (buf), KST_BS * 8)
/* lazy-reduction steps of the modular accumulation; the stand-in variants
   (ksmul_tile_noadd.c, _cnt.c) override them */
#ifndef KST_RED2
#define KST_RED2(x, q2) ((x) >= (q2) ? (x) - (q2) : (x))
#endif
#ifndef KST_RED1
#define KST_RED1(x, q) ((x) >= (q) ? (x) - (q) : (x))
#endif

int main(void)
{
    KCYC_BEGIN();
    const unsigned tid = me();
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    if (tid == 0)
        mem_reset();
    barrier_wait(&kst_barrier);

    const uint32_t M = KST_CTX.M, L = KST_CTX.L, mode = HEPIM_HWMUL ? KST_BARRETT : KST_CTX.mode;
    const uint64_t q = KST_CTX.modulus, q2 = 2 * q;
    const uint64_t cr[3] = { KST_CTX.const_ratio[0], KST_CTX.const_ratio[1], KST_CTX.const_ratio[2] };
    uint64_t *o = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *k0 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *k1 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *s0 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *s1 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *a0 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *a1 = (uint64_t *)mem_alloc(KST_BS * 8);

    uint64_t bytes = 0;
    const uint32_t nb = M / KST_BS;
    const uint32_t lo = nb * tid / NR_TASKLETS, hi = nb * (tid + 1) / NR_TASKLETS;
    for (uint32_t b = lo; b < hi; b++)
    {
        const uint64_t e0 = (uint64_t)b * KST_BS;
        for (uint32_t i = 0; i < KST_BS; i++)
            a0[i] = a1[i] = 0;
        for (uint32_t J = 0; J < L; J++)
        {
            const uint64_t boff = ((uint64_t)J * M + e0) * 8;
            RD(KST_CTX.off_op, o);
            RD(KST_CTX.off_k0, k0);
            RD(KST_CTX.off_k1, k1);
            bytes += 3 * KST_BS * 8;
            if (mode == KST_SHOUP_K)
            {
                RD(KST_CTX.off_k0s, s0);
                RD(KST_CTX.off_k1s, s1);
                bytes += 2 * KST_BS * 8;
                for (uint32_t i = 0; i < KST_BS; i++)
                {
                    uint64_t x = a0[i] + multiply_uint_mod_lazy(o[i], k0[i], s0[i], q);
                    a0[i] = KST_RED2(x, q2);
                    uint64_t y = a1[i] + multiply_uint_mod_lazy(o[i], k1[i], s1[i], q);
                    a1[i] = KST_RED2(y, q2);
                }
            }
            else if (mode == KST_SHOUP_OP)
            {
                RD(KST_CTX.off_ops, s0);
                bytes += KST_BS * 8;
                for (uint32_t i = 0; i < KST_BS; i++)
                {
                    uint64_t x = a0[i] + multiply_uint_mod_lazy(k0[i], o[i], s0[i], q);
                    a0[i] = KST_RED2(x, q2);
                    uint64_t y = a1[i] + multiply_uint_mod_lazy(k1[i], o[i], s0[i], q);
                    a1[i] = KST_RED2(y, q2);
                }
            }
            else
            {
                for (uint32_t i = 0; i < KST_BS; i++)
                {
                    a0[i] = add_uint_mod(a0[i], multiply_uint_mod(o[i], k0[i], q, cr), q);
                    a1[i] = add_uint_mod(a1[i], multiply_uint_mod(o[i], k1[i], q, cr), q);
                }
            }
        }
        if (mode != KST_BARRETT)
            for (uint32_t i = 0; i < KST_BS; i++)
            {
                a0[i] = KST_RED1(a0[i], q);
                a1[i] = KST_RED1(a1[i], q);
            }
        mram_write(a0, (__mram_ptr void *)(H + KST_CTX.off_out + e0 * 8), KST_BS * 8);
        mram_write(a1, (__mram_ptr void *)(H + KST_CTX.off_out + ((uint64_t)M + e0) * 8), KST_BS * 8);
        bytes += 2 * KST_BS * 8;
    }
    KST_MRAM_BYTES[tid] = bytes;
    barrier_wait(&kst_barrier);
    KCYC_END();
    return 0;
}
