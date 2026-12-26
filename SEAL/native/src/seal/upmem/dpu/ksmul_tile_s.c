/*
 * Layout-study copy of ksmul_tile.c (see support/ksmul_tile_s_context.h): the
 * same multiply-accumulate, looped over the R output moduli that a DPU holds in
 * a coefficient-slice layout. KST_MRAM_BYTES[t] reports the MRAM<->WRAM bytes
 * moved by tasklet t.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/ksmul_tile_s_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ksmul_tile_s_context KST_S_CTX;
__host uint64_t KST_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(kst_barrier, NR_TASKLETS);

#define RD(off, buf) mram_read((__mram_ptr void const *)(H + (off) + boff), (buf), KST_BS * 8)

int main(void)
{
    KCYC_BEGIN();
    const unsigned tid = me();
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    if (tid == 0)
        mem_reset();
    barrier_wait(&kst_barrier);

    const uint32_t Rn = KST_S_CTX.R, M = KST_S_CTX.M, L = KST_S_CTX.L,
                   mode = HEPIM_HWMUL ? KST_BARRETT : KST_S_CTX.mode;
    uint64_t *o = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *k0 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *k1 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *s0 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *s1 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *a0 = (uint64_t *)mem_alloc(KST_BS * 8);
    uint64_t *a1 = (uint64_t *)mem_alloc(KST_BS * 8);

    uint64_t bytes = 0;
    /* work items (row, block) over all R rows, spread across the tasklets: with
       small slices a row has fewer blocks than tasklets */
    const uint32_t nb = M / KST_BS, items = Rn * nb;
    uint32_t cur = 0xffffffffu;
    __dma_aligned kst_s_row w;
    for (uint32_t it = tid; it < items; it += NR_TASKLETS)
    {
        const uint32_t r = it / nb, b = it % nb;
        if (r != cur)
        {
            mram_read(
                (__mram_ptr void const *)(H + KST_S_CTX.off_rows + (uint64_t)r * sizeof(kst_s_row)), &w,
                sizeof(kst_s_row));
            bytes += sizeof(kst_s_row);
            cur = r;
        }
        const uint64_t q = w.modulus, q2 = 2 * q;
        const uint64_t cr[3] = { w.const_ratio[0], w.const_ratio[1], w.const_ratio[2] };
        const uint64_t e0 = (uint64_t)b * KST_BS;
        for (uint32_t i = 0; i < KST_BS; i++)
            a0[i] = a1[i] = 0;
        for (uint32_t J = 0; J < L; J++)
        {
            const uint64_t boff = ((uint64_t)J * M + e0) * 8;
            RD(w.off_op, o);
            RD(w.off_k0, k0);
            RD(w.off_k1, k1);
            bytes += 3 * KST_BS * 8;
            if (mode == KST_SHOUP_K)
            {
                RD(w.off_k0s, s0);
                RD(w.off_k1s, s1);
                bytes += 2 * KST_BS * 8;
                for (uint32_t i = 0; i < KST_BS; i++)
                {
                    uint64_t x = a0[i] + multiply_uint_mod_lazy(o[i], k0[i], s0[i], q);
                    a0[i] = x >= q2 ? x - q2 : x;
                    uint64_t y = a1[i] + multiply_uint_mod_lazy(o[i], k1[i], s1[i], q);
                    a1[i] = y >= q2 ? y - q2 : y;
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
                if (a0[i] >= q)
                    a0[i] -= q;
                if (a1[i] >= q)
                    a1[i] -= q;
            }
        mram_write(a0, (__mram_ptr void *)(H + w.off_out + e0 * 8), KST_BS * 8);
        mram_write(a1, (__mram_ptr void *)(H + w.off_out + ((uint64_t)M + e0) * 8), KST_BS * 8);
        bytes += 2 * KST_BS * 8;
    }
    KST_MRAM_BYTES[tid] = bytes;
    barrier_wait(&kst_barrier);
    KCYC_END();
    return 0;
}
