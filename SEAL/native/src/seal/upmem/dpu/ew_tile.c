/*
 * Layout-agnostic element-wise kernel (see support/ew_tile_context.h).
 * The rows*M coefficients are cut into EW_BS-element blocks; each tasklet
 * streams a contiguous range of blocks MRAM -> WRAM -> MRAM. M is a multiple
 * of EW_BS, so a block never straddles two rows (two moduli).
 * EW_MRAM_BYTES[t] reports the MRAM<->WRAM bytes moved by tasklet t.
 * Build with -fno-jump-tables (dpu/CMakeLists.txt): the switch below has
 * enough cases for LLVM to emit a jump table, and a jump table in this PIE
 * DPU binary faults the DPU at launch.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/ew_tile_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ew_tile_context EW_CTX;
__host uint64_t EW_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(ew_barrier, NR_TASKLETS);

static uint64_t *g_q, *g_cr, *g_s, *g_ss;

#define RD(off, buf) mram_read((__mram_ptr void const *)(H + (off) + boff), (buf), SZ)
#define WR(buf, off) mram_write((buf), (__mram_ptr void *)(H + (off) + boff), SZ)

int main(void)
{
    KCYC_BEGIN();
    const unsigned tid = me();
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t mode = EW_CTX.mode, rows = EW_CTX.rows, M = EW_CTX.M;

    if (tid == 0)
    {
        mem_reset();
        g_q = (uint64_t *)mem_alloc(rows * 8);
        g_cr = (uint64_t *)mem_alloc(rows * 24);
        g_s = (uint64_t *)mem_alloc(rows * 8);
        g_ss = (uint64_t *)mem_alloc(rows * 8);
        mram_read((__mram_ptr void const *)(H + EW_CTX.off_q), g_q, rows * 8);
        mram_read((__mram_ptr void const *)(H + EW_CTX.off_cr), g_cr, rows * 24);
        if (mode == EW_SMUL)
        {
            mram_read((__mram_ptr void const *)(H + EW_CTX.off_s), g_s, rows * 8);
            if (EW_CTX.shoup && !HEPIM_HWMUL)
                mram_read((__mram_ptr void const *)(H + EW_CTX.off_ss), g_ss, rows * 8);
        }
    }
    barrier_wait(&ew_barrier);

    uint64_t *a0 = (uint64_t *)mem_alloc(EW_BS * 8);
    uint64_t *a1 = (uint64_t *)mem_alloc(EW_BS * 8);
    uint64_t *b0 = (uint64_t *)mem_alloc(EW_BS * 8);
    uint64_t *b1 = (uint64_t *)mem_alloc(EW_BS * 8);

    const uint32_t SZ = EW_BS * 8;
    const uint64_t nb = ((uint64_t)rows * M) / EW_BS;
    const uint64_t lo = nb * tid / NR_TASKLETS, hi = nb * (tid + 1) / NR_TASKLETS;
    uint64_t bytes = 0;

    for (uint64_t b = lo; b < hi; b++)
    {
        const uint64_t e0 = b * EW_BS;
        const uint32_t r = (uint32_t)(e0 / M);
        const uint64_t q = g_q[r];
        const uint64_t *cr = &g_cr[3 * r];
        const uint64_t boff = e0 * 8;
        switch (mode)
        {
        case EW_ADD:
            RD(EW_CTX.off_a0, a0);
            RD(EW_CTX.off_a1, a1);
            RD(EW_CTX.off_b0, b0);
            RD(EW_CTX.off_b1, b1);
            for (uint32_t i = 0; i < EW_BS; i++)
            {
                a0[i] = add_uint_mod(a0[i], b0[i], q);
                a1[i] = add_uint_mod(a1[i], b1[i], q);
            }
            WR(a0, EW_CTX.off_o0);
            WR(a1, EW_CTX.off_o1);
            bytes += 6 * SZ;
            break;
        case EW_SUB:
            RD(EW_CTX.off_a0, a0);
            RD(EW_CTX.off_a1, a1);
            RD(EW_CTX.off_b0, b0);
            RD(EW_CTX.off_b1, b1);
            for (uint32_t i = 0; i < EW_BS; i++)
            {
                a0[i] = sub_uint_mod(a0[i], b0[i], q);
                a1[i] = sub_uint_mod(a1[i], b1[i], q);
            }
            WR(a0, EW_CTX.off_o0);
            WR(a1, EW_CTX.off_o1);
            bytes += 6 * SZ;
            break;
        case EW_NEG:
            RD(EW_CTX.off_a0, a0);
            RD(EW_CTX.off_a1, a1);
            for (uint32_t i = 0; i < EW_BS; i++)
            {
                a0[i] = a0[i] ? q - a0[i] : 0;
                a1[i] = a1[i] ? q - a1[i] : 0;
            }
            WR(a0, EW_CTX.off_o0);
            WR(a1, EW_CTX.off_o1);
            bytes += 4 * SZ;
            break;
        case EW_PMUL:
            RD(EW_CTX.off_a0, a0);
            RD(EW_CTX.off_a1, a1);
            RD(EW_CTX.off_b0, b0);
            if (EW_CTX.shoup && !HEPIM_HWMUL)
            {
                RD(EW_CTX.off_bs, b1);
                for (uint32_t i = 0; i < EW_BS; i++)
                {
                    a0[i] = multiply_uint_mod_shoup(a0[i], b0[i], b1[i], q);
                    a1[i] = multiply_uint_mod_shoup(a1[i], b0[i], b1[i], q);
                }
                WR(a0, EW_CTX.off_o0);
                WR(a1, EW_CTX.off_o1);
                bytes += 6 * SZ;
                break;
            }
            for (uint32_t i = 0; i < EW_BS; i++)
            {
                a0[i] = multiply_uint_mod(a0[i], b0[i], q, cr);
                a1[i] = multiply_uint_mod(a1[i], b0[i], q, cr);
            }
            WR(a0, EW_CTX.off_o0);
            WR(a1, EW_CTX.off_o1);
            bytes += 5 * SZ;
            break;
        case EW_SMUL:
        {
            const uint64_t s = g_s[r];
            RD(EW_CTX.off_a0, a0);
            RD(EW_CTX.off_a1, a1);
            if (EW_CTX.shoup && !HEPIM_HWMUL)
            {
                const uint64_t ss = g_ss[r];
                for (uint32_t i = 0; i < EW_BS; i++)
                {
                    a0[i] = multiply_uint_mod_shoup(a0[i], s, ss, q);
                    a1[i] = multiply_uint_mod_shoup(a1[i], s, ss, q);
                }
                WR(a0, EW_CTX.off_o0);
                WR(a1, EW_CTX.off_o1);
                bytes += 4 * SZ;
                break;
            }
            for (uint32_t i = 0; i < EW_BS; i++)
            {
                a0[i] = multiply_uint_mod(a0[i], s, q, cr);
                a1[i] = multiply_uint_mod(a1[i], s, q, cr);
            }
            WR(a0, EW_CTX.off_o0);
            WR(a1, EW_CTX.off_o1);
            bytes += 4 * SZ;
            break;
        }
        default: /* EW_CMUL3 */
            RD(EW_CTX.off_a0, a0);
            RD(EW_CTX.off_a1, a1);
            RD(EW_CTX.off_b0, b0);
            RD(EW_CTX.off_b1, b1);
            for (uint32_t i = 0; i < EW_BS; i++)
            {
                const uint64_t x0 = a0[i], x1 = a1[i], y0 = b0[i], y1 = b1[i];
                a0[i] = multiply_uint_mod(x0, y0, q, cr);
                a1[i] = add_uint_mod(multiply_uint_mod(x0, y1, q, cr), multiply_uint_mod(x1, y0, q, cr), q);
                b0[i] = multiply_uint_mod(x1, y1, q, cr);
            }
            WR(a0, EW_CTX.off_o0);
            WR(a1, EW_CTX.off_o1);
            WR(b0, EW_CTX.off_o2);
            bytes += 7 * SZ;
            break;
        }
    }
    EW_MRAM_BYTES[tid] = bytes;
    barrier_wait(&ew_barrier);
    KCYC_END();
    return 0;
}
