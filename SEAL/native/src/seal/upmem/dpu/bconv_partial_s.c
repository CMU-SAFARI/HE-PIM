/*
 * Layout-study copy of bconv_partial.c (see support/bconv_partial_s_context.h):
 * the same per-coefficient conversion, accumulated over the R input limbs held
 * by this DPU. With shoup = 1 every multiplier is a constant with a Shoup
 * factor, as in bconv_partial.c. BCPS_MRAM_BYTES[t] reports the MRAM<->WRAM
 * bytes moved by tasklet t.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/bconv_partial_s_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host bconv_partial_s_context BCPS_CTX;
__host uint64_t BCPS_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(bps_barrier, NR_TASKLETS);

#define KMAX 32

static uint64_t *s_rc, *s_p, *s_crp;
static __dma_aligned uint64_t g_acc[NR_TASKLETS][KMAX];

int main(void)
{
    const unsigned tid = me();
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t M = BCPS_CTX.M, K = BCPS_CTX.K, R = BCPS_CTX.R, sh = BCPS_CTX.shoup;
    const uint32_t W = 6 + 2 * K;
    uint64_t bytes = 0;
    if (tid == 0)
    {
        mem_reset();
        s_rc = (uint64_t *)mem_alloc(R * W * 8);
        s_p = (uint64_t *)mem_alloc(K * 8);
        s_crp = (uint64_t *)mem_alloc(K * 24);
        for (uint32_t o = 0; o < R * W * 8; o += 2048)
        {
            const uint32_t n = (R * W * 8 - o < 2048) ? R * W * 8 - o : 2048;
            mram_read((__mram_ptr void const *)(H + BCPS_CTX.off_rc + o), (uint8_t *)s_rc + o, n);
        }
        mram_read((__mram_ptr void const *)(H + BCPS_CTX.off_p), s_p, K * 8);
        mram_read((__mram_ptr void const *)(H + BCPS_CTX.off_crp), s_crp, K * 24);
        bytes += (uint64_t)R * W * 8 + K * 32;
    }
    barrier_wait(&bps_barrier);
    uint64_t *acc = g_acc[tid];
    for (uint32_t n = tid; n < M; n += NR_TASKLETS)
    {
        for (uint32_t j = 0; j < K; j++)
            acc[j] = 0;
        for (uint32_t i = 0; i < R; i++)
        {
            const uint64_t *rc = s_rc + (uint64_t)i * W;
            const uint64_t qi = rc[0], qhi = rc[1], qhis = rc[2];
            const uint64_t *Mc = rc + 6, *Ms = rc + 6 + K;
            uint64_t x;
            mram_read((__mram_ptr void const *)(H + BCPS_CTX.off_x + ((uint64_t)i * M + n) * 8), &x, 8);
            bytes += 8;
            if (sh)
            {
                const uint64_t t = multiply_uint_mod_shoup(x, qhi, qhis, qi);
                for (uint32_t j = 0; j < K; j++)
                    acc[j] = add_uint_mod(acc[j], multiply_uint_mod_shoup(t, Mc[j], Ms[j], s_p[j]), s_p[j]);
            }
            else
            {
                const uint64_t t = multiply_uint_mod(x, qhi, qi, rc + 3);
                for (uint32_t j = 0; j < K; j++)
                    acc[j] = add_uint_mod(acc[j], multiply_uint_mod(t, Mc[j], s_p[j], s_crp + 3 * j), s_p[j]);
            }
        }
        for (uint32_t j = 0; j < K; j++)
            mram_write(&acc[j], (__mram_ptr void *)(H + BCPS_CTX.off_out + ((uint64_t)j * M + n) * 8), 8);
        bytes += (uint64_t)K * 8;
    }
    BCPS_MRAM_BYTES[tid] = bytes;
    barrier_wait(&bps_barrier);
    return 0;
}
