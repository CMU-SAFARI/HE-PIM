/*
 * Batched four-step NTT steps (see support/ntt_batch_context.h).
 * ROWS: rows are processed in WRAM batches of NTB_BATCH_BYTES. All 16 tasklets
 * cooperate on one batch (load + twiddle multiply, bit reversal, one barrier
 * per butterfly stage, store), so every tasklet stays busy even when a DPU
 * holds only a few rows (fine-grained split layouts).
 * TRANSPOSE: 8x8 tiles, tiles distributed across tasklets.
 * NTB_MRAM_BYTES[t] reports MRAM<->WRAM bytes moved by tasklet t.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/ntt_batch_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ntt_batch_context NTB_CTX;
__host uint64_t NTB_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(nb_barrier, NR_TASKLETS);

static uint64_t *s_buf, *s_W, *s_Ws, *s_q, *s_cr;

static inline uint32_t bitrev(uint32_t x, uint32_t logm)
{
    uint32_t r = 0;
    for (uint32_t i = 0; i < logm; i++)
    {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

static void run_rows(
    const ntb_step *st, uint32_t limbs, unsigned tid, uint64_t H, uint64_t *twc, uint64_t *tws, const bool sh,
    uint64_t *bytes)
{
    const uint32_t m = st->m, logm = st->logm, rows = st->rows;
    const uint32_t half_m = m >> 1, loghm = logm - 1;
    uint32_t rpb = NTB_BATCH_BYTES / (m * 8);
    if (rpb > rows)
        rpb = rows;

    for (uint32_t l = 0; l < limbs; l++)
    {
        barrier_wait(&nb_barrier);
        if (tid == 0)
        {
            mram_read((__mram_ptr void const *)(H + st->off_w + (uint64_t)l * half_m * 8), s_W, half_m * 8);
            *bytes += half_m * 8;
            if (sh)
            {
                mram_read((__mram_ptr void const *)(H + st->off_ws + (uint64_t)l * half_m * 8), s_Ws, half_m * 8);
                *bytes += half_m * 8;
            }
        }
        barrier_wait(&nb_barrier);
        const uint64_t q = s_q[l];
        const uint64_t *cr = &s_cr[3 * l];

        for (uint32_t r0 = 0; r0 < rows; r0 += rpb)
        {
            const uint32_t nr = (rows - r0 < rpb) ? rows - r0 : rpb;
            const uint32_t E = nr * m;
            const uint64_t eoff = ((uint64_t)l * rows + r0) * m * 8;
            const uint64_t dbase = H + st->off_in + eoff, tbase = H + st->off_tw + eoff, sbase = H + st->off_tws + eoff;

            for (uint32_t e = tid * NTB_CHUNK; e < E; e += NR_TASKLETS * NTB_CHUNK)
            {
                mram_read((__mram_ptr void const *)(dbase + (uint64_t)e * 8), s_buf + e, NTB_CHUNK * 8);
                *bytes += NTB_CHUNK * 8;
                if (st->op == NTB_ROWS_PRE)
                {
                    mram_read((__mram_ptr void const *)(tbase + (uint64_t)e * 8), twc, NTB_CHUNK * 8);
                    *bytes += NTB_CHUNK * 8;
                    if (sh)
                    {
                        mram_read((__mram_ptr void const *)(sbase + (uint64_t)e * 8), tws, NTB_CHUNK * 8);
                        *bytes += NTB_CHUNK * 8;
                        for (uint32_t i = 0; i < NTB_CHUNK; i++)
                            s_buf[e + i] = multiply_uint_mod_shoup(s_buf[e + i], twc[i], tws[i], q);
                    }
                    else
                        for (uint32_t i = 0; i < NTB_CHUNK; i++)
                            s_buf[e + i] = multiply_uint_mod(s_buf[e + i], twc[i], q, cr);
                }
            }
            barrier_wait(&nb_barrier);

            for (uint32_t e = tid; e < E; e += NR_TASKLETS)
            {
                const uint32_t i = e & (m - 1), j = bitrev(i, logm);
                if (i < j)
                {
                    const uint32_t base = e - i;
                    uint64_t t = s_buf[base + i];
                    s_buf[base + i] = s_buf[base + j];
                    s_buf[base + j] = t;
                }
            }
            barrier_wait(&nb_barrier);

            const uint32_t B = nr * half_m;
            for (uint32_t s = 1; s <= logm; s++)
            {
                const uint32_t half = 1u << (s - 1), logh = s - 1, tstep_log = logm - s;
                for (uint32_t b = tid; b < B; b += NR_TASKLETS)
                {
                    const uint32_t row = b >> loghm, t = b & (half_m - 1);
                    const uint32_t g = t >> logh, j = t & (half - 1);
                    const uint32_t i0 = row * m + (g << s) + j, i1 = i0 + half;
                    const uint64_t u = s_buf[i0];
                    const uint32_t wi = j << tstep_log;
                    const uint64_t v = sh ? multiply_uint_mod_shoup(s_buf[i1], s_W[wi], s_Ws[wi], q)
                                          : multiply_uint_mod(s_buf[i1], s_W[wi], q, cr);
                    s_buf[i0] = add_uint_mod(u, v, q);
                    s_buf[i1] = sub_uint_mod(u, v, q);
                }
                barrier_wait(&nb_barrier);
            }

            for (uint32_t e = tid * NTB_CHUNK; e < E; e += NR_TASKLETS * NTB_CHUNK)
            {
                if (st->op == NTB_ROWS_POST)
                {
                    mram_read((__mram_ptr void const *)(tbase + (uint64_t)e * 8), twc, NTB_CHUNK * 8);
                    *bytes += NTB_CHUNK * 8;
                    if (sh)
                    {
                        mram_read((__mram_ptr void const *)(sbase + (uint64_t)e * 8), tws, NTB_CHUNK * 8);
                        *bytes += NTB_CHUNK * 8;
                        for (uint32_t i = 0; i < NTB_CHUNK; i++)
                            s_buf[e + i] = multiply_uint_mod_shoup(s_buf[e + i], twc[i], tws[i], q);
                    }
                    else
                        for (uint32_t i = 0; i < NTB_CHUNK; i++)
                            s_buf[e + i] = multiply_uint_mod(s_buf[e + i], twc[i], q, cr);
                }
                mram_write(s_buf + e, (__mram_ptr void *)(dbase + (uint64_t)e * 8), NTB_CHUNK * 8);
                *bytes += NTB_CHUNK * 8;
            }
            barrier_wait(&nb_barrier);
        }
    }
}

static void run_transpose(
    const ntb_step *st, uint32_t limbs, unsigned tid, uint64_t H, uint64_t *tile, uint64_t *col, uint64_t *bytes)
{
    const uint32_t R = st->rows, C = st->m;
    const uint32_t ntc = C >> 3, T = (R >> 3) * ntc;
    for (uint32_t l = 0; l < limbs; l++)
    {
        const uint64_t in = H + st->off_in + (uint64_t)l * R * C * 8;
        const uint64_t out = H + st->off_out + (uint64_t)l * R * C * 8;
        for (uint32_t t = tid; t < T; t += NR_TASKLETS)
        {
            const uint32_t ti = t / ntc, tj = t % ntc;
            for (uint32_t a = 0; a < 8; a++)
                mram_read((__mram_ptr void const *)(in + ((uint64_t)(ti * 8 + a) * C + tj * 8) * 8), tile + a * 8, 64);
            for (uint32_t c = 0; c < 8; c++)
            {
                for (uint32_t a = 0; a < 8; a++)
                    col[a] = tile[a * 8 + c];
                mram_write(col, (__mram_ptr void *)(out + ((uint64_t)(tj * 8 + c) * R + ti * 8) * 8), 64);
            }
            *bytes += 2 * 8 * 64;
        }
        barrier_wait(&nb_barrier);
    }
}

int main(void)
{
    const unsigned tid = me();
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t limbs = NTB_CTX.limbs;
    if (tid == 0)
    {
        mem_reset();
        s_q = (uint64_t *)mem_alloc(limbs * 8);
        s_cr = (uint64_t *)mem_alloc(limbs * 24);
        s_buf = (uint64_t *)mem_alloc(NTB_BATCH_BYTES);
        s_W = (uint64_t *)mem_alloc(128 * 8);
        s_Ws = (uint64_t *)mem_alloc(128 * 8);
        mram_read((__mram_ptr void const *)(H + NTB_CTX.off_q), s_q, limbs * 8);
        for (uint32_t o = 0; o < limbs * 24; o += 1536)
        {
            const uint32_t n = (limbs * 24 - o < 1536) ? limbs * 24 - o : 1536;
            mram_read((__mram_ptr void const *)(H + NTB_CTX.off_cr + o), (uint8_t *)s_cr + o, n);
        }
    }
    barrier_wait(&nb_barrier);
    uint64_t *twc = (uint64_t *)mem_alloc(NTB_CHUNK * 8);
    uint64_t *tile = (uint64_t *)mem_alloc(64 * 8);
    uint64_t *col = (uint64_t *)mem_alloc(8 * 8);
    uint64_t bytes = (tid == 0) ? (uint64_t)limbs * 32 : 0; /* q and const_ratio per limb */

    const uint32_t nsteps = NTB_CTX.nsteps & 0xffff;
    const bool sh = (NTB_CTX.nsteps >> 16) & 1;
    for (uint32_t s = 0; s < nsteps; s++)
    {
        const ntb_step *st = &NTB_CTX.step[s];
        /* the transpose tile doubles as the Shoup chunk of the row steps */
        if (st->op == NTB_TRANSPOSE)
            run_transpose(st, limbs, tid, H, tile, col, &bytes);
        else
            run_rows(st, limbs, tid, H, twc, tile, sh, &bytes);
        barrier_wait(&nb_barrier);
    }
    NTB_MRAM_BYTES[tid] = bytes;
    return 0;
}
