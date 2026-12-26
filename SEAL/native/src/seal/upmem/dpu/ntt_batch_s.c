/*
 * Layout-study copy of ntt_batch.c (see support/ntt_batch_s_context.h): the
 * twiddle tables, row roots, q and Barrett ratios of limb l are those of table
 * tid[l], so limbs that share a modulus share one resident table entry.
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
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/ntt_batch_s_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ntt_batch_s_context NTB_CTX;
__host uint64_t NTB_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(nb_barrier, NR_TASKLETS);

static uint64_t *s_buf, *s_W, *s_Ws, *s_q, *s_cr;
static uint32_t *s_tid;
static uint16_t *s_br;
static uint32_t s_br_logm;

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

static void build_br(uint32_t logm, unsigned tid)
{
    if (s_br_logm == logm)
        return;
    barrier_wait(&nb_barrier);
    for (uint32_t i = tid; i < (1u << logm); i += NR_TASKLETS)
        s_br[i] = (uint16_t)bitrev(i, logm);
    barrier_wait(&nb_barrier);
    if (tid == 0)
        s_br_logm = logm;
    barrier_wait(&nb_barrier);
}

static void run_rows(
    const ntb_step *st, uint32_t limbs, unsigned tid, uint64_t H, uint64_t *twc, uint64_t *tws, const bool sh,
    uint64_t *bytes)
{
    const uint32_t m = st->m, logm = st->logm, rows = st->rows;
    const uint32_t half_m = m >> 1;
    uint32_t rpb = NTB_BATCH_BYTES / (m * 8);
    if (rpb > rows)
        rpb = rows;

    build_br(logm, tid);
    for (uint32_t l = 0; l < limbs; l++)
    {
        barrier_wait(&nb_barrier);
        const uint32_t t = s_tid[l];
        if (tid == 0)
        {
            mram_read((__mram_ptr void const *)(H + st->off_w + (uint64_t)t * half_m * 8), s_W, half_m * 8);
            *bytes += half_m * 8;
            if (sh)
            {
                mram_read((__mram_ptr void const *)(H + st->off_ws + (uint64_t)t * half_m * 8), s_Ws, half_m * 8);
                *bytes += half_m * 8;
            }
        }
        barrier_wait(&nb_barrier);
        const uint64_t q = s_q[t];
        const uint64_t *cr = &s_cr[3 * t];

        for (uint32_t r0 = 0; r0 < rows; r0 += rpb)
        {
            const uint32_t nr = (rows - r0 < rpb) ? rows - r0 : rpb;
            const uint32_t E = nr * m;
            const uint64_t eoff = ((uint64_t)l * rows + r0) * m * 8, toff = ((uint64_t)t * rows + r0) * m * 8;
            const uint64_t dbase = H + st->off_in + eoff, tbase = H + st->off_tw + toff, sbase = H + st->off_tws + toff;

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

            for (uint32_t row = 0; row < nr; row++)
            {
                uint64_t *rb = s_buf + (row << logm);
                for (uint32_t i = tid; i < m; i += NR_TASKLETS)
                {
                    const uint32_t j = s_br[i];
                    if (i < j)
                    {
                        const uint64_t tt = rb[i];
                        rb[i] = rb[j];
                        rb[j] = tt;
                    }
                }
            }
            barrier_wait(&nb_barrier);

            /* butterflies, two radix-2 stages per pass (as ntt_batch.c) */
            uint32_t s = 1;
            for (; s + 1 <= logm; s += 2)
            {
                const uint32_t lh = s - 1, h = 1u << lh, ta = logm - s, tb = ta - 1;
                const uint32_t Q = nr << (logm - 2);
                const uint32_t q0 = (Q * tid) / NR_TASKLETS, q1 = (Q * (tid + 1)) / NR_TASKLETS;
                if (q0 < q1)
                {
                    uint32_t j = q0 & (h - 1);
                    uint64_t *x = s_buf + ((q0 >> lh) << (lh + 2)) + j;
                    const uint64_t *wA = s_W + (j << ta), *wB0 = s_W + (j << tb), *wB1 = s_W + ((j + h) << tb);
                    const uint64_t *sA = s_Ws + (j << ta), *sB0 = s_Ws + (j << tb), *sB1 = s_Ws + ((j + h) << tb);
                    const uint32_t da = 1u << ta, db = 1u << tb, h2 = 2 * h, h3 = 3 * h;
                    for (uint32_t qd = q0; qd < q1; qd++)
                    {
#define MULP(x_, w_, s_) (sh ? multiply_uint_mod_shoup((x_), *(w_), *(s_), q) : multiply_uint_mod((x_), *(w_), q, cr))
                        uint64_t x0 = x[0], x2 = x[h2];
                        uint64_t v = MULP(x[h], wA, sA), y = MULP(x[h3], wA, sA);
                        const uint64_t x1 = sub_uint_mod(x0, v, q), x3 = sub_uint_mod(x2, y, q);
                        x0 = add_uint_mod(x0, v, q);
                        x2 = add_uint_mod(x2, y, q);
                        v = MULP(x2, wB0, sB0);
                        y = MULP(x3, wB1, sB1);
                        x[0] = add_uint_mod(x0, v, q);
                        x[h2] = sub_uint_mod(x0, v, q);
                        x[h] = add_uint_mod(x1, y, q);
                        x[h3] = sub_uint_mod(x1, y, q);
#undef MULP
                        if (++j == h)
                        {
                            j = 0;
                            x += h3 + 1;
                            wA = s_W;
                            wB0 = s_W;
                            wB1 = s_W + (h << tb);
                            sA = s_Ws;
                            sB0 = s_Ws;
                            sB1 = s_Ws + (h << tb);
                        }
                        else
                        {
                            x++;
                            wA += da;
                            wB0 += db;
                            wB1 += db;
                            sA += da;
                            sB0 += db;
                            sB1 += db;
                        }
                    }
                }
                barrier_wait(&nb_barrier);
            }
            if (s == logm)
            {
                const uint32_t lh = s - 1, h = 1u << lh, ta = logm - s, B = nr << (logm - 1);
                for (uint32_t bb = tid; bb < B; bb += NR_TASKLETS)
                {
                    const uint32_t row = bb >> (logm - 1), tt = bb & (half_m - 1);
                    const uint32_t g = tt >> lh, j = tt & (h - 1);
                    uint64_t *x = s_buf + (row << logm) + (g << s) + j;
                    const uint32_t wi = j << ta;
                    const uint64_t u = x[0];
                    const uint64_t v = sh ? multiply_uint_mod_shoup(x[h], s_W[wi], s_Ws[wi], q)
                                          : multiply_uint_mod(x[h], s_W[wi], q, cr);
                    x[0] = add_uint_mod(u, v, q);
                    x[h] = sub_uint_mod(u, v, q);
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
        /* R, C are powers of two <= 256: 32-bit shifts instead of software division and multiplication */
        const uint32_t lc = __builtin_ctz(C), lr = __builtin_ctz(R);
        for (uint32_t t = tid; t < T; t += NR_TASKLETS)
        {
            const uint32_t ti = t >> (lc - 3), tj = t & (ntc - 1);
            for (uint32_t a = 0; a < 8; a++)
                mram_read((__mram_ptr void const *)(in + ((((ti << 3) + a) << lc) + (tj << 3)) * 8), tile + a * 8, 64);
            for (uint32_t c = 0; c < 8; c++)
            {
                for (uint32_t a = 0; a < 8; a++)
                    col[a] = tile[(a << 3) + c];
                mram_write(col, (__mram_ptr void *)(out + ((((tj << 3) + c) << lr) + (ti << 3)) * 8), 64);
            }
            *bytes += 2 * 8 * 64;
        }
        barrier_wait(&nb_barrier);
    }
}

int main(void)
{
    KCYC_BEGIN();
    const unsigned tid = me();
    const uint64_t H = (uint64_t)DPU_MRAM_HEAP_POINTER;
    const uint32_t limbs = NTB_CTX.limbs, ntab = NTB_CTX.ntab;
    if (tid == 0)
    {
        mem_reset();
        s_q = (uint64_t *)mem_alloc(ntab * 8);
        s_cr = (uint64_t *)mem_alloc(ntab * 24);
        s_tid = (uint32_t *)mem_alloc(((limbs + 1) & ~1u) * 4);
        s_buf = (uint64_t *)mem_alloc(NTB_BATCH_BYTES);
        s_W = (uint64_t *)mem_alloc(128 * 8);
        s_Ws = (uint64_t *)mem_alloc(128 * 8);
        s_br = (uint16_t *)mem_alloc(256 * 2);
        s_br_logm = 0;
        for (uint32_t o = 0; o < ntab * 8; o += 2048)
        {
            const uint32_t n = (ntab * 8 - o < 2048) ? ntab * 8 - o : 2048;
            mram_read((__mram_ptr void const *)(H + NTB_CTX.off_q + o), (uint8_t *)s_q + o, n);
        }
        for (uint32_t o = 0; o < ntab * 24; o += 1536)
        {
            const uint32_t n = (ntab * 24 - o < 1536) ? ntab * 24 - o : 1536;
            mram_read((__mram_ptr void const *)(H + NTB_CTX.off_cr + o), (uint8_t *)s_cr + o, n);
        }
        const uint32_t tb = ((limbs + 1) & ~1u) * 4;
        for (uint32_t o = 0; o < tb; o += 2048)
        {
            const uint32_t n = (tb - o < 2048) ? tb - o : 2048;
            mram_read((__mram_ptr void const *)(H + NTB_CTX.off_tid + o), (uint8_t *)s_tid + o, n);
        }
    }
    barrier_wait(&nb_barrier);
    uint64_t *twc = (uint64_t *)mem_alloc(NTB_CHUNK * 8);
    uint64_t *tile = (uint64_t *)mem_alloc(64 * 8);
    uint64_t *col = (uint64_t *)mem_alloc(8 * 8);
    uint64_t bytes =
        (tid == 0) ? (uint64_t)ntab * 32 + (uint64_t)limbs * 4 : 0; /* q and const_ratio per table, tid per limb */

    const uint32_t nsteps = NTB_CTX.nsteps & 0xffff;
    const bool sh = !HEPIM_HWMUL && ((NTB_CTX.nsteps >> 16) & 1);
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
    barrier_wait(&nb_barrier);
    KCYC_END();
    return 0;
}
