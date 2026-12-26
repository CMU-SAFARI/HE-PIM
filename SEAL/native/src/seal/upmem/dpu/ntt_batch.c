/*
 * Batched four-step NTT steps (see support/ntt_batch_context.h).
 * ROWS: rows are processed in WRAM batches of NTB_BATCH_BYTES; all 16 tasklets
 * cooperate on one batch, so every tasklet stays busy even when a DPU holds only a
 * few rows (fine-grained split layouts).
 * TRANSPOSE: 8x8 tiles, tiles distributed across tasklets.
 * ROWS_PRE runs DIF and leaves every row bit-reversed; ROWS_POST runs DIT on rows the
 * host placed bit-reversed, so the kernel never permutes (see run_rows). Butterflies run
 * two radix-2 stages per pass (radix 4); the stages within a tasklet's own block need no
 * barrier; all index arithmetic uses shifts (the DPU has no 32-bit multiplier).
 * NTB_MRAM_BYTES[t] reports MRAM<->WRAM bytes moved by tasklet t.
 */
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <barrier.h>
#include "seal/upmem/support/kcycles.h"
#include "seal/upmem/support/ntt_batch_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ntt_batch_context NTB_CTX;
#ifdef NTB_PROF
/* ntt_batch_profc: cycles of the whole launch (NTB_PERF) and per phase (NTB_PH) */
__host uint64_t NTB_PERF;
/* cycles per phase (tasklet 0, measured between the barriers that end each phase):
   0 load + twiddle, 1 bit reversal, 2..5 radix-4 passes, 6 store (+ twiddle), 7 table load */
__host uint64_t NTB_PH[8];
#define PH(i)                                      \
    do                                             \
    {                                              \
        if (tid == 0)                              \
        {                                          \
            const uint64_t _c = perfcounter_get(); \
            NTB_PH[i] += _c - ph_last;             \
            ph_last = _c;                          \
        }                                          \
    } while (0)
static uint64_t ph_last;
#else
#define PH(i) \
    do        \
    {         \
    } while (0)
#endif
__host uint64_t NTB_MRAM_BYTES[NR_TASKLETS];
BARRIER_INIT(nb_barrier, NR_TASKLETS);

static uint64_t *s_buf, *s_W, *s_Ws, *s_q, *s_cr;
/* Butterfly kernels over the rows held in s_buf (rows are contiguous blocks of m = 2^logm).
   A quad covers two radix-2 stages on 4 elements. DIT (decimation in time, stages from
   small to large blocks) takes bit-reversed input and gives natural output; DIF
   (decimation in frequency, large to small) takes natural input and gives bit-reversed
   output. The host places or reads the bit-reversed rows in its existing copy loops, so
   the kernel never permutes. */
#define MULW(x_, w_, s_) (sh ? multiply_uint_mod_shoup((x_), *(w_), *(s_), q) : multiply_uint_mod((x_), *(w_), q, cr))

/* DIT stages s, s + 1 (half h = 2^(s-1)) on quads [q0, q1) */
static void dit4(
    uint64_t *buf, uint32_t logm, uint32_t s, uint32_t q0, uint32_t q1, const uint64_t *W, const uint64_t *Ws, bool sh,
    uint64_t q, const uint64_t *cr)
{
    if (q0 >= q1)
        return;
    const uint32_t lh = s - 1, h = 1u << lh, ta = logm - s, tb = ta - 1;
    uint32_t j = q0 & (h - 1);
    uint64_t *x = buf + ((q0 >> lh) << (lh + 2)) + j;
    const uint64_t *wA = W + (j << ta), *wB0 = W + (j << tb), *wB1 = W + ((j + h) << tb);
    const uint64_t *sA = Ws + (j << ta), *sB0 = Ws + (j << tb), *sB1 = Ws + ((j + h) << tb);
    const uint32_t da = 1u << ta, db = 1u << tb, h2 = 2 * h, h3 = 3 * h;
    for (uint32_t qd = q0; qd < q1; qd++)
    {
        uint64_t x0 = x[0], x2 = x[h2];
        uint64_t v = MULW(x[h], wA, sA), y = MULW(x[h3], wA, sA);
        const uint64_t x1 = sub_uint_mod(x0, v, q), x3 = sub_uint_mod(x2, y, q);
        x0 = add_uint_mod(x0, v, q);
        x2 = add_uint_mod(x2, y, q);
        v = MULW(x2, wB0, sB0);
        y = MULW(x3, wB1, sB1);
        x[0] = add_uint_mod(x0, v, q);
        x[h2] = sub_uint_mod(x0, v, q);
        x[h] = add_uint_mod(x1, y, q);
        x[h3] = sub_uint_mod(x1, y, q);
        if (++j == h)
        {
            j = 0;
            x += h3 + 1;
            wA = W;
            wB0 = W;
            wB1 = W + (h << tb);
            sA = Ws;
            sB0 = Ws;
            sB1 = Ws + (h << tb);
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

/* DIT stage s on butterflies [b0, b1) */
static void dit2(
    uint64_t *buf, uint32_t logm, uint32_t s, uint32_t b0, uint32_t b1, const uint64_t *W, const uint64_t *Ws, bool sh,
    uint64_t q, const uint64_t *cr)
{
    const uint32_t lh = s - 1, h = 1u << lh, ta = logm - s;
    for (uint32_t b = b0; b < b1; b++)
    {
        const uint32_t j = b & (h - 1);
        uint64_t *x = buf + ((b >> lh) << s) + j;
        const uint64_t u = x[0], v = MULW(x[h], W + (j << ta), Ws + (j << ta));
        x[0] = add_uint_mod(u, v, q);
        x[h] = sub_uint_mod(u, v, q);
    }
}

/* DIF stages s, s - 1 (quarter hq = 2^(s-2)) on quads [q0, q1) */
static void dif4(
    uint64_t *buf, uint32_t logm, uint32_t s, uint32_t q0, uint32_t q1, const uint64_t *W, const uint64_t *Ws, bool sh,
    uint64_t q, const uint64_t *cr)
{
    if (q0 >= q1)
        return;
    const uint32_t lh = s - 2, hq = 1u << lh, ta = logm - s, tb = ta + 1;
    uint32_t j = q0 & (hq - 1);
    uint64_t *x = buf + ((q0 >> lh) << s) + j;
    const uint64_t *wA0 = W + (j << ta), *wA1 = W + ((j + hq) << ta), *wB = W + (j << tb);
    const uint64_t *sA0 = Ws + (j << ta), *sA1 = Ws + ((j + hq) << ta), *sB = Ws + (j << tb);
    const uint32_t da = 1u << ta, db = 1u << tb, h2 = 2 * hq, h3 = 3 * hq;
    for (uint32_t qd = q0; qd < q1; qd++)
    {
        const uint64_t x0 = x[0], x1 = x[hq], x2 = x[h2], x3 = x[h3];
        /* stage s: (x0, x2), (x1, x3) */
        const uint64_t a0 = add_uint_mod(x0, x2, q), a1 = add_uint_mod(x1, x3, q);
        const uint64_t a2 = MULW(sub_uint_mod(x0, x2, q), wA0, sA0), a3 = MULW(sub_uint_mod(x1, x3, q), wA1, sA1);
        /* stage s - 1: (a0, a1), (a2, a3) */
        x[0] = add_uint_mod(a0, a1, q);
        x[hq] = MULW(sub_uint_mod(a0, a1, q), wB, sB);
        x[h2] = add_uint_mod(a2, a3, q);
        x[h3] = MULW(sub_uint_mod(a2, a3, q), wB, sB);
        if (++j == hq)
        {
            j = 0;
            x += h3 + 1;
            wA0 = W;
            wA1 = W + (hq << ta);
            wB = W;
            sA0 = Ws;
            sA1 = Ws + (hq << ta);
            sB = Ws;
        }
        else
        {
            x++;
            wA0 += da;
            wA1 += da;
            wB += db;
            sA0 += da;
            sA1 += da;
            sB += db;
        }
    }
}

/* DIF stage s on butterflies [b0, b1) */
static void dif2(
    uint64_t *buf, uint32_t logm, uint32_t s, uint32_t b0, uint32_t b1, const uint64_t *W, const uint64_t *Ws, bool sh,
    uint64_t q, const uint64_t *cr)
{
    const uint32_t lh = s - 1, h = 1u << lh, ta = logm - s;
    for (uint32_t b = b0; b < b1; b++)
    {
        const uint32_t j = b & (h - 1);
        uint64_t *x = buf + ((b >> lh) << s) + j;
        const uint64_t u = x[0], v = x[h];
        x[0] = add_uint_mod(u, v, q);
        x[h] = MULW(sub_uint_mod(u, v, q), W + (j << ta), Ws + (j << ta));
    }
}

static inline uint32_t lg2(uint32_t x) { return 31 - __builtin_clz(x); }

/* Every tasklet owns a contiguous block of Bt = E / NR_TASKLETS elements: the stages whose
   blocks fit in Bt run without barriers; the remaining (larger) stages run as passes over
   all tasklets with one barrier each. ROWS_PRE: twiddle multiply, then DIF (output
   bit-reversed per row). ROWS_POST: DIT (input bit-reversed per row), then twiddle multiply. */
static void run_rows(
    const ntb_step *st, uint32_t limbs, unsigned tid, uint64_t H, uint64_t *twc, uint64_t *tws, const bool sh,
    uint64_t *bytes)
{
    const uint32_t m = st->m, logm = st->logm, rows = st->rows;
    const uint32_t half_m = m >> 1;
    uint32_t rpb = NTB_BATCH_BYTES / (m * 8);
    if (rpb > rows)
        rpb = rows;

    /* row roots of every limb, loaded once by several tasklets */
    barrier_wait(&nb_barrier);
    if (tid < limbs)
    {
        mram_read(
            (__mram_ptr void const *)(H + st->off_w + (uint64_t)tid * half_m * 8), s_W + tid * half_m, half_m * 8);
        *bytes += half_m * 8;
    }
    else if (sh && tid >= 8 && tid - 8 < limbs)
    {
        const uint32_t l = tid - 8;
        mram_read((__mram_ptr void const *)(H + st->off_ws + (uint64_t)l * half_m * 8), s_Ws + l * half_m, half_m * 8);
        *bytes += half_m * 8;
    }
    barrier_wait(&nb_barrier);
    PH(7);

    for (uint32_t l = 0; l < limbs; l++)
    {
        const uint64_t q = s_q[l];
        const uint64_t *cr = &s_cr[3 * l];
        const uint64_t *W = s_W + l * half_m, *Ws = s_Ws + l * half_m;

        for (uint32_t r0 = 0; r0 < rows; r0 += rpb)
        {
            const uint32_t nr = (rows - r0 < rpb) ? rows - r0 : rpb;
            const uint32_t E = nr * m, Bt = E / NR_TASKLETS, Lloc = lg2(Bt) < logm ? lg2(Bt) : logm;
            const uint32_t e0 = tid * Bt;
            const uint64_t eoff = ((uint64_t)l * rows + r0) * m * 8;
            const uint64_t dbase = H + st->off_in + eoff, tbase = H + st->off_tw + eoff, sbase = H + st->off_tws + eoff;
            uint64_t *own = s_buf + e0;

            /* load the own block (and, ROWS_PRE, multiply by its element twiddles) */
            for (uint32_t c = 0; c < Bt; c += NTB_CHUNK)
            {
                const uint32_t n = Bt - c < NTB_CHUNK ? Bt - c : NTB_CHUNK;
                mram_read((__mram_ptr void const *)(dbase + (uint64_t)(e0 + c) * 8), own + c, n * 8);
                *bytes += n * 8;
                if (st->op == NTB_ROWS_PRE)
                {
                    mram_read((__mram_ptr void const *)(tbase + (uint64_t)(e0 + c) * 8), twc, n * 8);
                    *bytes += n * 8;
                    if (sh)
                    {
                        mram_read((__mram_ptr void const *)(sbase + (uint64_t)(e0 + c) * 8), tws, n * 8);
                        *bytes += n * 8;
                        for (uint32_t i = 0; i < n; i++)
                            own[c + i] = multiply_uint_mod_shoup(own[c + i], twc[i], tws[i], q);
                    }
                    else
                        for (uint32_t i = 0; i < n; i++)
                            own[c + i] = multiply_uint_mod(own[c + i], twc[i], q, cr);
                }
            }
            PH(0);

            const uint32_t Q = E >> 2, B2 = E >> 1;
            const uint32_t gq0 = (Q * tid) / NR_TASKLETS, gq1 = (Q * (tid + 1)) / NR_TASKLETS;
            const uint32_t gb0 = (B2 * tid) / NR_TASKLETS, gb1 = (B2 * (tid + 1)) / NR_TASKLETS;
            const uint32_t lq0 = (tid * Bt) >> 2, lq1 = lq0 + (Bt >> 2), lb0 = (tid * Bt) >> 1, lb1 = lb0 + (Bt >> 1);
            if (st->op == NTB_ROWS_PRE)
            {
                /* DIF: the large stages over all tasklets, then the own block */
                barrier_wait(&nb_barrier);
                uint32_t s = logm;
                for (; s >= Lloc + 2; s -= 2)
                {
                    dif4(s_buf, logm, s, gq0, gq1, W, Ws, sh, q, cr);
                    barrier_wait(&nb_barrier);
                }
                if (s == Lloc + 1)
                {
                    dif2(s_buf, logm, s, gb0, gb1, W, Ws, sh, q, cr);
                    barrier_wait(&nb_barrier);
                    s--;
                }
                PH(2);
                for (; s >= 2; s -= 2)
                    dif4(s_buf, logm, s, lq0, lq1, W, Ws, sh, q, cr);
                if (s == 1)
                    dif2(s_buf, logm, 1, lb0, lb1, W, Ws, sh, q, cr);
                PH(3);
            }
            else
            {
                /* DIT: the own block, then the large stages over all tasklets */
                uint32_t s = 1;
                for (; s + 1 <= Lloc; s += 2)
                    dit4(s_buf, logm, s, lq0, lq1, W, Ws, sh, q, cr);
                if (s == Lloc)
                {
                    dit2(s_buf, logm, s, lb0, lb1, W, Ws, sh, q, cr);
                    s++;
                }
                PH(3);
                barrier_wait(&nb_barrier);
                for (; s + 1 <= logm; s += 2)
                {
                    dit4(s_buf, logm, s, gq0, gq1, W, Ws, sh, q, cr);
                    barrier_wait(&nb_barrier);
                }
                if (s == logm)
                {
                    dit2(s_buf, logm, s, gb0, gb1, W, Ws, sh, q, cr);
                    barrier_wait(&nb_barrier);
                }
                PH(2);
            }

            /* store the own block (ROWS_POST: after its element twiddles) */
            for (uint32_t c = 0; c < Bt; c += NTB_CHUNK)
            {
                const uint32_t n = Bt - c < NTB_CHUNK ? Bt - c : NTB_CHUNK;
                if (st->op == NTB_ROWS_POST)
                {
                    mram_read((__mram_ptr void const *)(tbase + (uint64_t)(e0 + c) * 8), twc, n * 8);
                    *bytes += n * 8;
                    if (sh)
                    {
                        mram_read((__mram_ptr void const *)(sbase + (uint64_t)(e0 + c) * 8), tws, n * 8);
                        *bytes += n * 8;
                        for (uint32_t i = 0; i < n; i++)
                            own[c + i] = multiply_uint_mod_shoup(own[c + i], twc[i], tws[i], q);
                    }
                    else
                        for (uint32_t i = 0; i < n; i++)
                            own[c + i] = multiply_uint_mod(own[c + i], twc[i], q, cr);
                }
                mram_write(own + c, (__mram_ptr void *)(dbase + (uint64_t)(e0 + c) * 8), n * 8);
                *bytes += n * 8;
            }
            PH(6);
        }
    }
    barrier_wait(&nb_barrier);
}

#undef MULW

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
    const uint32_t limbs = NTB_CTX.limbs;
    if (tid == 0)
    {
        mem_reset();
        s_q = (uint64_t *)mem_alloc(limbs * 8);
        s_cr = (uint64_t *)mem_alloc(limbs * 24);
        s_buf = (uint64_t *)mem_alloc(NTB_BATCH_BYTES);
        s_W = (uint64_t *)mem_alloc(2 * 128 * 8); /* row roots of up to two limbs */
        s_Ws = (uint64_t *)mem_alloc(2 * 128 * 8);
        mram_read((__mram_ptr void const *)(H + NTB_CTX.off_q), s_q, limbs * 8);
        for (uint32_t o = 0; o < limbs * 24; o += 1536)
        {
            const uint32_t n = (limbs * 24 - o < 1536) ? limbs * 24 - o : 1536;
            mram_read((__mram_ptr void const *)(H + NTB_CTX.off_cr + o), (uint8_t *)s_cr + o, n);
        }
    }
    barrier_wait(&nb_barrier);
#ifdef NTB_PROF
    if (tid == 0)
    {
        ph_last = perfcounter_get();
        for (int i = 0; i < 8; i++)
            NTB_PH[i] = 0;
    }
#endif
    uint64_t *twc = (uint64_t *)mem_alloc(NTB_CHUNK * 8);
    uint64_t *tile = (uint64_t *)mem_alloc(64 * 8);
    uint64_t *col = (uint64_t *)mem_alloc(8 * 8);
    uint64_t bytes = (tid == 0) ? (uint64_t)limbs * 32 : 0; /* q and const_ratio per limb */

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
#ifdef NTB_PROF
    if (tid == 0)
        NTB_PERF = perfcounter_get();
#endif
    return 0;
}
