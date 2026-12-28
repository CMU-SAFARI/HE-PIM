#pragma once
#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

/* Batched four-step NTT building blocks. A DPU runs a short program of steps
   over `limbs` limb-polynomials held in its MRAM:
     ROWS_PRE : data[e] *= tw[e], then a cyclic m-point NTT on every row
     ROWS_POST: cyclic m-point NTT on every row, then data[e] *= tw[e]
     TRANSPOSE: per limb, [rows][m] (off_in) -> [m][rows] (off_out)
   With N = R*C, a negacyclic NTT is ROWS_PRE(A) -> transpose -> ROWS_PRE(B).
   On one DPU (whole limb) the transpose is local; when a limb is split across
   DPUs it becomes a host-mediated all-to-all between two single-step launches. */
#define NTB_MAX_STEPS 4
#define NTB_ROWS_PRE 1
#define NTB_ROWS_POST 2
#define NTB_TRANSPOSE 3
#define NTB_BATCH_BYTES 16384 /* shared WRAM batch of rows */
#define NTB_CHUNK 64 /* elements per tasklet DMA chunk */

#ifdef __cplusplus
namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
#endif
            typedef struct
            {
                uint32_t op;
                uint32_t rows; /* rows per limb (TRANSPOSE: matrix rows)          */
                uint32_t m; /* row length, power of two in [64, 256] (TRANSPOSE: matrix cols) */
                uint32_t logm;
                uint64_t off_in; /* [limbs][rows][m], transformed in place by ROWS  */
                uint64_t off_out; /* TRANSPOSE destination [limbs][m][rows]          */
                uint64_t off_tw; /* ROWS: element twiddles, same shape as data      */
                uint64_t off_w; /* ROWS: cyclic root powers [limbs][m/2]           */
                uint64_t off_tws; /* ROWS with shoup: Shoup factors of tw            */
                uint64_t off_ws; /* ROWS with shoup: Shoup factors of w             */
            } ntb_step;

            typedef struct
            {
                uint32_t limbs;
                uint32_t nsteps; /* low 16 bits: steps; bit 16: shoup (constants carry Shoup factors) */
                uint64_t off_q; /* q[limbs]      */
                uint64_t off_cr; /* cr[3*limbs]   */
                ntb_step step[NTB_MAX_STEPS];
            } ntt_batch_context;
#ifdef __cplusplus
        }
    }
}
#endif
