/*
 * Stand-in for bconv_partial.c used by the DPU-time breakdown of Section VII:
 * every MRAM<->WRAM DMA (mram_read, mram_write) is removed, so the run time drops by the DMA time that the tasklets do not hide.
 * Everything else is unchanged. The results are incorrect. Use this kernel only for timing.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include "seal/upmem/support/cuintarithsmallmod.h"
#undef mram_read
#undef mram_write
#define mram_read(from, to, n) ((void)(from), (void)(to), (void)(n))
#define mram_write(from, to, n) ((void)(from), (void)(to), (void)(n))
#define AUTOS_IDX(x) ((x) < M ? (x) : 0)
#include "bconv_partial.c"
