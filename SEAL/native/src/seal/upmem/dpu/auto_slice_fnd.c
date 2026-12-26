/*
 * Stand-in for auto_slice.c used by the DPU-time breakdown of Section VII:
 * the automorphism performs no modular arithmetic, so this equals the _nodma variant.
 * Everything else is unchanged. The results are incorrect. Use this kernel only for timing.
 */
#define HEPIM_HWMUL 1 /* no Shoup factors with a hardware multiplier */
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
#include "auto_slice.c"
