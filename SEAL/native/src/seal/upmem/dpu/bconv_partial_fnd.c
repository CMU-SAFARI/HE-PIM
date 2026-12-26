/*
 * Stand-in for bconv_partial.c used by the DPU-time breakdown of Section VII:
 * modular multiplication, modular addition/subtraction, and MRAM<->WRAM DMA are all removed (_fast + _noadd + _nodma).
 * Everything else is unchanged. The results are incorrect. Use this kernel only for timing.
 */
#define HEPIM_HWMUL 1 /* no Shoup factors with a hardware multiplier */
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include "seal/upmem/support/cuintarithsmallmod.h"
#define multiply_uint_mod(a, b, q, cr) ((a) ^ (b))
#define multiply_uint_mod_shoup(x, y, ys, q) ((x) ^ (y))
#define multiply_uint_mod_lazy(x, y, ys, q) ((x) ^ (y))
#define add_uint_mod(a, b, q) ((a) ^ (b))
#define sub_uint_mod(a, b, q) ((a) ^ (b))
#define negate_uint_mod(a, q) (a)
#define KST_RED2(x, q2) (x)
#define KST_RED1(x, q) (x)
#undef mram_read
#undef mram_write
#define mram_read(from, to, n) ((void)(from), (void)(to), (void)(n))
#define mram_write(from, to, n) ((void)(from), (void)(to), (void)(n))
#define AUTOS_IDX(x) ((x) < M ? (x) : 0)
#include "bconv_partial.c"
