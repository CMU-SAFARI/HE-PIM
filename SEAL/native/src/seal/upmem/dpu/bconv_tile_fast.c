/*
 * Hardware-multiplier stand-in for bconv_tile.c: every 64-bit modular multiply
 * is replaced by one XOR, which stands in for a modular multiplier that
 * returns one result per cycle. Everything else (MRAM traffic, loop and
 * address arithmetic, additions, barriers) is unchanged, so the run time is
 * the kernel time with a hardware multiplier.
 * The results are incorrect. Use this kernel only for timing.
 */
#define HEPIM_HWMUL 1 /* no Shoup factors with a hardware multiplier */
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "seal/upmem/support/cuintarithsmallmod.h"
#define multiply_uint_mod(a, b, q, cr) ((a) ^ (b))
#include "bconv_tile.c"
