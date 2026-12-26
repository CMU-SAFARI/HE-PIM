/*
 * Stand-in for bconv_partial.c used by the DPU-time breakdown of Section VII:
 * every 64-bit modular addition, subtraction, and lazy-reduction compare is replaced by one XOR (or nothing), so the run time drops by the time of modular addition.
 * Everything else is unchanged. The results are incorrect. Use this kernel only for timing.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include "seal/upmem/support/cuintarithsmallmod.h"
#define add_uint_mod(a, b, q) ((a) ^ (b))
#define sub_uint_mod(a, b, q) ((a) ^ (b))
#define negate_uint_mod(a, q) (a)
#define KST_RED2(x, q2) (x)
#define KST_RED1(x, q) (x)
#include "bconv_partial.c"
