/*
 * Stand-in for bconv_partial.c used by the DPU-time breakdown of Section VII:
 * counts the 64-bit modular multiplications (HEPIM_MULCNT) and modular additions/subtractions/reduction compares
 * (HEPIM_ADDCNT) per tasklet; results are correct. Everything else is unchanged.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <defs.h>
#include <mram.h>
#include "seal/upmem/support/cuintarithsmallmod.h"
__host uint64_t HEPIM_MULCNT[NR_TASKLETS];
__host uint64_t HEPIM_ADDCNT[NR_TASKLETS];
#define multiply_uint_mod(a, b, q, cr) (HEPIM_MULCNT[me()]++, multiply_uint_mod(a, b, q, cr))
#define multiply_uint_mod_shoup(x, y, ys, q) (HEPIM_MULCNT[me()]++, multiply_uint_mod_shoup(x, y, ys, q))
#define multiply_uint_mod_lazy(x, y, ys, q) (HEPIM_MULCNT[me()]++, multiply_uint_mod_lazy(x, y, ys, q))
#define add_uint_mod(a, b, q) (HEPIM_ADDCNT[me()]++, add_uint_mod(a, b, q))
#define sub_uint_mod(a, b, q) (HEPIM_ADDCNT[me()]++, sub_uint_mod(a, b, q))
#define KST_RED2(x, q2) (HEPIM_ADDCNT[me()]++, ((x) >= (q2) ? (x) - (q2) : (x)))
#define KST_RED1(x, q) (HEPIM_ADDCNT[me()]++, ((x) >= (q) ? (x) - (q) : (x)))
#include "bconv_partial.c"
