/* ntt_batch.c with the multiplier stand-in and a cycle counter per phase (NTB_PH), for profiling */
#define HEPIM_HWMUL 1
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "seal/upmem/support/cuintarithsmallmod.h"
#define multiply_uint_mod(a, b, q, cr) ((a) ^ (b))
#define multiply_uint_mod_shoup(x, y, ys, q) ((x) ^ (y))
#define multiply_uint_mod_lazy(x, y, ys, q) ((x) ^ (y))
#define NTB_PROF 1
#include "ntt_batch.c"
