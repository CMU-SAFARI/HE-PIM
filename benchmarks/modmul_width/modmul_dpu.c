/* Cost of one modular multiplication on a DPU with 64-bit words (the backend's own
   routines from support/cuintarith*.h) against 32-bit words (primes below 2^30, as in
   Cheddar's 32-bit parameters). Every tasklet multiplies its WRAM slice element-wise,
   REPS times; tasklet 0 counts the cycles of the whole pass between two barriers. */
#include <defs.h>
#include <barrier.h>
#include <perfcounter.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "cuintarithsmallmod.h"

#define PER 32
BARRIER_INIT(bar, NR_TASKLETS);
__host uint32_t MODE, REPS;
__host uint64_t Q64, RATIO64[2], Q32, MU32, CYC;
__host uint64_t A64[NR_TASKLETS * PER], B64[NR_TASKLETS * PER], BS64[NR_TASKLETS * PER], C64[NR_TASKLETS * PER];
__host uint32_t A32[NR_TASKLETS * PER], B32[NR_TASKLETS * PER], BS32[NR_TASKLETS * PER], C32[NR_TASKLETS * PER];

/* 32-bit Barrett: q < 2^30, mu = floor(2^60 / q) */
static inline uint32_t mulmod32_barrett(uint32_t x, uint32_t y, uint32_t q, uint32_t mu)
{
    uint64_t p = (uint64_t)x * y;
    uint32_t qh = (uint32_t)((uint64_t)(uint32_t)(p >> 29) * mu >> 31);
    uint32_t r = (uint32_t)p - qh * q;
    r -= (r >= q) * q;
    return r - (r >= q) * q;
}

/* 32-bit Shoup: ys = floor(y * 2^32 / q) */
static inline uint32_t mulmod32_shoup(uint32_t x, uint32_t y, uint32_t ys, uint32_t q)
{
    uint32_t qh = (uint32_t)((uint64_t)x * ys >> 32);
    uint32_t r = x * y - qh * q;
    return r - (r >= q) * q;
}

int main(void)
{
    uint32_t t = me(), lo = t * PER, hi = lo + PER;
    if (t == 0)
        perfcounter_config(COUNT_CYCLES, true);
    barrier_wait(&bar);
    uint64_t q = Q64;
    uint32_t q32 = (uint32_t)Q32, mu = (uint32_t)MU32;
    for (uint32_t r = 0; r < REPS; r++)
    {
        switch (MODE)
        {
        case 0:
            for (uint32_t i = lo; i < hi; i++)
                C64[i] = multiply_uint_mod(A64[i], B64[i], q, RATIO64);
            break;
        case 1:
            for (uint32_t i = lo; i < hi; i++)
                C64[i] = multiply_uint_mod_shoup(A64[i], B64[i], BS64[i], q);
            break;
        case 2:
            for (uint32_t i = lo; i < hi; i++)
                C32[i] = mulmod32_barrett(A32[i], B32[i], q32, mu);
            break;
        default:
            for (uint32_t i = lo; i < hi; i++)
                C32[i] = mulmod32_shoup(A32[i], B32[i], BS32[i], q32);
            break;
        }
    }
    barrier_wait(&bar);
    if (t == 0)
        CYC = perfcounter_get();
    return 0;
}
