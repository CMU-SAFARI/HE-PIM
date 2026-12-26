#pragma once
/* Kernel cycle counter for Section VII: tasklet 0 starts the DPU cycle
   counter when the kernel starts and stores it in HEPIM_CYC after the final barrier,
   so HEPIM_CYC is the kernel body time of this DPU (no boot, no host synchronization).
   The host reads it from every DPU after a launch with HEPIM_COUNT_CYCLES=1. */
#include <defs.h>
#include <perfcounter.h>
__host uint64_t HEPIM_CYC;
#define KCYC_BEGIN()                                \
    do                                              \
    {                                               \
        if (me() == 0)                              \
            perfcounter_config(COUNT_CYCLES, true); \
    } while (0)
/* HEPIM_HWMUL = 1 in the hardware-multiplier stand-ins (_fast, _fn, _fnd, _profc): a
   hardware modular multiplier needs no precomputed Shoup factors, so the kernels take
   their plain multiplication path and do not fetch the factors from MRAM */
#ifndef HEPIM_HWMUL
#define HEPIM_HWMUL 0
#endif
#define KCYC_END()                         \
    do                                     \
    {                                      \
        if (me() == 0)                     \
            HEPIM_CYC = perfcounter_get(); \
    } while (0)
