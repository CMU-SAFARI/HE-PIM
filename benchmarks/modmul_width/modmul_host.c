/* Host for modmul_dpu.c: one DPU, four modes, results checked against __int128 / uint64 references.
   Prints cycles per modular multiplication (all 16 tasklets, so pipeline throughput).
   Usage: modmul_host <dpu binary> [reps] */
#include <dpu.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define NT 16
#define PER 32
#define N (NT * PER)
static uint64_t a64[N], b64[N], bs64[N], c64[N];
static uint32_t a32[N], b32[N], bs32[N], c32[N];

static uint64_t rnd(void) { return ((uint64_t)rand() << 42) ^ ((uint64_t)rand() << 21) ^ (uint64_t)rand(); }

int main(int argc, char **argv)
{
    uint32_t reps = argc > 2 ? atoi(argv[2]) : 200;
    const char *bad = getenv("HEPIM_BAD_RANKS");
    char buf[256];
    strncpy(buf, bad ? bad : "", sizeof buf - 1);
    buf[sizeof buf - 1] = 0;
    struct dpu_set_t held[8];
    int nh = 0;
    for (char *s = strtok(buf, ","); s && nh < 8; s = strtok(NULL, ","))
    {
        char prof[96];
        snprintf(prof, sizeof prof, "rankPath=/dev/dpu_rank%s,disableResetOnAlloc=true", s);
        if (dpu_alloc_ranks(1, prof, &held[nh]) == DPU_OK)
            nh++;
    }
    struct dpu_set_t set, d;
    DPU_ASSERT(dpu_alloc(1, NULL, &set));
    DPU_ASSERT(dpu_load(set, argv[1], NULL));
    const uint64_t q = 1152921504606584833ULL; /* 60-bit NTT prime, as the backend's chain */
    const uint32_t q32 = 1069547521u; /* 30-bit NTT-friendly prime (1 mod 2^17) */
    unsigned __int128 r128 = (~(unsigned __int128)0) / q; /* floor(2^128 / q), as SEAL's const_ratio */
    uint64_t ratio[2] = { (uint64_t)r128, (uint64_t)(r128 >> 64) };
    uint64_t mu = (uint64_t)(((unsigned __int128)1 << 60) / q32);
    srand(7);
    for (int i = 0; i < N; i++)
    {
        a64[i] = rnd() % q;
        b64[i] = rnd() % q;
        bs64[i] = (uint64_t)(((unsigned __int128)b64[i] << 64) / q);
        a32[i] = rnd() % q32;
        b32[i] = rnd() % q32;
        bs32[i] = (uint32_t)(((uint64_t)b32[i] << 32) / q32);
    }
    DPU_FOREACH(set, d)
    {
        DPU_ASSERT(dpu_copy_to(d, "Q64", 0, &q, 8));
        DPU_ASSERT(dpu_copy_to(d, "RATIO64", 0, ratio, 16));
        uint64_t q32w = q32;
        DPU_ASSERT(dpu_copy_to(d, "Q32", 0, &q32w, 8));
        DPU_ASSERT(dpu_copy_to(d, "MU32", 0, &mu, 8));
        DPU_ASSERT(dpu_copy_to(d, "A64", 0, a64, sizeof a64));
        DPU_ASSERT(dpu_copy_to(d, "B64", 0, b64, sizeof b64));
        DPU_ASSERT(dpu_copy_to(d, "BS64", 0, bs64, sizeof bs64));
        DPU_ASSERT(dpu_copy_to(d, "A32", 0, a32, sizeof a32));
        DPU_ASSERT(dpu_copy_to(d, "B32", 0, b32, sizeof b32));
        DPU_ASSERT(dpu_copy_to(d, "BS32", 0, bs32, sizeof bs32));
    }
    const char *name[4] = { "64-bit Barrett", "64-bit Shoup", "32-bit Barrett", "32-bit Shoup" };
    printf("#mode,name,reps,cycles,cycles_per_modmul,check\n");
    for (uint32_t m = 0; m < 4; m++)
    {
        uint64_t best = ~0ULL;
        int ok = 1;
        for (int trial = 0; trial < 5; trial++)
        {
            DPU_FOREACH(set, d)
            {
                DPU_ASSERT(dpu_copy_to(d, "MODE", 0, &m, 4));
                DPU_ASSERT(dpu_copy_to(d, "REPS", 0, &reps, 4));
            }
            DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
            uint64_t cyc;
            DPU_FOREACH(set, d) DPU_ASSERT(dpu_copy_from(d, "CYC", 0, &cyc, 8));
            if (cyc < best)
                best = cyc;
        }
        DPU_FOREACH(set, d)
        {
            if (m < 2)
                DPU_ASSERT(dpu_copy_from(d, "C64", 0, c64, sizeof c64));
            else
                DPU_ASSERT(dpu_copy_from(d, "C32", 0, c32, sizeof c32));
        }
        for (int i = 0; i < N; i++)
        {
            if (m < 2)
                ok &= c64[i] == (uint64_t)((unsigned __int128)a64[i] * b64[i] % q);
            else
                ok &= c32[i] == (uint32_t)((uint64_t)a32[i] * b32[i] % q32);
        }
        printf(
            "%u,%s,%u,%llu,%.1f,%s\n", m, name[m], reps, (unsigned long long)best, (double)best / ((double)N * reps),
            ok ? "PASS" : "FAIL");
    }
    DPU_ASSERT(dpu_free(set));
    for (int i = 0; i < nh; i++)
        dpu_free(held[i]);
    return 0;
}
