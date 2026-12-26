#pragma once

#include <sys/time.h>
#include <algorithm> // for std::fill_n
#include "seal/ciphertext.h"
#include "seal/context.h"
#include <set>

extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}

namespace seal { namespace upmem { namespace upmem_backend {
extern "C"
{
    typedef struct Timer
    {
        struct timeval startTime[4];
        struct timeval stopTime[4];
        double time[4];
    } Timer;

    void start(Timer *timer, int i, int rep);
    void stop(Timer *timer, int i);
    void print(Timer *timer, int i, int REP);

#if UPMEM_PRINT
    void read_log(struct dpu_set_t dpu_set, std::set<int> view_logs_of_dpus = {});
#endif
}

bool is_valid_rc(uint32_t N, uint32_t R, uint32_t C);

void replicateAndInterleaveArray(const Modulus *arr, uint64_t N, uint64_t X, uint64_t *replicated = nullptr);

void replicateArray(const Modulus *arr, uint64_t N, uint64_t X, uint64_t *replicated = nullptr);

uint64_t find_log(uint64_t num);

uint64_t reverse_int(uint64_t num, uint64_t n);

void bit_reverse_vector(uint64_t *arr, uint64_t n);

void extract_qi_and_const_ratios(
    const Modulus *moduli, uint64_t count, uint64_t *qis = nullptr, uint64_t *ratios = nullptr);

struct LimbInfo
{
    size_t limb_index; // 0 to 2*L - 1
    size_t modulus_index; // 0 to L - 1
};

std::vector<std::vector<LimbInfo>> map_limbs_to_dpus(size_t L, size_t limbs_per_dpu);
}}} // namespace seal::upmem::upmem_backend

#define divceil(n, m) (((n) - 1) / (m) + 1)
#define roundup(n, m) ((n / m) * m + m)
