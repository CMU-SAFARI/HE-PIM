#include <seal/upmem/support/utils.h>
#include <seal/util/uintarithsmallmod.h>
#include <seal/util/common.h>
#include <cstdio>
#include <vector>
#include <utility> // for std::pair

namespace seal { namespace upmem { namespace upmem_backend {
extern "C"
{
    void start(Timer *timer, int i, int rep)
    {
        if (rep == 0)
        {
            timer->time[i] = 0.0;
        }
        gettimeofday(&timer->startTime[i], NULL);
    }

    void stop(Timer *timer, int i)
    {
        gettimeofday(&timer->stopTime[i], NULL);
        timer->time[i] += (timer->stopTime[i].tv_sec - timer->startTime[i].tv_sec) * 1000000.0 +
                          (timer->stopTime[i].tv_usec - timer->startTime[i].tv_usec);
    }

    void print(Timer *timer, int i, int REP) { printf("Time (ms): %f\t", timer->time[i] / (1000 * REP)); }

#if UPMEM_PRINT
    void read_log(struct dpu_set_t dpu_set, std::set<int> view_logs_of_dpus)
    {
        struct dpu_set_t dpu;
        uint64_t each_dpu = 0;
        printf("Display DPU Logs\n");
        DPU_FOREACH(dpu_set, dpu)
        {
            if (view_logs_of_dpus.size() > 0 && view_logs_of_dpus.find(each_dpu) == view_logs_of_dpus.end())
            {
                each_dpu++;
                continue;
            }
            printf("DPU#%ld:", each_dpu);
            DPU_ASSERT(dpulog_read_for_dpu(dpu.dpu, stdout));
            each_dpu++;
            printf("%ld: \n", each_dpu);
        }
    }
#endif
}

bool is_valid_rc(uint32_t N, uint32_t R, uint32_t C)
{
    // Map of allowed (R, C) for each N
    const std::vector<std::pair<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>>> valid_layouts = {
        { 4096, { { 16, 256 }, { 32, 128 }, { 64, 64 }, { 128, 32 }, { 256, 16 } } },
        { 8192, { { 32, 256 }, { 64, 128 }, { 128, 64 }, { 256, 32 } } },
        { 16384, { { 64, 256 }, { 128, 128 }, { 256, 64 } } },
        { 32768, { { 128, 256 }, { 256, 128 } } },
        { 65536, { { 256, 256 } } }
    };

    for (const auto &entry : valid_layouts)
    {
        if (entry.first == N)
        {
            for (const auto &rc : entry.second)
            {
                if (rc.first == R && rc.second == C)
                    return true;
            }
            return false; // Found N but no matching (R, C)
        }
    }

    return false; // N not found
}

void replicateAndInterleaveArray(const Modulus *arr, uint64_t N, uint64_t X, uint64_t *replicated)
{
    uint64_t newSize = N * X;
    uint64_t *out = replicated;
    for (uint64_t i = 0; i < N; i++)
    {
        // fill X copies of arr[i] into output
        std::fill_n(out, X / 2, arr[i].value());
        out += X / 2;
    }
    std::copy(replicated, out, out);
}

void replicateArray(const Modulus *arr, uint64_t N, uint64_t X, uint64_t *replicated)
{
    uint64_t newSize = N * X;
    uint64_t *out = replicated;
    for (uint64_t i = 0; i < N; i++)
    {
        // fill X copies of arr[i] into output
        std::fill_n(out, X, arr[i].value());
        out += X;
    }
}

uint64_t find_log(uint64_t num)
{
    uint64_t cnt = 0;
    while (num > 1)
    {
        cnt++;
        num = num >> 1;
    }
    return cnt;
}

uint64_t reverse_int(uint64_t num, uint64_t n)
{
    int i, reversedDecimal = 0, bit;

    // Convert decimal to reversed binary and calculate decimal value of reversed binary in one go
    for (i = 0; i < n; i++)
    {
        bit = (num >> i) & 1; // Get the ith bit from right
        reversedDecimal = (reversedDecimal << 1) | bit; // Append bit to reversedDecimal
    }

    return reversedDecimal;
}

/*Function to reverse the input array*/
void bit_reverse_vector(uint64_t *arr, uint64_t n)
{
    uint64_t *flag_arr = (uint64_t *)calloc(sizeof(uint64_t), n);
    uint64_t len = find_log(n);
    uint64_t i, rev_indx, tmp;

    for (i = 0; i < n; i++)
    {
        rev_indx = reverse_int(i, len);
        if (rev_indx != i && flag_arr[i] != 1)
        {
            tmp = arr[i];
            arr[i] = arr[rev_indx];
            arr[rev_indx] = tmp;
            flag_arr[i] = 1;
            flag_arr[rev_indx] = 1;
        }
    }
}

void extract_qi_and_const_ratios(const Modulus *moduli, uint64_t count, uint64_t *qis, uint64_t *ratios)
{
    for (uint64_t i = 0; i < count; i++)
    {
        qis[i] = moduli[i].value();
        auto const_ratio = moduli[i].const_ratio();
        ratios[3 * i] = const_ratio[0]; // Lower 64 bits
        ratios[3 * i + 1] = const_ratio[1]; // Middle 64 bits
        ratios[3 * i + 2] = const_ratio[2]; // Upper 64 bits
    }
}

std::vector<std::vector<LimbInfo>> map_limbs_to_dpus(size_t L, size_t limbs_per_dpu)
{
    size_t total_limbs = 2 * L;
    size_t num_dpus = (total_limbs + limbs_per_dpu - 1) / limbs_per_dpu; // ceil

    std::vector<std::vector<LimbInfo>> dpu_map(num_dpus);

    for (size_t limb_idx = 0; limb_idx < total_limbs; ++limb_idx)
    {
        size_t modulus_idx = limb_idx % L;
        size_t dpu_idx = limb_idx / limbs_per_dpu;

        dpu_map[dpu_idx].push_back({ limb_idx, modulus_idx });
    }

    return dpu_map;
}
}}} // namespace seal::upmem::upmem_backend
