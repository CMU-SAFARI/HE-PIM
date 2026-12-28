/* Cost of converting a ciphertext from one data layout to another through the host (Figure 4(b) of the paper).

   A ciphertext has 2 polynomials of L limbs with N coefficients. The layouts are
     LP-1   one whole limb per DPU               (L DPUs)
     LC-k   every limb split into k slices       (L x k DPUs)
     CS-k   one coefficient slice of all limbs   (k DPUs)
   A conversion pulls the ciphertext from the DPUs of the first layout, reorders it on the host, and pushes it to the
   DPUs of the second layout. The first run is checked by reading the data back.

   Usage: seal_layout_convert <N> <limbs> [reps]     (L = limbs - 1)
   CSV on stdout: convert,N,L,from,to,from_dpus,to_dpus,pull_ms,reorder_ms,push_ms,total_ms,bytes,ok */
#include "seal/upmem/host/lc_layout.h"
extern "C"
{
#include <dpu.h>
}
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace std;
namespace lc = seal::upmem::upmem_backend::lc;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(vector<double> v)
{
    sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* rows limb slices of M coefficients on each DPU */
struct Layout
{
    string name;
    uint32_t dpus, rows;
    size_t M;
    bool by_limb; /* LP and LC: consecutive DPUs hold the slices of one limb */

    /* position in the polynomial of row r of DPU d */
    size_t offset(uint32_t d, uint32_t r, size_t N) const
    {
        return by_limb ? (size_t)d * M : (size_t)r * N + (size_t)d * M;
    }
};

typedef vector<vector<uint64_t>> Buffers; /* one per DPU: polynomial 0, then polynomial 1 */

static void pack(const Layout &y, const vector<uint64_t> *X, size_t N, Buffers &b)
{
    b.resize(y.dpus);
#pragma omp parallel for
    for (uint32_t d = 0; d < y.dpus; d++)
    {
        b[d].resize(2 * y.rows * y.M);
        for (int p = 0; p < 2; p++)
            for (uint32_t r = 0; r < y.rows; r++)
                memcpy(&b[d][(p * y.rows + r) * y.M], &X[p][y.offset(d, r, N)], y.M * 8);
    }
}

static void unpack(const Layout &y, const Buffers &b, size_t N, vector<uint64_t> *X)
{
#pragma omp parallel for
    for (uint32_t d = 0; d < y.dpus; d++)
        for (int p = 0; p < 2; p++)
            for (uint32_t r = 0; r < y.rows; r++)
                memcpy(&X[p][y.offset(d, r, N)], &b[d][(p * y.rows + r) * y.M], y.M * 8);
}

/* copies both polynomials between the buffers and the MRAM of the DPUs, one polynomial per transfer */
static void copy(dpu_set_t set, dpu_xfer_t direction, const Layout &y, Buffers &b)
{
    const size_t words = y.rows * y.M;
    for (int p = 0; p < 2; p++)
    {
        dpu_set_t dpu;
        uint32_t d;
        DPU_FOREACH(set, dpu, d) DPU_ASSERT(dpu_prepare_xfer(dpu, b[d].data() + p * words));
        DPU_ASSERT(
            dpu_push_xfer(set, direction, DPU_MRAM_HEAP_POINTER_NAME, p * words * 8, words * 8, DPU_XFER_DEFAULT));
    }
}

static dpu_set_t allocate(uint32_t dpus)
{
    dpu_set_t set;
    DPU_ASSERT(dpu_alloc(dpus, NULL, &set));
    DPU_ASSERT(dpu_load(set, UPMEM_BINARY_DIR "/upmem_ew_tile", NULL)); /* any kernel: it defines the MRAM heap */
    return set;
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        fprintf(stderr, "usage: %s <N> <limbs> [reps]\n", argv[0]);
        return 1;
    }
    const size_t N = strtoul(argv[1], 0, 0), L = strtoul(argv[2], 0, 0) - 1;
    const int reps = argc > 3 ? max(1, atoi(argv[3])) : 3;
    lc::hold_bad_ranks();
    uint32_t available = 0;
    {
        dpu_set_t all;
        DPU_ASSERT(dpu_alloc(DPU_ALLOCATE_ALL, NULL, &all));
        DPU_ASSERT(dpu_get_nr_dpus(all, &available));
        DPU_ASSERT(dpu_free(all));
    }

    vector<Layout> layouts;
    auto add = [&](const Layout &y) {
        if (y.dpus <= available)
            layouts.push_back(y);
    };
    add({ "LP-1", (uint32_t)L, 1, N, true });
    for (uint32_t k = 2; k <= 64; k *= 2)
        add({ "LC-" + to_string(k), (uint32_t)L * k, 1, N / k, true });
    for (uint32_t k = 4; k <= 1024; k *= 4)
        add({ "CS-" + to_string(k), k, (uint32_t)L, N / k, false });

    vector<uint64_t> X[2], Y[2];
    mt19937_64 g(41);
    for (int p = 0; p < 2; p++)
    {
        X[p].resize(L * N);
        Y[p].resize(L * N);
        for (auto &x : X[p])
            x = g() >> 4;
    }

    int failures = 0;
    printf("#convert,N,L,from,to,from_dpus,to_dpus,pull_ms,reorder_ms,push_ms,total_ms,bytes,ok\n");
    for (const Layout &from : layouts)
        for (const Layout &to : layouts)
        {
            if (from.name == to.name)
                continue;
            Buffers a, b;
            vector<double> pull, reorder, push;
            bool ok = true;
            for (int rep = 0; rep < reps; rep++)
            {
                pack(from, X, N, a);
                dpu_set_t set = allocate(from.dpus);
                copy(set, DPU_XFER_TO_DPU, from, a);
                for (auto &v : a)
                    fill(v.begin(), v.end(), 0);
                pack(to, Y, N, b); /* touch the buffers before the timed part */
                const double t0 = now_ms();
                copy(set, DPU_XFER_FROM_DPU, from, a);
                const double t1 = now_ms();
                unpack(from, a, N, Y);
                pack(to, Y, N, b);
                const double t2 = now_ms();
                DPU_ASSERT(dpu_free(set));
                set = allocate(to.dpus);
                const double t3 = now_ms();
                copy(set, DPU_XFER_TO_DPU, to, b);
                push.push_back(now_ms() - t3);
                pull.push_back(t1 - t0);
                reorder.push_back(t2 - t1);
                if (rep == 0)
                {
                    for (auto &v : b)
                        fill(v.begin(), v.end(), 0);
                    copy(set, DPU_XFER_FROM_DPU, to, b);
                    unpack(to, b, N, Y);
                    ok = Y[0] == X[0] && Y[1] == X[1];
                }
                DPU_ASSERT(dpu_free(set));
            }
            failures += !ok;
            const double tp = median(pull), tr = median(reorder), tq = median(push);
            printf(
                "convert,%zu,%zu,%s,%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%zu,%s\n", N, L, from.name.c_str(), to.name.c_str(),
                from.dpus, to.dpus, tp, tr, tq, tp + tr + tq, 2 * L * N * 8, ok ? "PASS" : "FAIL");
            fflush(stdout);
        }
    return failures ? 1 : 0;
}
