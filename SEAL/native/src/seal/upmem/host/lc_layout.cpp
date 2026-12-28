/* Split-limb data layout (LC-k) for the UPMEM backend; see lc_layout.h.

   DPU d of the set handles limb group g = d / k and slice s = d % k, so the k
   slices of one limb sit on consecutive DPUs (one rank for k = 64).

   MRAM heap map of every DPU:
     [ 0,  8 MB)  work area, rewritten by every kernel launch
     [ 8, 16 MB)  NTT twiddle tables, resident, tagged by modulus assignment
     [16, 63 MB)  key-switching keys and their Shoup factors, resident, one
                  slot per key and round; once full, further keys go through a
                  scratch slot instead of evicting (BSGS uses keys cyclically) */
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/bench.h"
#include "seal/upmem/support/auto_slice_context.h"
#include "seal/upmem/support/bconv_partial_context.h"
#include "seal/upmem/support/ew_tile_context.h"
#include "seal/upmem/support/ksmul_tile_context.h"
#include "seal/upmem/support/ntt_batch_context.h"
#include "seal/util/numth.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/uintarithsmallmod.h"
extern "C"
{
#include <dpu.h>
}
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>

using namespace seal::util;

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            namespace lc
            {

                static const std::string BIN = std::string(UPMEM_BINARY_DIR) + "/";
                static const uint64_t WORK_CAP = 8ull << 20;
                static const uint64_t TAB = 8ull << 20, TAB_CAP = 8ull << 20;
                static const uint64_t KEYS = 16ull << 20, KEYS_END = 63ull << 20;

                static Stats g_stats;

                Stats &stats()
                {
                    return g_stats;
                }

                /* copy categories (Stats::cat_*) */
                static int g_cat = CAT_STAGE, g_incat = CAT_STAGE;
                static uint64_t g_op_launches = 1; /* launches since op_start(); nonzero outside an operation */

                CatScope::CatScope(int c) : prev(g_cat)
                {
                    g_cat = c;
                }

                CatScope::~CatScope()
                {
                    g_cat = prev;
                }

                InCatScope::InCatScope(int c) : prev(g_incat)
                {
                    g_incat = c;
                }

                InCatScope::~InCatScope()
                {
                    g_incat = prev;
                }

                void op_start()
                {
                    g_op_launches = 0;
                }

                static std::vector<uint64_t> g_scratch[SCR_N];

                uint64_t *scratch(int id, size_t words)
                {
                    if (g_scratch[id].size() < words)
                        g_scratch[id].resize(words);
                    return g_scratch[id].data();
                }

                static bool env_on(const char *name)
                {
                    const char *e = std::getenv(name);
                    return e && *e && std::string(e) != "0";
                }

                bool use_shoup()
                {
                    return !env_on("HEPIM_NO_SHOUP");
                }

                bool use_hoist()
                {
                    return !env_on("HEPIM_NO_HOIST");
                }

                bool use_defer()
                {
                    return !env_on("HEPIM_NO_DEFER");
                }

                bool automorph_on_dpus()
                {
                    return env_on("HEPIM_AUTO_DPU");
                }

                static uint32_t ilog2(uint64_t x)
                {
                    uint32_t r = 0;
                    while ((1ull << r) < x)
                        r++;
                    return r;
                }

                /* DPU ranks */

                static bool g_held = false;
                static std::vector<dpu_set_t> g_held_sets;
                static uint32_t g_max_dpus = 0;

                void hold_bad_ranks()
                {
                    if (g_held)
                        return;
                    g_held = true;
                    const char *e = std::getenv("HEPIM_BAD_RANKS");
                    std::string bad = e ? e : "";
                    size_t pos = 0;
                    while (!bad.empty() && pos != std::string::npos)
                    {
                        size_t nx = bad.find(',', pos);
                        std::string r = bad.substr(pos, nx == std::string::npos ? std::string::npos : nx - pos);
                        pos = (nx == std::string::npos) ? nx : nx + 1;
                        if (r.empty())
                            continue;
                        dpu_set_t s;
                        /* no reset on allocation: a faulty rank can fail its reset, so it could not be held otherwise
                         */
                        if (dpu_alloc_ranks(
                                1, ("rankPath=/dev/dpu_rank" + r + ",disableResetOnAlloc=true").c_str(), &s) == DPU_OK)
                            g_held_sets.push_back(s);
                        else
                            fprintf(
                                stderr, "HEPIM_BAD_RANKS: rank %s is not available, so it is not held\n", r.c_str());
                    }
                }

                static uint32_t max_dpus()
                {
                    if (!g_max_dpus)
                    {
                        hold_bad_ranks();
                        dpu_set_t all;
                        uint32_t n = 0;
                        if (dpu_alloc(DPU_ALLOCATE_ALL, NULL, &all) == DPU_OK)
                        {
                            dpu_get_nr_dpus(all, &n);
                            dpu_free(all);
                        }
                        if (!n)
                            throw std::runtime_error("lc: no DPUs available");
                        g_max_dpus = n;
                    }
                    return g_max_dpus;
                }

                static bool pool_fits(uint32_t k, size_t hint);

                uint32_t slices(size_t N, size_t hint)
                {
                    if (N < 4096 || N > 65536 || (N & (N - 1)))
                        return 0; /* ntt_batch rows are 64..256 long */
                    const uint32_t logN = ilog2(N), R = 1u << (logN / 2), C = (uint32_t)(N / R);
                    uint32_t kmax = std::min(R, C);
                    while (kmax > 1 && N / kmax < 64)
                        kmax >>= 1;
                    if (const char *e = std::getenv("HEPIM_LC_K"))
                    {
                        uint32_t v = (uint32_t)std::atoi(e);
                        if (v && !(v & (v - 1)) && v <= kmax)
                            return v;
                    }
                    if (!hint)
                        return std::min<uint32_t>(64, kmax);
                    /* measured: more slices per limb is faster as long as the limbs fit the DPUs
                       at once (Conv at 5 limbs: 23.3 s at k = 64, 10.7 s at k = 256) */
                    const uint32_t cur = pool_slices();
                    if (cur && cur <= kmax && pool_fits(cur, hint))
                        return cur;
                    uint32_t k = kmax;
                    const uint64_t D = max_dpus();
                    while (k > 1 && (uint64_t)hint * k > D)
                        k >>= 1;
                    return k;
                }

                void prepare(size_t N)
                {
                    hold_bad_ranks();
                    if (!slices(N))
                        throw std::invalid_argument("the UPMEM backend supports N = 4096 to 65536");
                }

                size_t groups_hint(const SEALContext &context)
                {
                    return context.key_context_data()->parms().coeff_modulus().size();
                }

                /* The DPU set */

                struct Pool
                {
                    bool have = false;
                    dpu_set_t set{};
                    uint32_t n = 0, k = 0, G = 0;
                    uint64_t epoch = 0;
                    std::string loaded;

                    struct TabSet
                    {
                        std::vector<const void *> tag;
                        uint64_t base;
                    };

                    std::vector<TabSet> tab_sets; /* resident twiddle-table sets, one per modulus assignment */
                    uint64_t tab_epoch = ~0ull, tab_set_bytes = 0;

                    struct Slot
                    {
                        uint64_t id, off;
                    };

                    std::vector<Slot> keys;
                    uint64_t key_top = KEYS;
                    uint64_t key_scratch = 0; /* offset of the scratch key slot */
                    std::vector<uint64_t> zero, trash, bufA, bufB;
                };

                static Pool P;

                uint32_t pool_dpus()
                {
                    return P.have ? P.n : 0;
                }

                uint32_t pool_slices()
                {
                    return P.have ? P.k : 0;
                }

                static bool pool_fits(uint32_t k, size_t hint)
                {
                    return (uint64_t)hint * k <= max_dpus();
                }

                static void ensure(uint32_t k, size_t want)
                {
                    const uint32_t maxG = max_dpus() / k;
                    if (!maxG)
                        throw std::runtime_error("lc: fewer DPUs than slices per limb");
                    uint32_t G = (uint32_t)std::min<size_t>(std::max<size_t>(want, 1), maxG);
                    if (P.have && P.k == k && P.G >= G)
                        return;
                    if (P.have)
                    {
                        dpu_free(P.set);
                        P.have = false;
                    }
                    double t0 = bench_now();
                    DPU_ASSERT(dpu_alloc(G * k, NULL, &P.set));
                    uint32_t n = 0;
                    DPU_ASSERT(dpu_get_nr_dpus(P.set, &n));
                    P.have = true;
                    P.n = n;
                    P.k = k;
                    P.G = n / k;
                    P.epoch++;
                    P.loaded.clear();
                    P.tab_sets.clear();
                    P.keys.clear();
                    P.key_top = KEYS;
                    g_stats.alloc_ms += bench_now() - t0;
                }

                void release()
                {
                    if (P.have)
                        dpu_free(P.set);
                    P.have = false;
                    P.epoch++;
                }

                static void use(const char *name)
                {
                    static const char *sfx = std::getenv("HEPIM_BIN_SUFFIX");
                    std::string b = BIN + name + (sfx ? sfx : "");
                    /* a stand-in variant that does not exist for this kernel (e.g. the
                       automorphism has no modular multiplication) falls back to the kernel */
                    if (sfx && access(b.c_str(), R_OK) != 0)
                        b = BIN + name;
                    if (P.loaded == b)
                        return;
                    double t0 = bench_now();
                    DPU_ASSERT(dpu_load(P.set, b.c_str(), NULL));
                    P.loaded = b;
                    g_stats.load_ms += bench_now() - t0;
                    g_stats.loads++;
                }

                static void charge(dpu_xfer_t dir, int cat, double ms, uint64_t bytes)
                {
                    int c = cat >= 0 ? cat : g_cat;
                    if (dir == DPU_XFER_TO_DPU && g_op_launches == 0 && c != CAT_KEY && c != CAT_TABLE)
                        c = CAT_INIT;
                    g_stats.cat_ms[c] += ms;
                    g_stats.cat_bytes[c] += bytes;
                    g_stats.cat_copies[c]++;
                }

                static void xfer(
                    dpu_xfer_t dir, const std::vector<const void *> &p, uint64_t off, uint64_t bytes,
                    const char *sym = DPU_MRAM_HEAP_POINTER_NAME, int cat = -1)
                {
                    double t0 = bench_now();
                    dpu_set_t d;
                    uint32_t i;
                    DPU_FOREACH(P.set, d, i) DPU_ASSERT(dpu_prepare_xfer(d, const_cast<void *>(p[i])));
                    DPU_ASSERT(dpu_push_xfer(P.set, dir, sym, off, bytes, DPU_XFER_DEFAULT));
                    double t = bench_now() - t0;
                    g_stats.xfer_ms += t;
                    g_stats.xfer_bytes += bytes * (uint64_t)p.size();
                    g_xfer_ms += t;
                    charge(dir, cat, t, bytes * (uint64_t)p.size());
                }

                static void push(
                    const std::vector<const void *> &p, uint64_t off, uint64_t bytes,
                    const char *sym = DPU_MRAM_HEAP_POINTER_NAME, int cat = -1)
                {
                    xfer(DPU_XFER_TO_DPU, p, off, bytes, sym, cat);
                }

                static void pull(const std::vector<const void *> &p, uint64_t off, uint64_t bytes, int cat = -1)
                {
                    xfer(DPU_XFER_FROM_DPU, p, off, bytes, DPU_MRAM_HEAP_POINTER_NAME, cat);
                }

                static void bcast(const char *sym, uint64_t off, const void *p, uint64_t bytes)
                {
                    double t0 = bench_now();
                    DPU_ASSERT(dpu_broadcast_to(P.set, sym, off, p, bytes, DPU_XFER_DEFAULT));
                    double t = bench_now() - t0;
                    g_stats.xfer_ms += t;
                    g_xfer_ms += t;
                    charge(DPU_XFER_TO_DPU, -1, t, bytes * (uint64_t)P.n);
                }

                static std::map<std::string, std::pair<double, uint64_t>> g_ktime;

                const std::map<std::string, std::pair<double, uint64_t>> &kernel_times()
                {
                    return g_ktime;
                }

                static void launch()
                {
                    double t0 = bench_now();
                    DPU_ASSERT(dpu_launch(P.set, DPU_SYNCHRONOUS));
                    double t = bench_now() - t0;
                    {
                        auto &kt = g_ktime[P.loaded.substr(P.loaded.rfind('/') + 1)];
                        kt.first += t;
                        kt.second++;
                    }
                    static const bool count_cyc = std::getenv("HEPIM_COUNT_CYCLES") != nullptr;
                    if (count_cyc && P.loaded.find("upmem_empty") == std::string::npos)
                    {
                        /* kernel body cycles of every DPU, one parallel transfer */
                        const double r0 = bench_now();
                        static std::vector<uint64_t> cyc;
                        cyc.assign(P.n, 0);
                        dpu_set_t d;
                        uint32_t i;
                        DPU_FOREACH(P.set, d, i) DPU_ASSERT(dpu_prepare_xfer(d, &cyc[i]));
                        DPU_ASSERT(dpu_push_xfer(
                            P.set, DPU_XFER_FROM_DPU, "HEPIM_CYC", 0, sizeof(uint64_t), DPU_XFER_DEFAULT));
                        uint64_t mx = 0;
                        double sum = 0;
                        for (uint64_t c : cyc)
                        {
                            mx = std::max(mx, c);
                            sum += (double)c;
                        }
                        g_stats.body_ms += (double)mx / 350e3;
                        g_stats.body_mean_ms += sum / P.n / 350e3;
                        g_stats.cyc_read_ms += bench_now() - r0;
                    }
                    g_stats.dpu_ms += t;
                    g_dpu_ms += t;
                    g_stats.launches++;
                    g_op_launches++;
                    static const bool count_ops = std::getenv("HEPIM_COUNT_OPS") != nullptr;
                    if (count_ops && P.loaded.size() > 4 && P.loaded.compare(P.loaded.size() - 4, 4, "_cnt") == 0)
                    {
                        /* the _cnt kernels count per tasklet and never clear: read, then zero */
                        uint64_t m[NR_TASKLETS], a[NR_TASKLETS];
                        static const std::vector<uint64_t> zero(NR_TASKLETS, 0);
                        dpu_set_t d;
                        uint32_t i;
                        DPU_FOREACH(P.set, d, i)
                        {
                            if (dpu_copy_from(d, "HEPIM_MULCNT", 0, m, sizeof(m)) != DPU_OK ||
                                dpu_copy_from(d, "HEPIM_ADDCNT", 0, a, sizeof(a)) != DPU_OK)
                                break;
                            uint64_t sm = 0, sa = 0;
                            for (uint32_t k = 0; k < NR_TASKLETS; k++)
                            {
                                sm += m[k];
                                sa += a[k];
                            }
                            g_stats.mul_ops += sm;
                            g_stats.add_ops += sa;
                            g_stats.mul_ops_max = std::max(g_stats.mul_ops_max, sm);
                            g_stats.add_ops_max = std::max(g_stats.add_ops_max, sa);
                        }
                        dpu_broadcast_to(P.set, "HEPIM_MULCNT", 0, zero.data(), sizeof(m), DPU_XFER_DEFAULT);
                        dpu_broadcast_to(P.set, "HEPIM_ADDCNT", 0, zero.data(), sizeof(a), DPU_XFER_DEFAULT);
                    }
                    if (P.loaded.find("_prof") != std::string::npos)
                    {
                        /* profiling kernels: DPU-wide instruction or cycle counter of DPU 0 */
                        uint64_t v = 0;
                        dpu_set_t d0;
                        DPU_FOREACH(P.set, d0)
                        {
                            dpu_copy_from(d0, "NTB_PERF", 0, &v, sizeof(v));
                            break;
                        }
                        uint64_t ph[8] = {};
                        DPU_FOREACH(P.set, d0)
                        {
                            dpu_copy_from(d0, "NTB_PH", 0, ph, sizeof(ph));
                            break;
                        }
                        fprintf(
                            stderr, "[perf] %s %llu %.3f ph %llu %llu %llu %llu %llu %llu %llu %llu\n",
                            P.loaded.c_str(), (unsigned long long)v, t, (unsigned long long)ph[0],
                            (unsigned long long)ph[1], (unsigned long long)ph[2], (unsigned long long)ph[3],
                            (unsigned long long)ph[4], (unsigned long long)ph[5], (unsigned long long)ph[6],
                            (unsigned long long)ph[7]);
                    }
                    static const bool count = std::getenv("HEPIM_COUNT_MRAM") != nullptr;
                    if (count)
                    {
                        const char *sym = P.loaded.find("ntt_batch") != std::string::npos       ? "NTB_MRAM_BYTES"
                                          : P.loaded.find("ew_tile") != std::string::npos       ? "EW_MRAM_BYTES"
                                          : P.loaded.find("ksmul_tile") != std::string::npos    ? "KST_MRAM_BYTES"
                                          : P.loaded.find("bconv_partial") != std::string::npos ? "BCP_MRAM_BYTES"
                                          : P.loaded.find("auto_slice") != std::string::npos    ? "AUTOS_MRAM_BYTES"
                                                                                                : nullptr;
                        if (sym)
                        {
                            uint64_t c[NR_TASKLETS];
                            dpu_set_t d;
                            uint32_t i;
                            DPU_FOREACH(P.set, d, i)
                            {
                                dpu_error_t e = dpu_copy_from(d, sym, 0, c, sizeof(c));
                                if (e != DPU_OK)
                                {
                                    static int warned = 0;
                                    if (!warned++)
                                        fprintf(
                                            stderr, "[mram] cannot read %s from %s (err %d)\n", sym, P.loaded.c_str(),
                                            (int)e);
                                    break;
                                }
                                for (uint32_t k = 0; k < NR_TASKLETS; k++)
                                    g_mram_bytes += c[k];
                            }
                        }
                    }
                }

                double launch_overhead_ms(int reps, double *p10, double *p90)
                {
                    if (!P.have || reps <= 0)
                        return 0;
                    use("upmem_empty");
                    std::vector<double> t(reps);
                    for (int r = 0; r < reps; r++)
                    {
                        double t0 = bench_now();
                        DPU_ASSERT(dpu_launch(P.set, DPU_SYNCHRONOUS));
                        t[r] = bench_now() - t0;
                    }
                    std::sort(t.begin(), t.end());
                    if (p10)
                        *p10 = t[reps / 10];
                    if (p90)
                        *p90 = t[std::min(reps - 1, reps * 9 / 10)];
                    return t[reps / 2];
                }

                /* zero source of `words` words, and a private sink of `words` words per DPU */
                static const uint64_t *zeros(size_t words)
                {
                    if (P.zero.size() < words)
                        P.zero.assign(words, 0);
                    return P.zero.data();
                }

                static uint64_t *sink(uint32_t d, size_t words)
                {
                    if (P.trash.size() < (size_t)P.n * words)
                        P.trash.resize((size_t)P.n * words);
                    return P.trash.data() + (size_t)d * words;
                }

                /* NTT */

                /* Four-step negacyclic NTT with N = R*C. Coefficient x[C*r + c]; evaluation
                   X[kr + R*kc] = x(psi^(2k+1)); SEAL stores X[k] at position bitrev(k). */
                struct NT
                {
                    std::vector<uint64_t> twA, twB, twAi, twBi, WR, WC, WRi, WCi;
                    std::vector<uint64_t> sA, sB, sAi, sBi, sWR, sWC, sWRi, sWCi; /* Shoup factors */
                    uint64_t q;
                    std::array<uint64_t, 3> cr;
                };

                static std::map<std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>, std::unique_ptr<NT>> g_nt;
                static std::map<size_t, std::vector<uint32_t>> g_bitrev;

                static uint64_t invm(uint64_t a, const Modulus &q)
                {
                    uint64_t r;
                    if (!try_invert_uint_mod(a % q.value(), q, r))
                        throw std::runtime_error("lc: no inverse");
                    return r;
                }

                static void build_nt(const Modulus &q, uint64_t psi, uint32_t R, uint32_t C, NT &t)
                {
                    const uint64_t N = (uint64_t)R * C;
                    const uint64_t om = multiply_uint_mod(psi, psi, q), psii = invm(psi, q), omi = invm(om, q);
                    const uint64_t invR = invm(R, q), invC = invm(C, q);
                    std::vector<uint64_t> pp(N), pi(N), op(N), oi(N);
                    pp[0] = pi[0] = op[0] = oi[0] = 1;
                    for (uint64_t n = 1; n < N; n++)
                    {
                        pp[n] = multiply_uint_mod(pp[n - 1], psi, q);
                        pi[n] = multiply_uint_mod(pi[n - 1], psii, q);
                        op[n] = multiply_uint_mod(op[n - 1], om, q);
                        oi[n] = multiply_uint_mod(oi[n - 1], omi, q);
                    }
                    t.twA.resize(N);
                    t.twAi.resize(N);
                    t.twB.resize(N);
                    t.twBi.resize(N);
                    for (uint32_t c = 0; c < C; c++)
                        for (uint32_t r = 0; r < R; r++)
                        {
                            t.twA[(size_t)c * R + r] = pp[(uint64_t)C * r + c];
                            t.twAi[(size_t)c * R + r] = multiply_uint_mod(pi[(uint64_t)C * r + c], invR, q);
                        }
                    for (uint32_t kr = 0; kr < R; kr++)
                        for (uint32_t c = 0; c < C; c++)
                        {
                            uint64_t e = ((uint64_t)c * kr) % N;
                            t.twB[(size_t)kr * C + c] = op[e];
                            t.twBi[(size_t)kr * C + c] = multiply_uint_mod(oi[e], invC, q);
                        }
                    t.WR.resize(R / 2);
                    t.WRi.resize(R / 2);
                    t.WC.resize(C / 2);
                    t.WCi.resize(C / 2);
                    for (uint32_t j = 0; j < R / 2; j++)
                    {
                        t.WR[j] = op[(uint64_t)C * j];
                        t.WRi[j] = oi[(uint64_t)C * j];
                    }
                    for (uint32_t j = 0; j < C / 2; j++)
                    {
                        t.WC[j] = op[(uint64_t)R * j];
                        t.WCi[j] = oi[(uint64_t)R * j];
                    }
                    t.q = q.value();
                    auto cr = q.const_ratio();
                    t.cr = { cr[0], cr[1], cr[2] };
                    auto sh = [&](const std::vector<uint64_t> &v) {
                        std::vector<uint64_t> o(v.size());
                        for (size_t i = 0; i < v.size(); i++)
                            o[i] = (uint64_t)(((unsigned __int128)v[i] << 64) / t.q);
                        return o;
                    };
                    t.sA = sh(t.twA);
                    t.sB = sh(t.twB);
                    t.sAi = sh(t.twAi);
                    t.sBi = sh(t.twBi);
                    t.sWR = sh(t.WR);
                    t.sWC = sh(t.WC);
                    t.sWRi = sh(t.WRi);
                    t.sWCi = sh(t.WCi);
                }

                static std::vector<const NT *> get_nts(
                    const std::vector<const NTTTables *> &tabs, uint32_t R, uint32_t C)
                {
                    std::vector<std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>> key(tabs.size());
                    std::vector<size_t> missing;
                    for (size_t j = 0; j < tabs.size(); j++)
                    {
                        key[j] = std::make_tuple(tabs[j]->modulus().value(), tabs[j]->get_root(), R, C);
                        if (!g_nt.count(key[j]))
                        {
                            g_nt[key[j]] = nullptr;
                            missing.push_back(j);
                        }
                    }
                    std::vector<std::unique_ptr<NT>> built(missing.size());
#pragma omp parallel for
                    for (size_t m = 0; m < missing.size(); m++)
                    {
                        built[m].reset(new NT);
                        build_nt(tabs[missing[m]]->modulus(), tabs[missing[m]]->get_root(), R, C, *built[m]);
                    }
                    for (size_t m = 0; m < missing.size(); m++)
                        g_nt[key[missing[m]]] = std::move(built[m]);
                    std::vector<const NT *> out(tabs.size());
                    for (size_t j = 0; j < tabs.size(); j++)
                        out[j] = g_nt[key[j]].get();
                    return out;
                }

                static const std::vector<uint32_t> &bitrev_table(size_t N)
                {
                    auto &v = g_bitrev[N];
                    if (v.empty())
                    {
                        const uint32_t logN = ilog2(N);
                        v.resize(N);
                        for (uint32_t i = 0; i < N; i++)
                            v[i] = reverse_bits<uint32_t>(i, logN);
                    }
                    return v;
                }

                void ntt(
                    const std::vector<uint64_t *> &polys, const std::vector<const NTTTables *> &tabs, bool inverse,
                    size_t hint, const std::vector<const uint64_t *> *src)
                {
                    const size_t J = polys.size();
                    if (!J)
                        return;
                    const size_t N = tabs[0]->coeff_count();
                    const uint32_t k = slices(N, hint);
                    if (!k)
                        throw std::invalid_argument("lc::ntt: degree not supported by the split layout");
                    double h0 = bench_now();
                    ensure(k, hint);
                    const uint32_t logN = ilog2(N), R = 1u << (logN / 2), C = (uint32_t)(N / R);
                    const uint32_t ca = C / k, rb = R / k, n = P.n, G = P.G;
                    const size_t E = N / k;
                    const uint64_t Z = 2ull * E * 8;
                    /* polynomials per DPU: two, or one when the batch has no more polynomials than limb
                       groups (e.g. the 24-limb INTT of ModUp, or the 2-polynomial INTT of ModDown), which
                       halves the work of every DPU; the tables keep their two-slot layout */
                    const uint32_t ppd = J <= G ? 1 : 2;
                    const uint64_t ZX = ppd * E * 8;
                    /* one table set: data tables, then (with Shoup) their Shoup factors; several
                       sets stay resident so that alternating bases (e.g. Q and P in ModUp) do not
                       re-send them */
                    const uint64_t W2 = 2 * (uint64_t)(R + C) * 8;
                    const uint64_t basic = 4 * Z + W2 + 64;
                    const bool sh_on = use_shoup() && 2 * basic <= TAB_CAP;
                    const uint64_t set_bytes = ((sh_on ? 2 * basic : basic) + 63) / 64 * 64;
                    if (set_bytes > TAB_CAP || Z > WORK_CAP)
                        throw std::runtime_error("lc::ntt: tables exceed the MRAM map");
                    uint64_t TWA, TWB, TWAi, TWBi, WA, WB, WAi, WBi, OQ, OCR, sTWA, sTWB, sTWAi, sTWBi, sWA, sWB, sWAi,
                        sWBi;
                    auto map_at = [&](uint64_t base) {
                        TWA = base;
                        TWB = base + Z;
                        TWAi = base + 2 * Z;
                        TWBi = base + 3 * Z;
                        WA = base + 4 * Z;
                        WB = WA + (uint64_t)R * 8;
                        WAi = WB + (uint64_t)C * 8;
                        WBi = WAi + (uint64_t)R * 8;
                        OQ = WBi + (uint64_t)C * 8;
                        OCR = OQ + 16;
                        const uint64_t SH = base + basic;
                        sTWA = SH;
                        sTWB = SH + Z;
                        sTWAi = SH + 2 * Z;
                        sTWBi = SH + 3 * Z;
                        sWA = SH + 4 * Z;
                        sWB = sWA + (uint64_t)R * 8;
                        sWAi = sWB + (uint64_t)C * 8;
                        sWBi = sWAi + (uint64_t)R * 8;
                    };
                    const std::vector<const NT *> nts = get_nts(tabs, R, C);
                    const std::vector<uint32_t> &br = bitrev_table(N);
                    /* the kernel's forward row NTT (DIF) leaves each row bit-reversed and its inverse row
                       NTT (DIT) takes bit-reversed rows: the copy loops below read or place rows through
                       brR / brC instead of the kernel permuting them */
                    const std::vector<uint32_t> &brR = bitrev_table(R), &brC = bitrev_table(C);

                    auto one = [&](uint32_t op, uint32_t rows, uint32_t m, uint64_t tw, uint64_t w, uint64_t tws,
                                   uint64_t ws) {
                        ntt_batch_context c{};
                        c.limbs = ppd;
                        c.nsteps = 1 | (sh_on ? (1u << 16) : 0u);
                        c.off_q = OQ;
                        c.off_cr = OCR;
                        ntb_step &s = c.step[0];
                        s.op = op;
                        s.rows = rows;
                        s.m = m;
                        s.logm = ilog2(m);
                        s.off_in = 0;
                        s.off_tw = tw;
                        s.off_w = w;
                        s.off_tws = tws;
                        s.off_ws = ws;
                        return c;
                    };

                    P.bufA.resize((size_t)n * 2 * E);
                    P.bufB.resize((size_t)n * 2 * E);
                    uint64_t *A = P.bufA.data(), *B = P.bufB.data();
                    std::vector<const void *> pa(n), pb(n);
                    for (uint32_t d = 0; d < n; d++)
                    {
                        pa[d] = A + (size_t)d * 2 * E;
                        pb[d] = B + (size_t)d * 2 * E;
                    }
                    g_stats.host_ms += bench_now() - h0;

                    for (size_t r0 = 0; r0 < J; r0 += ppd * (size_t)G)
                    {
                        double t0 = bench_now();
                        auto job = [&](uint32_t d, int pp) -> long {
                            if (pp >= (int)ppd)
                                return -1;
                            size_t j = r0 + ppd * (size_t)(d / k) + pp;
                            return j < J ? (long)j : -1;
                        };
                        /* twiddle tables for this modulus assignment, unless already resident */
                        std::vector<const void *> tag(2 * (size_t)G);
                        for (size_t x = 0; x < tag.size(); x++)
                        {
                            const size_t g = x / 2, pp = x % 2, jj = r0 + ppd * g + pp;
                            tag[x] = nts[(pp < ppd && jj < J) ? jj : r0];
                        }
                        use("upmem_ntt_batch");
                        if (P.tab_epoch != P.epoch || P.tab_set_bytes != set_bytes)
                        {
                            P.tab_sets.clear();
                            P.tab_epoch = P.epoch;
                            P.tab_set_bytes = set_bytes;
                        }
                        long found = -1;
                        for (size_t x = 0; x < P.tab_sets.size(); x++)
                            if (P.tab_sets[x].tag == tag)
                            {
                                found = (long)x;
                                break;
                            }
                        if (found < 0 && (P.tab_sets.size() + 1) * set_bytes > TAB_CAP)
                            P.tab_sets.clear();
                        const uint64_t base = found >= 0 ? P.tab_sets[found].base : TAB + P.tab_sets.size() * set_bytes;
                        map_at(base);
                        const ntt_batch_context fA = one(NTB_ROWS_PRE, ca, R, TWA, WA, sTWA, sWA),
                                                fB = one(NTB_ROWS_PRE, rb, C, TWB, WB, sTWB, sWB);
                        const ntt_batch_context iB = one(NTB_ROWS_POST, rb, C, TWBi, WBi, sTWBi, sWBi),
                                                iA = one(NTB_ROWS_POST, ca, R, TWAi, WAi, sTWAi, sWAi);
                        if (found < 0)
                        {
                            std::vector<uint64_t> ta((size_t)n * 2 * E), tb(ta.size()), tai(ta.size()), tbi(ta.size());
                            std::vector<uint64_t> wa((size_t)n * R), wb((size_t)n * C), wai(wa.size()), wbi(wb.size()),
                                qc((size_t)n * 8);
                            std::vector<uint64_t> sta, stb, stai, stbi, swa, swb, swai, swbi;
                            if (sh_on)
                            {
                                sta.resize(ta.size());
                                stb.resize(ta.size());
                                stai.resize(ta.size());
                                stbi.resize(ta.size());
                                swa.resize(wa.size());
                                swb.resize(wb.size());
                                swai.resize(wa.size());
                                swbi.resize(wb.size());
                            }
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const uint32_t blk = d % k;
                                for (int pp = 0; pp < 2; pp++)
                                {
                                    const NT &t = *(const NT *)tag[2 * (d / k) + pp];
                                    uint64_t *xa = &ta[(size_t)d * 2 * E + pp * E],
                                             *xai = &tai[(size_t)d * 2 * E + pp * E];
                                    uint64_t *xb = &tb[(size_t)d * 2 * E + pp * E],
                                             *xbi = &tbi[(size_t)d * 2 * E + pp * E];
                                    const size_t base = (size_t)d * 2 * E + pp * E;
                                    for (uint32_t cl = 0; cl < ca; cl++)
                                        for (uint32_t r = 0; r < R; r++)
                                        {
                                            size_t src = (size_t)(blk * ca + cl) * R + r;
                                            xa[(size_t)cl * R + r] = t.twA[src];
                                            xai[(size_t)cl * R + r] = t.twAi[src];
                                            if (sh_on)
                                            {
                                                sta[base + (size_t)cl * R + r] = t.sA[src];
                                                stai[base + (size_t)cl * R + r] = t.sAi[src];
                                            }
                                        }
                                    for (uint32_t rl = 0; rl < rb; rl++)
                                        for (uint32_t c = 0; c < C; c++)
                                        {
                                            size_t src = (size_t)(blk * rb + rl) * C + c;
                                            xb[(size_t)rl * C + c] = t.twB[src];
                                            xbi[(size_t)rl * C + c] = t.twBi[src];
                                            if (sh_on)
                                            {
                                                stb[base + (size_t)rl * C + c] = t.sB[src];
                                                stbi[base + (size_t)rl * C + c] = t.sBi[src];
                                            }
                                        }
                                    std::memcpy(&wa[(size_t)d * R + pp * R / 2], t.WR.data(), R / 2 * 8);
                                    std::memcpy(&wai[(size_t)d * R + pp * R / 2], t.WRi.data(), R / 2 * 8);
                                    std::memcpy(&wb[(size_t)d * C + pp * C / 2], t.WC.data(), C / 2 * 8);
                                    std::memcpy(&wbi[(size_t)d * C + pp * C / 2], t.WCi.data(), C / 2 * 8);
                                    if (sh_on)
                                    {
                                        std::memcpy(&swa[(size_t)d * R + pp * R / 2], t.sWR.data(), R / 2 * 8);
                                        std::memcpy(&swai[(size_t)d * R + pp * R / 2], t.sWRi.data(), R / 2 * 8);
                                        std::memcpy(&swb[(size_t)d * C + pp * C / 2], t.sWC.data(), C / 2 * 8);
                                        std::memcpy(&swbi[(size_t)d * C + pp * C / 2], t.sWCi.data(), C / 2 * 8);
                                    }
                                    qc[(size_t)d * 8 + pp] = t.q;
                                    for (int x = 0; x < 3; x++)
                                        qc[(size_t)d * 8 + 2 + 3 * pp + x] = t.cr[x];
                                }
                            }
                            auto ptrs = [&](std::vector<uint64_t> &v, size_t stride) {
                                std::vector<const void *> p(n);
                                for (uint32_t d = 0; d < n; d++)
                                    p[d] = v.data() + (size_t)d * stride;
                                return p;
                            };
                            CatScope cs(CAT_TABLE);
                            push(ptrs(ta, 2 * E), TWA, Z);
                            push(ptrs(tb, 2 * E), TWB, Z);
                            push(ptrs(tai, 2 * E), TWAi, Z);
                            push(ptrs(tbi, 2 * E), TWBi, Z);
                            push(ptrs(wa, R), WA, (uint64_t)R * 8);
                            push(ptrs(wb, C), WB, (uint64_t)C * 8);
                            push(ptrs(wai, R), WAi, (uint64_t)R * 8);
                            push(ptrs(wbi, C), WBi, (uint64_t)C * 8);
                            push(ptrs(qc, 8), OQ, 64);
                            if (sh_on)
                            {
                                push(ptrs(sta, 2 * E), sTWA, Z);
                                push(ptrs(stb, 2 * E), sTWB, Z);
                                push(ptrs(stai, 2 * E), sTWAi, Z);
                                push(ptrs(stbi, 2 * E), sTWBi, Z);
                                push(ptrs(swa, R), sWA, (uint64_t)R * 8);
                                push(ptrs(swb, C), sWB, (uint64_t)C * 8);
                                push(ptrs(swai, R), sWAi, (uint64_t)R * 8);
                                push(ptrs(swbi, C), sWBi, (uint64_t)C * 8);
                            }
                            P.tab_sets.push_back({ tag, base });
                            g_stats.table_pushes++;
                        }
                        double t1 = bench_now();
                        /* all-to-all between the column blocks (phase A) and row blocks (phase B) of every limb */
                        auto a2b = [&]() {
#pragma omp parallel for collapse(2)
                            for (uint32_t g = 0; g < G; g++)
                                for (uint32_t db = 0; db < k; db++)
                                {
                                    uint64_t *o = B + (size_t)(g * k + db) * 2 * E;
                                    for (int pp = 0; pp < (int)ppd; pp++)
                                        for (uint32_t rl = 0; rl < rb; rl++)
                                        {
                                            const uint32_t kr = db * rb + rl;
                                            for (uint32_t c = 0; c < C; c++)
                                                o[pp * E + (size_t)rl * C + c] =
                                                    A[(size_t)(g * k + c / ca) * 2 * E + pp * E + (size_t)(c % ca) * R +
                                                      brR[kr]];
                                        }
                                }
                        };
                        auto b2a = [&]() {
#pragma omp parallel for collapse(2)
                            for (uint32_t g = 0; g < G; g++)
                                for (uint32_t da = 0; da < k; da++)
                                {
                                    uint64_t *o = A + (size_t)(g * k + da) * 2 * E;
                                    for (int pp = 0; pp < (int)ppd; pp++)
                                        for (uint32_t cl = 0; cl < ca; cl++)
                                        {
                                            const uint32_t c = da * ca + cl;
                                            for (uint32_t r = 0; r < R; r++)
                                                o[pp * E + (size_t)cl * R + brR[r]] =
                                                    B[(size_t)(g * k + r / rb) * 2 * E + pp * E + (size_t)(r % rb) * C +
                                                      c];
                                        }
                                }
                        };
                        double th = 0, ti = 0; /* host time of this round, and of its transpose */
                        if (!inverse)
                        {
                            double s0 = bench_now();
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const uint32_t blk = d % k;
                                for (int pp = 0; pp < 2; pp++)
                                {
                                    uint64_t *o = A + (size_t)d * 2 * E + pp * E;
                                    const long j = job(d, pp);
                                    if (j < 0)
                                    {
                                        if (pp < (int)ppd)
                                            std::memset(o, 0, E * 8);
                                        continue;
                                    }
                                    const uint64_t *x = src ? (*src)[j] : polys[j];
                                    for (uint32_t cl = 0; cl < ca; cl++)
                                        for (uint32_t r = 0; r < R; r++)
                                            o[(size_t)cl * R + r] = x[(size_t)C * r + blk * ca + cl];
                                }
                            }
                            th += bench_now() - s0;
                            push(pa, 0, ZX, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                            bcast("NTB_CTX", 0, &fA, sizeof(fA));
                            launch();
                            double x0 = bench_now();
                            pull(pa, 0, ZX, CAT_INTRA);
                            s0 = bench_now();
                            a2b();
                            th += bench_now() - s0;
                            ti += bench_now() - s0;
                            g_stats.rearr_intra_ms += bench_now() - s0;
                            push(pb, 0, ZX, DPU_MRAM_HEAP_POINTER_NAME, CAT_INTRA);
                            g_stats.xchg_ms += bench_now() - x0;
                            g_stats.xchg_bytes += (uint64_t)n * ZX;
                            bcast("NTB_CTX", 0, &fB, sizeof(fB));
                            launch();
                            pull(pb, 0, ZX);
                            s0 = bench_now();
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const uint32_t blk = d % k;
                                for (int pp = 0; pp < 2; pp++)
                                {
                                    const long j = job(d, pp);
                                    if (j < 0)
                                        continue;
                                    const uint64_t *o = B + (size_t)d * 2 * E + pp * E;
                                    uint64_t *X = polys[j];
                                    for (uint32_t rl = 0; rl < rb; rl++)
                                        for (uint32_t kc = 0; kc < C; kc++)
                                            X[br[blk * rb + rl + (size_t)R * kc]] = o[(size_t)rl * C + brC[kc]];
                                }
                            }
                            th += bench_now() - s0;
                        }
                        else
                        {
                            double s0 = bench_now();
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const uint32_t blk = d % k;
                                for (int pp = 0; pp < 2; pp++)
                                {
                                    uint64_t *o = B + (size_t)d * 2 * E + pp * E;
                                    const long j = job(d, pp);
                                    if (j < 0)
                                    {
                                        if (pp < (int)ppd)
                                            std::memset(o, 0, E * 8);
                                        continue;
                                    }
                                    const uint64_t *X = src ? (*src)[j] : polys[j];
                                    for (uint32_t rl = 0; rl < rb; rl++)
                                        for (uint32_t kc = 0; kc < C; kc++)
                                            o[(size_t)rl * C + brC[kc]] = X[br[blk * rb + rl + (size_t)R * kc]];
                                }
                            }
                            th += bench_now() - s0;
                            push(pb, 0, ZX, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                            bcast("NTB_CTX", 0, &iB, sizeof(iB));
                            launch();
                            double x0 = bench_now();
                            pull(pb, 0, ZX, CAT_INTRA);
                            s0 = bench_now();
                            b2a();
                            th += bench_now() - s0;
                            ti += bench_now() - s0;
                            g_stats.rearr_intra_ms += bench_now() - s0;
                            push(pa, 0, ZX, DPU_MRAM_HEAP_POINTER_NAME, CAT_INTRA);
                            g_stats.xchg_ms += bench_now() - x0;
                            g_stats.xchg_bytes += (uint64_t)n * ZX;
                            bcast("NTB_CTX", 0, &iA, sizeof(iA));
                            launch();
                            pull(pa, 0, ZX);
                            s0 = bench_now();
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const uint32_t blk = d % k;
                                for (int pp = 0; pp < 2; pp++)
                                {
                                    const long j = job(d, pp);
                                    if (j < 0)
                                        continue;
                                    const uint64_t *o = A + (size_t)d * 2 * E + pp * E;
                                    uint64_t *x = polys[j];
                                    for (uint32_t cl = 0; cl < ca; cl++)
                                        for (uint32_t r = 0; r < R; r++)
                                            x[(size_t)C * r + blk * ca + cl] = o[(size_t)cl * R + r];
                                }
                            }
                            th += bench_now() - s0;
                        }
                        g_stats.host_ms += (t1 - t0) + th;
                        g_stats.rearr_stage_ms += th - ti;
                    }
                }

                /* Element-wise */

                static inline uint64_t shoup(uint64_t y, uint64_t q);

                /* per-DPU row table: q, Barrett ratio (3), scalar, Shoup factor of the scalar */
                static std::vector<uint64_t> row_tables(const std::vector<Row> &rows, size_t r0)
                {
                    std::vector<uint64_t> tab((size_t)P.n * 6);
                    for (uint32_t d = 0; d < P.n; d++)
                    {
                        size_t r = r0 + d / P.k;
                        const Row &w = rows[r < rows.size() ? r : r0];
                        auto cr = w.q->const_ratio();
                        uint64_t *t = &tab[(size_t)d * 6];
                        t[0] = w.q->value();
                        t[1] = cr[0];
                        t[2] = cr[1];
                        t[3] = cr[2];
                        t[4] = w.s;
                        t[5] = shoup(w.s % w.q->value(), w.q->value());
                    }
                    return tab;
                }

                static const uint64_t *shoup_of(const uint64_t *p, const std::vector<Modulus> &q, size_t L, size_t N);

                void ew(int mode, const std::vector<Row> &rows, size_t N, size_t hint)
                {
                    if (rows.empty())
                        return;
                    const uint32_t k = slices(N, hint);
                    if (!k)
                        throw std::invalid_argument("lc::ew: degree not supported by the split layout");
                    ensure(k, hint);
                    use("upmem_ew_tile");
                    const uint32_t n = P.n, G = P.G;
                    const size_t M = N / k;
                    const uint64_t S = M * 8;
                    ew_tile_context c{};
                    c.mode = mode;
                    c.rows = 1;
                    c.M = (uint32_t)M;
                    c.off_a0 = 0;
                    c.off_a1 = S;
                    c.off_b0 = 2 * S;
                    c.off_b1 = 3 * S;
                    c.off_o0 = 0;
                    c.off_o1 = S;
                    c.off_o2 = 2 * S;
                    c.off_q = 4 * S;
                    c.off_cr = 4 * S + 8;
                    c.off_s = 4 * S + 32;
                    c.off_ss = 4 * S + 40;
                    c.shoup = ((mode == EW_PMUL || mode == EW_SMUL) && use_shoup()) ? 1 : 0;
                    c.off_bs = 3 * S; /* PMUL does not use b1: its slot carries the Shoup factors of b0 */
                    const bool needb0 = mode != EW_SMUL && mode != EW_NEG,
                               needb1 = mode == EW_ADD || mode == EW_SUB || mode == EW_CMUL3;
                    const uint64_t *z = zeros(M);
                    std::vector<const uint64_t *> bs(rows.size(), nullptr);
                    if (mode == EW_PMUL && c.shoup)
                        for (size_t r = 0; r < rows.size(); r++)
                            if (rows[r].b0)
                                bs[r] = shoup_of(rows[r].b0, std::vector<Modulus>{ *rows[r].q }, 1, N);
                    /* HEPIM_EW_BATCH=1: give each DPU up to R rows per launch instead of one,
                       packed into contiguous staging buffers, so a batch of many ciphertexts
                       pays the launch cost once per R rounds. R is bounded by the work region
                       of MRAM and by the 2048-byte limit of one mram_read of the row tables. */
                    const char *eb = getenv("HEPIM_EW_BATCH");
                    uint32_t R = 1;
                    if (eb && atoi(eb) > 0)
                    {
                        const uint64_t need = (rows.size() + G - 1) / G, cap = WORK_CAP / (4 * S + 48);
                        R = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(std::min<uint64_t>(need, cap), 80));
                    }
                    if (R > 1)
                    {
                        const uint64_t RS = R * S, T = 4 * RS;
                        c.rows = R;
                        c.off_a0 = 0;
                        c.off_a1 = RS;
                        c.off_b0 = 2 * RS;
                        c.off_b1 = 3 * RS;
                        c.off_bs = 3 * RS;
                        c.off_o0 = 0;
                        c.off_o1 = RS;
                        c.off_o2 = 2 * RS;
                        c.off_q = T;
                        c.off_cr = T + 8 * R;
                        c.off_s = T + 32 * R;
                        c.off_ss = T + 40 * R;
                        const size_t W = (size_t)R * M;
                        std::vector<uint64_t> s0((size_t)n * W), s1((size_t)n * W), s2((size_t)n * W),
                            s3((size_t)n * W), tb((size_t)n * R * 6);
                        auto slot = [&](std::vector<uint64_t> &v, uint32_t d, uint32_t j) {
                            return v.data() + (size_t)d * W + (size_t)j * M;
                        };
                        auto dptr = [&](std::vector<uint64_t> &v, size_t per) {
                            std::vector<const void *> p(n);
                            for (uint32_t d = 0; d < n; d++)
                                p[d] = v.data() + (size_t)d * per;
                            return p;
                        };
                        const bool b1slot = needb1 || (mode == EW_PMUL && c.shoup);
                        for (size_t base = 0; base < rows.size(); base += (size_t)G * R)
                        {
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const size_t g = d / k, off = (size_t)(d % k) * M;
                                uint64_t *t = tb.data() + (size_t)d * R * 6;
                                for (uint32_t j = 0; j < R; j++)
                                {
                                    const size_t r = base + g + (size_t)G * j;
                                    const Row *w = r < rows.size() ? &rows[r] : nullptr;
                                    const Row &wt = w ? *w : rows[base];
                                    const uint64_t *src0 = (w && w->a0) ? w->a0 + off : z,
                                                   *src1 = (w && w->a1) ? w->a1 + off : z;
                                    std::memcpy(slot(s0, d, j), src0, S);
                                    std::memcpy(slot(s1, d, j), src1, S);
                                    if (needb0)
                                        std::memcpy(slot(s2, d, j), (w && w->b0) ? w->b0 + off : z, S);
                                    if (b1slot)
                                    {
                                        const uint64_t *src3 = (mode == EW_PMUL && c.shoup)
                                                                   ? ((w && bs[r]) ? bs[r] + off : z)
                                                                   : ((w && w->b1) ? w->b1 + off : z);
                                        std::memcpy(slot(s3, d, j), src3, S);
                                    }
                                    auto cr = wt.q->const_ratio();
                                    t[j] = wt.q->value();
                                    t[R + 3 * j] = cr[0];
                                    t[R + 3 * j + 1] = cr[1];
                                    t[R + 3 * j + 2] = cr[2];
                                    t[4 * R + j] = wt.s;
                                    t[5 * R + j] = shoup(wt.s % wt.q->value(), wt.q->value());
                                }
                            }
                            push(dptr(tb, (size_t)R * 6), T, 48 * R);
                            push(dptr(s0, W), 0, RS, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                            push(dptr(s1, W), RS, RS, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                            if (needb0)
                                push(dptr(s2, W), 2 * RS, RS);
                            if (b1slot)
                                push(dptr(s3, W), 3 * RS, RS);
                            bcast("EW_CTX", 0, &c, sizeof(c));
                            launch();
                            pull(dptr(s0, W), 0, RS);
                            pull(dptr(s1, W), RS, RS);
                            if (mode == EW_CMUL3)
                                pull(dptr(s2, W), 2 * RS, RS);
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const size_t g = d / k, off = (size_t)(d % k) * M;
                                for (uint32_t j = 0; j < R; j++)
                                {
                                    const size_t r = base + g + (size_t)G * j;
                                    if (r >= rows.size())
                                        continue;
                                    const Row &w = rows[r];
                                    if (w.a0)
                                        std::memcpy((w.d0 ? w.d0 : w.a0) + off, slot(s0, d, j), S);
                                    if (w.a1)
                                        std::memcpy((w.d1 ? w.d1 : w.a1) + off, slot(s1, d, j), S);
                                    if (mode == EW_CMUL3 && w.o2)
                                        std::memcpy(w.o2 + off, slot(s2, d, j), S);
                                }
                            }
                        }
                        return;
                    }
                    for (size_t r0 = 0; r0 < rows.size(); r0 += G)
                    {
                        std::vector<const void *> a0(n), a1(n), b0(n), b1(n), o0(n), o1(n), o2(n);
                        for (uint32_t d = 0; d < n; d++)
                        {
                            const size_t r = r0 + d / k, off = (size_t)(d % k) * M;
                            const Row *w = r < rows.size() ? &rows[r] : nullptr;
                            a0[d] = (w && w->a0) ? (const void *)(w->a0 + off) : z;
                            a1[d] = (w && w->a1) ? (const void *)(w->a1 + off) : z;
                            b0[d] = (w && w->b0) ? (const void *)(w->b0 + off) : z;
                            b1[d] = (w && w->b1) ? (const void *)(w->b1 + off) : z;
                            if (mode == EW_PMUL && c.shoup)
                                b1[d] = (w && bs[r]) ? (const void *)(bs[r] + off) : z;
                            o0[d] = (w && w->a0) ? (const void *)((w->d0 ? w->d0 : w->a0) + off) : sink(d, M);
                            o1[d] = (w && w->a1) ? (const void *)((w->d1 ? w->d1 : w->a1) + off) : sink(d, M);
                            o2[d] = (w && w->o2) ? (const void *)(w->o2 + off) : sink(d, M);
                        }
                        std::vector<uint64_t> tab = row_tables(rows, r0);
                        std::vector<const void *> pt(n);
                        for (uint32_t d = 0; d < n; d++)
                            pt[d] = &tab[(size_t)d * 6];
                        push(pt, 4 * S, 48);
                        push(a0, 0, S, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                        push(a1, S, S, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                        if (needb0)
                            push(b0, 2 * S, S);
                        if (needb1 || (mode == EW_PMUL && c.shoup))
                            push(b1, 3 * S, S);
                        bcast("EW_CTX", 0, &c, sizeof(c));
                        launch();
                        pull(o0, 0, S);
                        pull(o1, S, S);
                        if (mode == EW_CMUL3)
                            pull(o2, 2 * S, S);
                    }
                }

                void accumulate(
                    const std::vector<Row> &out, const std::vector<std::vector<Row>> &terms, size_t N, size_t hint)
                {
                    if (out.empty() || terms.empty())
                        return;
                    const uint32_t k = slices(N, hint);
                    if (!k)
                        throw std::invalid_argument("lc::accumulate: degree not supported by the split layout");
                    const size_t M = N / k;
                    if (terms.size() == 1)
                    {
                        for (size_t r = 0; r < out.size(); r++)
                        {
                            if (out[r].a0)
                                std::memcpy(out[r].a0, terms[0][r].b0, N * 8);
                            if (out[r].a1)
                                std::memcpy(out[r].a1, terms[0][r].b1, N * 8);
                        }
                        return;
                    }
                    ensure(k, hint);
                    use("upmem_ew_tile");
                    const uint32_t n = P.n, G = P.G;
                    const uint64_t S = M * 8;
                    ew_tile_context c{};
                    c.mode = EW_ADD;
                    c.rows = 1;
                    c.M = (uint32_t)M;
                    c.off_a0 = 0;
                    c.off_a1 = S;
                    c.off_b0 = 2 * S;
                    c.off_b1 = 3 * S;
                    c.off_o0 = 0;
                    c.off_o1 = S;
                    c.off_o2 = 2 * S;
                    c.off_q = 4 * S;
                    c.off_cr = 4 * S + 8;
                    c.off_s = 4 * S + 32;
                    c.off_ss = 4 * S + 40;
                    const uint64_t *z = zeros(M);
                    for (size_t r0 = 0; r0 < out.size(); r0 += G)
                    {
                        std::vector<uint64_t> tab = row_tables(out, r0);
                        std::vector<const void *> pt(n);
                        for (uint32_t d = 0; d < n; d++)
                            pt[d] = &tab[(size_t)d * 6];
                        push(pt, 4 * S, 48, DPU_MRAM_HEAP_POINTER_NAME, CAT_STAGE);
                        bcast("EW_CTX", 0, &c, sizeof(c));
                        for (size_t t = 0; t < terms.size(); t++)
                        {
                            std::vector<const void *> p0(n), p1(n);
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const size_t r = r0 + d / k, off = (size_t)(d % k) * M;
                                const Row *w = r < out.size() ? &terms[t][r] : nullptr;
                                p0[d] = (w && w->b0) ? (const void *)(w->b0 + off) : z;
                                p1[d] = (w && w->b1) ? (const void *)(w->b1 + off) : z;
                            }
                            push(p0, t == 0 ? 0 : 2 * S, S);
                            push(p1, t == 0 ? S : 3 * S, S);
                            if (t > 0)
                                launch();
                        }
                        std::vector<const void *> o0(n), o1(n);
                        for (uint32_t d = 0; d < n; d++)
                        {
                            const size_t r = r0 + d / k, off = (size_t)(d % k) * M;
                            const Row *w = r < out.size() ? &out[r] : nullptr;
                            o0[d] = (w && w->a0) ? (const void *)(w->a0 + off) : sink(d, M);
                            o1[d] = (w && w->a1) ? (const void *)(w->a1 + off) : sink(d, M);
                        }
                        pull(o0, 0, S, CAT_STAGE);
                        pull(o1, S, S, CAT_STAGE);
                    }
                }

                /* Divide by the last modulus */

                void divide_last(
                    const std::vector<uint64_t *> &last, const NTTTables *last_tab,
                    const std::vector<std::vector<uint64_t *>> &limbs, const std::vector<const NTTTables *> &tabs,
                    const std::vector<uint64_t> &inv, const std::vector<std::vector<uint64_t *>> *add, size_t N,
                    size_t hint)
                {
                    const size_t C = last.size(), I = tabs.size();
                    if (!C)
                        return;
                    const Modulus &ql = last_tab->modulus();
                    const uint64_t half = ql.value() >> 1;
                    /* rounding: last + q_last/2 in the coefficient domain */
                    ntt(last, std::vector<const NTTTables *>(C, last_tab), true, hint);
                    std::vector<uint64_t> hv(N, half);
                    std::vector<Row> rows;
                    for (size_t c = 0; c < C; c += 2)
                    {
                        Row w;
                        w.a0 = last[c];
                        w.a1 = c + 1 < C ? last[c + 1] : nullptr;
                        w.b0 = hv.data();
                        w.b1 = hv.data();
                        w.q = &ql;
                        rows.push_back(w);
                    }
                    ew(EW_ADD, rows, N, hint);
                    /* t[c][i] = NTT_i((last[c] mod q_i) - (q_last/2 mod q_i)) */
                    double h0 = bench_now();
                    uint64_t *t = scratch(SCR_DIV_T, C * I * N), *hq = scratch(SCR_DIV_HQ, I * N);
                    g_stats.rearr_buf_ms += bench_now() - h0;
                    /* T(c, i) receives last[c] reduced mod q_i: the reduction and the subtraction below read
                       last[c] directly and write T(c, i), so the host makes no copies of the last limb */
                    auto T = [&](size_t c, size_t i) {
                        return t + (c * I + i) * N;
                    };
                    for (size_t i = 0; i < I; i++)
                        std::fill(hq + i * N, hq + (i + 1) * N, half % tabs[i]->modulus().value());
                    g_stats.host_ms += bench_now() - h0;
                    std::vector<Row> red, sub, dif, mul, acc;
                    for (size_t i = 0; i < I; i++)
                        for (size_t c = 0; c < C; c += 2)
                        {
                            const bool two = c + 1 < C;
                            Row w;
                            w.q = &tabs[i]->modulus();
                            w.s = 1;
                            const bool reduce = ql.value() > w.q->value();
                            w.a0 = last[c];
                            w.a1 = two ? last[c + 1] : nullptr;
                            w.d0 = T(c, i);
                            w.d1 = two ? T(c + 1, i) : nullptr;
                            if (reduce)
                            {
                                red.push_back(w);
                                w.a0 = T(c, i);
                                w.a1 = two ? T(c + 1, i) : nullptr;
                                w.d0 = w.d1 = nullptr; /* the subtraction runs in place */
                            }
                            w.b0 = w.b1 = hq + i * N;
                            sub.push_back(w);
                            Row d;
                            d.a0 = limbs[c][i];
                            d.a1 = two ? limbs[c + 1][i] : nullptr;
                            d.q = w.q;
                            d.b0 = T(c, i);
                            d.b1 = two ? T(c + 1, i) : nullptr;
                            d.s = inv[i];
                            dif.push_back(d);
                            mul.push_back(d);
                            if (add)
                            {
                                Row v;
                                v.a0 = (*add)[c][i];
                                v.a1 = two ? (*add)[c + 1][i] : nullptr;
                                v.q = w.q;
                                v.b0 = d.a0;
                                v.b1 = d.a1;
                                acc.push_back(v);
                            }
                        }
                    ew(EW_SMUL, red, N, hint); /* reduction mod q_i (multiplication by 1) */
                    {
                        /* first push of the copies of the last limb to the DPUs of every other limb */
                        InCatScope ic(CAT_CROSS);
                        ew(EW_SUB, sub, N, hint);
                    }
                    std::vector<uint64_t *> tp(C * I);
                    std::vector<const NTTTables *> tt(C * I);
                    for (size_t x = 0; x < C * I; x++)
                    {
                        tp[x] = T(x / I, x % I);
                        tt[x] = tabs[x % I];
                    }
                    ntt(tp, tt, false, hint);
                    /* (limbs - t) * q_last^-1, then optionally added into add */
                    ew(EW_SUB, dif, N, hint);
                    ew(EW_SMUL, mul, N, hint);
                    if (add)
                        ew(EW_ADD, acc, N, hint);
                }

                void ct_ew(
                    int mode, Ciphertext &a, const Ciphertext *b, size_t polys, const SEALContext &context,
                    const uint64_t *plain, uint64_t scalar)
                {
                    auto &q = context.get_context_data(a.parms_id())->parms().coeff_modulus();
                    const size_t N = a.poly_modulus_degree(), L = a.coeff_modulus_size();
                    std::vector<Row> rows;
                    std::vector<uint64_t> sc(L);
                    for (size_t l = 0; l < L; l++)
                    {
                        const size_t o = l * N;
                        if (mode == EW_ADD || mode == EW_SUB || mode == EW_NEG)
                        {
                            for (size_t p = 0; p < polys; p += 2)
                            {
                                Row w;
                                w.q = &q[l];
                                w.a0 = a.data(p) + o;
                                w.a1 = p + 1 < polys ? a.data(p + 1) + o : nullptr;
                                if (b)
                                {
                                    w.b0 = b->data(p) + o;
                                    w.b1 = p + 1 < polys ? b->data(p + 1) + o : nullptr;
                                }
                                rows.push_back(w);
                            }
                            continue;
                        }
                        Row w;
                        w.q = &q[l];
                        w.a0 = a.data(0) + o;
                        w.a1 = a.data(1) + o;
                        if (mode == EW_PMUL)
                            w.b0 = plain + o;
                        if (mode == EW_SMUL)
                            w.s = scalar % q[l].value();
                        if (mode == EW_CMUL3)
                        {
                            w.b0 = b->data(0) + o;
                            w.b1 = b->data(1) + o;
                            w.o2 = a.data(2) + o;
                        }
                        rows.push_back(w);
                    }
                    ew(mode, rows, N, groups_hint(context));
                }

                /* Shoup */

                /* floor(y * 2^64 / q) for a constant operand y < q */
                static inline uint64_t shoup(uint64_t y, uint64_t q)
                {
                    return (uint64_t)(((unsigned __int128)y << 64) / q);
                }

                /* Shoup factors of a constant NTT-form plaintext (L limbs of N), cached by
                   address and a fingerprint of its content: weights are reused across calls. */
                struct ShoupEntry
                {
                    uint64_t fp;
                    std::vector<uint64_t> v;
                };

                static std::map<const uint64_t *, ShoupEntry> g_shoup;

                static const uint64_t *shoup_of(const uint64_t *p, const std::vector<Modulus> &q, size_t L, size_t N)
                {
                    uint64_t fp = L * 1315423911ull ^ N;
                    for (size_t x : { (size_t)0, N / 2, L * N - 1 })
                        fp = fp * 0x100000001b3ull ^ p[x];
                    fp = fp * 0x100000001b3ull ^ q[0].value();
                    auto it = g_shoup.find(p);
                    if (it != g_shoup.end() && it->second.fp == fp)
                        return it->second.v.data();
                    ShoupEntry e;
                    e.fp = fp;
                    e.v.resize(L * N);
                    double h0 = bench_now();
#pragma omp parallel for
                    for (size_t l = 0; l < L; l++)
                    {
                        const uint64_t ql = q[l].value();
                        for (size_t n = 0; n < N; n++)
                            e.v[l * N + n] = shoup(p[l * N + n], ql);
                    }
                    g_stats.host_ms += bench_now() - h0;
                    auto &slot = g_shoup[p];
                    slot = std::move(e);
                    return slot.v.data();
                }

                /* BSGS inner sums */

                /* Reuses the key-switch multiply kernel: the baby ciphertexts take the place
                   of the two key components (resident for all giant steps) and the diagonals
                   of one giant step take the place of the operand digits, with their Shoup
                   factors (KST_SHOUP_OP). Baby steps are processed in chunks that fit the work
                   area, and the partial sums of later chunks are added on the DPUs. */
                void bsgs_inner(
                    const std::vector<const Ciphertext *> &baby, const std::vector<std::vector<const uint64_t *>> &diag,
                    std::vector<Ciphertext> &out, const SEALContext &context)
                {
                    const size_t t = baby.size(), J = diag.size();
                    if (!t || !J)
                        return;
                    const size_t N = baby[0]->poly_modulus_degree(), L = baby[0]->coeff_modulus_size();
                    auto &q = context.get_context_data(baby[0]->parms_id())->parms().coeff_modulus();
                    const uint32_t k = slices(N, groups_hint(context));
                    if (!k)
                        throw std::invalid_argument("lc::bsgs_inner: degree not supported by the split layout");
                    const size_t M = N / k;
                    size_t tc = t; /* baby steps per chunk: 4 [tc][M] blocks + out[2][M] */
                    while (tc > 1 && 4 * tc * M * 8 + 2 * M * 8 > WORK_CAP)
                        tc = (tc + 1) / 2;
                    if (4 * tc * M * 8 + 2 * M * 8 > WORK_CAP)
                        throw std::runtime_error("lc::bsgs_inner: slice too large for the MRAM map");
                    ensure(k, groups_hint(context));
                    use("upmem_ksmul_tile");
                    const uint32_t n = P.n, G = P.G;
                    /* Shoup factors of every distinct diagonal (cached across calls) */
                    std::map<const uint64_t *, const uint64_t *> sh;
                    for (auto &dj : diag)
                        for (const uint64_t *p : dj)
                            if (p && !sh.count(p))
                                sh[p] = shoup_of(p, q, L, N);
                    std::vector<uint64_t> b0((size_t)n * tc * M), b1(b0.size()), dg(b0.size()), ds(b0.size()), part;
                    std::vector<const void *> p0(n), p1(n), pd(n), pds(n), pc(n), q0(n), q1(n);
                    for (uint32_t d = 0; d < n; d++)
                    {
                        p0[d] = &b0[(size_t)d * tc * M];
                        p1[d] = &b1[(size_t)d * tc * M];
                        pd[d] = &dg[(size_t)d * tc * M];
                        pds[d] = &ds[(size_t)d * tc * M];
                    }
                    std::vector<ksmul_tile_context> ctx(n);
                    for (size_t r0 = 0; r0 < L; r0 += G)
                    {
                        for (size_t c0 = 0; c0 < t; c0 += tc)
                        {
                            const size_t tn = std::min(tc, t - c0);
                            const uint64_t B = tn * M * 8;
                            const uint64_t OFF_OP = 0, OFF_OPS = B, OFF_K0 = 2 * B, OFF_K1 = 3 * B, OFF_OUT = 4 * B;
                            const bool first = c0 == 0;
                            use("upmem_ksmul_tile");
                            if (!first)
                                part.assign((size_t)J * 2 * L * N, 0); /* only the limbs of this round are written */
                            double h0 = bench_now();
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const size_t l = std::min(r0 + d / k, L - 1), s = d % k;
                                for (size_t i = 0; i < tn; i++)
                                {
                                    std::memcpy(
                                        &b0[((size_t)d * tc + i) * M], baby[c0 + i]->data(0) + l * N + s * M, M * 8);
                                    std::memcpy(
                                        &b1[((size_t)d * tc + i) * M], baby[c0 + i]->data(1) + l * N + s * M, M * 8);
                                }
                                auto cr = q[l].const_ratio();
                                ksmul_tile_context &c = ctx[d];
                                c = ksmul_tile_context{};
                                c.M = (uint32_t)M;
                                c.L = (uint32_t)tn;
                                c.modulus = q[l].value();
                                for (int x = 0; x < 3; x++)
                                    c.const_ratio[x] = cr[x];
                                c.off_op = OFF_OP;
                                c.off_k0 = OFF_K0;
                                c.off_k1 = OFF_K1;
                                c.off_out = OFF_OUT;
                                c.mode = use_shoup() ? KST_SHOUP_OP : KST_BARRETT;
                                c.off_ops = OFF_OPS;
                            }
                            for (uint32_t d = 0; d < n; d++)
                                pc[d] = &ctx[d];
                            g_stats.host_ms += bench_now() - h0;
                            push(pc, 0, sizeof(ksmul_tile_context), "KST_CTX");
                            push(p0, OFF_K0, B);
                            push(p1, OFF_K1, B);
                            for (size_t j = 0; j < J; j++)
                            {
                                h0 = bench_now();
#pragma omp parallel for
                                for (uint32_t d = 0; d < n; d++)
                                {
                                    const size_t l = std::min(r0 + d / k, L - 1), s = d % k;
                                    for (size_t i = 0; i < tn; i++)
                                    {
                                        uint64_t *o = &dg[((size_t)d * tc + i) * M],
                                                 *os = &ds[((size_t)d * tc + i) * M];
                                        const uint64_t *src = c0 + i < diag[j].size() ? diag[j][c0 + i] : nullptr;
                                        if (src)
                                        {
                                            std::memcpy(o, src + l * N + s * M, M * 8);
                                            std::memcpy(os, sh[src] + l * N + s * M, M * 8);
                                        }
                                        else
                                        {
                                            std::memset(o, 0, M * 8);
                                            std::memset(os, 0, M * 8);
                                        }
                                    }
                                }
                                for (uint32_t d = 0; d < n; d++)
                                {
                                    const size_t l = r0 + d / k, s = d % k;
                                    const bool real = l < L;
                                    uint64_t *dst0 = first ? out[j].data(0) : part.data() + (j * 2 + 0) * L * N;
                                    uint64_t *dst1 = first ? out[j].data(1) : part.data() + (j * 2 + 1) * L * N;
                                    q0[d] = real ? (const void *)(dst0 + l * N + s * M) : sink(d, 2 * M);
                                    q1[d] = real ? (const void *)(dst1 + l * N + s * M) : sink(d, 2 * M) + M;
                                }
                                g_stats.host_ms += bench_now() - h0;
                                push(pd, OFF_OP, B);
                                push(pds, OFF_OPS, B);
                                launch();
                                pull(q0, OFF_OUT, M * 8);
                                pull(q1, OFF_OUT + M * 8, M * 8);
                            }
                            if (!first)
                            {
                                /* partial sums of later chunks are added on the DPUs */
                                const size_t l1 = std::min(L, r0 + G);
                                std::vector<Row> rows;
                                for (size_t j = 0; j < J; j++)
                                    for (size_t l = r0; l < l1; l++)
                                    {
                                        Row w;
                                        w.a0 = out[j].data(0) + l * N;
                                        w.a1 = out[j].data(1) + l * N;
                                        w.q = &q[l];
                                        w.b0 = part.data() + (j * 2 + 0) * L * N + l * N;
                                        w.b1 = part.data() + (j * 2 + 1) * L * N + l * N;
                                        rows.push_back(w);
                                    }
                                ew(EW_ADD, rows, N, groups_hint(context));
                            }
                        }
                    }
                }

                /* BConv */

                static uint64_t mm128(uint64_t a, uint64_t b, uint64_t q)
                {
                    return (uint64_t)(((unsigned __int128)a * b) % q);
                }

                void bconv(
                    const uint64_t *in, uint64_t *out, const std::vector<Modulus> &ibase,
                    const std::vector<Modulus> &obase, size_t N, size_t hint)
                {
                    const size_t L = ibase.size(), K = obase.size();
                    const uint32_t k = slices(N, hint);
                    if (!k)
                        throw std::invalid_argument("lc::bconv: degree not supported by the split layout");
                    const size_t Ms = N / k;
                    if ((1 + K) * Ms * 8 + 6 * K * 8 > WORK_CAP)
                        throw std::runtime_error("lc::bconv: output base too large");
                    std::vector<uint64_t> qi(L), qhi(L), Mt(K * L), pj(K), crp(3 * K);
                    for (size_t j = 0; j < K; j++)
                    {
                        pj[j] = obase[j].value();
                        auto c = obase[j].const_ratio();
                        for (int x = 0; x < 3; x++)
                            crp[3 * j + x] = c[x];
                    }
                    for (size_t i = 0; i < L; i++)
                        qi[i] = ibase[i].value();
                    for (size_t i = 0; i < L; i++)
                    {
                        uint64_t h = 1;
                        for (size_t t = 0; t < L; t++)
                            if (t != i)
                                h = mm128(h, qi[t] % qi[i], qi[i]);
                        qhi[i] = invm(h, ibase[i]);
                        for (size_t j = 0; j < K; j++)
                        {
                            uint64_t hp = 1;
                            for (size_t t = 0; t < L; t++)
                                if (t != i)
                                    hp = mm128(hp, qi[t] % pj[j], pj[j]);
                            Mt[j * L + i] = hp;
                        }
                    }
                    ensure(k, hint);
                    const uint32_t n = P.n, G = P.G;
                    const uint64_t bout = Ms * 8, bM = bout + K * Ms * 8, bpj = bM + K * 8, bcr = bpj + K * 8;
                    const double b0 = bench_now();
                    if (L > G)
                        std::fill(out, out + K * N, 0); /* later rounds add into out */
                    uint64_t *part = scratch(SCR_BC_PART, (size_t)n * K * Ms); /* fully written by the pull */
                    g_stats.rearr_buf_ms += bench_now() - b0;
                    const uint64_t *z = zeros(Ms);
                    for (size_t r0 = 0; r0 < L; r0 += G)
                    {
                        use("upmem_bconv_partial");
                        std::vector<bconv_partial_context> ctx(n);
                        std::vector<uint64_t> mcol((size_t)n * K), mcs((size_t)n * K);
                        std::vector<const void *> pc(n), px(n), pm(n), pms(n), pp(n);
                        for (uint32_t d = 0; d < n; d++)
                        {
                            const size_t i = r0 + d / k, ii = i < L ? i : r0;
                            ctx[d] = bconv_partial_context{};
                            ctx[d].N = (uint32_t)Ms;
                            ctx[d].K = (uint32_t)K;
                            ctx[d].qi = qi[ii];
                            ctx[d].qiHatInv = qhi[ii];
                            ctx[d].qiHatInv_shoup = shoup(qhi[ii], qi[ii]);
                            ctx[d].shoup = use_shoup() ? 1 : 0;
                            auto c = ibase[ii].const_ratio();
                            for (int x = 0; x < 3; x++)
                                ctx[d].cr_q[x] = c[x];
                            for (size_t j = 0; j < K; j++)
                            {
                                mcol[(size_t)d * K + j] = Mt[j * L + ii];
                                mcs[(size_t)d * K + j] = shoup(Mt[j * L + ii], pj[j]);
                            }
                            pc[d] = &ctx[d];
                            px[d] = i < L ? (const void *)(in + i * N + (size_t)(d % k) * Ms) : z;
                            pm[d] = &mcol[(size_t)d * K];
                            pms[d] = &mcs[(size_t)d * K];
                            pp[d] = &part[(size_t)d * K * Ms];
                        }
                        push(pc, 0, sizeof(bconv_partial_context), "BCONV_P_CONTEXT");
                        push(px, 0, Ms * 8);
                        push(pm, bM, K * 8);
                        push(pms, bcr + 3 * K * 8, K * 8);
                        bcast(DPU_MRAM_HEAP_POINTER_NAME, bpj, pj.data(), K * 8);
                        bcast(DPU_MRAM_HEAP_POINTER_NAME, bcr, crp.data(), 3 * K * 8);
                        launch();
                        pull(pp, bout, K * Ms * 8, CAT_CROSS);
                        double h0 = bench_now();
                        const size_t gv = std::min<size_t>(G, L - r0);
                        /* the partial sums of the gv input limbs are added on the DPUs */
                        uint64_t *full = scratch(SCR_BC_FULL, (size_t)gv * K * N);
#pragma omp parallel for collapse(2)
                        for (size_t g = 0; g < gv; g++)
                            for (size_t j = 0; j < K; j++)
                                for (uint32_t s = 0; s < k; s++)
                                    std::memcpy(
                                        &full[(g * K + j) * N + (size_t)s * Ms],
                                        &part[((size_t)(g * k + s) * K + j) * Ms], Ms * 8);
                        g_stats.host_ms += bench_now() - h0;
                        g_stats.rearr_cross_ms += bench_now() - h0;
                        std::vector<Row> outr(K);
                        std::vector<std::vector<Row>> terms;
                        for (size_t j = 0; j < K; j++)
                        {
                            outr[j].a0 = out + j * N;
                            outr[j].q = &obase[j];
                        }
                        if (r0 > 0)
                        {
                            terms.emplace_back(K);
                            for (size_t j = 0; j < K; j++)
                            {
                                terms.back()[j].b0 = out + j * N;
                                terms.back()[j].q = &obase[j];
                            }
                        }
                        for (size_t g = 0; g < gv; g++)
                        {
                            terms.emplace_back(K);
                            for (size_t j = 0; j < K; j++)
                            {
                                terms.back()[j].b0 = &full[(g * K + j) * N];
                                terms.back()[j].q = &obase[j];
                            }
                        }
                        {
                            CatScope cs(CAT_CROSS); /* the partial sums travel to the DPUs of their output limb */
                            accumulate(outr, terms, N, hint);
                        }
                    }
                }

                /* Key switching */

                KsOperand::KsOperand(size_t rns_, size_t decomp_, size_t N_, size_t hint)
                    : rns(rns_), decomp(decomp_), N(N_)
                {
                    k = slices(N, hint);
                    if (!k)
                        throw std::invalid_argument("lc::KsOperand: degree not supported by the split layout");
                    M = N / k;
                    const double b0 = bench_now();
                    buf = scratch(SCR_KSOP, rns * k * decomp * M); /* every slice is written by scatter */
                    g_stats.rearr_stage_ms += bench_now() - b0;
                }

                void KsOperand::scatter(size_t I, size_t J, const uint64_t *full)
                {
                    for (size_t s = 0; s < k; s++)
                        std::memcpy(buf + ((I * k + s) * decomp + J) * M, full + s * M, M * 8);
                }

                static uint64_t mix(uint64_t h, uint64_t v)
                {
                    return (h ^ v) * 0x100000001b3ull + (h >> 29);
                }

                void ksmul(
                    const KsOperand &op, const std::vector<PublicKey> &key, const std::vector<size_t> &key_index,
                    const std::vector<Modulus> &qs, uint64_t *acc0, uint64_t *acc1, size_t hint)
                {
                    const size_t rns = op.rns, decomp = op.decomp, N = op.N, k = op.k, M = op.M;
                    ensure((uint32_t)k, hint);
                    use("upmem_ksmul_tile");
                    const uint32_t n = P.n, G = P.G;
                    const uint64_t B = decomp * M * 8;
                    const uint64_t SLOT = 4 * B; /* K0 | K0 Shoup | K1 | K1 Shoup */
                    /* The scratch slot sits at a fixed offset sized for the largest key of this
                       DPU set (hint = key-level moduli, so at most hint digits). A scratch slot
                       sized by the current key would move with the key level, and a larger key
                       would then overwrite the tail of a smaller key stored resident after it. */
                    const uint64_t SLOT_MAX = 4 * std::max<uint64_t>(decomp, hint) * M * 8;
                    if (B + 2 * M * 8 > WORK_CAP || SLOT + SLOT_MAX > KEYS_END - KEYS)
                        throw std::runtime_error("lc::ksmul: operand exceeds the MRAM map");
                    const uint64_t SCRATCH = KEYS_END - SLOT_MAX;
                    if (P.key_scratch != SCRATCH)
                    {
                        /* another context with a different modulus chain: its scratch slot may overlap the resident
                         * keys */
                        P.keys.clear();
                        P.key_top = KEYS;
                        P.key_scratch = SCRATCH;
                    }
                    const uint64_t *z = zeros(decomp * M);
                    for (size_t r0 = 0; r0 < rns; r0 += G)
                    {
                        /* identify the key rows this round needs */
                        uint64_t id = mix(0xcbf29ce484222325ull, (uint64_t)(uintptr_t)key[0].data().data());
                        id = mix(id, decomp);
                        id = mix(id, N);
                        id = mix(id, r0);
                        id = mix(id, P.G);
                        for (size_t I = r0; I < std::min<size_t>(rns, r0 + G); I++)
                            id = mix(id, key_index[I]);
                        for (size_t J : { (size_t)0, decomp - 1 })
                            for (size_t c = 0; c < 2; c++)
                                for (size_t x = 0; x < 4; x++)
                                    id = mix(id, key[J].data().data(c)[key_index[r0] * N + x * (N / 4) + 7]);
                        uint64_t off = 0;
                        bool hit = false;
                        for (auto &sl : P.keys)
                            if (sl.id == id)
                            {
                                off = sl.off;
                                hit = true;
                                break;
                            }
                        if (!hit)
                        {
                            /* resident slot while there is room (keeping the scratch slot free), else scratch */
                            const bool resident = P.key_top + SLOT <= SCRATCH;
                            off = resident ? P.key_top : SCRATCH;
                            std::vector<uint64_t> kb((size_t)n * 4 * decomp * M);
                            double h0 = bench_now();
#pragma omp parallel for
                            for (uint32_t d = 0; d < n; d++)
                            {
                                const size_t I = std::min<size_t>(r0 + d / k, rns - 1), s = d % k;
                                const uint64_t qv = qs[I].value();
                                uint64_t *base = &kb[(size_t)d * 4 * decomp * M];
                                for (size_t J = 0; J < decomp; J++)
                                    for (int c = 0; c < 2; c++)
                                    {
                                        const uint64_t *src = key[J].data().data(c) + key_index[I] * N + s * M;
                                        uint64_t *v = base + ((size_t)(2 * c) * decomp + J) * M,
                                                 *vs = base + ((size_t)(2 * c + 1) * decomp + J) * M;
                                        for (size_t m = 0; m < M; m++)
                                        {
                                            v[m] = src[m];
                                            vs[m] = shoup(src[m], qv);
                                        }
                                    }
                            }
                            g_stats.host_ms += bench_now() - h0;
                            g_stats.key_host_ms += bench_now() - h0;
                            std::vector<const void *> pk(n);
                            for (uint32_t d = 0; d < n; d++)
                                pk[d] = &kb[(size_t)d * 4 * decomp * M];
                            push(pk, off, SLOT, DPU_MRAM_HEAP_POINTER_NAME, CAT_KEY);
                            if (resident)
                            {
                                P.key_top += SLOT;
                                P.keys.push_back({ id, off });
                            }
                            g_stats.key_pushes++;
                        }
                        else
                            g_stats.key_hits++;

                        std::vector<ksmul_tile_context> ctx(n);
                        std::vector<const void *> pc(n), po(n), q0(n), q1(n);
                        for (uint32_t d = 0; d < n; d++)
                        {
                            const size_t I = r0 + d / k, s = d % k;
                            const bool real = I < rns;
                            const Modulus &q = qs[real ? I : r0];
                            auto cr = q.const_ratio();
                            ksmul_tile_context &c = ctx[d];
                            c = ksmul_tile_context{};
                            c.M = (uint32_t)M;
                            c.L = (uint32_t)decomp;
                            c.modulus = q.value();
                            for (int x = 0; x < 3; x++)
                                c.const_ratio[x] = cr[x];
                            c.off_op = 0;
                            c.off_out = B;
                            c.off_k0 = off;
                            c.off_k0s = off + B;
                            c.off_k1 = off + 2 * B;
                            c.off_k1s = off + 3 * B;
                            c.mode = use_shoup() ? KST_SHOUP_K : KST_BARRETT;
                            pc[d] = &ctx[d];
                            po[d] = real ? (const void *)op.slice(I, s) : z;
                            q0[d] = real ? (const void *)(acc0 + I * N + s * M) : sink(d, 2 * M);
                            q1[d] = real ? (const void *)(acc1 + I * N + s * M) : sink(d, 2 * M) + M;
                        }
                        push(pc, 0, sizeof(ksmul_tile_context), "KST_CTX");
                        push(po, 0, B);
                        launch();
                        pull(q0, B, M * 8);
                        pull(q1, B + M * 8, M * 8);
                    }
                }

                /* Automorphism */

                /* The NTT-domain Galois map sends source slice s of every limb whole to one
                   destination slice dst[s], so each DPU permutes its slice with a local table
                   that stays resident at AUTO_TAB, and the result pull routes the slice to its
                   destination. The table is pushed again only for a new map or DPU set. */
                static const uint64_t AUTO_TAB = KEYS_END;

                void automorph(const uint64_t *in, uint64_t *out, const uint32_t *T, size_t N, size_t L, size_t hint)
                {
                    const uint32_t k = slices(N, hint);
                    if (!k)
                        throw std::invalid_argument("lc::automorph: degree not supported by the split layout");
                    ensure(k, hint);
                    use("upmem_auto_slice");
                    const uint32_t n = P.n, G = P.G;
                    const size_t M = N / k;
                    const uint64_t S = M * 8, TS = (M * 4 + 7) & ~7ull;
                    static std::vector<uint32_t> dst, loc, tagT;
                    static uint64_t tag_epoch = ~0ull;
                    static uint32_t tag_k = 0;
                    if (tag_epoch != P.epoch || tag_k != k || tagT.size() != N || !std::equal(T, T + N, tagT.begin()))
                    {
                        dst.assign(k, 0);
                        loc.assign(N, 0);
                        for (uint32_t t = 0; t < k; t++)
                        {
                            const uint32_t s = T[(size_t)t * M] / (uint32_t)M;
                            dst[s] = t;
                            for (size_t r = 0; r < M; r++)
                            {
                                const uint32_t x = T[(size_t)t * M + r];
                                if (x / M != s)
                                    throw std::runtime_error("lc::automorph: map does not move whole slices");
                                loc[(size_t)s * M + r] = x - s * (uint32_t)M;
                            }
                        }
                        std::vector<const void *> pt(n);
                        for (uint32_t d = 0; d < n; d++)
                            pt[d] = loc.data() + (size_t)(d % k) * M;
                        push(pt, AUTO_TAB, TS, DPU_MRAM_HEAP_POINTER_NAME, CAT_TABLE);
                        tagT.assign(T, T + N);
                        tag_epoch = P.epoch;
                        tag_k = k;
                    }
                    auto_slice_context c{};
                    c.M = (uint32_t)M;
                    c.off_in = 0;
                    c.off_out = S;
                    c.off_t = AUTO_TAB;
                    bcast("AUTOS_CTX", 0, &c, sizeof(c));
                    const uint64_t *z = zeros(M);
                    for (size_t r0 = 0; r0 < L; r0 += G)
                    {
                        std::vector<const void *> a(n), o(n);
                        for (uint32_t d = 0; d < n; d++)
                        {
                            const size_t r = r0 + d / k, s = d % k;
                            a[d] = r < L ? (const void *)(in + r * N + s * M) : (const void *)z;
                            o[d] = r < L ? (const void *)(out + r * N + (size_t)dst[s] * M) : (const void *)sink(d, M);
                        }
                        push(a, 0, S, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                        launch();
                        pull(o, S, S);
                        g_stats.route_bytes += (uint64_t)std::min<size_t>(G, L - r0) * k * S;
                    }
                }

            } // namespace lc
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
