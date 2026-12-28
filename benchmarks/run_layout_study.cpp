/* Layout study across DPU budgets (Figure 4 of the paper).

   A layout is (k, G): every limb is cut into k coefficient slices, and the
   limbs are spread over G limb groups of k DPUs each, so a layout occupies
   k * G DPUs and a DPU holds ceil(jobs / G) limb slices per launch:
     LC-k : split-limb, k slices per limb, G = 25 groups (one key-level limb each)
     CS-k : coefficient slice of all limbs, k DPUs, G = 1
     LP-p : p whole limbs per DPU, k = 1, G = 25 / p
   The engine below is the backend's split-limb engine (host/lc_layout.cpp)
   with this generalization: every operation batches all the limb slices of a
   DPU into one launch instead of running one limb per group per round. It uses
   the same arithmetic (Shoup constants where the tables fit the MRAM map) and
   the study kernels ntt_batch_s, ksmul_tile_s, auto_rows, and bconv_partial_s,
   which add a per-limb table index, several output moduli, several rows, and
   several input limbs per DPU to the backend kernels. As in the backend,
   ciphertexts stay in host memory between operations, so every operation
   includes staging its operands and results.

   Measured per layout:
     prim : HAdd, PMul, CMul, NTT, INTT, BConv (K = L), automorphism, key multiply,
            each split into DPU compute, CPU-DPU transfer, and host time, and
            checked bit for bit against SEAL 4.1.2
     seq  : relinearization, HRot, and HMult (CMul + relinearization + rescale)
            run step by step as the backend runs them, every step timed
            (step rows), and checked against SEAL
   Layouts with k > 256 cannot run the four-step NTT (rows of at most 256
   coefficients); for them the sequences run with the NTT steps skipped, so the
   other steps are timed (their results are not checked).

   Usage: seal_layout_study <limbs> <reps> <layout> [layout ...]   e.g. LC-64 CS-256 LP-1
   Env: HEPIM_BAD_RANKS (default none), HEPIM_NO_SHOUP=1, ONLY=prim|seq
   CSV on stdout (see the '#' header lines), progress on stderr. */
#include "seal/seal.h"
#include "seal/util/ntt.h"
#include "seal/util/numth.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/rns.h"
#include "seal/util/uintarithsmallmod.h"
#include "seal/upmem/support/auto_rows_context.h"
#include "seal/upmem/support/bconv_partial_s_context.h"
#include "seal/upmem/support/ew_tile_context.h"
#include "seal/upmem/support/ksmul_tile_s_context.h"
#include "seal/upmem/support/ntt_batch_s_context.h"
extern "C"
{
#include <dpu.h>
}
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <unistd.h>

using namespace std;
using namespace seal;
using namespace seal::util;
using namespace seal::upmem::upmem_backend;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

static uint32_t ilog2(uint64_t x)
{
    uint32_t r = 0;
    while ((1ull << r) < x)
        r++;
    return r;
}

static inline uint64_t shoup(uint64_t y, uint64_t q)
{
    return (uint64_t)(((unsigned __int128)y << 64) / q);
}

struct Infeasible : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

/* Engine */

namespace lcs
{
    static const string BIN = string(UPMEM_BINARY_DIR) + "/";
    /* MRAM heap map: work area, NTT tables, keys, automorphism table */
    static const uint64_t WORK_CAP = 16ull << 20;
    static const uint64_t TAB = 16ull << 20, TAB_CAP = 8ull << 20;
    static const uint64_t KEYS = 24ull << 20, KEYS_END = 62ull << 20;
    static const uint64_t TAUTO = 62ull << 20; /* up to 1 MB: uint32 [M] */

    struct St
    {
        double xfer = 0, dpu = 0, xchg = 0;
        uint64_t launches = 0, table_pushes = 0, key_pushes = 0, key_hits = 0, xfer_bytes = 0;
        /* Section VII: every copy charged to one category (time, bytes summed over DPUs):
           CAT_STAGE operands and results, CAT_TRANS the NTT transpose (within a limb),
           CAT_REPL limb copies between limbs (ModUp digits, ModDown last limb, BConv
           partial sums), CAT_KEYTAB keys and tables; plus the CPU rearrangement of the
           transposes and replications, and the automorphism slice routing done by the pull */
        double cat_ms[4] = {};
        uint64_t cat_b[4] = {};
        double r_trans = 0, r_repl = 0;
        uint64_t route_b = 0;
        double cyc_read = 0; /* HEPIM_COUNT_CYCLES=1: host time reading the kernel cycle counters (excluded) */
    };

    static St S;

    enum
    {
        CAT_STAGE = 0,
        CAT_TRANS,
        CAT_REPL,
        CAT_KEYTAB
    };

    static int g_cat = CAT_STAGE, g_incat = CAT_STAGE;

    struct CatScope
    {
        int prev;

        explicit CatScope(int c) : prev(g_cat)
        {
            g_cat = c;
        }

        ~CatScope()
        {
            g_cat = prev;
        }
    };

    struct InCatScope
    {
        int prev;

        explicit InCatScope(int c) : prev(g_incat)
        {
            g_incat = c;
        }

        ~InCatScope()
        {
            g_incat = prev;
        }
    };

    static bool g_skip_ntt = false;

    static bool use_shoup()
    {
        const char *e = getenv("HEPIM_NO_SHOUP");
        return !(e && *e && string(e) != "0");
    }

    struct Pool
    {
        bool have = false;
        dpu_set_t set{};
        uint32_t n = 0, k = 0, G = 0;
        uint64_t epoch = 0;
        string loaded;
        /* resident NTT tables: the moduli (by NT pointer) of the current table set */
        vector<const void *> tab_tag;
        bool tab_sh = false;
        uint64_t tab_epoch = ~0ull;

        /* resident keys */
        struct Slot
        {
            uint64_t id, off;
        };

        vector<Slot> keys;
        uint64_t key_top = KEYS;
        /* resident automorphism table */
        uint64_t auto_epoch = ~0ull;
        vector<uint32_t> auto_T;
        vector<uint32_t> dst, loc;
        vector<uint64_t> zero;
    };

    static Pool P;
    static vector<dpu_set_t> g_held;

    static void hold_bad_ranks()
    {
        static bool done = false;
        if (done)
            return;
        done = true;
        const char *e = getenv("HEPIM_BAD_RANKS");
        string bad = e ? e : "";
        size_t pos = 0;
        while (!bad.empty() && pos != string::npos)
        {
            size_t nx = bad.find(',', pos);
            string r = bad.substr(pos, nx == string::npos ? string::npos : nx - pos);
            pos = (nx == string::npos) ? nx : nx + 1;
            if (r.empty())
                continue;
            dpu_set_t s;
            if (dpu_alloc_ranks(1, ("rankPath=/dev/dpu_rank" + r + ",disableResetOnAlloc=true").c_str(), &s) == DPU_OK)
                g_held.push_back(s);
        }
    }

    static void release()
    {
        if (P.have)
            dpu_free(P.set);
        P = Pool{};
    }

    static void set_layout(uint32_t k, uint32_t G)
    {
        hold_bad_ranks();
        const uint64_t epoch = P.epoch;
        release();
        DPU_ASSERT(dpu_alloc(k * G, NULL, &P.set));
        DPU_ASSERT(dpu_get_nr_dpus(P.set, &P.n));
        if (P.n != k * G)
            throw runtime_error("lcs: got " + to_string(P.n) + " DPUs, wanted " + to_string(k * G));
        P.have = true;
        P.k = k;
        P.G = G;
        P.epoch = epoch + 1;
    }

    static void use(const char *name)
    {
        /* HEPIM_BIN_SUFFIX selects stand-in kernels (e.g. _fast, the hardware-multiplier
           stand-in); kernels without that variant (no modular multiplication) keep their own */
        static const char *sfx = getenv("HEPIM_BIN_SUFFIX");
        string b = BIN + name + (sfx ? sfx : "");
        if (sfx && access(b.c_str(), R_OK) != 0)
            b = BIN + name;
        if (P.loaded == b)
            return;
        DPU_ASSERT(dpu_load(P.set, b.c_str(), NULL));
        P.loaded = b;
    }

    static void xfer(
        dpu_xfer_t dir, const vector<const void *> &p, uint64_t off, uint64_t bytes,
        const char *sym = DPU_MRAM_HEAP_POINTER_NAME, int cat = -1)
    {
        const double t0 = now_ms();
        dpu_set_t d;
        uint32_t i;
        DPU_FOREACH(P.set, d, i) DPU_ASSERT(dpu_prepare_xfer(d, const_cast<void *>(p[i])));
        DPU_ASSERT(dpu_push_xfer(P.set, dir, sym, off, bytes, DPU_XFER_DEFAULT));
        const double t = now_ms() - t0;
        S.xfer += t;
        S.xfer_bytes += bytes * (uint64_t)p.size();
        const int c = cat >= 0 ? cat : g_cat;
        S.cat_ms[c] += t;
        S.cat_b[c] += bytes * (uint64_t)p.size();
    }

    static void push(
        const vector<const void *> &p, uint64_t off, uint64_t bytes, const char *sym = DPU_MRAM_HEAP_POINTER_NAME,
        int cat = -1)
    {
        xfer(DPU_XFER_TO_DPU, p, off, bytes, sym, cat);
    }

    static void pull(const vector<const void *> &p, uint64_t off, uint64_t bytes, int cat = -1)
    {
        xfer(DPU_XFER_FROM_DPU, p, off, bytes, DPU_MRAM_HEAP_POINTER_NAME, cat);
    }

    static void bcast(const char *sym, uint64_t off, const void *p, uint64_t bytes)
    {
        const double t0 = now_ms();
        DPU_ASSERT(dpu_broadcast_to(P.set, sym, off, p, bytes, DPU_XFER_DEFAULT));
        const double t = now_ms() - t0;
        S.xfer += t;
        S.cat_ms[CAT_STAGE] += t;
        S.cat_b[CAT_STAGE] += bytes * (uint64_t)P.n;
    }

    static void launch()
    {
        const double t0 = now_ms();
        DPU_ASSERT(dpu_launch(P.set, DPU_SYNCHRONOUS));
        const double wall = now_ms() - t0;
        S.launches++;
        static const bool count_cyc = getenv("HEPIM_COUNT_CYCLES") != nullptr;
        if (!count_cyc)
        {
            S.dpu += wall;
            return;
        }
        /* DPU computation measured on the DPUs: the kernel body of the slowest DPU
           (support/kcycles.h); boot and host synchronization stay in the host time */
        const double r0 = now_ms();
        static vector<uint64_t> cyc;
        cyc.assign(P.n, 0);
        dpu_set_t d;
        uint32_t i;
        DPU_FOREACH(P.set, d, i) DPU_ASSERT(dpu_prepare_xfer(d, &cyc[i]));
        DPU_ASSERT(dpu_push_xfer(P.set, DPU_XFER_FROM_DPU, "HEPIM_CYC", 0, sizeof(uint64_t), DPU_XFER_DEFAULT));
        uint64_t mx = 0;
        for (uint64_t c : cyc)
            mx = std::max(mx, c);
        S.dpu += (double)mx / 350e3;
        S.cyc_read += now_ms() - r0;
    }

    static const uint64_t *zeros(size_t words)
    {
        if (P.zero.size() < words)
            P.zero.assign(words, 0);
        return P.zero.data();
    }

    /* a private sink of `words` words per DPU, for the outputs of padding slots */
    static uint64_t *sink(uint32_t d, size_t words)
    {
        static vector<uint64_t> trash;
        if (trash.size() < (size_t)P.n * words)
            trash.resize((size_t)P.n * words);
        return trash.data() + (size_t)d * words;
    }

    /* per-DPU staging buffer of `words` words; the storage of each id persists
       across calls (as the backend's bufA/bufB), so it is not reallocated or cleared */
    static vector<uint64_t> g_stage[24];

    struct Stage
    {
        vector<uint64_t> *v = nullptr;
        size_t w = 0;

        explicit Stage(int id) : v(&g_stage[id])
        {}

        void init(uint32_t n, size_t words)
        {
            w = words;
            if (v->size() < (size_t)n * words)
                v->resize((size_t)n * words);
        }

        uint64_t *at(uint32_t d)
        {
            return v->data() + (size_t)d * w;
        }

        vector<const void *> ptrs(uint32_t n)
        {
            vector<const void *> p(n);
            for (uint32_t d = 0; d < n; d++)
                p[d] = at(d);
            return p;
        }
    };

    /* NTT */

    struct NT
    {
        vector<uint64_t> twA, twB, twAi, twBi, WR, WC, WRi, WCi;
        vector<uint64_t> sA, sB, sAi, sBi, sWR, sWC, sWRi, sWCi;
        uint64_t q;
        array<uint64_t, 3> cr;
    };

    static map<tuple<uint64_t, uint64_t, uint32_t, uint32_t>, unique_ptr<NT>> g_nt;

    static uint64_t invm(uint64_t a, const Modulus &q)
    {
        uint64_t r;
        if (!try_invert_uint_mod(a % q.value(), q, r))
            throw runtime_error("lcs: no inverse");
        return r;
    }

    static void build_nt(const Modulus &q, uint64_t psi, uint32_t R, uint32_t C, NT &t)
    {
        const uint64_t N = (uint64_t)R * C;
        const uint64_t om = multiply_uint_mod(psi, psi, q), psii = invm(psi, q), omi = invm(om, q);
        const uint64_t invR = invm(R, q), invC = invm(C, q);
        vector<uint64_t> pp(N), pi(N), op(N), oi(N);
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
        auto sh = [&](const vector<uint64_t> &v) {
            vector<uint64_t> o(v.size());
            for (size_t i = 0; i < v.size(); i++)
                o[i] = shoup(v[i], t.q);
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

    static vector<const NT *> get_nts(const vector<const NTTTables *> &tabs, uint32_t R, uint32_t C)
    {
        vector<tuple<uint64_t, uint64_t, uint32_t, uint32_t>> key(tabs.size());
        vector<size_t> missing;
        for (size_t j = 0; j < tabs.size(); j++)
        {
            key[j] = make_tuple(tabs[j]->modulus().value(), tabs[j]->get_root(), R, C);
            if (!g_nt.count(key[j]))
            {
                g_nt[key[j]] = nullptr;
                missing.push_back(j);
            }
        }
        vector<unique_ptr<NT>> built(missing.size());
#pragma omp parallel for
        for (size_t m = 0; m < missing.size(); m++)
        {
            built[m].reset(new NT);
            build_nt(tabs[missing[m]]->modulus(), tabs[missing[m]]->get_root(), R, C, *built[m]);
        }
        for (size_t m = 0; m < missing.size(); m++)
            g_nt[key[missing[m]]] = std::move(built[m]);
        vector<const NT *> out(tabs.size());
        for (size_t j = 0; j < tabs.size(); j++)
            out[j] = g_nt[key[j]].get();
        return out;
    }

    static const vector<uint32_t> &bitrev_table(size_t N)
    {
        static map<size_t, vector<uint32_t>> m;
        auto &v = m[N];
        if (v.empty())
        {
            const uint32_t logN = ilog2(N);
            v.resize(N);
            for (uint32_t i = 0; i < N; i++)
                v[i] = reverse_bits<uint32_t>(i, logN);
        }
        return v;
    }

    /* the four-step NTT needs whole rows of R and C coefficients on every DPU */
    static bool ntt_capable(size_t N)
    {
        const uint32_t logN = ilog2(N), R = 1u << (logN / 2), C = (uint32_t)(N / R);
        return P.k <= std::min(R, C) && N / P.k >= 64;
    }

    /* Negacyclic NTT (inverse = false) or inverse NTT of limb polynomials in place,
       in SEAL's order and bit-identical to SEAL. Job j (one limb polynomial) runs on
       DPU group g in slot r of a launch; the twiddle tables of the moduli a group
       needs are resident in its MRAM, indexed per slot. */
    static void ntt(const vector<uint64_t *> &polys, const vector<const NTTTables *> &tabs, bool inverse)
    {
        const size_t J = polys.size();
        if (!J)
            return;
        if (g_skip_ntt)
            return;
        const size_t N = tabs[0]->coeff_count();
        if (!ntt_capable(N))
            throw Infeasible("ntt: k > rows");
        const uint32_t logN = ilog2(N), R = 1u << (logN / 2), C = (uint32_t)(N / R);
        const uint32_t k = P.k, G = P.G, n = P.n, ca = C / k, rb = R / k;
        const size_t E = N / k;
        const vector<const NT *> nts = get_nts(tabs, R, C);
        const vector<uint32_t> &br = bitrev_table(N);
        vector<const NT *> mods;
        vector<uint32_t> job_mod(J);
        for (size_t j = 0; j < J; j++)
        {
            auto it = find(mods.begin(), mods.end(), nts[j]);
            if (it == mods.end())
            {
                job_mod[j] = (uint32_t)mods.size();
                mods.push_back(nts[j]);
            }
            else
                job_mod[j] = (uint32_t)(it - mods.begin());
        }
        /* table bytes per modulus: tw A, B, Ai, Bi (E each) and row roots (R + C), Shoup copies */
        const uint64_t per = (4 * (uint64_t)E + R + C) * 8;
        const uint64_t cap_sh = TAB_CAP / (2 * per + 32), cap_b = TAB_CAP / (per + 32);
        /* Shoup tables whenever one fits (measured: keeping Barrett tables resident in
           LC-8 instead is 5% slower, the 3x slower DPU arithmetic outweighs the pushes) */
        const bool sh = use_shoup() && cap_sh >= 1;
        const size_t Tmax = sh ? cap_sh : cap_b;
        if (!Tmax)
            throw Infeasible("ntt: tables exceed the MRAM map");
        const bool local = (k == 1); /* whole limbs: transpose on the DPU */
        const uint64_t job_bytes = (local ? 2 : 1) * (uint64_t)E * 8;
        const size_t Rw = (size_t)((WORK_CAP - (64 << 10)) / job_bytes);
        if (!Rw)
            throw Infeasible("ntt: one limb exceeds the work area");

        /* table map for T tables per DPU */
        struct TM
        {
            uint64_t Z, RW, CW, TWA, TWB, TWAi, TWBi, WA, WB, WAi, WBi, sTWA, sTWB, sTWAi, sTWBi, sWA, sWB, sWAi, sWBi,
                OQ, OCR;
        };

        auto tmap = [&](size_t T) {
            TM m;
            m.Z = (uint64_t)T * E * 8;
            m.RW = (uint64_t)T * R / 2 * 8;
            m.CW = (uint64_t)T * C / 2 * 8;
            m.TWA = TAB;
            m.TWB = m.TWA + m.Z;
            m.TWAi = m.TWB + m.Z;
            m.TWBi = m.TWAi + m.Z;
            m.WA = m.TWBi + m.Z;
            m.WB = m.WA + m.RW;
            m.WAi = m.WB + m.CW;
            m.WBi = m.WAi + m.RW;
            const uint64_t basic = m.WBi + m.CW - TAB, SH = TAB + basic;
            m.sTWA = SH;
            m.sTWB = SH + m.Z;
            m.sTWAi = m.sTWB + m.Z;
            m.sTWBi = m.sTWAi + m.Z;
            m.sWA = m.sTWBi + m.Z;
            m.sWB = m.sWA + m.RW;
            m.sWAi = m.sWB + m.CW;
            m.sWBi = m.sWAi + m.RW;
            m.OQ = TAB + (sh ? 2 : 1) * basic;
            m.OCR = m.OQ + T * 8;
            return m;
        };
        /* push the tables of lists[g] (at most T entries) to every DPU of group g */
        auto push_tables = [&](const vector<vector<const NT *>> &lists, size_t T, const TM &m) {
            Stage ta(0), tb(1), tai(2), tbi(3), wa(4), wb(5), wai(6), wbi(7), sta(8), stb(9), stai(10), stbi(11),
                swa(12), swb(13), swai(14), swbi(15), qc(16);
            for (Stage *x : { &ta, &tb, &tai, &tbi })
                x->init(n, T * E);
            for (Stage *x : { &wa, &wai })
                x->init(n, T * R / 2);
            for (Stage *x : { &wb, &wbi })
                x->init(n, T * C / 2);
            if (sh)
            {
                for (Stage *x : { &sta, &stb, &stai, &stbi })
                    x->init(n, T * E);
                for (Stage *x : { &swa, &swai })
                    x->init(n, T * R / 2);
                for (Stage *x : { &swb, &swbi })
                    x->init(n, T * C / 2);
            }
            qc.init(n, 4 * T);
#pragma omp parallel for
            for (uint32_t d = 0; d < n; d++)
            {
                const uint32_t blk = d % k;
                const vector<const NT *> &lst = lists[d / k];
                for (size_t t = 0; t < lst.size(); t++)
                {
                    const NT &x = *lst[t];
                    for (uint32_t cl = 0; cl < ca; cl++)
                        for (uint32_t r = 0; r < R; r++)
                        {
                            const size_t src = (size_t)(blk * ca + cl) * R + r, dst = t * E + (size_t)cl * R + r;
                            ta.at(d)[dst] = x.twA[src];
                            tai.at(d)[dst] = x.twAi[src];
                            if (sh)
                            {
                                sta.at(d)[dst] = x.sA[src];
                                stai.at(d)[dst] = x.sAi[src];
                            }
                        }
                    for (uint32_t rl = 0; rl < rb; rl++)
                        for (uint32_t c = 0; c < C; c++)
                        {
                            const size_t src = (size_t)(blk * rb + rl) * C + c, dst = t * E + (size_t)rl * C + c;
                            tb.at(d)[dst] = x.twB[src];
                            tbi.at(d)[dst] = x.twBi[src];
                            if (sh)
                            {
                                stb.at(d)[dst] = x.sB[src];
                                stbi.at(d)[dst] = x.sBi[src];
                            }
                        }
                    memcpy(wa.at(d) + t * R / 2, x.WR.data(), R / 2 * 8);
                    memcpy(wai.at(d) + t * R / 2, x.WRi.data(), R / 2 * 8);
                    memcpy(wb.at(d) + t * C / 2, x.WC.data(), C / 2 * 8);
                    memcpy(wbi.at(d) + t * C / 2, x.WCi.data(), C / 2 * 8);
                    if (sh)
                    {
                        memcpy(swa.at(d) + t * R / 2, x.sWR.data(), R / 2 * 8);
                        memcpy(swai.at(d) + t * R / 2, x.sWRi.data(), R / 2 * 8);
                        memcpy(swb.at(d) + t * C / 2, x.sWC.data(), C / 2 * 8);
                        memcpy(swbi.at(d) + t * C / 2, x.sWCi.data(), C / 2 * 8);
                    }
                    qc.at(d)[t] = x.q;
                    for (int y = 0; y < 3; y++)
                        qc.at(d)[T + 3 * t + y] = x.cr[y];
                }
            }
            CatScope cs(CAT_KEYTAB);
            push(ta.ptrs(n), m.TWA, m.Z);
            push(tb.ptrs(n), m.TWB, m.Z);
            push(tai.ptrs(n), m.TWAi, m.Z);
            push(tbi.ptrs(n), m.TWBi, m.Z);
            push(wa.ptrs(n), m.WA, m.RW);
            push(wb.ptrs(n), m.WB, m.CW);
            push(wai.ptrs(n), m.WAi, m.RW);
            push(wbi.ptrs(n), m.WBi, m.CW);
            if (sh)
            {
                push(sta.ptrs(n), m.sTWA, m.Z);
                push(stb.ptrs(n), m.sTWB, m.Z);
                push(stai.ptrs(n), m.sTWAi, m.Z);
                push(stbi.ptrs(n), m.sTWBi, m.Z);
                push(swa.ptrs(n), m.sWA, m.RW);
                push(swb.ptrs(n), m.sWB, m.CW);
                push(swai.ptrs(n), m.sWAi, m.RW);
                push(swbi.ptrs(n), m.sWBi, m.CW);
            }
            push(qc.ptrs(n), m.OQ, 32 * T);
            S.table_pushes++;
        };
        auto step = [&](uint32_t op, uint32_t rows, uint32_t mm, uint64_t in, uint64_t out, uint64_t tw, uint64_t w,
                        uint64_t tws, uint64_t ws) {
            ntb_step s{};
            s.op = op;
            s.rows = rows;
            s.m = mm;
            s.logm = ilog2(mm);
            s.off_in = in;
            s.off_out = out;
            s.off_tw = tw;
            s.off_w = w;
            s.off_tws = tws;
            s.off_ws = ws;
            return s;
        };
        /* one launch round: jl[g][r] = job of group g, slot r; tx[g][r] = its table index */
        auto run_round = [&](const vector<vector<size_t>> &jl, const vector<vector<uint32_t>> &tx, size_t T,
                             const TM &m) {
            uint32_t Rn = 0;
            for (auto &v : jl)
                Rn = std::max<uint32_t>(Rn, (uint32_t)v.size());
            if (!Rn)
                return;
            auto job = [&](uint32_t g, uint32_t r) -> long {
                return r < jl[g].size() ? (long)jl[g][r] : -1;
            };
            const uint64_t D0 = 0, D1 = (uint64_t)Rn * E * 8, OTID = (local ? 2 : 1) * (uint64_t)Rn * E * 8;
            Stage tidv(17);
            tidv.init(n, (Rn + 1) / 2);
            for (uint32_t d = 0; d < n; d++)
            {
                uint32_t *t = (uint32_t *)tidv.at(d);
                for (uint32_t r = 0; r < Rn; r++)
                    t[r] = r < tx[d / k].size() ? tx[d / k][r] : 0;
            }
            push(tidv.ptrs(n), OTID, ((Rn + 1) / 2) * 8);
            ntt_batch_s_context c{};
            c.limbs = Rn;
            c.ntab = (uint32_t)T;
            c.off_q = m.OQ;
            c.off_cr = m.OCR;
            c.off_tid = OTID;
            Stage A(18), B(19);
            A.init(n, (size_t)Rn * E);
            B.init(n, (size_t)Rn * E);
            if (!inverse)
            {
#pragma omp parallel for
                for (uint32_t d = 0; d < n; d++)
                {
                    const uint32_t blk = d % k;
                    for (uint32_t r = 0; r < Rn; r++)
                    {
                        const long j = job(d / k, r);
                        if (j < 0)
                            continue;
                        uint64_t *o = A.at(d) + (size_t)r * E;
                        const uint64_t *x = polys[j];
                        for (uint32_t cl = 0; cl < ca; cl++)
                            for (uint32_t rr = 0; rr < R; rr++)
                                o[(size_t)cl * R + rr] = x[(size_t)C * rr + blk * ca + cl];
                    }
                }
            }
            else
            {
#pragma omp parallel for
                for (uint32_t d = 0; d < n; d++)
                {
                    const uint32_t blk = d % k;
                    for (uint32_t r = 0; r < Rn; r++)
                    {
                        const long j = job(d / k, r);
                        if (j < 0)
                            continue;
                        uint64_t *o = B.at(d) + (size_t)r * E;
                        const uint64_t *X = polys[j];
                        for (uint32_t rl = 0; rl < rb; rl++)
                            for (uint32_t kc = 0; kc < C; kc++)
                                o[(size_t)rl * C + kc] = X[br[blk * rb + rl + (size_t)R * kc]];
                    }
                }
            }
            if (local)
            {
                c.nsteps = 3 | (sh ? (1u << 16) : 0u);
                if (!inverse)
                {
                    c.step[0] = step(NTB_ROWS_PRE, C, R, D0, 0, m.TWA, m.WA, m.sTWA, m.sWA);
                    c.step[1] = step(NTB_TRANSPOSE, C, R, D0, D1, 0, 0, 0, 0);
                    c.step[2] = step(NTB_ROWS_PRE, R, C, D1, 0, m.TWB, m.WB, m.sTWB, m.sWB);
                    push(A.ptrs(n), D0, (uint64_t)Rn * E * 8, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                    bcast("NTB_CTX", 0, &c, sizeof(c));
                    launch();
                    pull(B.ptrs(n), D1, (uint64_t)Rn * E * 8);
                }
                else
                {
                    c.step[0] = step(NTB_ROWS_POST, R, C, D1, 0, m.TWBi, m.WBi, m.sTWBi, m.sWBi);
                    c.step[1] = step(NTB_TRANSPOSE, R, C, D1, D0, 0, 0, 0, 0);
                    c.step[2] = step(NTB_ROWS_POST, C, R, D0, 0, m.TWAi, m.WAi, m.sTWAi, m.sWAi);
                    push(B.ptrs(n), D1, (uint64_t)Rn * E * 8, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                    bcast("NTB_CTX", 0, &c, sizeof(c));
                    launch();
                    pull(A.ptrs(n), D0, (uint64_t)Rn * E * 8);
                }
            }
            else
            {
                c.nsteps = 1 | (sh ? (1u << 16) : 0u);
                auto a2b = [&]() {
#pragma omp parallel for collapse(2)
                    for (uint32_t g = 0; g < G; g++)
                        for (uint32_t db = 0; db < k; db++)
                            for (uint32_t r = 0; r < Rn; r++)
                            {
                                uint64_t *o = B.at(g * k + db) + (size_t)r * E;
                                for (uint32_t rl = 0; rl < rb; rl++)
                                {
                                    const uint32_t kr = db * rb + rl;
                                    for (uint32_t cc = 0; cc < C; cc++)
                                        o[(size_t)rl * C + cc] =
                                            A.at(g * k + cc / ca)[(size_t)r * E + (size_t)(cc % ca) * R + kr];
                                }
                            }
                };
                auto b2a = [&]() {
#pragma omp parallel for collapse(2)
                    for (uint32_t g = 0; g < G; g++)
                        for (uint32_t da = 0; da < k; da++)
                            for (uint32_t r = 0; r < Rn; r++)
                            {
                                uint64_t *o = A.at(g * k + da) + (size_t)r * E;
                                for (uint32_t cl = 0; cl < ca; cl++)
                                {
                                    const uint32_t cc = da * ca + cl;
                                    for (uint32_t rr = 0; rr < R; rr++)
                                        o[(size_t)cl * R + rr] =
                                            B.at(g * k + rr / rb)[(size_t)r * E + (size_t)(rr % rb) * C + cc];
                                }
                            }
                };
                if (!inverse)
                {
                    c.step[0] = step(NTB_ROWS_PRE, ca, R, D0, 0, m.TWA, m.WA, m.sTWA, m.sWA);
                    push(A.ptrs(n), D0, (uint64_t)Rn * E * 8, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                    bcast("NTB_CTX", 0, &c, sizeof(c));
                    launch();
                    const double x0 = now_ms();
                    pull(A.ptrs(n), D0, (uint64_t)Rn * E * 8, CAT_TRANS);
                    const double h0 = now_ms();
                    a2b();
                    S.r_trans += now_ms() - h0;
                    push(B.ptrs(n), D0, (uint64_t)Rn * E * 8, DPU_MRAM_HEAP_POINTER_NAME, CAT_TRANS);
                    S.xchg += now_ms() - x0;
                    c.step[0] = step(NTB_ROWS_PRE, rb, C, D0, 0, m.TWB, m.WB, m.sTWB, m.sWB);
                    bcast("NTB_CTX", 0, &c, sizeof(c));
                    launch();
                    pull(B.ptrs(n), D0, (uint64_t)Rn * E * 8);
                }
                else
                {
                    c.step[0] = step(NTB_ROWS_POST, rb, C, D0, 0, m.TWBi, m.WBi, m.sTWBi, m.sWBi);
                    push(B.ptrs(n), D0, (uint64_t)Rn * E * 8, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                    bcast("NTB_CTX", 0, &c, sizeof(c));
                    launch();
                    const double x0 = now_ms();
                    pull(B.ptrs(n), D0, (uint64_t)Rn * E * 8, CAT_TRANS);
                    const double h0 = now_ms();
                    b2a();
                    S.r_trans += now_ms() - h0;
                    push(A.ptrs(n), D0, (uint64_t)Rn * E * 8, DPU_MRAM_HEAP_POINTER_NAME, CAT_TRANS);
                    S.xchg += now_ms() - x0;
                    c.step[0] = step(NTB_ROWS_POST, ca, R, D0, 0, m.TWAi, m.WAi, m.sTWAi, m.sWAi);
                    bcast("NTB_CTX", 0, &c, sizeof(c));
                    launch();
                    pull(A.ptrs(n), D0, (uint64_t)Rn * E * 8);
                }
            }
            if (!inverse)
            {
#pragma omp parallel for
                for (uint32_t d = 0; d < n; d++)
                {
                    const uint32_t blk = d % k;
                    for (uint32_t r = 0; r < Rn; r++)
                    {
                        const long j = job(d / k, r);
                        if (j < 0)
                            continue;
                        const uint64_t *o = B.at(d) + (size_t)r * E;
                        uint64_t *X = polys[j];
                        for (uint32_t rl = 0; rl < rb; rl++)
                            for (uint32_t kc = 0; kc < C; kc++)
                                X[br[blk * rb + rl + (size_t)R * kc]] = o[(size_t)rl * C + kc];
                    }
                }
            }
            else
            {
#pragma omp parallel for
                for (uint32_t d = 0; d < n; d++)
                {
                    const uint32_t blk = d % k;
                    for (uint32_t r = 0; r < Rn; r++)
                    {
                        const long j = job(d / k, r);
                        if (j < 0)
                            continue;
                        const uint64_t *o = A.at(d) + (size_t)r * E;
                        uint64_t *x = polys[j];
                        for (uint32_t cl = 0; cl < ca; cl++)
                            for (uint32_t rr = 0; rr < R; rr++)
                                x[(size_t)C * rr + blk * ca + cl] = o[(size_t)cl * R + rr];
                    }
                }
            }
        };
        use("upmem_ntt_batch_s"); /* MRAM transfers need a loaded program; MRAM survives later loads */

        if (mods.size() <= Tmax)
        {
            /* every group holds the tables of all moduli: keep the resident list and
               add the missing moduli (as the backend keeps several table sets resident) */
            vector<const NT *> tl;
            if (P.tab_epoch == P.epoch && P.tab_sh == sh)
                for (const void *x : P.tab_tag)
                    tl.push_back((const NT *)x);
            bool have = !tl.empty();
            for (const NT *x : mods)
                if (have && find(tl.begin(), tl.end(), x) == tl.end())
                    have = false;
            if (!have)
            {
                for (const NT *x : mods)
                    if (find(tl.begin(), tl.end(), x) == tl.end())
                        tl.push_back(x);
                if (tl.size() > Tmax)
                    tl = mods;
            }
            const size_t T = tl.size();
            const TM m = tmap(T);
            if (!have)
            {
                push_tables(vector<vector<const NT *>>(G, tl), T, m);
                P.tab_tag.assign(tl.begin(), tl.end());
                P.tab_sh = sh;
                P.tab_epoch = P.epoch;
            }
            vector<uint32_t> tpos(mods.size());
            for (size_t x = 0; x < mods.size(); x++)
                tpos[x] = (uint32_t)(find(tl.begin(), tl.end(), mods[x]) - tl.begin());
            for (size_t b0 = 0; b0 < J; b0 += (size_t)G * Rw)
            {
                const size_t cnt = std::min(J - b0, (size_t)G * Rw);
                vector<vector<size_t>> jl(G);
                vector<vector<uint32_t>> tx(G);
                for (size_t i = 0; i < cnt; i++)
                {
                    const size_t j = b0 + i;
                    jl[i % G].push_back(j);
                    tx[i % G].push_back(tpos[job_mod[j]]);
                }
                run_round(jl, tx, T, m);
            }
            return;
        }
        /* the tables of all moduli do not fit one DPU: every round gives each group
           its own moduli (at most Tmax) and up to Rw of their jobs, so all groups work */
        vector<vector<size_t>> q(mods.size());
        for (size_t j = 0; j < J; j++)
            q[job_mod[j]].push_back(j);
        vector<size_t> head(mods.size(), 0);
        size_t pending = J, cursor = 0;
        const TM m = tmap(Tmax);
        while (pending)
        {
            vector<vector<size_t>> jl(G);
            vector<vector<uint32_t>> tx(G);
            vector<vector<const NT *>> lists(G);
            /* balance: every group takes at most its share of the pending jobs */
            const size_t tgt = std::min(Rw, (pending + G - 1) / G);
            for (uint32_t g = 0; g < G && pending; g++)
            {
                for (size_t tries = 0; tries < mods.size() && jl[g].size() < tgt && lists[g].size() < Tmax; tries++)
                {
                    const size_t mi = cursor;
                    if (head[mi] >= q[mi].size())
                    {
                        cursor = (cursor + 1) % mods.size();
                        continue;
                    }
                    const uint32_t t = (uint32_t)lists[g].size();
                    lists[g].push_back(mods[mi]);
                    while (head[mi] < q[mi].size() && jl[g].size() < tgt)
                    {
                        jl[g].push_back(q[mi][head[mi]++]);
                        tx[g].push_back(t);
                        pending--;
                    }
                    if (head[mi] >= q[mi].size())
                        cursor = (cursor + 1) % mods.size();
                }
            }
            push_tables(lists, Tmax, m);
            run_round(jl, tx, Tmax, m);
        }
        P.tab_epoch = ~0ull; /* the resident tables now differ per group */
    }

    /* Element-wise */

    struct Row
    {
        uint64_t *a0 = nullptr, *a1 = nullptr;
        const uint64_t *b0 = nullptr, *b1 = nullptr;
        uint64_t *o2 = nullptr;
        const Modulus *q = nullptr;
        uint64_t s = 0;
    };

    static map<const uint64_t *, vector<uint64_t>> g_shoup;

    static const uint64_t *shoup_of(const uint64_t *p, const Modulus &q, size_t N)
    {
        auto &v = g_shoup[p];
        if (v.size() != N)
        {
            v.resize(N);
            for (size_t i = 0; i < N; i++)
                v[i] = shoup(p[i], q.value());
        }
        return v.data();
    }

    /* rows of two limb polynomials (a0, a1) with second operands (b0, b1); row r on
       DPU group r % G, slot r / G of a launch */
    static void ew(int mode, const vector<Row> &rows, size_t N)
    {
        if (rows.empty())
            return;
        const uint32_t k = P.k, G = P.G, n = P.n;
        const size_t M = N / k;
        if (M % EW_BS)
            throw Infeasible("ew: slice not a multiple of the kernel block");
        const uint64_t S1 = M * 8;
        const bool needb0 = mode != EW_SMUL && mode != EW_NEG,
                   needb1 = mode == EW_ADD || mode == EW_SUB || mode == EW_CMUL3;
        const bool sh = (mode == EW_PMUL || mode == EW_SMUL) && use_shoup();
        const bool b1slot = needb1 || (mode == EW_PMUL && sh);
        const uint64_t cap = std::min<uint64_t>(64, WORK_CAP / (4 * S1 + 48));
        if (!cap)
            throw Infeasible("ew: one row exceeds the work area");
        use("upmem_ew_tile");
        const uint64_t *z = zeros(M);
        vector<const uint64_t *> bs(rows.size(), nullptr);
        if (mode == EW_PMUL && sh)
            for (size_t r = 0; r < rows.size(); r++)
                if (rows[r].b0)
                    bs[r] = shoup_of(rows[r].b0, *rows[r].q, N);
        for (size_t base = 0; base < rows.size(); base += (size_t)G * cap)
        {
            const size_t cnt = std::min<size_t>(rows.size() - base, (size_t)G * cap);
            const uint32_t Rn = (uint32_t)((cnt + G - 1) / G);
            const uint64_t RS = Rn * S1, T = 4 * RS;
            ew_tile_context c{};
            c.mode = mode;
            c.rows = Rn;
            c.M = (uint32_t)M;
            c.shoup = sh ? 1 : 0;
            c.off_a0 = 0;
            c.off_a1 = RS;
            c.off_b0 = 2 * RS;
            c.off_b1 = 3 * RS;
            c.off_bs = 3 * RS;
            c.off_o0 = 0;
            c.off_o1 = RS;
            c.off_o2 = 2 * RS;
            c.off_q = T;
            c.off_cr = T + 8 * Rn;
            c.off_s = T + 32 * Rn;
            c.off_ss = T + 40 * Rn;
            /* row tables (small), then every slot moved straight between the
               ciphertexts in host memory and MRAM, one transfer per slot and operand */
            Stage tb(20);
            tb.init(n, (size_t)Rn * 6);
            auto row_of = [&](uint32_t d, uint32_t j) -> const Row * {
                const size_t i = (size_t)j * G + d / k;
                return i < cnt ? &rows[base + i] : nullptr;
            };
            for (uint32_t d = 0; d < n; d++)
            {
                uint64_t *t = tb.at(d);
                for (uint32_t j = 0; j < Rn; j++)
                {
                    const Row *w = row_of(d, j);
                    const Row &wt = w ? *w : rows[base];
                    auto cr = wt.q->const_ratio();
                    t[j] = wt.q->value();
                    t[Rn + 3 * j] = cr[0];
                    t[Rn + 3 * j + 1] = cr[1];
                    t[Rn + 3 * j + 2] = cr[2];
                    t[4 * Rn + j] = wt.s;
                    t[5 * Rn + j] = shoup(wt.s % wt.q->value(), wt.q->value());
                }
            }
            push(tb.ptrs(n), T, 48 * Rn);
            vector<const void *> pa0(n), pa1(n), pb0(n), pb1(n);
            for (uint32_t j = 0; j < Rn; j++)
            {
                for (uint32_t d = 0; d < n; d++)
                {
                    const size_t off = (size_t)(d % k) * M;
                    const Row *w = row_of(d, j);
                    const size_t r = w ? (size_t)(w - rows.data()) : 0;
                    pa0[d] = (w && w->a0) ? (const void *)(w->a0 + off) : z;
                    pa1[d] = (w && w->a1) ? (const void *)(w->a1 + off) : z;
                    pb0[d] = (w && w->b0) ? (const void *)(w->b0 + off) : z;
                    pb1[d] = (mode == EW_PMUL && sh) ? ((w && bs[r]) ? (const void *)(bs[r] + off) : z)
                                                     : ((w && w->b1) ? (const void *)(w->b1 + off) : z);
                }
                push(pa0, (uint64_t)j * S1, S1, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                push(pa1, RS + (uint64_t)j * S1, S1, DPU_MRAM_HEAP_POINTER_NAME, g_incat);
                if (needb0)
                    push(pb0, 2 * RS + (uint64_t)j * S1, S1);
                if (b1slot)
                    push(pb1, 3 * RS + (uint64_t)j * S1, S1);
            }
            bcast("EW_CTX", 0, &c, sizeof(c));
            launch();
            for (uint32_t j = 0; j < Rn; j++)
            {
                for (uint32_t d = 0; d < n; d++)
                {
                    const size_t off = (size_t)(d % k) * M;
                    const Row *w = row_of(d, j);
                    pa0[d] = (w && w->a0) ? (const void *)(w->a0 + off) : sink(d, 3 * M);
                    pa1[d] = (w && w->a1) ? (const void *)(w->a1 + off) : sink(d, 3 * M) + M;
                    pb0[d] = (w && w->o2) ? (const void *)(w->o2 + off) : sink(d, 3 * M) + 2 * M;
                }
                pull(pa0, (uint64_t)j * S1, S1);
                pull(pa1, RS + (uint64_t)j * S1, S1);
                if (mode == EW_CMUL3)
                    pull(pb0, 2 * RS + (uint64_t)j * S1, S1);
            }
        }
    }

    /* Divide by the last modulus */

    static void divide_last(
        const vector<uint64_t *> &last, const NTTTables *last_tab, const vector<vector<uint64_t *>> &limbs,
        const vector<const NTTTables *> &tabs, const vector<uint64_t> &inv, const vector<vector<uint64_t *>> *add,
        size_t N)
    {
        const size_t C = last.size(), I = tabs.size();
        if (!C)
            return;
        const Modulus &ql = last_tab->modulus();
        const uint64_t half = ql.value() >> 1;
        ntt(last, vector<const NTTTables *>(C, last_tab), true);
        vector<uint64_t> hv(N, half);
        vector<Row> rows;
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
        ew(EW_ADD, rows, N);
        vector<uint64_t> t(C * I * N), hq(I * N);
        auto T = [&](size_t c, size_t i) {
            return t.data() + (c * I + i) * N;
        };
        const double h0 = now_ms();
#pragma omp parallel for
        for (size_t x = 0; x < C * I; x++)
            memcpy(T(x / I, x % I), last[x / I], N * 8);
        S.r_repl += now_ms() - h0;
        for (size_t i = 0; i < I; i++)
            fill(hq.data() + i * N, hq.data() + (i + 1) * N, half % tabs[i]->modulus().value());
        vector<Row> red, sub, dif, mul, acc;
        for (size_t i = 0; i < I; i++)
            for (size_t c = 0; c < C; c += 2)
            {
                const bool two = c + 1 < C;
                Row w;
                w.a0 = T(c, i);
                w.a1 = two ? T(c + 1, i) : nullptr;
                w.q = &tabs[i]->modulus();
                w.s = 1;
                if (ql.value() > w.q->value())
                    red.push_back(w);
                w.b0 = w.b1 = hq.data() + i * N;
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
        ew(EW_SMUL, red, N);
        {
            InCatScope ic(CAT_REPL); /* first push of the copies of the last limb to every other limb */
            ew(EW_SUB, sub, N);
        }
        vector<uint64_t *> tp(C * I);
        vector<const NTTTables *> tt(C * I);
        for (size_t x = 0; x < C * I; x++)
        {
            tp[x] = T(x / I, x % I);
            tt[x] = tabs[x % I];
        }
        ntt(tp, tt, false);
        ew(EW_SUB, dif, N);
        ew(EW_SMUL, mul, N);
        if (add)
            ew(EW_ADD, acc, N);
    }

    /* BConv */

    static uint64_t mm128(uint64_t a, uint64_t b, uint64_t q)
    {
        return (uint64_t)(((unsigned __int128)a * b) % q);
    }

    /* accumulate on the DPUs, as the backend: out row r (a0) = sum over t of
       terms[t][r] (b0); every term is pushed once and the sum is pulled once */
    static void accumulate(const vector<Row> &out, const vector<vector<Row>> &terms, size_t N)
    {
        if (out.empty() || terms.empty())
            return;
        if (terms.size() == 1)
        {
            for (size_t r = 0; r < out.size(); r++)
                memcpy(out[r].a0, terms[0][r].b0, N * 8);
            return;
        }
        const uint32_t k = P.k, G = P.G, n = P.n;
        const size_t M = N / k;
        const uint64_t S1 = M * 8;
        const uint64_t cap = std::min<uint64_t>(64, WORK_CAP / (4 * S1 + 48));
        use("upmem_ew_tile");
        const uint64_t *z = zeros(M);
        for (size_t base = 0; base < out.size(); base += (size_t)G * cap)
        {
            const size_t cnt = std::min<size_t>(out.size() - base, (size_t)G * cap);
            const uint32_t Rn = (uint32_t)((cnt + G - 1) / G);
            const uint64_t RS = Rn * S1, T = 4 * RS;
            ew_tile_context c{};
            c.mode = EW_ADD;
            c.rows = Rn;
            c.M = (uint32_t)M;
            c.off_a0 = 0;
            c.off_a1 = RS;
            c.off_b0 = 2 * RS;
            c.off_b1 = 3 * RS;
            c.off_bs = 3 * RS;
            c.off_o0 = 0;
            c.off_o1 = RS;
            c.off_o2 = 2 * RS;
            c.off_q = T;
            c.off_cr = T + 8 * Rn;
            c.off_s = T + 32 * Rn;
            c.off_ss = T + 40 * Rn;
            auto idx = [&](uint32_t d, uint32_t j) -> long {
                const size_t i = (size_t)j * G + d / k;
                return i < cnt ? (long)(base + i) : -1;
            };
            Stage tb(20);
            tb.init(n, (size_t)Rn * 6);
            for (uint32_t d = 0; d < n; d++)
                for (uint32_t j = 0; j < Rn; j++)
                {
                    const long r = idx(d, j);
                    const Modulus &q = *out[r < 0 ? base : (size_t)r].q;
                    auto cr = q.const_ratio();
                    uint64_t *t = tb.at(d);
                    t[j] = q.value();
                    t[Rn + 3 * j] = cr[0];
                    t[Rn + 3 * j + 1] = cr[1];
                    t[Rn + 3 * j + 2] = cr[2];
                    t[4 * Rn + j] = 0;
                    t[5 * Rn + j] = 0;
                }
            push(tb.ptrs(n), T, 48 * Rn, DPU_MRAM_HEAP_POINTER_NAME, CAT_STAGE);
            vector<const void *> pz(n, z), p(n);
            for (uint32_t j = 0; j < Rn; j++)
            {
                push(pz, RS + (uint64_t)j * S1, S1, DPU_MRAM_HEAP_POINTER_NAME, CAT_STAGE);
                push(pz, 3 * RS + (uint64_t)j * S1, S1, DPU_MRAM_HEAP_POINTER_NAME, CAT_STAGE);
            }
            bcast("EW_CTX", 0, &c, sizeof(c));
            for (size_t t = 0; t < terms.size(); t++)
            {
                for (uint32_t j = 0; j < Rn; j++)
                {
                    for (uint32_t d = 0; d < n; d++)
                    {
                        const long r = idx(d, j);
                        p[d] = (r >= 0 && terms[t][r].b0) ? (const void *)(terms[t][r].b0 + (size_t)(d % k) * M) : z;
                    }
                    push(p, (t == 0 ? 0 : 2 * RS) + (uint64_t)j * S1, S1);
                }
                if (t > 0)
                    launch();
            }
            for (uint32_t j = 0; j < Rn; j++)
            {
                for (uint32_t d = 0; d < n; d++)
                {
                    const long r = idx(d, j);
                    p[d] = r >= 0 ? (const void *)(out[r].a0 + (size_t)(d % k) * M) : sink(d, M);
                }
                pull(p, (uint64_t)j * S1, S1, CAT_STAGE);
            }
        }
    }

    /* fast base conversion of the L limbs of in (base ibase) to the K limbs of out (base obase) */
    static void bconv(
        const uint64_t *in, uint64_t *out, const vector<Modulus> &ibase, const vector<Modulus> &obase, size_t N)
    {
        const size_t L = ibase.size(), K = obase.size();
        const uint32_t k = P.k, G = P.G, n = P.n;
        const size_t Ms = N / k;
        if (K > 32)
            throw Infeasible("bconv: K > 32");
        const uint32_t Rn = (uint32_t)((L + G - 1) / G);
        const uint64_t W = 6 + 2 * K;
        const uint64_t off_x = 0, off_out = (uint64_t)Rn * Ms * 8, off_rc = off_out + K * Ms * 8,
                       off_p = off_rc + Rn * W * 8, off_crp = off_p + K * 8;
        if (off_crp + K * 24 > WORK_CAP)
            throw Infeasible("bconv: exceeds the work area");
        vector<uint64_t> qi(L), qhi(L), Mt(K * L), pj(K), crp(3 * K);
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
        use("upmem_bconv_partial_s");
        const bool sh = use_shoup();
        const uint64_t *z = zeros(Ms);
        Stage rc(21);
        rc.init(n, (size_t)Rn * W);
        for (uint32_t d = 0; d < n; d++)
        {
            const uint32_t g = d / k;
            for (uint32_t r = 0; r < Rn; r++)
            {
                const size_t i = (size_t)r * G + g, ii = i < L ? i : 0;
                uint64_t *w = rc.at(d) + (size_t)r * W;
                w[0] = qi[ii];
                w[1] = qhi[ii];
                w[2] = shoup(qhi[ii], qi[ii]);
                auto c = ibase[ii].const_ratio();
                w[3] = c[0];
                w[4] = c[1];
                w[5] = c[2];
                for (size_t j = 0; j < K; j++)
                {
                    w[6 + j] = Mt[j * L + ii];
                    w[6 + K + j] = shoup(Mt[j * L + ii], pj[j]);
                }
            }
        }
        bconv_partial_s_context c{};
        c.M = (uint32_t)Ms;
        c.K = (uint32_t)K;
        c.R = Rn;
        c.shoup = sh ? 1 : 0;
        c.off_x = off_x;
        c.off_out = off_out;
        c.off_rc = off_rc;
        c.off_p = off_p;
        c.off_crp = off_crp;
        vector<const void *> px(n);
        for (uint32_t r = 0; r < Rn; r++)
        {
            for (uint32_t d = 0; d < n; d++)
            {
                const size_t i = (size_t)r * G + d / k;
                px[d] = i < L ? (const void *)(in + i * N + (size_t)(d % k) * Ms)
                              : z; /* padding rows are zero: they add nothing */
            }
            push(px, off_x + (uint64_t)r * Ms * 8, Ms * 8);
        }
        push(rc.ptrs(n), off_rc, (uint64_t)Rn * W * 8);
        bcast(DPU_MRAM_HEAP_POINTER_NAME, off_p, pj.data(), K * 8);
        bcast(DPU_MRAM_HEAP_POINTER_NAME, off_crp, crp.data(), K * 24);
        bcast("BCPS_CTX", 0, &c, sizeof(c));
        launch();
        if (G == 1)
        {
            /* all input limbs on every DPU: the sums are complete */
            for (size_t j = 0; j < K; j++)
            {
                for (uint32_t d = 0; d < n; d++)
                    px[d] = out + j * N + (size_t)(d % k) * Ms;
                pull(px, off_out + j * Ms * 8, Ms * 8);
            }
            return;
        }
        /* partial sums of each group, then the sum over groups on the DPUs */
        const uint32_t gv = (uint32_t)std::min<size_t>(G, L);
        static vector<uint64_t> full;
        if (full.size() < (size_t)gv * K * N)
            full.resize((size_t)gv * K * N);
        for (size_t j = 0; j < K; j++)
        {
            for (uint32_t d = 0; d < n; d++)
            {
                const uint32_t g = d / k;
                px[d] = g < gv ? (const void *)(&full[((size_t)g * K + j) * N + (size_t)(d % k) * Ms]) : sink(d, Ms);
            }
            pull(px, off_out + j * Ms * 8, Ms * 8, CAT_REPL); /* partial sums leave the DPUs of their input limb */
        }
        vector<Row> outr(K);
        vector<vector<Row>> terms(gv, vector<Row>(K));
        for (size_t j = 0; j < K; j++)
        {
            outr[j].a0 = out + j * N;
            outr[j].q = &obase[j];
            for (uint32_t g = 0; g < gv; g++)
            {
                terms[g][j].b0 = &full[((size_t)g * K + j) * N];
                terms[g][j].q = &obase[j];
            }
        }
        CatScope cs(CAT_REPL); /* the partial sums travel to the DPUs of their output limb */
        accumulate(outr, terms, N);
    }

    /* Key multiply */

    static uint64_t mix(uint64_t h, uint64_t v)
    {
        return (h ^ v) * 0x100000001b3ull + (h >> 29);
    }

    /* key-switching operand as the backend's KsOperand: for every output modulus I
       and slice s, the decomp digit slices are contiguous ([I][s][J][Ms]) */
    struct KsOp
    {
        size_t rns = 0, decomp = 0, N = 0, k = 0, Ms = 0;
        vector<uint64_t> buf;

        KsOp(size_t rns_, size_t decomp_, size_t N_) : rns(rns_), decomp(decomp_), N(N_), k(P.k), Ms(N_ / P.k)
        {
            buf.resize(rns * k * decomp * Ms);
        }

        void scatter(size_t I, size_t J, const uint64_t *full)
        {
            for (size_t s = 0; s < k; s++)
                memcpy(buf.data() + ((I * k + s) * decomp + J) * Ms, full + s * Ms, Ms * 8);
        }

        const uint64_t *slice(size_t I, size_t s) const
        {
            return buf.data() + (I * k + s) * decomp * Ms;
        }
    };

    /* acc0[I], acc1[I] = sum_J op[I][J] * key[J].data(c)[key_index[I]] mod qs[I], for every output modulus I */
    static void ksmul(
        const KsOp &op, const vector<PublicKey> &key, const vector<size_t> &key_index, const vector<Modulus> &qs,
        uint64_t *acc0, uint64_t *acc1)
    {
        const size_t rns = op.rns, decomp = op.decomp, N = op.N, Ms = op.Ms;
        const uint32_t k = P.k, G = P.G, n = P.n;
        if (op.k != k)
            throw runtime_error("ksmul: operand built for another layout");
        if (Ms % KST_BS)
            throw Infeasible("ksmul: slice not a multiple of the kernel block");
        const uint64_t B = decomp * Ms * 8;
        bool sh = use_shoup();
        uint64_t SLOT = (sh ? 4 : 2) * B;
        if (SLOT > KEYS_END - KEYS)
        {
            sh = false;
            SLOT = 2 * B;
        }
        if (SLOT > KEYS_END - KEYS)
            throw Infeasible("ksmul: one key row exceeds the key region");
        const uint32_t Rall = (uint32_t)((rns + G - 1) / G);
        uint32_t Rc = Rall;
        while (Rc > 1 && ((uint64_t)Rc * (B + 2 * Ms * 8 + sizeof(kst_s_row)) > WORK_CAP ||
                          (uint64_t)Rc * SLOT > KEYS_END - KEYS))
            Rc--;
        if ((uint64_t)Rc * (B + 2 * Ms * 8 + sizeof(kst_s_row)) > WORK_CAP)
            throw Infeasible("ksmul: one row exceeds the work area");
        const bool all_resident = (uint64_t)Rall * SLOT <= KEYS_END - KEYS;
        use("upmem_ksmul_tile_s");
        const uint64_t *z = zeros(decomp * Ms);
        for (uint32_t s0 = 0; s0 < Rall; s0 += Rc)
        {
            const uint32_t Rn = std::min(Rc, Rall - s0);
            auto modulus_of = [&](uint32_t g, uint32_t r) -> long {
                const size_t I = (size_t)(s0 + r) * G + g;
                return I < rns ? (long)I : -1;
            };
            uint64_t id = mix(0xcbf29ce484222325ull, (uint64_t)(uintptr_t)key[0].data().data());
            id = mix(id, decomp);
            id = mix(id, N);
            id = mix(id, s0);
            id = mix(id, Rn);
            id = mix(id, P.epoch);
            id = mix(id, sh);
            for (size_t I = 0; I < rns; I++)
                id = mix(id, key_index[I]);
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
                /* the scratch slot sits at the end of the key region, and a key stays resident only
                   while a scratch slot of its size still fits behind it, so a key that does not fit
                   never overwrites a resident one (the backend's key-cache fix) */
                const uint64_t scratch = KEYS_END - (uint64_t)Rn * SLOT;
                const bool resident = all_resident && P.key_top + (uint64_t)Rn * SLOT <= scratch;
                off = resident ? P.key_top : scratch;
                Stage kb(22); /* ksmul loads its kernel above, before this push */
                kb.init(n, (size_t)Rn * SLOT / 8);
#pragma omp parallel for
                for (uint32_t d = 0; d < n; d++)
                {
                    const uint32_t g = d / k, blk = d % k;
                    for (uint32_t r = 0; r < Rn; r++)
                    {
                        const long I = modulus_of(g, r);
                        const size_t Ir = I < 0 ? 0 : (size_t)I;
                        const uint64_t qv = qs[Ir].value();
                        uint64_t *base = kb.at(d) + (size_t)r * SLOT / 8;
                        for (size_t J = 0; J < decomp; J++)
                            for (int c = 0; c < 2; c++)
                            {
                                const uint64_t *src = key[J].data().data(c) + key_index[Ir] * N + (size_t)blk * Ms;
                                uint64_t *v = base + ((size_t)(sh ? 2 * c : c) * decomp + J) * Ms;
                                memcpy(v, src, Ms * 8);
                                if (sh)
                                {
                                    uint64_t *vs = base + ((size_t)(2 * c + 1) * decomp + J) * Ms;
                                    for (size_t m = 0; m < Ms; m++)
                                        vs[m] = shoup(src[m], qv);
                                }
                            }
                    }
                }
                push(kb.ptrs(n), off, (uint64_t)Rn * SLOT, DPU_MRAM_HEAP_POINTER_NAME, CAT_KEYTAB);
                if (resident)
                {
                    P.key_top += (uint64_t)Rn * SLOT;
                    P.keys.push_back({ id, off });
                }
                S.key_pushes++;
            }
            else
                S.key_hits++;
            const uint64_t OUT = (uint64_t)Rn * B, ROWS = OUT + (uint64_t)Rn * 2 * Ms * 8;
            Stage rows(23);
            rows.init(n, (size_t)Rn * sizeof(kst_s_row) / 8);
            for (uint32_t d = 0; d < n; d++)
                for (uint32_t r = 0; r < Rn; r++)
                {
                    const long I = modulus_of(d / k, r);
                    const size_t Ir = I < 0 ? 0 : (size_t)I;
                    kst_s_row &w = ((kst_s_row *)rows.at(d))[r];
                    w = kst_s_row{};
                    w.modulus = qs[Ir].value();
                    auto cr = qs[Ir].const_ratio();
                    for (int x = 0; x < 3; x++)
                        w.const_ratio[x] = cr[x];
                    const uint64_t kr = off + (uint64_t)r * SLOT;
                    w.off_op = (uint64_t)r * B;
                    w.off_k0 = kr;
                    w.off_k0s = kr + B;
                    w.off_k1 = sh ? kr + 2 * B : kr + B;
                    w.off_k1s = kr + 3 * B;
                    w.off_out = OUT + (uint64_t)r * 2 * Ms * 8;
                }
            push(rows.ptrs(n), ROWS, (uint64_t)Rn * sizeof(kst_s_row));
            vector<const void *> p(n);
            for (uint32_t r = 0; r < Rn; r++)
            {
                for (uint32_t d = 0; d < n; d++)
                {
                    const long I = modulus_of(d / k, r);
                    p[d] = I >= 0 ? (const void *)op.slice((size_t)I, d % k) : z;
                }
                push(p, (uint64_t)r * B, B);
            }
            ksmul_tile_s_context c{};
            c.R = Rn;
            c.M = (uint32_t)Ms;
            c.L = (uint32_t)decomp;
            c.mode = sh ? KST_SHOUP_K : KST_BARRETT;
            c.off_rows = ROWS;
            bcast("KST_S_CTX", 0, &c, sizeof(c));
            launch();
            for (uint32_t r = 0; r < Rn; r++)
                for (int cc = 0; cc < 2; cc++)
                {
                    for (uint32_t d = 0; d < n; d++)
                    {
                        const long I = modulus_of(d / k, r);
                        p[d] = I >= 0 ? (const void *)((cc ? acc1 : acc0) + (size_t)I * N + (size_t)(d % k) * Ms)
                                      : sink(d, Ms);
                    }
                    pull(p, OUT + (uint64_t)r * 2 * Ms * 8 + (uint64_t)cc * Ms * 8, Ms * 8);
                }
        }
    }

    /* Automorphism */

    /* out[l][i] = in[l][T[i]] for L limbs: each DPU permutes its slices with a
       resident local table, and the result pull routes every slice to its
       destination slice (the Galois map moves whole slices) */
    static void automorph(const uint64_t *in, uint64_t *out, const uint32_t *T, size_t N, size_t L)
    {
        const uint32_t k = P.k, G = P.G, n = P.n;
        const size_t M = N / k;
        const uint64_t TS = (M * 4 + 7) & ~7ull;
        if (TAUTO + TS > (64ull << 20) - (64 << 10))
            throw Infeasible("automorph: table exceeds the MRAM map");
        use("upmem_auto_rows");
        if (!(P.auto_epoch == P.epoch && P.auto_T.size() == N && equal(T, T + N, P.auto_T.begin())))
        {
            P.dst.assign(k, 0);
            P.loc.assign(N, 0);
            for (uint32_t t = 0; t < k; t++)
            {
                const uint32_t s = T[(size_t)t * M] / (uint32_t)M;
                P.dst[s] = t;
                for (size_t r = 0; r < M; r++)
                {
                    const uint32_t x = T[(size_t)t * M + r];
                    if (x / M != s)
                        throw runtime_error("automorph: map does not move whole slices");
                    P.loc[(size_t)s * M + r] = x - s * (uint32_t)M;
                }
            }
            vector<const void *> pt(n);
            for (uint32_t d = 0; d < n; d++)
                pt[d] = P.loc.data() + (size_t)(d % k) * M;
            push(pt, TAUTO, TS, DPU_MRAM_HEAP_POINTER_NAME, CAT_KEYTAB);
            P.auto_T.assign(T, T + N);
            P.auto_epoch = P.epoch;
        }
        use("upmem_auto_rows");
        const uint32_t Rall = (uint32_t)((L + G - 1) / G);
        uint32_t Rc = Rall;
        while (Rc > 1 && 2ull * Rc * M * 8 > WORK_CAP)
            Rc--;
        if (2ull * Rc * M * 8 > WORK_CAP)
            throw Infeasible("automorph: one row exceeds the work area");
        const uint64_t *z = zeros(M);
        vector<const void *> p(n);
        for (uint32_t s0 = 0; s0 < Rall; s0 += Rc)
        {
            const uint32_t Rn = std::min(Rc, Rall - s0);
            auto limb_of = [&](uint32_t g, uint32_t r) -> long {
                const size_t l = (size_t)(s0 + r) * G + g;
                return l < L ? (long)l : -1;
            };
            auto_rows_context c{};
            c.M = (uint32_t)M;
            c.rows = Rn;
            c.off_in = 0;
            c.off_out = (uint64_t)Rn * M * 8;
            c.off_t = TAUTO;
            for (uint32_t r = 0; r < Rn; r++)
            {
                for (uint32_t d = 0; d < n; d++)
                {
                    const long l = limb_of(d / k, r);
                    p[d] = l >= 0 ? (const void *)(in + (size_t)l * N + (size_t)(d % k) * M) : z;
                }
                push(p, (uint64_t)r * M * 8, M * 8);
            }
            bcast("AUTOR_CTX", 0, &c, sizeof(c));
            launch();
            for (uint32_t r = 0; r < Rn; r++)
            {
                for (uint32_t d = 0; d < n; d++)
                {
                    const long l = limb_of(d / k, r);
                    p[d] = l >= 0 ? (const void *)(out + (size_t)l * N + (size_t)P.dst[d % k] * M) : sink(d, M);
                }
                pull(p, c.off_out + (uint64_t)r * M * 8, M * 8);
                S.route_b += (uint64_t)n * M * 8;
            }
        }
    }
} // namespace lcs

/* Workloads */

struct Env
{
    size_t N = 65536, limbs, L;
    unique_ptr<SEALContext> ctx;
    unique_ptr<KeyGenerator> kg;
    RelinKeys rk;
    GaloisKeys gk;
    unique_ptr<Evaluator> ev;
    unique_ptr<CKKSEncoder> enc;
    vector<Modulus> Q, Pb;
    Ciphertext ct, ct2;
    Plaintext pt;
    double scale = pow(2.0, 50);

    Env(size_t limbs_) : limbs(limbs_)
    {
        vector<int> bits{ 60 };
        for (size_t i = 0; i + 2 < limbs; i++)
            bits.push_back(59);
        bits.push_back(60);
        const size_t Ld = limbs - 1;
        vector<int> all = bits;
        for (size_t i = 0; i < Ld; i++)
            all.push_back(59);
        auto primes = CoeffModulus::Create(N, all);
        vector<Modulus> chain(primes.begin(), primes.begin() + limbs);
        Pb.assign(primes.begin() + limbs, primes.end());
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(N);
        parms.set_coeff_modulus(chain);
        ctx.reset(new SEALContext(parms, true, sec_level_type::none));
        Q = ctx->first_context_data()->parms().coeff_modulus();
        L = Q.size();
        const double t0 = now_ms();
        kg.reset(new KeyGenerator(*ctx));
        PublicKey pk;
        kg->create_public_key(pk);
        kg->create_relin_keys(rk);
        kg->create_galois_keys(vector<int>{ 1 }, gk);
        fprintf(stderr, "[study] limbs=%zu L=%zu keygen %.0f ms\n", limbs, L, now_ms() - t0);
        ev.reset(new Evaluator(*ctx));
        enc.reset(new CKKSEncoder(*ctx));
        Encryptor e(*ctx, pk);
        vector<double> v(enc->slot_count()), w(enc->slot_count());
        for (size_t i = 0; i < v.size(); i++)
        {
            v[i] = 0.001 * (double)(i % 997);
            w[i] = 0.002 * (double)(i % 499);
        }
        Plaintext p, p2;
        enc->encode(v, scale, p);
        enc->encode(w, scale, p2);
        e.encrypt(p, ct);
        e.encrypt(p2, ct2);
        enc->encode(w, scale, pt);
    }
};

static bool same_data(const Ciphertext &a, const Ciphertext &b, size_t polys, size_t limbs, size_t N)
{
    for (size_t p = 0; p < polys; p++)
        if (memcmp(a.data(p), b.data(p), limbs * N * 8))
            return false;
    return true;
}

/* step log of one sequence run */
struct StepRec
{
    string name;
    size_t jobs;
    double total, xfer, dpu;
    double cat_ms[4];
    uint64_t cat_b[4];
    double r_trans, r_repl;
    uint64_t route_b, launches;
};

static vector<StepRec> *g_log = nullptr;

template <class F>
static void stepped(const char *name, size_t jobs, F f)
{
    const lcs::St s0 = lcs::S;
    const double t0 = now_ms();
    f();
    const double t = now_ms() - t0 - (lcs::S.cyc_read - s0.cyc_read);
    if (g_log)
    {
        StepRec r{ name,
                   jobs,
                   t,
                   lcs::S.xfer - s0.xfer,
                   lcs::S.dpu - s0.dpu,
                   {},
                   {},
                   lcs::S.r_trans - s0.r_trans,
                   lcs::S.r_repl - s0.r_repl,
                   lcs::S.route_b - s0.route_b,
                   lcs::S.launches - s0.launches };
        for (int c = 0; c < 4; c++)
        {
            r.cat_ms[c] = lcs::S.cat_ms[c] - s0.cat_ms[c];
            r.cat_b[c] = lcs::S.cat_b[c] - s0.cat_b[c];
        }
        g_log->push_back(r);
    }
}

/* SEAL key switching (one special prime) as the backend runs it: ModUp, key multiply, ModDown */
static void switch_key(Env &E, Ciphertext &encrypted, const uint64_t *target, const vector<PublicKey> &key_vector)
{
    const SEALContext &context = *E.ctx;
    const size_t N = E.N, decomp = encrypted.coeff_modulus_size(), rns = decomp + 1;
    auto &kcd = *context.key_context_data();
    auto &key_modulus = kcd.parms().coeff_modulus();
    const size_t ks = key_modulus.size();
    const NTTTables *tabs = kcd.small_ntt_tables();
    auto ki = [&](size_t I) {
        return I == decomp ? ks - 1 : I;
    };
    /* ModUp: INTT of every digit, reduction of digit J modulo every other key modulus I, NTT under I */
    vector<uint64_t> t;
    vector<uint64_t *> pt(decomp);
    vector<const NTTTables *> tt(decomp);
    stepped("modup_intt", decomp, [&] {
        t.assign(target, target + decomp * N);
        for (size_t J = 0; J < decomp; J++)
        {
            pt[J] = t.data() + J * N;
            tt[J] = &tabs[J];
        }
        lcs::ntt(pt, tt, true);
    });
    vector<size_t> xs;
    for (size_t x = 0; x < rns * decomp; x++)
        if (x / decomp != x % decomp)
            xs.push_back(x);
    vector<uint64_t> R;
    vector<lcs::Row> rows;
    stepped("modup_reduce", 0, [&] {
        R.resize(xs.size() * N);
        const double h0 = now_ms();
#pragma omp parallel for
        for (size_t m = 0; m < xs.size(); m++)
            memcpy(R.data() + m * N, t.data() + (xs[m] % decomp) * N, N * 8);
        lcs::S.r_repl += now_ms() - h0;
        for (size_t I = 0; I < rns; I++)
        {
            const Modulus &qI = key_modulus[ki(I)];
            lcs::Row w;
            for (size_t m = 0; m < xs.size(); m++)
            {
                if (xs[m] / decomp != I || key_modulus[xs[m] % decomp].value() <= qI.value())
                    continue;
                if (!w.a0)
                {
                    w.a0 = R.data() + m * N;
                    w.q = &qI;
                    w.s = 1;
                }
                else
                {
                    w.a1 = R.data() + m * N;
                    rows.push_back(w);
                    w = lcs::Row();
                }
            }
            if (w.a0)
                rows.push_back(w);
        }
        lcs::ew(EW_SMUL, rows, N);
    });
    g_log && !g_log->empty() ? (void)(g_log->back().jobs = rows.size()) : (void)0;
    vector<uint64_t *> pr(xs.size());
    vector<const NTTTables *> tr(xs.size());
    for (size_t m = 0; m < xs.size(); m++)
    {
        pr[m] = R.data() + m * N;
        tr[m] = &tabs[ki(xs[m] / decomp)];
    }
    stepped("modup_ntt", xs.size(), [&] {
        lcs::InCatScope ic(lcs::CAT_REPL); /* the digit copies reach the DPUs of their output modulus */
        lcs::ntt(pr, tr, false);
    });
    vector<long> pos(rns * decomp, -1);
    for (size_t m = 0; m < xs.size(); m++)
        pos[xs[m]] = (long)m;
    unique_ptr<lcs::KsOp> opp;
    stepped("modup_pack", rns * decomp, [&] {
        opp.reset(new lcs::KsOp(rns, decomp, N));
        lcs::KsOp &op = *opp;
#pragma omp parallel for
        for (size_t x = 0; x < rns * decomp; x++)
            op.scatter(x / decomp, x % decomp, pos[x] < 0 ? target + (x % decomp) * N : R.data() + (size_t)pos[x] * N);
    });
    /* key multiply */
    vector<size_t> kidx(rns);
    vector<Modulus> qs(rns);
    for (size_t I = 0; I < rns; I++)
    {
        kidx[I] = ki(I);
        qs[I] = key_modulus[kidx[I]];
    }
    vector<uint64_t> acc0, acc1;
    stepped("keymul", rns, [&] {
        acc0.assign(rns * N, 0);
        acc1.assign(rns * N, 0);
        lcs::ksmul(*opp, key_vector, kidx, qs, acc0.data(), acc1.data());
        opp.reset();
    });
    /* ModDown: divide by the special prime and add into encrypted */
    auto modswitch = kcd.rns_tool()->inv_q_last_mod_q();
    vector<uint64_t *> last = { acc0.data() + decomp * N, acc1.data() + decomp * N };
    vector<vector<uint64_t *>> limbs(2), add(2);
    vector<const NTTTables *> tb(decomp);
    vector<uint64_t> inv(decomp);
    for (size_t i = 0; i < decomp; i++)
    {
        tb[i] = &tabs[i];
        inv[i] = modswitch[i].operand;
        for (int c = 0; c < 2; c++)
        {
            limbs[c].push_back((c ? acc1 : acc0).data() + i * N);
            add[c].push_back(encrypted.data(c) + i * N);
        }
    }
    stepped("moddown", decomp, [&] { lcs::divide_last(last, &tabs[ks - 1], limbs, tb, inv, &add, N); });
}

static void relinearize(Env &E, Ciphertext &x)
{
    vector<uint64_t> d2;
    stepped("copy", 0, [&] { d2.assign(x.data(2), x.data(2) + x.coeff_modulus_size() * E.N); });
    switch_key(E, x, d2.data(), E.rk.data()[0]);
    stepped("resize", 0, [&] { x.resize(*E.ctx, x.parms_id(), 2); });
}

static vector<uint32_t> galois_table(Env &E, int step)
{
    const size_t N = E.N;
    const int logN = (int)ilog2(N);
    const uint32_t elt = E.ctx->key_context_data()->galois_tool()->get_elt_from_step(step);
    vector<uint32_t> T(N);
    for (size_t i = N; i < 2 * N; i++)
    {
        const uint32_t r = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
        const uint64_t ir = (((uint64_t)elt * r) >> 1) & (N - 1);
        T[i - N] = reverse_bits<uint32_t>((uint32_t)ir, logN);
    }
    return T;
}

static void rotate(Env &E, Ciphertext &x, int step)
{
    const size_t N = E.N, L = x.coeff_modulus_size();
    const vector<uint32_t> T = galois_table(E, step);
    const uint32_t elt = E.ctx->key_context_data()->galois_tool()->get_elt_from_step(step);
    vector<uint64_t> c0p, c1p;
    stepped("auto_c0", L, [&] {
        c0p.resize(L * N);
        lcs::automorph(x.data(0), c0p.data(), T.data(), N, L);
        copy(c0p.begin(), c0p.end(), x.data(0));
    });
    stepped("auto_c1", L, [&] {
        c1p.resize(L * N);
        lcs::automorph(x.data(1), c1p.data(), T.data(), N, L);
        fill(x.data(1), x.data(1) + L * N, 0);
    });
    switch_key(E, x, c1p.data(), E.gk.data()[GaloisKeys::get_index(elt)]);
}

static void cmul(Env &E, const Ciphertext &a, const Ciphertext &b, Ciphertext &out)
{
    const size_t N = E.N, L = a.coeff_modulus_size();
    stepped("cmul", L, [&] {
        out = a;
        out.resize(*E.ctx, a.parms_id(), 3);
        copy(a.data(0), a.data(0) + 2 * L * N, out.data(0));
        vector<lcs::Row> rows(L);
        for (size_t l = 0; l < L; l++)
        {
            rows[l].a0 = out.data(0) + l * N;
            rows[l].a1 = out.data(1) + l * N;
            rows[l].b0 = b.data(0) + l * N;
            rows[l].b1 = b.data(1) + l * N;
            rows[l].o2 = out.data(2) + l * N;
            rows[l].q = &E.Q[l];
        }
        lcs::ew(EW_CMUL3, rows, N);
    });
    out.scale() = a.scale() * b.scale();
}

/* rescale in place: limbs 0..L-2 of every polynomial become the result */
static void rescale(Env &E, Ciphertext &x)
{
    auto &cd = *E.ctx->get_context_data(x.parms_id());
    const size_t N = E.N, L = cd.parms().coeff_modulus().size();
    const NTTTables *tabs = cd.small_ntt_tables();
    auto inv_q_last = cd.rns_tool()->inv_q_last_mod_q();
    vector<uint64_t *> lastp(x.size());
    vector<vector<uint64_t *>> limbs(x.size());
    vector<const NTTTables *> tb(L - 1);
    vector<uint64_t> inv(L - 1);
    for (size_t i = 0; i + 1 < L; i++)
    {
        tb[i] = &tabs[i];
        inv[i] = inv_q_last[i].operand;
    }
    for (size_t c = 0; c < x.size(); c++)
    {
        lastp[c] = x.data(c) + (L - 1) * N;
        for (size_t i = 0; i + 1 < L; i++)
            limbs[c].push_back(x.data(c) + i * N);
    }
    stepped("rescale", L, [&] { lcs::divide_last(lastp, &tabs[L - 1], limbs, tb, inv, nullptr, N); });
}

static double median(vector<double> v)
{
    sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

/* 1 if a check failed, except with the stand-in kernels (_fast, _fn, _fnd), whose results are wrong on purpose */
static int exit_code(int failures)
{
    const char *s = getenv("HEPIM_BIN_SUFFIX");
    const bool standin = s && *s && string(s) != "_cnt";
    return failures && !standin ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        fprintf(stderr, "usage: seal_layout_study <limbs> <reps> <layout> [layout ...]\n");
        return 1;
    }
    const size_t limbs = strtoul(argv[1], 0, 0);
    const int reps = atoi(argv[2]);
    const char *only = getenv("ONLY");
    int failures = 0;
    Env E(limbs);
    const size_t N = E.N, L = E.L, Lk = E.ctx->key_context_data()->parms().coeff_modulus().size();
    const NTTTables *tabs = E.ctx->first_context_data()->small_ntt_tables();

    /* SEAL references */
    Ciphertext r_hadd = E.ct, r_pmul = E.ct, r_cmul, r_relin, r_rot = E.ct, r_hm;
    E.ev->add_inplace(r_hadd, E.ct2);
    E.ev->multiply_plain_inplace(r_pmul, E.pt);
    E.ev->multiply(E.ct, E.ct2, r_cmul);
    r_relin = r_cmul;
    E.ev->relinearize_inplace(r_relin, E.rk);
    E.ev->rotate_vector_inplace(r_rot, 1, E.gk);
    r_hm = r_relin;
    E.ev->rescale_to_next_inplace(r_hm);
    /* coefficient-form ciphertext for the NTT and BConv references */
    vector<uint64_t> coef(2 * L * N), r_ntt(2 * L * N), r_bconv(L * N);
    copy(E.ct.data(0), E.ct.data(0) + 2 * L * N, coef.data());
    for (size_t p = 0; p < 2; p++)
        for (size_t l = 0; l < L; l++)
            inverse_ntt_negacyclic_harvey(CoeffIter(coef.data() + (p * L + l) * N), tabs[l]);
    copy(E.ct.data(0), E.ct.data(0) + 2 * L * N, r_ntt.data());
    {
        RNSBase ib(E.Q, MemoryManager::GetPool()), ob(E.Pb, MemoryManager::GetPool());
        BaseConverter conv(ib, ob, MemoryManager::GetPool());
        conv.fast_convert_array(ConstRNSIter(coef.data(), N), RNSIter(r_bconv.data(), N), MemoryManager::GetPool());
    }
    const vector<uint32_t> T1 = galois_table(E, 1);
    vector<uint64_t> r_auto(L * N);
    for (size_t l = 0; l < L; l++)
        for (size_t i = 0; i < N; i++)
            r_auto[l * N + i] = E.ct.data(0)[l * N + T1[i]];

    printf("#prim,layout,k,G,dpus,op,total_ms,xfer_ms,dpu_ms,host_ms,ok\n");
    printf("#step,layout,k,G,dpus,seq,idx,step,jobs,total_ms,xfer_ms,dpu_ms,host_ms\n");
    printf("#seq,layout,k,G,dpus,seq,total_ms,xfer_ms,dpu_ms,host_ms,ok\n");
    printf(
        "#stepcold,layout,k,G,dpus,seq,idx,step,jobs,total_ms,xfer_ms,dpu_ms,host_ms  (first run: tables and keys "
        "pushed)\n");
    printf(
        "#primx,layout,k,G,dpus,op,stage_ms,trans_ms,repl_ms,keytab_ms,stage_b,trans_b,repl_b,keytab_b,rearr_trans_ms,"
        "rearr_repl_ms,route_b,launches  (mean per run)\n");
    printf(
        "#stepx,layout,k,G,dpus,seq,idx,step,stage_ms,trans_ms,repl_ms,keytab_ms,stage_b,trans_b,repl_b,keytab_b,rearr_"
        "trans_ms,rearr_repl_ms,route_b,launches\n");
    fflush(stdout);
    for (int a = 3; a < argc; a++)
    {
        const string name = argv[a];
        const string fam = name.substr(0, 2);
        const uint32_t par = (uint32_t)atoi(name.c_str() + 3);
        uint32_t k, G;
        if (fam == "LC")
        {
            k = par;
            G = (uint32_t)Lk;
        }
        else if (fam == "CS")
        {
            k = par;
            G = 1;
        }
        else if (fam == "LP")
        {
            k = 1;
            G = (uint32_t)((Lk + par - 1) / par);
        }
        else
        {
            fprintf(stderr, "unknown layout %s\n", name.c_str());
            continue;
        }
        try
        {
            lcs::set_layout(k, G);
        }
        catch (exception &e)
        {
            fprintf(stderr, "[study] %s: %s\n", name.c_str(), e.what());
            continue;
        }
        const bool cap = lcs::ntt_capable(N);
        fprintf(stderr, "[study] %s k=%u G=%u dpus=%u ntt=%d\n", name.c_str(), k, G, lcs::P.n, cap);
        auto tag = [&]() {
            return name + "," + to_string(k) + "," + to_string(G) + "," + to_string(lcs::P.n);
        };

        /* Primitives: warm-up, then the median of reps runs */
        auto prim = [&](const char *op, function<void()> run, function<bool()> check) {
            if (only && string(only) != "prim")
                return;
            try
            {
                run();
                const bool ok = check ? check() : true;
                failures += !ok;
                vector<double> t, x, d;
                const lcs::St sa = lcs::S;
                for (int r = 0; r < reps; r++)
                {
                    const lcs::St s0 = lcs::S;
                    const double t0 = now_ms();
                    run();
                    t.push_back(now_ms() - t0 - (lcs::S.cyc_read - s0.cyc_read));
                    x.push_back(lcs::S.xfer - s0.xfer);
                    d.push_back(lcs::S.dpu - s0.dpu);
                }
                const double mt = median(t), mx = median(x), md = median(d);
                printf(
                    "prim,%s,%s,%.3f,%.3f,%.3f,%.3f,%s\n", tag().c_str(), op, mt, mx, md, mt - mx - md,
                    ok ? "PASS" : "FAIL");
                /* copy categories and CPU rearrangement, mean over the runs (as stepx) */
                const lcs::St &sb = lcs::S;
                const double R = reps > 0 ? reps : 1;
                printf(
                    "primx,%s,%s,%.3f,%.3f,%.3f,%.3f,%.0f,%.0f,%.0f,%.0f,%.3f,%.3f,%.0f,%.0f\n", tag().c_str(), op,
                    (sb.cat_ms[0] - sa.cat_ms[0]) / R, (sb.cat_ms[1] - sa.cat_ms[1]) / R,
                    (sb.cat_ms[2] - sa.cat_ms[2]) / R, (sb.cat_ms[3] - sa.cat_ms[3]) / R,
                    (sb.cat_b[0] - sa.cat_b[0]) / R, (sb.cat_b[1] - sa.cat_b[1]) / R, (sb.cat_b[2] - sa.cat_b[2]) / R,
                    (sb.cat_b[3] - sa.cat_b[3]) / R, (sb.r_trans - sa.r_trans) / R, (sb.r_repl - sa.r_repl) / R,
                    (sb.route_b - sa.route_b) / R, (sb.launches - sa.launches) / R);
            }
            catch (Infeasible &e)
            {
                printf("prim,%s,%s,,,,,INFEASIBLE(%s)\n", tag().c_str(), op, e.what());
            }
            fflush(stdout);
        };
        Ciphertext x;
        vector<lcs::Row> rows(L);
        auto ct_rows = [&](Ciphertext &c, const Ciphertext *b, const Plaintext *p) {
            for (size_t l = 0; l < L; l++)
            {
                rows[l] = lcs::Row();
                rows[l].a0 = c.data(0) + l * N;
                rows[l].a1 = c.data(1) + l * N;
                rows[l].q = &E.Q[l];
                if (b)
                {
                    rows[l].b0 = b->data(0) + l * N;
                    rows[l].b1 = b->data(1) + l * N;
                }
                if (p)
                    rows[l].b0 = p->data() + l * N;
            }
        };
        prim(
            "hadd",
            [&] {
                x = E.ct;
                ct_rows(x, &E.ct2, nullptr);
                lcs::ew(EW_ADD, rows, N);
            },
            [&] { return same_data(x, r_hadd, 2, L, N); });
        prim(
            "pmul",
            [&] {
                x = E.ct;
                ct_rows(x, nullptr, &E.pt);
                lcs::ew(EW_PMUL, rows, N);
            },
            [&] { return same_data(x, r_pmul, 2, L, N); });
        prim("cmul", [&] { cmul(E, E.ct, E.ct2, x); }, [&] { return same_data(x, r_cmul, 3, L, N); });
        vector<uint64_t> buf(2 * L * N);
        vector<uint64_t *> bp(2 * L);
        vector<const NTTTables *> bt(2 * L);
        for (size_t j = 0; j < 2 * L; j++)
        {
            bp[j] = buf.data() + j * N;
            bt[j] = &tabs[j % L];
        }
        if (cap)
        {
            prim(
                "ntt",
                [&] {
                    copy(coef.begin(), coef.end(), buf.begin());
                    lcs::ntt(bp, bt, false);
                },
                [&] { return buf == r_ntt; });
            prim(
                "intt",
                [&] {
                    copy(r_ntt.begin(), r_ntt.end(), buf.begin());
                    lcs::ntt(bp, bt, true);
                },
                [&] { return buf == coef; });
        }
        else
        {
            printf(
                "prim,%s,ntt,,,,,INFEASIBLE(k > 256)\nprim,%s,intt,,,,,INFEASIBLE(k > 256)\n", tag().c_str(),
                tag().c_str());
        }
        vector<uint64_t> bo(L * N);
        prim("bconv", [&] { lcs::bconv(coef.data(), bo.data(), E.Q, E.Pb, N); }, [&] { return bo == r_bconv; });
        vector<uint64_t> ao(L * N);
        prim(
            "automorph", [&] { lcs::automorph(E.ct.data(0), ao.data(), T1.data(), N, L); },
            [&] { return ao == r_auto; });
        /* key multiply alone, on the ModUp operand of the relinearization */
        {
            Ciphertext m;
            E.ev->multiply(E.ct, E.ct2, m);
            const size_t decomp = L, rns = L + 1;
            auto &kcd = *E.ctx->key_context_data();
            auto &km = kcd.parms().coeff_modulus();
            lcs::KsOp op(rns, decomp, N);
            for (size_t I = 0; I < rns; I++)
                for (size_t J = 0; J < decomp; J++)
                    op.scatter(I, J, m.data(2) + J * N);
            vector<size_t> kidx(rns);
            vector<Modulus> qs(rns);
            for (size_t I = 0; I < rns; I++)
            {
                kidx[I] = I == decomp ? km.size() - 1 : I;
                qs[I] = km[kidx[I]];
            }
            vector<uint64_t> a0(rns * N), a1(rns * N);
            prim(
                "keymul", [&] { lcs::ksmul(op, E.rk.data()[0], kidx, qs, a0.data(), a1.data()); },
                [&] {
                    /* reference for output modulus 0 */
                    const Modulus &q = qs[0];
                    for (size_t i = 0; i < N; i += 997)
                    {
                        uint64_t s0 = 0, s1 = 0;
                        for (size_t J = 0; J < decomp; J++)
                        {
                            const uint64_t o = m.data(2)[J * N + i];
                            s0 = add_uint_mod(
                                s0, multiply_uint_mod(o, E.rk.data()[0][J].data().data(0)[kidx[0] * N + i], q), q);
                            s1 = add_uint_mod(
                                s1, multiply_uint_mod(o, E.rk.data()[0][J].data().data(1)[kidx[0] * N + i], q), q);
                        }
                        if (s0 != a0[i] || s1 != a1[i])
                            return false;
                    }
                    return true;
                });
        }

        /* Sequences, step by step */
        if (!only || string(only) == "seq")
        {
            lcs::g_skip_ntt = !cap;
            auto seq = [&](const char *sname, function<void(Ciphertext &)> run, const Ciphertext &in,
                           const Ciphertext &ref, size_t polys, size_t rl) {
                vector<vector<StepRec>> logs;
                vector<double> t, xx, d;
                bool ok = false;
                for (int r = 0; r <= reps; r++)
                {
                    vector<StepRec> lg;
                    g_log = &lg;
                    Ciphertext c = in;
                    const lcs::St s0 = lcs::S;
                    const double t0 = now_ms();
                    try
                    {
                        run(c);
                    }
                    catch (Infeasible &e)
                    {
                        g_log = nullptr;
                        printf("seq,%s,%s,,,,,INFEASIBLE(%s)\n", tag().c_str(), sname, e.what());
                        fflush(stdout);
                        return;
                    }
                    const double tt = now_ms() - t0 - (lcs::S.cyc_read - s0.cyc_read);
                    g_log = nullptr;
                    if (r == 0)
                    { /* warm-up: also the cost of a cold start (tables, keys, kernel loads) */
                        ok = cap && same_data(c, ref, polys, rl, N);
                        for (size_t i = 0; i < lg.size(); i++)
                            printf(
                                "stepcold,%s,%s,%zu,%s,%zu,%.3f,%.3f,%.3f,%.3f\n", tag().c_str(), sname, i,
                                lg[i].name.c_str(), lg[i].jobs, lg[i].total, lg[i].xfer, lg[i].dpu,
                                lg[i].total - lg[i].xfer - lg[i].dpu);
                        continue;
                    }
                    t.push_back(tt);
                    xx.push_back(lcs::S.xfer - s0.xfer);
                    d.push_back(lcs::S.dpu - s0.dpu);
                    logs.push_back(lg);
                }
                for (size_t i = 0; i < logs[0].size(); i++)
                {
                    vector<double> a, b, c2;
                    for (auto &lg : logs)
                    {
                        a.push_back(lg[i].total);
                        b.push_back(lg[i].xfer);
                        c2.push_back(lg[i].dpu);
                    }
                    const double ma = median(a), mb = median(b), mc = median(c2);
                    printf(
                        "step,%s,%s,%zu,%s,%zu,%.3f,%.3f,%.3f,%.3f\n", tag().c_str(), sname, i, logs[0][i].name.c_str(),
                        logs[0][i].jobs, ma, mb, mc, ma - mb - mc);
                    /* copy categories (median ms, bytes), CPU rearrangement of the exchanges, launches */
                    vector<double> cm[4], rt, rr;
                    for (auto &lg : logs)
                    {
                        for (int c = 0; c < 4; c++)
                            cm[c].push_back(lg[i].cat_ms[c]);
                        rt.push_back(lg[i].r_trans);
                        rr.push_back(lg[i].r_repl);
                    }
                    const StepRec &z = logs[0][i];
                    printf(
                        "stepx,%s,%s,%zu,%s,%.3f,%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu,%.3f,%.3f,%llu,%llu\n",
                        tag().c_str(), sname, i, z.name.c_str(), median(cm[0]), median(cm[1]), median(cm[2]),
                        median(cm[3]), (unsigned long long)z.cat_b[0], (unsigned long long)z.cat_b[1],
                        (unsigned long long)z.cat_b[2], (unsigned long long)z.cat_b[3], median(rt), median(rr),
                        (unsigned long long)z.route_b, (unsigned long long)z.launches);
                }
                const double mt = median(t), mx = median(xx), md = median(d);
                failures += cap && !ok;
                printf(
                    "seq,%s,%s,%.3f,%.3f,%.3f,%.3f,%s\n", tag().c_str(), sname, mt, mx, md, mt - mx - md,
                    cap ? (ok ? "PASS" : "FAIL") : "UNCHECKED");
                fflush(stdout);
            };
            Ciphertext m3;
            E.ev->multiply(E.ct, E.ct2, m3);
            seq("relin", [&](Ciphertext &c) { relinearize(E, c); }, m3, r_relin, 2, L);
            seq("hrot", [&](Ciphertext &c) { rotate(E, c, 1); }, E.ct, r_rot, 2, L);
            seq(
                "hmult",
                [&](Ciphertext &c) {
                    Ciphertext o;
                    cmul(E, c, E.ct2, o);
                    if (getenv("HEPIM_DEBUG"))
                        fprintf(stderr, "[dbg] hmult cmul ok=%d\n", (int)same_data(o, r_cmul, 3, L, N));
                    relinearize(E, o);
                    if (getenv("HEPIM_DEBUG"))
                        fprintf(stderr, "[dbg] hmult relin ok=%d\n", (int)same_data(o, r_relin, 2, L, N));
                    rescale(E, o);
                    if (getenv("HEPIM_DEBUG"))
                        fprintf(stderr, "[dbg] hmult rescale ok=%d\n", (int)same_data(o, r_hm, 2, L - 1, N));
                    c = o;
                },
                E.ct, r_hm, 2, L - 1);
            lcs::g_skip_ntt = false;
        }
        lcs::release();
    }
    return exit_code(failures);
}
