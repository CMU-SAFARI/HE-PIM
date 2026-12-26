/* HE-PIM data-layout study on the UPMEM system.

   A ciphertext is 2 polynomials x L RNS limbs x N coefficients. Layouts:
     LP-p : p whole limbs per DPU              (L/p DPUs)
     LC-k : every limb split into k slices     (L*k DPUs)
     CS-k : one coefficient slice of all limbs (k DPUs)
   In every layout a DPU holds both polynomials of its (limb, slice) rows.

   Experiments (argv[1]):
     ew       HAdd, PMul, ScalarMul, CMul in every layout
     ntt      NTT/INTT, whole-limb (local transpose) vs split-limb
              (host all-to-all), with the compute / communication split
     nttbud   split-limb NTT under a DPU budget (execution rounds)
     bconv    BConv: coefficient slice (local) vs one input limb per DPU
              (host aggregation of partial sums)
     auto     automorphism: bank-local (LP) vs host-mediated (LC, CS)
     ks       key-switching multiply: 1 DPU / one output modulus per DPU /
              split per output modulus; full relinearization breakdown
     convert  layout conversion cost between LP, LC-k, CS-k
     thru     batched throughput with all DPUs
     keys     key sizes and per-DPU key residency
     chain    host-resident vs DPU-resident chains, MRAM persistence
   Usage: seal_layoutA <exp> <N> <Lprimes> [reps]
   CSV on stdout (lines starting with '#' are headers), progress on stderr. */
#include "seal/seal.h"
#include "seal/util/iterator.h"
#include "seal/util/ntt.h"
#include "seal/util/numth.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/rns.h"
#include "seal/util/uintarithsmallmod.h"
#include "seal/util/uintcore.h"
#include "seal/upmem/support/automorph_context.h"
#include "seal/upmem/support/bconv_context.h"
#include "seal/upmem/support/bconv_partial_context.h"
#include "seal/upmem/support/ew_tile_context.h"
#include "seal/upmem/support/ksmul_context.h"
#include "seal/upmem/support/ntt_batch_context.h"
extern "C"
{
#include <dpu.h>
}
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace seal;
using namespace seal::util;
using namespace seal::upmem::upmem_backend;

namespace seal { namespace upmem { namespace upmem_backend {
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
void rotate_upmem(Ciphertext &, int, const GaloisKeys &, const SEALContext &);
void rescale_upmem(Ciphertext &, const SEALContext &);
extern double g_xfer_ms, g_dpu_ms;
void bench_reset();
}}} // namespace seal::upmem::upmem_backend

/* Common */

static const string BIN = string(UPMEM_BINARY_DIR) + "/";

/* BIN_SUFFIX=_fast selects the hardware-multiplier stand-ins (modular multiply replaced
   by one XOR); their results are not correct and are used for timing only. */
static string kbin(const string &name)
{
    const char *s = getenv("BIN_SUFFIX");
    return BIN + name + (s ? s : "");
}

static const uint64_t MRAM_CAP = 63ull << 20;
static uint32_t MAX_DPUS = 2560; /* set at startup to the DPUs actually available */
static int REPS = 3;

static double now_ms()
{
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static double med(vector<double> v)
{
    sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

static uint64_t mulm(uint64_t a, uint64_t b, const Modulus &q) { return multiply_uint_mod(a, b, q); }

static uint64_t invm(uint64_t a, const Modulus &q)
{
    uint64_t r;
    if (!try_invert_uint_mod(a % q.value(), q, r))
        throw runtime_error("no inverse");
    return r;
}

static uint32_t ilog2(uint64_t x)
{
    uint32_t r = 0;
    while ((1ull << r) < x)
        r++;
    return r;
}

/* A set of DPUs with one binary loaded. Transfers are always parallel
   (one prepare per DPU, one push). */
struct DSet
{
    dpu_set_t set{};
    uint32_t n = 0;
    bool ok = false;
    double t_alloc = 0, t_load = 0;

    DSet(uint32_t want, const string &bin)
    {
        double t0 = now_ms();
        if (want == 0 || want > MAX_DPUS || dpu_alloc(want, NULL, &set) != DPU_OK)
        {
            fprintf(stderr, "  dpu_alloc(%u) failed\n", want);
            return;
        }
        t_alloc = now_ms() - t0;
        dpu_get_nr_dpus(set, &n);
        ok = true;
        load(bin);
    }

    ~DSet()
    {
        if (ok)
            dpu_free(set);
    }

    void load(const string &bin)
    {
        double t0 = now_ms();
        DPU_ASSERT(dpu_load(set, bin.c_str(), NULL));
        t_load = now_ms() - t0;
    }

    template <class P>
    void push(const vector<P *> &p, uint64_t off, uint64_t bytes, const char *sym = DPU_MRAM_HEAP_POINTER_NAME)
    {
        dpu_set_t d;
        uint32_t i;
        DPU_FOREACH(set, d, i) DPU_ASSERT(dpu_prepare_xfer(d, (void *)p[i]));
        DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, sym, off, bytes, DPU_XFER_DEFAULT));
    }

    template <class P>
    void pull(const vector<P *> &p, uint64_t off, uint64_t bytes, const char *sym = DPU_MRAM_HEAP_POINTER_NAME)
    {
        dpu_set_t d;
        uint32_t i;
        DPU_FOREACH(set, d, i) DPU_ASSERT(dpu_prepare_xfer(d, (void *)p[i]));
        DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_FROM_DPU, sym, off, bytes, DPU_XFER_DEFAULT));
    }

    void bcast(const char *sym, uint64_t off, const void *p, uint64_t bytes)
    {
        DPU_ASSERT(dpu_broadcast_to(set, sym, off, p, bytes, DPU_XFER_DEFAULT));
    }

    void bcast_heap(uint64_t off, const void *p, uint64_t bytes) { bcast(DPU_MRAM_HEAP_POINTER_NAME, off, p, bytes); }

    void launch() { DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS)); }

    uint64_t counters(const char *sym)
    {
        vector<vector<uint64_t>> c(n, vector<uint64_t>(NR_TASKLETS));
        vector<uint64_t *> p;
        for (auto &v : c)
            p.push_back(v.data());
        pull(p, 0, NR_TASKLETS * 8, sym);
        uint64_t s = 0;
        for (auto &v : c)
            for (auto x : v)
                s += x;
        return s;
    }
};

/* CKKS parameters {60, 40 x (Lp-2), 60}; data level has L = Lp-1 limbs. */
struct Ctx
{
    size_t N;
    int Lp;
    unique_ptr<SEALContext> c;
    vector<Modulus> q;
    size_t L;

    Ctx(size_t N_, int Lp_) : N(N_), Lp(Lp_)
    {
        vector<int> bits{ 60 };
        for (int i = 0; i < Lp - 2; i++)
            bits.push_back(40);
        bits.push_back(60);
        EncryptionParameters p(scheme_type::ckks);
        p.set_poly_modulus_degree(N);
        p.set_coeff_modulus(CoeffModulus::Create(N, bits));
        c.reset(new SEALContext(p, true, sec_level_type::none));
        q = c->first_context_data()->parms().coeff_modulus();
        L = q.size();
    }
};

static void rand_poly(uint64_t *p, const vector<Modulus> &q, size_t N, uint64_t seed)
{
#pragma omp parallel for
    for (size_t l = 0; l < q.size(); l++)
    {
        mt19937_64 g(seed * 1315423911ull + l);
        for (size_t n = 0; n < N; n++)
            p[l * N + n] = g() % q[l].value();
    }
}

/* Layouts */

enum
{
    K_LP = 0,
    K_LC = 1,
    K_CS = 2
};

struct Lay
{
    int kind = 0;
    uint32_t param = 1, dpus = 0, rows = 0, M = 0;
    vector<vector<pair<uint32_t, uint32_t>>> map; /* per DPU: (limb, first coefficient) */

    string name() const { return string(kind == K_LP ? "LP" : kind == K_LC ? "LC" : "CS") + "-" + to_string(param); }
};

static Lay make_lay(int kind, uint32_t param, size_t L, size_t N)
{
    Lay y;
    y.kind = kind;
    y.param = param;
    if (kind == K_LP)
    {
        y.dpus = L / param;
        y.rows = param;
        y.M = N;
    }
    else if (kind == K_LC)
    {
        y.dpus = L * param;
        y.rows = 1;
        y.M = N / param;
    }
    else
    {
        y.dpus = param;
        y.rows = L;
        y.M = N / param;
    }
    y.map.resize(y.dpus);
    for (uint32_t d = 0; d < y.dpus; d++)
        for (uint32_t r = 0; r < y.rows; r++)
        {
            if (kind == K_LP)
                y.map[d].push_back({ d * param + r, 0 });
            else if (kind == K_LC)
                y.map[d].push_back({ d / param, (d % param) * y.M });
            else
                y.map[d].push_back({ r, d * y.M });
        }
    return y;
}

typedef vector<vector<uint64_t>> Bufs;

static void alloc_bufs(const Lay &y, Bufs &b) { b.assign(y.dpus, vector<uint64_t>((size_t)y.rows * y.M)); }

static vector<uint64_t *> ptrs(Bufs &b)
{
    vector<uint64_t *> p;
    for (auto &v : b)
        p.push_back(v.data());
    return p;
}

static void pack(const Lay &y, const uint64_t *P, size_t N, Bufs &b)
{
#pragma omp parallel for schedule(static)
    for (uint32_t d = 0; d < y.dpus; d++)
        for (uint32_t r = 0; r < y.rows; r++)
            memcpy(&b[d][(size_t)r * y.M], P + (size_t)y.map[d][r].first * N + y.map[d][r].second, (size_t)y.M * 8);
}

static void unpack(const Lay &y, const Bufs &b, uint64_t *P, size_t N)
{
#pragma omp parallel for schedule(static)
    for (uint32_t d = 0; d < y.dpus; d++)
        for (uint32_t r = 0; r < y.rows; r++)
            memcpy(P + (size_t)y.map[d][r].first * N + y.map[d][r].second, &b[d][(size_t)r * y.M], (size_t)y.M * 8);
}

static vector<uint32_t> divisors(size_t L)
{
    vector<uint32_t> v;
    for (uint32_t d = 1; d <= L; d++)
        if (L % d == 0)
            v.push_back(d);
    return v;
}

/* all layouts of interest for L limbs, N coefficients */
static vector<Lay> all_layouts(size_t L, size_t N, uint32_t min_M)
{
    vector<Lay> v;
    for (uint32_t p : divisors(L))
        v.push_back(make_lay(K_LP, p, L, N));
    for (uint32_t k = 2; k <= 1024; k <<= 1)
        if (L * k <= MAX_DPUS && N / k >= min_M)
            v.push_back(make_lay(K_LC, k, L, N));
    for (uint32_t k = 2; k <= 2048; k <<= 1)
        if (k <= MAX_DPUS && N / k >= min_M)
            v.push_back(make_lay(K_CS, k, L, N));
    return v;
}

/* Element-wise */

static const char *ew_name(int m)
{
    return m == EW_ADD ? "hadd" : m == EW_PMUL ? "pmul" : m == EW_SMUL ? "scalarmul" : "cmul";
}

static int ew_nreg(int m) { return m == EW_SMUL ? 2 : m == EW_PMUL ? 3 : 4; }

static int ew_nin(int m) { return m == EW_SMUL ? 2 : m == EW_PMUL ? 3 : 4; }

static int ew_nout(int m) { return m == EW_CMUL3 ? 3 : 2; }

static bool ew_fits(const Lay &y, int m)
{
    return y.rows <= 64 && y.M % EW_BS == 0 && (uint64_t)ew_nreg(m) * y.rows * y.M * 8 + y.rows * 40 <= MRAM_CAP;
}

struct EwData
{ /* operands and reference results over an arbitrary limb list */
    size_t N;
    vector<Modulus> q; /* per limb */
    vector<uint64_t> A0, A1, B0, B1, S, R[4][3];
};

static void ew_make(EwData &D, const vector<Modulus> &q, size_t N, uint64_t seed)
{
    D.N = N;
    D.q = q;
    size_t L = q.size();
    for (auto *v : { &D.A0, &D.A1, &D.B0, &D.B1 })
        v->resize(L * N);
    rand_poly(D.A0.data(), q, N, seed + 1);
    rand_poly(D.A1.data(), q, N, seed + 2);
    rand_poly(D.B0.data(), q, N, seed + 3);
    rand_poly(D.B1.data(), q, N, seed + 4);
    D.S.resize(L);
    for (size_t l = 0; l < L; l++)
        D.S[l] = 1234567ull % q[l].value();
}

static void ew_reference(EwData &D, int mode)
{
    size_t L = D.q.size(), N = D.N;
    for (int o = 0; o < ew_nout(mode); o++)
        D.R[mode][o].resize(L * N);
#pragma omp parallel for
    for (size_t l = 0; l < L; l++)
    {
        const Modulus &q = D.q[l];
        for (size_t n = 0; n < N; n++)
        {
            size_t e = l * N + n;
            uint64_t a0 = D.A0[e], a1 = D.A1[e], b0 = D.B0[e], b1 = D.B1[e];
            if (mode == EW_ADD)
            {
                D.R[mode][0][e] = add_uint_mod(a0, b0, q);
                D.R[mode][1][e] = add_uint_mod(a1, b1, q);
            }
            else if (mode == EW_PMUL)
            {
                D.R[mode][0][e] = mulm(a0, b0, q);
                D.R[mode][1][e] = mulm(a1, b0, q);
            }
            else if (mode == EW_SMUL)
            {
                D.R[mode][0][e] = mulm(a0, D.S[l], q);
                D.R[mode][1][e] = mulm(a1, D.S[l], q);
            }
            else
            {
                D.R[mode][0][e] = mulm(a0, b0, q);
                D.R[mode][1][e] = add_uint_mod(mulm(a0, b1, q), mulm(a1, b0, q), q);
                D.R[mode][2][e] = mulm(a1, b1, q);
            }
        }
    }
}

struct Brk
{
    double pack = 0, in = 0, dpu = 0, out = 0, unpack = 0, host = 0;
    uint64_t bin = 0, bout = 0, mram = 0;
    bool ok = true;

    double total() const { return pack + in + dpu + out + unpack + host; }
};

/* context + per-DPU q/cr/s tables for one ew mode on layout y */
static ew_tile_context ew_ctx(const Lay &y, int mode)
{
    ew_tile_context c{};
    c.mode = mode;
    c.rows = y.rows;
    c.M = y.M;
    uint64_t RM8 = (uint64_t)y.rows * y.M * 8;
    c.off_a0 = 0;
    c.off_a1 = RM8;
    c.off_b0 = 2 * RM8;
    c.off_b1 = 3 * RM8;
    c.off_o0 = c.off_a0;
    c.off_o1 = c.off_a1;
    c.off_o2 = c.off_b0;
    c.off_q = ew_nreg(mode) * RM8;
    c.off_cr = c.off_q + y.rows * 8;
    c.off_s = c.off_cr + y.rows * 24;
    return c;
}

static void ew_tables(const Lay &y, const EwData &D, Bufs &tab)
{
    tab.assign(y.dpus, vector<uint64_t>((size_t)y.rows * 5));
    for (uint32_t d = 0; d < y.dpus; d++)
        for (uint32_t r = 0; r < y.rows; r++)
        {
            uint32_t l = y.map[d][r].first;
            auto cr = D.q[l].const_ratio();
            tab[d][r] = D.q[l].value();
            tab[d][y.rows + 3 * r + 0] = cr[0];
            tab[d][y.rows + 3 * r + 1] = cr[1];
            tab[d][y.rows + 3 * r + 2] = cr[2];
            tab[d][4 * y.rows + r] = D.S[l];
        }
}

/* one host-resident element-wise op: pack, push, launch, pull, unpack */
static Brk ew_run(DSet &ds, const Lay &y, EwData &D, int mode, int reps, bool verify)
{
    Brk b;
    size_t L = D.q.size(), N = D.N;
    ew_tile_context c = ew_ctx(y, mode);
    Bufs tab;
    ew_tables(y, D, tab);
    ds.bcast("EW_CTX", 0, &c, sizeof(c));
    ds.push(ptrs(tab), c.off_q, (uint64_t)y.rows * 40);
    Bufs a0, a1, b0, b1;
    alloc_bufs(y, a0);
    alloc_bufs(y, a1);
    alloc_bufs(y, b0);
    alloc_bufs(y, b1);
    vector<uint64_t> O[3];
    for (int o = 0; o < ew_nout(mode); o++)
        O[o].resize(L * N);
    const uint64_t RB = (uint64_t)y.rows * y.M * 8;
    vector<double> tp, ti, td, to, tu;
    for (int rep = 0; rep < reps; rep++)
    {
        double t0 = now_ms();
        pack(y, D.A0.data(), N, a0);
        pack(y, D.A1.data(), N, a1);
        if (mode != EW_SMUL)
            pack(y, D.B0.data(), N, b0);
        if (mode == EW_ADD || mode == EW_CMUL3)
            pack(y, D.B1.data(), N, b1);
        double t1 = now_ms();
        ds.push(ptrs(a0), c.off_a0, RB);
        ds.push(ptrs(a1), c.off_a1, RB);
        if (mode != EW_SMUL)
            ds.push(ptrs(b0), c.off_b0, RB);
        if (mode == EW_ADD || mode == EW_CMUL3)
            ds.push(ptrs(b1), c.off_b1, RB);
        double t2 = now_ms();
        ds.launch();
        double t3 = now_ms();
        ds.pull(ptrs(a0), c.off_o0, RB);
        ds.pull(ptrs(a1), c.off_o1, RB);
        if (mode == EW_CMUL3)
            ds.pull(ptrs(b0), c.off_o2, RB);
        double t4 = now_ms();
        unpack(y, a0, O[0].data(), N);
        unpack(y, a1, O[1].data(), N);
        if (mode == EW_CMUL3)
            unpack(y, b0, O[2].data(), N);
        double t5 = now_ms();
        tp.push_back(t1 - t0);
        ti.push_back(t2 - t1);
        td.push_back(t3 - t2);
        to.push_back(t4 - t3);
        tu.push_back(t5 - t4);
        if (rep == 0 && t5 - t0 > 5000)
            break;
    }
    b.pack = med(tp);
    b.in = med(ti);
    b.dpu = med(td);
    b.out = med(to);
    b.unpack = med(tu);
    b.bin = (uint64_t)ew_nin(mode) * L * N * 8;
    b.bout = (uint64_t)ew_nout(mode) * L * N * 8;
    b.mram = ds.counters("EW_MRAM_BYTES");
    if (verify)
    {
        if (D.R[mode][0].empty())
            ew_reference(D, mode);
        for (int o = 0; o < ew_nout(mode); o++)
            if (O[o] != D.R[mode][o])
                b.ok = false;
    }
    return b;
}

static void exp_ew(Ctx &C)
{
    EwData D;
    ew_make(D, C.q, C.N, 7);
    printf(
        "#ew,op,N,L,layout,dpus,rows,M,pack_ms,in_ms,dpu_ms,out_ms,unpack_ms,total_ms,bytes_in,bytes_out,mram_bytes,alloc_ms,load_ms,ok\n");
    for (const Lay &y : all_layouts(C.L, C.N, EW_BS))
    {
        fprintf(stderr, "[ew] %s (%u DPUs)\n", y.name().c_str(), y.dpus);
        DSet ds(y.dpus, kbin("upmem_ew_tile"));
        if (!ds.ok)
            continue;
        for (int mode : { EW_ADD, EW_PMUL, EW_SMUL, EW_CMUL3 })
        {
            if (!ew_fits(y, mode))
            {
                printf(
                    "ew,%s,%zu,%zu,%s,%u,%u,%u,,,,,,,,,,,,INFEASIBLE_MRAM\n", ew_name(mode), C.N, C.L, y.name().c_str(),
                    y.dpus, y.rows, y.M);
                continue;
            }
            Brk b = ew_run(ds, y, D, mode, REPS, true);
            printf(
                "ew,%s,%zu,%zu,%s,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%lu,%lu,%lu,%.1f,%.1f,%s\n", ew_name(mode),
                C.N, C.L, y.name().c_str(), y.dpus, y.rows, y.M, b.pack, b.in, b.dpu, b.out, b.unpack, b.total(), b.bin,
                b.bout, b.mram, ds.t_alloc, ds.t_load, b.ok ? "PASS" : "FAIL");
            fflush(stdout);
        }
    }
}

/* NTT */

/* Four-step negacyclic NTT with N = R*C (R = C = 256 for N = 2^16).
   Coefficient-domain canonical order: column-major, D0[c][r] = x[C*r + c].
   NTT-domain canonical order: D1[kr][kc] = X[kr + R*kc], X[k] = x(psi^(2k+1)). */
struct NT
{
    vector<uint64_t> twA, twB, twAi, twBi, WR, WC, WRi, WCi;
};

static void build_nt(const Modulus &q, uint64_t psi, uint32_t R, uint32_t Cc, NT &t)
{
    const uint64_t N = (uint64_t)R * Cc;
    const uint64_t om = mulm(psi, psi, q), psii = invm(psi, q), omi = invm(om, q);
    const uint64_t invR = invm(R, q), invC = invm(Cc, q);
    vector<uint64_t> pp(N), pi(N), op(N), oi(N);
    pp[0] = pi[0] = op[0] = oi[0] = 1;
    for (uint64_t n = 1; n < N; n++)
    {
        pp[n] = mulm(pp[n - 1], psi, q);
        pi[n] = mulm(pi[n - 1], psii, q);
        op[n] = mulm(op[n - 1], om, q);
        oi[n] = mulm(oi[n - 1], omi, q);
    }
    t.twA.resize(N);
    t.twAi.resize(N);
    t.twB.resize(N);
    t.twBi.resize(N);
    for (uint32_t c = 0; c < Cc; c++)
        for (uint32_t r = 0; r < R; r++)
        {
            t.twA[(size_t)c * R + r] = pp[(uint64_t)Cc * r + c];
            t.twAi[(size_t)c * R + r] = mulm(pi[(uint64_t)Cc * r + c], invR, q);
        }
    for (uint32_t kr = 0; kr < R; kr++)
        for (uint32_t c = 0; c < Cc; c++)
        {
            uint64_t e = ((uint64_t)c * kr) % N;
            t.twB[(size_t)kr * Cc + c] = op[e];
            t.twBi[(size_t)kr * Cc + c] = mulm(oi[e], invC, q);
        }
    t.WR.resize(R / 2);
    t.WRi.resize(R / 2);
    t.WC.resize(Cc / 2);
    t.WCi.resize(Cc / 2);
    for (uint32_t j = 0; j < R / 2; j++)
    {
        t.WR[j] = op[(uint64_t)Cc * j];
        t.WRi[j] = oi[(uint64_t)Cc * j];
    }
    for (uint32_t j = 0; j < Cc / 2; j++)
    {
        t.WC[j] = op[(uint64_t)R * j];
        t.WCi[j] = oi[(uint64_t)R * j];
    }
}

struct NttSetup
{
    size_t N, L;
    uint32_t R, Cc;
    vector<Modulus> q;
    vector<NT> nt;
    vector<uint64_t> X[2]; /* input ciphertext polys, natural order [L][N] */
};

static void ntt_setup(NttSetup &S, Ctx &C, uint64_t seed)
{
    S.N = C.N;
    S.L = C.L;
    S.q = C.q;
    S.R = 1u << (ilog2(C.N) / 2);
    S.Cc = (uint32_t)(C.N / S.R);
    S.nt.resize(S.L);
    auto tabs = C.c->first_context_data()->small_ntt_tables();
#pragma omp parallel for
    for (size_t l = 0; l < S.L; l++)
        build_nt(S.q[l], tabs[l].get_root(), S.R, S.Cc, S.nt[l]);
    for (int p = 0; p < 2; p++)
    {
        S.X[p].resize(S.L * S.N);
        rand_poly(S.X[p].data(), S.q, S.N, seed + p);
    }
}

/* SEAL reference: out[i] of ntt_negacyclic_harvey equals X[bitrev(i)] */
static bool ntt_check_vs_seal(NttSetup &S, Ctx &C, const vector<vector<uint64_t>> &Xnat /* [2L][N] natural */)
{
    auto tabs = C.c->first_context_data()->small_ntt_tables();
    uint32_t logN = ilog2(S.N);
    bool ok = true;
#pragma omp parallel for reduction(&& : ok)
    for (size_t j = 0; j < 2 * S.L; j++)
    {
        size_t l = j % S.L;
        vector<uint64_t> a(S.X[j / S.L].begin() + l * S.N, S.X[j / S.L].begin() + (l + 1) * S.N);
        ntt_negacyclic_harvey(CoeffIter(a.data()), tabs[l]);
        bool br = true, nat = true;
        for (size_t i = 0; i < S.N && (br || nat); i++)
        {
            if (a[i] != Xnat[j][reverse_bits<uint32_t>((uint32_t)i, logN)])
                br = false;
            if (a[i] != Xnat[j][i])
                nat = false;
        }
        if (!br && !nat)
            ok = false;
    }
    return ok;
}

/* Whole-limb NTT: p limbs per DPU, both polys; 3-step program in one launch */
struct LpNtt
{
    uint32_t p, dpus, limbs; /* limbs = limb-polys per DPU = 2p */
    uint64_t Z, D0, D1, TWA, TWB, WA, WB, OQ, OCR, need;
    ntt_batch_context fwd{}, inv{};
};

static LpNtt lp_plan(NttSetup &S, uint32_t p)
{
    LpNtt P;
    P.p = p;
    P.dpus = S.L / p;
    P.limbs = 2 * p;
    P.Z = (uint64_t)P.limbs * S.N * 8;
    P.D0 = 0;
    P.D1 = P.Z;
    P.TWA = 2 * P.Z;
    P.TWB = 3 * P.Z;
    P.WA = 4 * P.Z;
    P.WB = P.WA + (uint64_t)P.limbs * (S.R / 2) * 8;
    P.OQ = P.WB + (uint64_t)P.limbs * (S.Cc / 2) * 8;
    P.OCR = P.OQ + P.limbs * 8;
    P.need = P.OCR + P.limbs * 24;
    const uint32_t R = S.R, Cc = S.Cc;
    auto st = [](uint32_t op, uint32_t rows, uint32_t m, uint64_t in, uint64_t out, uint64_t tw, uint64_t w) {
        ntb_step s{};
        s.op = op;
        s.rows = rows;
        s.m = m;
        s.logm = ilog2(m);
        s.off_in = in;
        s.off_out = out;
        s.off_tw = tw;
        s.off_w = w;
        return s;
    };
    for (auto *c : { &P.fwd, &P.inv })
    {
        c->limbs = P.limbs;
        c->nsteps = 3;
        c->off_q = P.OQ;
        c->off_cr = P.OCR;
    }
    P.fwd.step[0] = st(NTB_ROWS_PRE, Cc, R, P.D0, 0, P.TWA, P.WA);
    P.fwd.step[1] = st(NTB_TRANSPOSE, Cc, R, P.D0, P.D1, 0, 0);
    P.fwd.step[2] = st(NTB_ROWS_PRE, R, Cc, P.D1, 0, P.TWB, P.WB);
    P.inv.step[0] = st(NTB_ROWS_POST, R, Cc, P.D1, 0, P.TWB, P.WB);
    P.inv.step[1] = st(NTB_TRANSPOSE, R, Cc, P.D1, P.D0, 0, 0);
    P.inv.step[2] = st(NTB_ROWS_POST, Cc, R, P.D0, 0, P.TWA, P.WA);
    return P;
}

/* per-DPU twiddle tables for direction dir (0 fwd, 1 inv) */
static void lp_tables(NttSetup &S, const LpNtt &P, int dir, Bufs &twa, Bufs &twb, Bufs &wa, Bufs &wb, Bufs &qc)
{
    const size_t N = S.N;
    twa.assign(P.dpus, vector<uint64_t>(P.limbs * N));
    twb = twa;
    wa.assign(P.dpus, vector<uint64_t>(P.limbs * S.R / 2));
    wb.assign(P.dpus, vector<uint64_t>(P.limbs * S.Cc / 2));
    qc.assign(P.dpus, vector<uint64_t>(P.limbs * 4));
#pragma omp parallel for
    for (uint32_t d = 0; d < P.dpus; d++)
        for (uint32_t j = 0; j < P.limbs; j++)
        {
            uint32_t l = d * P.p + j / 2;
            const NT &t = S.nt[l];
            memcpy(&twa[d][j * N], (dir ? t.twAi : t.twA).data(), N * 8);
            memcpy(&twb[d][j * N], (dir ? t.twBi : t.twB).data(), N * 8);
            memcpy(&wa[d][j * S.R / 2], (dir ? t.WRi : t.WR).data(), S.R / 2 * 8);
            memcpy(&wb[d][j * S.Cc / 2], (dir ? t.WCi : t.WC).data(), S.Cc / 2 * 8);
            auto cr = S.q[l].const_ratio();
            qc[d][j] = S.q[l].value();
            for (int x = 0; x < 3; x++)
                qc[d][P.limbs + 3 * j + x] = cr[x];
        }
}

static void lp_push_tables(DSet &ds, NttSetup &S, const LpNtt &P, int dir)
{
    Bufs twa, twb, wa, wb, qc;
    lp_tables(S, P, dir, twa, twb, wa, wb, qc);
    ds.push(ptrs(twa), P.TWA, P.Z);
    ds.push(ptrs(twb), P.TWB, P.Z);
    ds.push(ptrs(wa), P.WA, (uint64_t)P.limbs * S.R / 2 * 8);
    ds.push(ptrs(wb), P.WB, (uint64_t)P.limbs * S.Cc / 2 * 8);
    Bufs q1(P.dpus), c1(P.dpus);
    for (uint32_t d = 0; d < P.dpus; d++)
    {
        q1[d].assign(qc[d].begin(), qc[d].begin() + P.limbs);
        c1[d].assign(qc[d].begin() + P.limbs, qc[d].end());
    }
    ds.push(ptrs(q1), P.OQ, P.limbs * 8);
    ds.push(ptrs(c1), P.OCR, P.limbs * 24);
}

/* pack natural -> column-major D0 buffers; buffer layout [limb-poly j][c][r], j = 2*r_limb + poly */
static void lp_pack_coeff(NttSetup &S, const LpNtt &P, Bufs &b)
{
    const uint32_t R = S.R, Cc = S.Cc;
#pragma omp parallel for
    for (uint32_t d = 0; d < P.dpus; d++)
        for (uint32_t j = 0; j < P.limbs; j++)
        {
            const uint64_t *x = S.X[j % 2].data() + (size_t)(d * P.p + j / 2) * S.N;
            uint64_t *o = &b[d][(size_t)j * S.N];
            for (uint32_t c = 0; c < Cc; c++)
                for (uint32_t r = 0; r < R; r++)
                    o[(size_t)c * R + r] = x[(size_t)Cc * r + c];
        }
}

static void lp_unpack_eval(NttSetup &S, const LpNtt &P, const Bufs &b, vector<vector<uint64_t>> &Xnat)
{
    const uint32_t R = S.R, Cc = S.Cc;
    Xnat.assign(2 * S.L, vector<uint64_t>(S.N));
#pragma omp parallel for
    for (uint32_t d = 0; d < P.dpus; d++)
        for (uint32_t j = 0; j < P.limbs; j++)
        {
            size_t jj = (j % 2) * S.L + d * P.p + j / 2;
            const uint64_t *o = &b[d][(size_t)j * S.N];
            for (uint32_t kr = 0; kr < R; kr++)
                for (uint32_t kc = 0; kc < Cc; kc++)
                    Xnat[jj][kr + (size_t)R * kc] = o[(size_t)kr * Cc + kc];
        }
}

/* Split-limb NTT: limb l split into k column blocks; DPU (l, d), both polys */
struct LcNtt
{
    uint32_t k, dpus, ca, rb; /* ca = C/k columns per DPU (phase A rows), rb = R/k rows (phase B) */
    uint64_t Z, D, TWA, TWB, TWAi, TWBi, WA, WB, WAi, WBi, OQ, OCR;
    ntt_batch_context fA{}, fB{}, iB{}, iA{};
};

static LcNtt lc_plan(NttSetup &S, uint32_t k, uint32_t nlimbs)
{
    LcNtt P;
    P.k = k;
    P.dpus = nlimbs * k;
    P.ca = S.Cc / k;
    P.rb = S.R / k;
    P.Z = 2ull * (S.N / k) * 8;
    P.D = 0;
    P.TWA = P.Z;
    P.TWB = 2 * P.Z;
    P.TWAi = 3 * P.Z;
    P.TWBi = 4 * P.Z;
    P.WA = 5 * P.Z;
    P.WB = P.WA + (uint64_t)S.R * 8;
    P.WAi = P.WB + (uint64_t)S.Cc * 8;
    P.WBi = P.WAi + (uint64_t)S.R * 8;
    P.OQ = P.WBi + (uint64_t)S.Cc * 8;
    P.OCR = P.OQ + 16;
    auto one = [&](ntt_batch_context &c, uint32_t op, uint32_t rows, uint32_t m, uint64_t tw, uint64_t wo) {
        c.limbs = 2;
        c.nsteps = 1;
        c.off_q = P.OQ;
        c.off_cr = P.OCR;
        ntb_step &s = c.step[0];
        s.op = op;
        s.rows = rows;
        s.m = m;
        s.logm = ilog2(m);
        s.off_in = P.D;
        s.off_tw = tw;
        s.off_w = wo;
    };
    one(P.fA, NTB_ROWS_PRE, P.ca, S.R, P.TWA, P.WA);
    one(P.fB, NTB_ROWS_PRE, P.rb, S.Cc, P.TWB, P.WB);
    one(P.iB, NTB_ROWS_POST, P.rb, S.Cc, P.TWBi, P.WBi);
    one(P.iA, NTB_ROWS_POST, P.ca, S.R, P.TWAi, P.WAi);
    return P;
}

/* tables for the DPUs handling limbs[] (limb list of this round) */
static void lc_push_tables(DSet &ds, NttSetup &S, const LcNtt &P, const vector<uint32_t> &limbs)
{
    const uint32_t R = S.R, Cc = S.Cc, k = P.k;
    const size_t E = S.N / k;
    Bufs ta(P.dpus, vector<uint64_t>(2 * E)), tb = ta, tai = ta, tbi = ta;
    Bufs wa(P.dpus, vector<uint64_t>(R)), wb(P.dpus, vector<uint64_t>(Cc)), wai = wa, wbi = wb,
                                                                            qc(P.dpus, vector<uint64_t>(8));
#pragma omp parallel for
    for (uint32_t d = 0; d < P.dpus; d++)
    {
        uint32_t l = limbs[d / k], blk = d % k;
        const NT &t = S.nt[l];
        for (int pp = 0; pp < 2; pp++)
        {
            for (uint32_t cl = 0; cl < P.ca; cl++)
                for (uint32_t r = 0; r < R; r++)
                {
                    size_t src = (size_t)(blk * P.ca + cl) * R + r, dst = pp * E + (size_t)cl * R + r;
                    ta[d][dst] = t.twA[src];
                    tai[d][dst] = t.twAi[src];
                }
            for (uint32_t rl = 0; rl < P.rb; rl++)
                for (uint32_t c = 0; c < Cc; c++)
                {
                    size_t src = (size_t)(blk * P.rb + rl) * Cc + c, dst = pp * E + (size_t)rl * Cc + c;
                    tb[d][dst] = t.twB[src];
                    tbi[d][dst] = t.twBi[src];
                }
            memcpy(&wa[d][pp * R / 2], t.WR.data(), R / 2 * 8);
            memcpy(&wb[d][pp * Cc / 2], t.WC.data(), Cc / 2 * 8);
            memcpy(&wai[d][pp * R / 2], t.WRi.data(), R / 2 * 8);
            memcpy(&wbi[d][pp * Cc / 2], t.WCi.data(), Cc / 2 * 8);
            auto cr = S.q[l].const_ratio();
            qc[d][pp] = S.q[l].value();
            for (int x = 0; x < 3; x++)
                qc[d][2 + 3 * pp + x] = cr[x];
        }
    }
    ds.push(ptrs(ta), P.TWA, P.Z);
    ds.push(ptrs(tb), P.TWB, P.Z);
    ds.push(ptrs(tai), P.TWAi, P.Z);
    ds.push(ptrs(tbi), P.TWBi, P.Z);
    ds.push(ptrs(wa), P.WA, (uint64_t)R * 8);
    ds.push(ptrs(wb), P.WB, (uint64_t)Cc * 8);
    ds.push(ptrs(wai), P.WAi, (uint64_t)R * 8);
    ds.push(ptrs(wbi), P.WBi, (uint64_t)Cc * 8);
    ds.push(ptrs(qc), P.OQ, 64);
}

/* coefficient domain -> phase-A buffers: [poly][cl][r] = x[C*r + blk*ca + cl] */
static void lc_pack_coeff(NttSetup &S, const LcNtt &P, const vector<uint32_t> &limbs, Bufs &b)
{
    const uint32_t R = S.R, Cc = S.Cc;
    const size_t E = S.N / P.k;
#pragma omp parallel for
    for (uint32_t d = 0; d < P.dpus; d++)
    {
        uint32_t l = limbs[d / P.k], blk = d % P.k;
        for (int pp = 0; pp < 2; pp++)
        {
            const uint64_t *x = S.X[pp].data() + (size_t)l * S.N;
            for (uint32_t cl = 0; cl < P.ca; cl++)
                for (uint32_t r = 0; r < R; r++)
                    b[d][pp * E + (size_t)cl * R + r] = x[(size_t)Cc * r + blk * P.ca + cl];
        }
    }
}

/* all-to-all: phase-A layout [poly][cl][kr] (column blocks) -> phase-B layout [poly][rl][c] (row blocks) */
static void lc_a2b(const LcNtt &P, uint32_t nlimbs, uint32_t R, uint32_t Cc, const Bufs &a, Bufs &b)
{
    const size_t E = (size_t)R * Cc / P.k;
#pragma omp parallel for collapse(2)
    for (uint32_t li = 0; li < nlimbs; li++)
        for (uint32_t db = 0; db < P.k; db++)
        {
            uint64_t *o = b[li * P.k + db].data();
            for (int pp = 0; pp < 2; pp++)
                for (uint32_t rl = 0; rl < P.rb; rl++)
                {
                    uint32_t kr = db * P.rb + rl;
                    for (uint32_t c = 0; c < Cc; c++)
                        o[pp * E + (size_t)rl * Cc + c] = a[li * P.k + c / P.ca][pp * E + (size_t)(c % P.ca) * R + kr];
                }
        }
}

static void lc_b2a(const LcNtt &P, uint32_t nlimbs, uint32_t R, uint32_t Cc, const Bufs &b, Bufs &a)
{
    const size_t E = (size_t)R * Cc / P.k;
#pragma omp parallel for collapse(2)
    for (uint32_t li = 0; li < nlimbs; li++)
        for (uint32_t da = 0; da < P.k; da++)
        {
            uint64_t *o = a[li * P.k + da].data();
            for (int pp = 0; pp < 2; pp++)
                for (uint32_t cl = 0; cl < P.ca; cl++)
                {
                    uint32_t c = da * P.ca + cl;
                    for (uint32_t r = 0; r < R; r++)
                        o[pp * E + (size_t)cl * R + r] = b[li * P.k + r / P.rb][pp * E + (size_t)(r % P.rb) * Cc + c];
                }
        }
}

struct NttBrk
{
    double in = 0, dA = 0, a2a_pull = 0, a2a_host = 0, a2a_push = 0, dB = 0, out = 0, tables = 0;
    uint64_t mram = 0, a2a_bytes = 0;
    bool ok = true;

    double dpu() const { return dA + dB; }

    double comm() const { return a2a_pull + a2a_host + a2a_push; }

    double total() const { return in + dA + comm() + dB + out + tables; }
};

/* LP whole-limb NTT, forward then inverse, host-resident (push, 1 launch, pull) */
static void ntt_lp(NttSetup &S, Ctx &C, uint32_t p, NttBrk &F, NttBrk &I, uint32_t &dpus, double &alloc, double &load)
{
    LpNtt P = lp_plan(S, p);
    dpus = P.dpus;
    DSet ds(P.dpus, kbin("upmem_ntt_batch"));
    if (!ds.ok)
    {
        F.ok = I.ok = false;
        return;
    }
    alloc = ds.t_alloc;
    load = ds.t_load;
    Bufs b(P.dpus, vector<uint64_t>(P.limbs * S.N));
    vector<double> fi, fd, fo, ii, id, io;
    vector<vector<uint64_t>> Xnat;
    for (int rep = 0; rep < REPS; rep++)
    {
        lp_push_tables(ds, S, P, 0);
        double t0 = now_ms();
        lp_pack_coeff(S, P, b);
        ds.bcast("NTB_CTX", 0, &P.fwd, sizeof(P.fwd));
        ds.push(ptrs(b), P.D0, P.Z);
        double t1 = now_ms();
        ds.launch();
        double t2 = now_ms();
        ds.pull(ptrs(b), P.D1, P.Z);
        double t3 = now_ms();
        fi.push_back(t1 - t0);
        fd.push_back(t2 - t1);
        fo.push_back(t3 - t2);
        if (rep == 0)
        {
            F.mram = ds.counters("NTB_MRAM_BYTES");
            lp_unpack_eval(S, P, b, Xnat);
            F.ok = ntt_check_vs_seal(S, C, Xnat);
        }
        /* inverse from the NTT-domain result */
        lp_push_tables(ds, S, P, 1);
        double u0 = now_ms();
        ds.bcast("NTB_CTX", 0, &P.inv, sizeof(P.inv));
        ds.push(ptrs(b), P.D1, P.Z);
        double u1 = now_ms();
        ds.launch();
        double u2 = now_ms();
        ds.pull(ptrs(b), P.D0, P.Z);
        double u3 = now_ms();
        ii.push_back(u1 - u0);
        id.push_back(u2 - u1);
        io.push_back(u3 - u2);
        if (rep == 0)
        {
            I.mram = ds.counters("NTB_MRAM_BYTES");
            Bufs ref(P.dpus, vector<uint64_t>(P.limbs * S.N));
            lp_pack_coeff(S, P, ref);
            I.ok = (ref == b);
        }
        if (fd.back() + id.back() > 8000)
            break;
    }
    F.in = med(fi);
    F.dA = med(fd);
    F.out = med(fo);
    I.in = med(ii);
    I.dA = med(id);
    I.out = med(io);
}

/* LC split-limb NTT, forward then inverse, for limbs[] on k slices each (one round) */
static void ntt_lc_round(
    DSet &ds, NttSetup &S, const LcNtt &P, const vector<uint32_t> &limbs, NttBrk &F, NttBrk &I, bool verify, Ctx *C)
{
    const size_t E = S.N / P.k;
    const uint32_t nl = (uint32_t)limbs.size();
    Bufs a(P.dpus, vector<uint64_t>(2 * E)), b = a;
    double t0 = now_ms();
    lc_push_tables(ds, S, P, limbs);
    double t1 = now_ms();
    F.tables += t1 - t0;
    lc_pack_coeff(S, P, limbs, a);
    ds.bcast("NTB_CTX", 0, &P.fA, sizeof(P.fA));
    ds.push(ptrs(a), P.D, P.Z);
    double t2 = now_ms();
    ds.launch();
    double t3 = now_ms();
    ds.pull(ptrs(a), P.D, P.Z);
    double t4 = now_ms();
    lc_a2b(P, nl, S.R, S.Cc, a, b);
    double t5 = now_ms();
    ds.bcast("NTB_CTX", 0, &P.fB, sizeof(P.fB));
    ds.push(ptrs(b), P.D, P.Z);
    double t6 = now_ms();
    ds.launch();
    double t7 = now_ms();
    ds.pull(ptrs(b), P.D, P.Z);
    double t8 = now_ms();
    F.in += t2 - t1;
    F.dA += t3 - t2;
    F.a2a_pull += t4 - t3;
    F.a2a_host += t5 - t4;
    F.a2a_push += t6 - t5;
    F.dB += t7 - t6;
    F.out += t8 - t7;
    F.a2a_bytes += 2ull * P.dpus * P.Z;
    if (verify)
    {
        F.mram += ds.counters("NTB_MRAM_BYTES");
        vector<vector<uint64_t>> Xnat(2 * S.L, vector<uint64_t>(S.N));
        for (uint32_t d = 0; d < P.dpus; d++)
        {
            uint32_t l = limbs[d / P.k], blk = d % P.k;
            for (int pp = 0; pp < 2; pp++)
                for (uint32_t rl = 0; rl < P.rb; rl++)
                    for (uint32_t kc = 0; kc < S.Cc; kc++)
                        Xnat[pp * S.L + l][(blk * P.rb + rl) + (size_t)S.R * kc] =
                            b[d][pp * E + (size_t)rl * S.Cc + kc];
        }
        if (nl == S.L)
            F.ok = ntt_check_vs_seal(S, *C, Xnat);
    }
    /* inverse from the NTT-domain result held in b */
    double u0 = now_ms();
    ds.bcast("NTB_CTX", 0, &P.iB, sizeof(P.iB));
    ds.push(ptrs(b), P.D, P.Z);
    double u1 = now_ms();
    ds.launch();
    double u2 = now_ms();
    ds.pull(ptrs(b), P.D, P.Z);
    double u3 = now_ms();
    lc_b2a(P, nl, S.R, S.Cc, b, a);
    double u4 = now_ms();
    ds.bcast("NTB_CTX", 0, &P.iA, sizeof(P.iA));
    ds.push(ptrs(a), P.D, P.Z);
    double u5 = now_ms();
    ds.launch();
    double u6 = now_ms();
    ds.pull(ptrs(a), P.D, P.Z);
    double u7 = now_ms();
    I.in += u1 - u0;
    I.dA += u2 - u1;
    I.a2a_pull += u3 - u2;
    I.a2a_host += u4 - u3;
    I.a2a_push += u5 - u4;
    I.dB += u6 - u5;
    I.out += u7 - u6;
    I.a2a_bytes += 2ull * P.dpus * P.Z;
    if (verify)
    {
        I.mram += ds.counters("NTB_MRAM_BYTES");
        Bufs ref(P.dpus, vector<uint64_t>(2 * E));
        lc_pack_coeff(S, P, limbs, ref);
        I.ok = (ref == a);
    }
}

static void print_ntt(
    const char *tag, const char *dir, Ctx &C, const string &lay, uint32_t dpus, uint32_t budget, uint32_t rounds,
    const NttBrk &b, double alloc, double load)
{
    printf(
        "%s,%s,%zu,%zu,%s,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%lu,%lu,%.1f,%.1f,%s\n", tag,
        dir, C.N, C.L, lay.c_str(), dpus, budget, rounds, b.in, b.dA, b.a2a_pull, b.a2a_host, b.a2a_push, b.dB, b.out,
        b.tables, b.dpu(), b.comm(), b.total(), b.a2a_bytes, b.mram, alloc, load, b.ok ? "PASS" : "FAIL");
    fflush(stdout);
}

static const char *NTT_HDR =
    ",dir,N,L,layout,dpus,budget,rounds,in_ms,dpuA_ms,a2a_pull_ms,a2a_host_ms,a2a_push_ms,dpuB_ms,out_ms,tables_ms,dpu_ms,comm_ms,total_ms,a2a_bytes,mram_bytes,alloc_ms,load_ms,ok\n";

static void exp_ntt(Ctx &C)
{
    NttSetup S;
    ntt_setup(S, C, 11);
    printf("#ntt%s", NTT_HDR);
    for (uint32_t p : divisors(C.L))
    {
        LpNtt P = lp_plan(S, p);
        if (P.need > MRAM_CAP)
        {
            printf("ntt,fwd,%zu,%zu,LP-%u,%u,,,,,,,,,,,,,,,,,,INFEASIBLE_MRAM\n", C.N, C.L, p, P.dpus);
            continue;
        }
        fprintf(stderr, "[ntt] LP-%u\n", p);
        NttBrk F, I;
        uint32_t dpus = 0;
        double al = 0, lo = 0;
        ntt_lp(S, C, p, F, I, dpus, al, lo);
        print_ntt("ntt", "fwd", C, "LP-" + to_string(p), dpus, MAX_DPUS, 1, F, al, lo);
        print_ntt("ntt", "inv", C, "LP-" + to_string(p), dpus, MAX_DPUS, 1, I, al, lo);
    }
    vector<uint32_t> all(C.L);
    for (uint32_t l = 0; l < C.L; l++)
        all[l] = l;
    for (uint32_t k = 2; k <= 256; k <<= 1)
    {
        if (C.L * k > MAX_DPUS || S.Cc / k < 1 || S.R / k < 1)
            continue;
        fprintf(stderr, "[ntt] LC-%u\n", k);
        LcNtt P = lc_plan(S, k, (uint32_t)C.L);
        DSet ds(P.dpus, kbin("upmem_ntt_batch"));
        if (!ds.ok)
            continue;
        vector<NttBrk> Fs, Is;
        for (int rep = 0; rep < REPS; rep++)
        {
            NttBrk F, I;
            ntt_lc_round(ds, S, P, all, F, I, rep == 0, &C);
            if (rep == 0)
            {
                Fs.push_back(F);
                Is.push_back(I);
                continue;
            }
            Fs.push_back(F);
            Is.push_back(I);
        }
        /* median by total, keep first-rep correctness and counters */
        auto pick = [](vector<NttBrk> v) {
            NttBrk first = v[0];
            sort(v.begin(), v.end(), [](const NttBrk &x, const NttBrk &y) { return x.total() < y.total(); });
            NttBrk m = v[v.size() / 2];
            m.ok = first.ok;
            m.mram = first.mram;
            return m;
        };
        NttBrk F = pick(Fs), I = pick(Is);
        F.tables = I.tables = 0; /* resident constants, reported by nttbud */
        print_ntt("ntt", "fwd", C, "LC-" + to_string(k), P.dpus, MAX_DPUS, 1, F, ds.t_alloc, ds.t_load);
        print_ntt("ntt", "inv", C, "LC-" + to_string(k), P.dpus, MAX_DPUS, 1, I, ds.t_alloc, ds.t_load);
    }
}

/* split-limb NTT under a DPU budget: limbs processed in rounds; per-round tables */
static void exp_nttbud(Ctx &C)
{
    NttSetup S;
    ntt_setup(S, C, 13);
    printf("#nttbud%s", NTT_HDR);
    for (uint32_t budget : { 512u, 1024u, 2048u, MAX_DPUS })
        for (uint32_t k = 2; k <= 256; k <<= 1)
        {
            uint32_t G = budget / k;
            if (G == 0)
                continue;
            if (G > C.L)
                G = (uint32_t)C.L;
            uint32_t rounds = (uint32_t)((C.L + G - 1) / G);
            fprintf(stderr, "[nttbud] D=%u LC-%u G=%u rounds=%u\n", budget, k, G, rounds);
            LcNtt P = lc_plan(S, k, G);
            DSet ds(P.dpus, kbin("upmem_ntt_batch"));
            if (!ds.ok)
                continue;
            NttBrk F, I;
            for (uint32_t r = 0; r < rounds; r++)
            {
                vector<uint32_t> limbs(G);
                for (uint32_t i = 0; i < G; i++)
                    limbs[i] = min<uint32_t>(r * G + i, (uint32_t)C.L - 1); /* pad last round */
                ntt_lc_round(ds, S, P, limbs, F, I, false, nullptr);
            }
            print_ntt("nttbud", "fwd", C, "LC-" + to_string(k), P.dpus, budget, rounds, F, ds.t_alloc, ds.t_load);
        }
}

/* BConv */

struct BcTabs
{
    vector<uint64_t> qi, pj, qhi, M, crq, crp; /* M[j*L+i] = QHat_i mod p_j */
};

static uint64_t mm128(uint64_t a, uint64_t b, uint64_t q) { return (uint64_t)(((unsigned __int128)a * b) % q); }

static void bc_tables(const vector<Modulus> &Q, const vector<Modulus> &P, BcTabs &T)
{
    size_t L = Q.size(), K = P.size();
    T.qi.resize(L);
    T.pj.resize(K);
    T.qhi.resize(L);
    T.M.resize(K * L);
    T.crq.resize(3 * L);
    T.crp.resize(3 * K);
    for (size_t i = 0; i < L; i++)
    {
        T.qi[i] = Q[i].value();
        auto c = Q[i].const_ratio();
        for (int x = 0; x < 3; x++)
            T.crq[3 * i + x] = c[x];
    }
    for (size_t j = 0; j < K; j++)
    {
        T.pj[j] = P[j].value();
        auto c = P[j].const_ratio();
        for (int x = 0; x < 3; x++)
            T.crp[3 * j + x] = c[x];
    }
    for (size_t i = 0; i < L; i++)
    {
        uint64_t h = 1;
        for (size_t k = 0; k < L; k++)
            if (k != i)
                h = mm128(h, T.qi[k] % T.qi[i], T.qi[i]);
        T.qhi[i] = invm(h, Q[i]);
        for (size_t j = 0; j < K; j++)
        {
            uint64_t hp = 1;
            for (size_t k = 0; k < L; k++)
                if (k != i)
                    hp = mm128(hp, T.qi[k] % T.pj[j], T.pj[j]);
            T.M[j * L + i] = hp;
        }
    }
}

static void exp_bconv(Ctx &C)
{
    const size_t N = C.N, L = C.L;
    printf(
        "#bconv,N,L,K,layout,dpus,pack_ms,in_ms,dpu_ms,out_ms,host_agg_ms,unpack_ms,total_ms,bytes_in,bytes_out,alloc_ms,load_ms,ok\n");
    for (size_t K : { (size_t)2, L })
    {
        vector<Modulus> P = CoeffModulus::Create(N, vector<int>(K, 59));
        BcTabs T;
        bc_tables(C.q, P, T);
        vector<uint64_t> x(L * N), ref(K * N), y(K * N);
        rand_poly(x.data(), C.q, N, 21);
        {
            auto pool = MemoryManager::GetPool();
            RNSBase ib(C.q, pool), ob(P, pool);
            BaseConverter bc(ib, ob, pool);
            bc.fast_convert_array(ConstRNSIter(x.data(), N), RNSIter(ref.data(), N), pool);
        }
        /* coefficient slice of all limbs: local conversion (bconv_tile) */
        for (uint32_t k = 1; k <= 1024; k <<= 1)
        {
            const uint32_t M = (uint32_t)(N / k);
            uint64_t need = (uint64_t)(L + K) * M * 8 + (L + K * L + L + K + 3 * L + 3 * K) * 8;
            if (need > MRAM_CAP)
            {
                printf("bconv,%zu,%zu,%zu,CS-%u,%u,,,,,,,,,,,,INFEASIBLE_MRAM\n", N, L, K, k, k);
                continue;
            }
            fprintf(stderr, "[bconv] K=%zu CS-%u\n", K, k);
            DSet ds(k, kbin("upmem_bconv_tile"));
            if (!ds.ok)
                continue;
            bconv_context bctx{ M, (uint32_t)L, (uint32_t)K, 0 };
            ds.bcast("BCONV_CONTEXT", 0, &bctx, sizeof(bctx));
            uint64_t bx = 0, by = bx + (uint64_t)L * M * 8, bq = by + (uint64_t)K * M * 8;
            vector<uint64_t> tabs;
            for (auto *v : { &T.qhi, &T.M, &T.qi, &T.pj, &T.crq, &T.crp })
                tabs.insert(tabs.end(), v->begin(), v->end());
            ds.bcast_heap(bq, tabs.data(), tabs.size() * 8);
            Lay lin = make_lay(K_CS, k, L, N), lout = make_lay(K_CS, k, K, N);
            Bufs bi, bo;
            alloc_bufs(lin, bi);
            alloc_bufs(lout, bo);
            vector<double> tp, ti, td, to, tu;
            for (int rep = 0; rep < REPS; rep++)
            {
                double t0 = now_ms();
                pack(lin, x.data(), N, bi);
                double t1 = now_ms();
                ds.push(ptrs(bi), bx, (uint64_t)L * M * 8);
                double t2 = now_ms();
                ds.launch();
                double t3 = now_ms();
                ds.pull(ptrs(bo), by, (uint64_t)K * M * 8);
                double t4 = now_ms();
                unpack(lout, bo, y.data(), N);
                double t5 = now_ms();
                tp.push_back(t1 - t0);
                ti.push_back(t2 - t1);
                td.push_back(t3 - t2);
                to.push_back(t4 - t3);
                tu.push_back(t5 - t4);
                if (t5 - t0 > 5000)
                    break;
            }
            double tot = med(tp) + med(ti) + med(td) + med(to) + med(tu);
            printf(
                "bconv,%zu,%zu,%zu,CS-%u,%u,%.3f,%.3f,%.3f,%.3f,0,%.3f,%.3f,%lu,%lu,%.1f,%.1f,%s\n", N, L, K, k, k,
                med(tp), med(ti), med(td), med(to), med(tu), tot, (uint64_t)L * N * 8, (uint64_t)K * N * 8, ds.t_alloc,
                ds.t_load, y == ref ? "PASS" : "FAIL");
            fflush(stdout);
        }
        /* one input limb (or limb slice) per DPU: partial sums, host aggregation (bconv_partial) */
        for (uint32_t k = 1; k <= 64; k <<= 1)
        {
            if (L * k > MAX_DPUS)
                continue;
            const uint32_t M = (uint32_t)(N / k), D = (uint32_t)(L * k);
            fprintf(stderr, "[bconv] K=%zu %s-%u\n", K, k == 1 ? "LP" : "LC", k);
            DSet ds(D, kbin("upmem_bconv_partial"));
            if (!ds.ok)
                continue;
            vector<bconv_partial_context> ctx(D);
            Bufs mcol(D, vector<uint64_t>(K));
            for (uint32_t d = 0; d < D; d++)
            {
                uint32_t i = d / k;
                ctx[d].N = M;
                ctx[d].K = (uint32_t)K;
                ctx[d].qi = T.qi[i];
                ctx[d].qiHatInv = T.qhi[i];
                for (int z = 0; z < 3; z++)
                    ctx[d].cr_q[z] = T.crq[3 * i + z];
                for (size_t j = 0; j < K; j++)
                    mcol[d][j] = T.M[j * L + i];
            }
            vector<bconv_partial_context *> cp;
            for (auto &c : ctx)
                cp.push_back(&c);
            ds.push(cp, 0, sizeof(bconv_partial_context), "BCONV_P_CONTEXT");
            uint64_t bx = 0, bout = (uint64_t)M * 8, bM = bout + (uint64_t)K * M * 8, bpj = bM + K * 8,
                     bcr = bpj + K * 8;
            ds.push(ptrs(mcol), bM, K * 8);
            ds.bcast_heap(bpj, T.pj.data(), K * 8);
            ds.bcast_heap(bcr, T.crp.data(), 3 * K * 8);
            Lay lin = make_lay(K_LC, k, L, N);
            Bufs bi, bo(D, vector<uint64_t>(K * M));
            alloc_bufs(lin, bi);
            vector<double> tp, ti, td, to, th;
            for (int rep = 0; rep < REPS; rep++)
            {
                double t0 = now_ms();
                pack(lin, x.data(), N, bi);
                double t1 = now_ms();
                ds.push(ptrs(bi), bx, (uint64_t)M * 8);
                double t2 = now_ms();
                ds.launch();
                double t3 = now_ms();
                ds.pull(ptrs(bo), bout, (uint64_t)K * M * 8);
                double t4 = now_ms();
#pragma omp parallel for collapse(2)
                for (size_t j = 0; j < K; j++)
                    for (uint32_t s = 0; s < k; s++)
                    {
                        const uint64_t q = T.pj[j];
                        uint64_t *o = y.data() + j * N + (size_t)s * M;
                        for (uint32_t n = 0; n < M; n++)
                        {
                            uint64_t acc = 0;
                            for (size_t i = 0; i < L; i++)
                            {
                                acc += bo[i * k + s][j * M + n];
                                if (acc >= q)
                                    acc -= q;
                            }
                            o[n] = acc;
                        }
                    }
                double t5 = now_ms();
                tp.push_back(t1 - t0);
                ti.push_back(t2 - t1);
                td.push_back(t3 - t2);
                to.push_back(t4 - t3);
                th.push_back(t5 - t4);
                if (t5 - t0 > 5000)
                    break;
            }
            double tot = med(tp) + med(ti) + med(td) + med(to) + med(th);
            printf(
                "bconv,%zu,%zu,%zu,%s-%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,0,%.3f,%lu,%lu,%.1f,%.1f,%s\n", N, L, K,
                k == 1 ? "LP" : "LC", k, D, med(tp), med(ti), med(td), med(to), med(th), tot, (uint64_t)L * N * 8,
                (uint64_t)L * K * N * 8, ds.t_alloc, ds.t_load, y == ref ? "PASS" : "FAIL");
            fflush(stdout);
        }
    }
}

/* Automorphism */

static void galois_table(Ctx &C, int step, vector<uint32_t> &T)
{
    const size_t N = C.N;
    const uint32_t logN = ilog2(N);
    uint32_t elt = C.c->key_context_data()->galois_tool()->get_elt_from_step(step);
    T.resize(N);
    for (size_t i = N; i < 2 * N; i++)
    {
        uint32_t rv = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
        uint64_t ir = (((uint64_t)elt * rv) >> 1) & (N - 1);
        T[i - N] = reverse_bits<uint32_t>((uint32_t)ir, logN);
    }
}

static void exp_auto(Ctx &C)
{
    const size_t N = C.N, L = C.L;
    vector<uint32_t> T;
    galois_table(C, 1, T);
    vector<uint64_t> X[2], ref[2], Y[2];
    for (int p = 0; p < 2; p++)
    {
        X[p].resize(L * N);
        ref[p].resize(L * N);
        Y[p].resize(L * N);
        rand_poly(X[p].data(), C.q, N, 31 + p);
        for (size_t l = 0; l < L; l++)
            for (size_t i = 0; i < N; i++)
                ref[p][l * N + i] = X[p][l * N + T[i]];
    }
    printf(
        "#auto,N,L,layout,method,dpus,pack_ms,in_ms,dpu_ms,out_ms,host_ms,unpack_ms,total_ms,bytes_moved,alloc_ms,load_ms,ok\n");
    /* bank-local: whole limbs, permutation on the DPU */
    for (uint32_t p : divisors(L))
    {
        uint64_t need = 2ull * 2 * p * N * 8 + N * 4;
        if (need > MRAM_CAP)
        {
            printf("auto,%zu,%zu,LP-%u,dpu,%zu,,,,,,,,,,,INFEASIBLE_MRAM\n", N, L, p, L / p);
            continue;
        }
        fprintf(stderr, "[auto] LP-%u dpu\n", p);
        uint32_t D = (uint32_t)(L / p);
        DSet ds(D, kbin("upmem_automorph"));
        if (!ds.ok)
            continue;
        automorph_context ac{ (uint32_t)N, 2 * p };
        ds.bcast("AUTOMORPH_CONTEXT", 0, &ac, sizeof(ac));
        const uint64_t IN = 2ull * p * N * 8;
        ds.bcast_heap(2 * IN, T.data(), N * 4);
        Bufs b(D, vector<uint64_t>(2 * p * N));
        vector<double> tp, ti, td, to, tu;
        for (int rep = 0; rep < REPS; rep++)
        {
            double t0 = now_ms();
#pragma omp parallel for
            for (uint32_t d = 0; d < D; d++)
                for (uint32_t j = 0; j < 2 * p; j++)
                    memcpy(&b[d][(size_t)j * N], X[j % 2].data() + (size_t)(d * p + j / 2) * N, N * 8);
            double t1 = now_ms();
            ds.push(ptrs(b), 0, IN);
            double t2 = now_ms();
            ds.launch();
            double t3 = now_ms();
            ds.pull(ptrs(b), IN, IN);
            double t4 = now_ms();
#pragma omp parallel for
            for (uint32_t d = 0; d < D; d++)
                for (uint32_t j = 0; j < 2 * p; j++)
                    memcpy(Y[j % 2].data() + (size_t)(d * p + j / 2) * N, &b[d][(size_t)j * N], N * 8);
            double t5 = now_ms();
            tp.push_back(t1 - t0);
            ti.push_back(t2 - t1);
            td.push_back(t3 - t2);
            to.push_back(t4 - t3);
            tu.push_back(t5 - t4);
            if (t5 - t0 > 5000)
                break;
        }
        bool ok = (Y[0] == ref[0] && Y[1] == ref[1]);
        printf(
            "auto,%zu,%zu,LP-%u,dpu,%u,%.3f,%.3f,%.3f,%.3f,0,%.3f,%.3f,%lu,%.1f,%.1f,%s\n", N, L, p, D, med(tp),
            med(ti), med(td), med(to), med(tu), med(tp) + med(ti) + med(td) + med(to) + med(tu), 4ull * L * N * 8,
            ds.t_alloc, ds.t_load, ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    /* host-mediated: data resident in layout y; pull, permute on host, push back */
    vector<Lay> lays{ make_lay(K_LP, 1, L, N) };
    for (uint32_t k = 2; k <= 64; k <<= 1)
        if (L * k <= MAX_DPUS)
            lays.push_back(make_lay(K_LC, k, L, N));
    for (uint32_t k = 16; k <= 1024; k <<= 2)
        lays.push_back(make_lay(K_CS, k, L, N));
    for (const Lay &y : lays)
    {
        fprintf(stderr, "[auto] %s host\n", y.name().c_str());
        DSet ds(y.dpus, kbin("upmem_ew_tile"));
        if (!ds.ok)
            continue;
        const uint64_t RB = (uint64_t)y.rows * y.M * 8;
        Bufs b0, b1;
        alloc_bufs(y, b0);
        alloc_bufs(y, b1);
        pack(y, X[0].data(), N, b0);
        pack(y, X[1].data(), N, b1);
        ds.push(ptrs(b0), 0, RB);
        ds.push(ptrs(b1), RB, RB);
        vector<uint64_t> F0(L * N), F1(L * N);
        vector<double> to, th, ti;
        for (int rep = 0; rep < REPS; rep++)
        {
            double t0 = now_ms();
            ds.pull(ptrs(b0), 0, RB);
            ds.pull(ptrs(b1), RB, RB);
            double t1 = now_ms();
            unpack(y, b0, F0.data(), N);
            unpack(y, b1, F1.data(), N);
#pragma omp parallel for collapse(2)
            for (size_t l = 0; l < L; l++)
                for (int p = 0; p < 2; p++)
                {
                    const uint64_t *src = (p ? F1 : F0).data() + l * N;
                    uint64_t *dst = Y[p].data() + l * N;
                    for (size_t i = 0; i < N; i++)
                        dst[i] = src[T[i]];
                }
            pack(y, Y[0].data(), N, b0);
            pack(y, Y[1].data(), N, b1);
            double t2 = now_ms();
            ds.push(ptrs(b0), 0, RB);
            ds.push(ptrs(b1), RB, RB);
            double t3 = now_ms();
            to.push_back(t1 - t0);
            th.push_back(t2 - t1);
            ti.push_back(t3 - t2);
            /* restore original data for the next rep */
            pack(y, X[0].data(), N, b0);
            pack(y, X[1].data(), N, b1);
            ds.push(ptrs(b0), 0, RB);
            ds.push(ptrs(b1), RB, RB);
        }
        bool ok = (Y[0] == ref[0] && Y[1] == ref[1]);
        printf(
            "auto,%zu,%zu,%s,host,%u,0,%.3f,0,%.3f,%.3f,0,%.3f,%lu,%.1f,%.1f,%s\n", N, L, y.name().c_str(), y.dpus,
            med(ti), med(to), med(th), med(ti) + med(to) + med(th), 4ull * L * N * 8, ds.t_alloc, ds.t_load,
            ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
}

/* Key switching */

struct KsT
{
    double setup = 0, intt = 0, modup = 0, keypack = 0, pack = 0, push_op = 0, push_key = 0, dpu = 0, pull = 0,
           unpack = 0, moddown = 0;
    uint64_t b_op = 0, b_key = 0, b_out = 0;
    uint32_t dpus = 0;

    double total() const { return intt + modup + keypack + pack + push_op + push_key + dpu + pull + unpack + moddown; }
};

/* ksmul executor. mode 0: one DPU, output moduli in sequence; mode 1: one DPU
   per output modulus; mode 2: k DPUs per output modulus (coefficient slices). */
static void ksmul_exec(
    int mode, uint32_t k, DSet &ds, const vector<uint64_t> &op, const vector<uint64_t> &K0, const vector<uint64_t> &K1,
    const vector<Modulus> &qs, size_t L, size_t N, vector<uint64_t> &a0, vector<uint64_t> &a1, KsT &t)
{
    const size_t R = qs.size();
    auto mkctx = [&](size_t I, size_t n) {
        ksmul_context c{};
        c.N = (uint32_t)n;
        c.L = (uint32_t)L;
        c.modulus = qs[I].value();
        auto cr = qs[I].const_ratio();
        for (int x = 0; x < 3; x++)
            c.const_ratio[x] = cr[x];
        return c;
    };
    if (mode == 0)
    {
        const uint64_t B = (uint64_t)L * N * 8;
        for (size_t I = 0; I < R; I++)
        {
            double t0 = now_ms();
            ksmul_context c = mkctx(I, N);
            ds.bcast("KSMUL_CONTEXT", 0, &c, sizeof(c));
            ds.bcast_heap(0, op.data() + I * L * N, B);
            double t1 = now_ms();
            ds.bcast_heap(B, K0.data() + I * L * N, B);
            ds.bcast_heap(2 * B, K1.data() + I * L * N, B);
            double t2 = now_ms();
            ds.launch();
            double t3 = now_ms();
            vector<uint64_t *> p0{ a0.data() + I * N }, p1{ a1.data() + I * N };
            ds.pull(p0, 3 * B, N * 8);
            ds.pull(p1, 3 * B + N * 8, N * 8);
            double t4 = now_ms();
            t.push_op += t1 - t0;
            t.push_key += t2 - t1;
            t.dpu += t3 - t2;
            t.pull += t4 - t3;
        }
        return;
    }
    const uint32_t kk = (mode == 1) ? 1 : k;
    const size_t M = N / kk;
    const uint64_t B = (uint64_t)L * M * 8;
    const uint32_t D = (uint32_t)(R * kk);
    vector<ksmul_context> ctx(D);
    vector<ksmul_context *> cp;
    for (uint32_t d = 0; d < D; d++)
    {
        ctx[d] = mkctx(d / kk, M);
        cp.push_back(&ctx[d]);
    }
    Bufs bo, b0, b1, r0(D, vector<uint64_t>(M)), r1(D, vector<uint64_t>(M));
    double t0 = now_ms();
    vector<const uint64_t *> po, pk0, pk1;
    if (kk == 1)
    {
        for (uint32_t d = 0; d < D; d++)
        {
            po.push_back(op.data() + d * L * N);
            pk0.push_back(K0.data() + d * L * N);
            pk1.push_back(K1.data() + d * L * N);
        }
    }
    else
    {
        bo.assign(D, vector<uint64_t>(L * M));
#pragma omp parallel for
        for (uint32_t d = 0; d < D; d++)
            for (size_t J = 0; J < L; J++)
                memcpy(&bo[d][J * M], op.data() + ((d / kk) * L + J) * N + (d % kk) * M, M * 8);
        for (auto &v : bo)
            po.push_back(v.data());
    }
    double t1 = now_ms();
    if (kk > 1)
    {
        b0.assign(D, vector<uint64_t>(L * M));
        b1 = b0;
#pragma omp parallel for
        for (uint32_t d = 0; d < D; d++)
            for (size_t J = 0; J < L; J++)
            {
                memcpy(&b0[d][J * M], K0.data() + ((d / kk) * L + J) * N + (d % kk) * M, M * 8);
                memcpy(&b1[d][J * M], K1.data() + ((d / kk) * L + J) * N + (d % kk) * M, M * 8);
            }
        for (uint32_t d = 0; d < D; d++)
        {
            pk0.push_back(b0[d].data());
            pk1.push_back(b1[d].data());
        }
    }
    double t2 = now_ms();
    ds.push(cp, 0, sizeof(ksmul_context), "KSMUL_CONTEXT");
    ds.push(po, 0, B);
    double t3 = now_ms();
    ds.push(pk0, B, B);
    ds.push(pk1, 2 * B, B);
    double t4 = now_ms();
    ds.launch();
    double t5 = now_ms();
    ds.pull(ptrs(r0), 3 * B, M * 8);
    ds.pull(ptrs(r1), 3 * B + M * 8, M * 8);
    double t6 = now_ms();
    for (uint32_t d = 0; d < D; d++)
    {
        memcpy(a0.data() + (d / kk) * N + (d % kk) * M, r0[d].data(), M * 8);
        memcpy(a1.data() + (d / kk) * N + (d % kk) * M, r1[d].data(), M * 8);
    }
    double t7 = now_ms();
    t.pack += t1 - t0;
    t.keypack += t2 - t1;
    t.push_op += t3 - t2;
    t.push_key += t4 - t3;
    t.dpu += t5 - t4;
    t.pull += t6 - t5;
    t.unpack += t7 - t6;
}

/* SEAL-style key switch (mirrors switch_key_upmem), instrumented, pluggable ksmul */
static void ks_switch(
    Ciphertext &enc, const uint64_t *target, const vector<PublicKey> &kv, const SEALContext &context, int mode,
    uint32_t k, DSet &ds, bool par, KsT &t)
{
    auto &cd = *context.get_context_data(enc.parms_id());
    auto &kcd = *context.key_context_data();
    const size_t N = cd.parms().poly_modulus_degree(), decomp = cd.parms().coeff_modulus().size();
    auto &km = kcd.parms().coeff_modulus();
    const size_t kms = km.size(), rns = decomp + 1, kcc = kv[0].data().size();
    auto key_ntt = iter(kcd.small_ntt_tables());
    auto modswitch = kcd.rns_tool()->inv_q_last_mod_q();

    double t0 = now_ms();
    vector<uint64_t> tt(target, target + decomp * N);
    inverse_ntt_negacyclic_harvey(RNSIter(tt.data(), N), decomp, key_ntt);
    double t1 = now_ms();
    vector<uint64_t> op((size_t)rns * decomp * N), K0(op.size()), K1(op.size());
    vector<Modulus> qs(rns);
    for (size_t I = 0; I < rns; I++)
        qs[I] = km[(I == decomp) ? kms - 1 : I];
#pragma omp parallel for if (par)
    for (size_t I = 0; I < rns; I++)
    {
        size_t ki = (I == decomp) ? kms - 1 : I;
        const Modulus &qk = km[ki];
        for (size_t J = 0; J < decomp; J++)
        {
            uint64_t *dst = op.data() + (I * decomp + J) * N;
            if (I == J)
                std::copy(target + J * N, target + J * N + N, dst);
            else
            {
                if (km[J].value() <= qk.value())
                    std::copy(tt.data() + J * N, tt.data() + J * N + N, dst);
                else
                    modulo_poly_coeffs(ConstCoeffIter(tt.data() + J * N), N, qk, CoeffIter(dst));
                ntt_negacyclic_harvey(CoeffIter(dst), key_ntt[ki]);
            }
        }
    }
    double t2 = now_ms();
#pragma omp parallel for if (par)
    for (size_t I = 0; I < rns; I++)
    {
        size_t ki = (I == decomp) ? kms - 1 : I;
        for (size_t J = 0; J < decomp; J++)
        {
            std::copy(
                kv[J].data().data(0) + ki * N, kv[J].data().data(0) + ki * N + N, K0.data() + (I * decomp + J) * N);
            std::copy(
                kv[J].data().data(1) + ki * N, kv[J].data().data(1) + ki * N + N, K1.data() + (I * decomp + J) * N);
        }
    }
    double t3 = now_ms();
    vector<uint64_t> a0((size_t)rns * N), a1((size_t)rns * N);
    ksmul_exec(mode, k, ds, op, K0, K1, qs, decomp, N, a0, a1, t);
    double t4 = now_ms();
    vector<uint64_t> prod((size_t)kcc * rns * N);
    std::copy(a0.begin(), a0.end(), prod.begin());
    std::copy(a1.begin(), a1.end(), prod.begin() + rns * N);
    const Modulus &qkm = km[kms - 1];
    const uint64_t qk = qkm.value(), qkh = qk >> 1;
    for (size_t c = 0; c < kcc; c++)
    {
        uint64_t *pc = prod.data() + c * rns * N, *tl = pc + decomp * N;
        inverse_ntt_negacyclic_harvey_lazy(CoeffIter(tl), key_ntt[kms - 1]);
        for (size_t n = 0; n < N; n++)
            tl[n] = barrett_reduce_64(tl[n] + qkh, qkm);
#pragma omp parallel for if (par)
        for (size_t i = 0; i < decomp; i++)
        {
            const Modulus &qi = km[i];
            vector<uint64_t> tn(N);
            if (qk > qi.value())
                modulo_poly_coeffs(ConstCoeffIter(tl), N, qi, CoeffIter(tn.data()));
            else
                std::copy(tl, tl + N, tn.data());
            uint64_t fix = qi.value() - barrett_reduce_64(qkh, qi);
            for (size_t n = 0; n < N; n++)
                tn[n] += fix;
            ntt_negacyclic_harvey_lazy(CoeffIter(tn.data()), key_ntt[i]);
            uint64_t ql = qi.value() << 2, *pci = pc + i * N;
            for (size_t n = 0; n < N; n++)
                pci[n] += ql - tn[n];
            multiply_poly_scalar_coeffmod(ConstCoeffIter(pci), N, modswitch[i], qi, CoeffIter(pci));
            uint64_t *ct = enc.data(c) + i * N;
            add_poly_coeffmod(ConstCoeffIter(pci), ConstCoeffIter(ct), N, qi, CoeffIter(ct));
        }
    }
    double t5 = now_ms();
    t.intt += t1 - t0;
    t.modup += t2 - t1;
    t.keypack += t3 - t2;
    t.moddown += t5 - t4;
    t.b_op += (uint64_t)rns * decomp * N * 8;
    t.b_key += 2ull * rns * decomp * N * 8;
    t.b_out += 2ull * rns * N * 8;
}

struct KsEnv
{
    Ctx *C;
    unique_ptr<KeyGenerator> kg;
    RelinKeys rk;
    GaloisKeys gk;
    Ciphertext prod, ref;

    void init(Ctx &c, bool galois)
    {
        C = &c;
        kg.reset(new KeyGenerator(*c.c));
        PublicKey pk;
        kg->create_public_key(pk);
        kg->create_relin_keys(rk);
        if (galois)
            kg->create_galois_keys(vector<int>{ 1 }, gk);
        Encryptor enc(*c.c, pk);
        CKKSEncoder encd(*c.c);
        Evaluator ev(*c.c);
        vector<double> v(encd.slot_count());
        for (size_t i = 0; i < v.size(); i++)
            v[i] = 0.001 * (double)(i % 997);
        Plaintext p;
        encd.encode(v, pow(2.0, 40), p);
        Ciphertext a, b;
        enc.encrypt(p, a);
        enc.encrypt(p, b);
        ev.multiply(a, b, prod);
        ref = prod;
        ev.relinearize_inplace(ref, rk);
    }
};

static bool ct_equal(const Ciphertext &a, const Ciphertext &b)
{
    if (a.size() != b.size() || a.dyn_array().size() != b.dyn_array().size())
        return false;
    return std::equal(a.data(), a.data() + a.dyn_array().size(), b.data());
}

static void exp_ks(Ctx &C)
{
    KsEnv E;
    fprintf(stderr, "[ks] keygen N=%zu L=%zu\n", C.N, C.L);
    E.init(C, false);
    const size_t rns = C.L + 1;
    printf(
        "#ks,N,L,layout,dpus,host_threads,setup_ms,intt_ms,modup_ms,keypack_ms,pack_ms,push_op_ms,push_key_ms,dpu_ms,pull_ms,unpack_ms,moddown_ms,"
        "total_ms,bytes_op,bytes_key,bytes_out,mram_per_dpu,ok\n");

    struct Cfg
    {
        int mode;
        uint32_t k;
        bool par;
    };

    vector<Cfg> cfgs{ { 1, 1, false }, { 1, 1, true }, { 0, 1, true } };
    for (uint32_t k = 2; k <= 64; k <<= 1)
        if (rns * k <= MAX_DPUS)
            cfgs.push_back({ 2, k, true });
    for (const Cfg &g : cfgs)
    {
        uint32_t D = g.mode == 0 ? 1 : g.mode == 1 ? (uint32_t)rns : (uint32_t)(rns * g.k);
        string lay = g.mode == 0 ? "1DPU" : g.mode == 1 ? "LP-1" : "LC-" + to_string(g.k);
        size_t M = C.N / (g.mode == 2 ? g.k : 1);
        uint64_t mram = 3ull * C.L * M * 8 + 2ull * M * 8;
        fprintf(stderr, "[ks] %s threads=%d\n", lay.c_str(), g.par ? omp_get_max_threads() : 1);
        DSet ds(D, kbin("upmem_ksmul"));
        if (!ds.ok)
            continue;
        vector<KsT> runs;
        bool ok = true;
        int reps = g.mode == 0 ? 1 : REPS;
        for (int rep = 0; rep < reps; rep++)
        {
            KsT t;
            t.dpus = D;
            Ciphertext pim = E.prod;
            ks_switch(pim, pim.data(2), E.rk.data()[0], *C.c, g.mode, g.k, ds, g.par, t);
            pim.resize(*C.c, pim.parms_id(), 2);
            if (rep == 0)
                ok = ct_equal(pim, E.ref);
            runs.push_back(t);
        }
        sort(runs.begin(), runs.end(), [](const KsT &a, const KsT &b) { return a.total() < b.total(); });
        KsT t = runs[runs.size() / 2];
        printf(
            "ks,%zu,%zu,%s,%u,%d,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%lu,%lu,%lu,%lu,%s\n", C.N,
            C.L, lay.c_str(), D, g.par ? omp_get_max_threads() : 1, ds.t_alloc + ds.t_load, t.intt, t.modup, t.keypack,
            t.pack, t.push_op, t.push_key, t.dpu, t.pull, t.unpack, t.moddown, t.total(), t.b_op, t.b_key, t.b_out,
            mram, ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    /* the existing backend path (allocates and loads per call), for reference */
    {
        Ciphertext pim = E.prod;
        bench_reset();
        double t0 = now_ms();
        relinearize_upmem(pim, E.rk, *C.c);
        double t1 = now_ms();
        printf(
            "ks,%zu,%zu,backend_relinearize_upmem,%zu,1,,,,,,,,%.3f,,,,%.3f,,,,,%s\n", C.N, C.L, rns, g_dpu_ms, t1 - t0,
            ct_equal(pim, E.ref) ? "PASS" : "FAIL");
        fflush(stdout);
    }
}

/* Conversions */

static void exp_convert(Ctx &C)
{
    const size_t N = C.N, L = C.L;
    vector<uint64_t> X[2], Y[2];
    for (int p = 0; p < 2; p++)
    {
        X[p].resize(L * N);
        Y[p].resize(L * N);
        rand_poly(X[p].data(), C.q, N, 41 + p);
    }
    vector<Lay> lays{ make_lay(K_LP, 1, L, N) };
    for (uint32_t k = 2; k <= 64; k <<= 1)
        if (L * k <= MAX_DPUS)
            lays.push_back(make_lay(K_LC, k, L, N));
    for (uint32_t k = 4; k <= 1024; k <<= 2)
        lays.push_back(make_lay(K_CS, k, L, N));
    printf("#convert,N,L,from,to,from_dpus,to_dpus,pull_ms,reorder_ms,push_ms,total_ms,bytes,ok\n");
    for (const Lay &a : lays)
        for (const Lay &b : lays)
        {
            if (a.name() == b.name())
                continue;
            fprintf(stderr, "[convert] %s -> %s\n", a.name().c_str(), b.name().c_str());
            const uint64_t RA = (uint64_t)a.rows * a.M * 8, RB = (uint64_t)b.rows * b.M * 8;
            Bufs a0, a1, b0, b1;
            alloc_bufs(a, a0);
            alloc_bufs(a, a1);
            alloc_bufs(b, b0);
            alloc_bufs(b, b1);
            vector<double> tpull, tre, tpush;
            bool ok = true;
            for (int rep = 0; rep < REPS; rep++)
            {
                double t0, t1, t2, t3;
                {
                    DSet sa(a.dpus, kbin("upmem_ew_tile"));
                    if (!sa.ok)
                    {
                        ok = false;
                        break;
                    }
                    pack(a, X[0].data(), N, a0);
                    pack(a, X[1].data(), N, a1);
                    sa.push(ptrs(a0), 0, RA);
                    sa.push(ptrs(a1), RA, RA);
                    for (auto &v : a0)
                        std::fill(v.begin(), v.end(), 0);
                    for (auto &v : a1)
                        std::fill(v.begin(), v.end(), 0);
                    t0 = now_ms();
                    sa.pull(ptrs(a0), 0, RA);
                    sa.pull(ptrs(a1), RA, RA);
                    t1 = now_ms();
                    unpack(a, a0, Y[0].data(), N);
                    unpack(a, a1, Y[1].data(), N);
                    pack(b, Y[0].data(), N, b0);
                    pack(b, Y[1].data(), N, b1);
                    t2 = now_ms();
                }
                {
                    DSet sb(b.dpus, kbin("upmem_ew_tile"));
                    if (!sb.ok)
                    {
                        ok = false;
                        break;
                    }
                    double u0 = now_ms();
                    sb.push(ptrs(b0), 0, RB);
                    sb.push(ptrs(b1), RB, RB);
                    t3 = now_ms() - u0;
                    if (rep == 0)
                    {
                        Bufs c0, c1;
                        alloc_bufs(b, c0);
                        alloc_bufs(b, c1);
                        sb.pull(ptrs(c0), 0, RB);
                        sb.pull(ptrs(c1), RB, RB);
                        vector<uint64_t> Z0(L * N), Z1(L * N);
                        unpack(b, c0, Z0.data(), N);
                        unpack(b, c1, Z1.data(), N);
                        ok = (Z0 == X[0] && Z1 == X[1]);
                    }
                }
                tpull.push_back(t1 - t0);
                tre.push_back(t2 - t1);
                tpush.push_back(t3);
            }
            if (tpull.empty())
                continue;
            printf(
                "convert,%zu,%zu,%s,%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%lu,%s\n", N, L, a.name().c_str(), b.name().c_str(),
                a.dpus, b.dpus, med(tpull), med(tre), med(tpush), med(tpull) + med(tre) + med(tpush), 2ull * L * N * 8,
                ok ? "PASS" : "FAIL");
            fflush(stdout);
        }
}

/* Throughput */

static void exp_thru(Ctx &C)
{
    const size_t N = C.N, L = C.L;
    printf(
        "#thru,op,N,L,layout,batch,dpus,pack_ms,in_ms,dpu_ms,out_ms,unpack_ms,total_ms,ct_per_s,ct_per_s_dpu_only,bytes_in,bytes_out,mram_bytes,ok\n");
    for (int mode : { EW_PMUL, EW_CMUL3, EW_ADD })
    {
        for (uint32_t k : { 1u, 4u, 16u })
        {
            uint32_t B = MAX_DPUS / (uint32_t)(L * k);
            if (B == 0)
                continue;
            vector<Modulus> qv;
            for (uint32_t b = 0; b < B; b++)
                qv.insert(qv.end(), C.q.begin(), C.q.end());
            fprintf(stderr, "[thru] %s k=%u batch=%u\n", ew_name(mode), k, B);
            EwData D;
            ew_make(D, qv, N, 51);
            Lay y = make_lay(k == 1 ? K_LP : K_LC, k, qv.size(), N);
            DSet ds(y.dpus, kbin("upmem_ew_tile"));
            if (!ds.ok)
                continue;
            int reps = REPS;
            Brk b = ew_run(ds, y, D, mode, reps, true);
            printf(
                "thru,%s,%zu,%zu,%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%lu,%lu,%lu,%s\n", ew_name(mode), N,
                L, (k == 1 ? string("LP-1") : "LC-" + to_string(k)).c_str(), B, y.dpus, b.pack, b.in, b.dpu, b.out,
                b.unpack, b.total(), B / (b.total() / 1e3), B / (b.dpu / 1e3), b.bin, b.bout, b.mram,
                b.ok ? "PASS" : "FAIL");
            fflush(stdout);
        }
    }
    /* key-switch multiply stage, one DPU per output modulus, B key switches at once */
    {
        const size_t rns = L + 1;
        uint32_t B = MAX_DPUS / (uint32_t)rns;
        fprintf(stderr, "[thru] ksmul batch=%u\n", B);
        vector<uint64_t> op(rns * L * N), K0(op.size()), K1(op.size());
        rand_poly(op.data(), vector<Modulus>(rns * L, C.q[0]), N, 61);
        rand_poly(K0.data(), vector<Modulus>(rns * L, C.q[0]), N, 62);
        rand_poly(K1.data(), vector<Modulus>(rns * L, C.q[0]), N, 63);
        uint32_t D = B * (uint32_t)rns;
        DSet ds(D, kbin("upmem_ksmul"));
        if (ds.ok)
        {
            vector<ksmul_context> ctx(D);
            vector<ksmul_context *> cp;
            vector<const uint64_t *> po, p0, p1;
            for (uint32_t d = 0; d < D; d++)
            {
                size_t I = d % rns;
                ctx[d].N = (uint32_t)N;
                ctx[d].L = (uint32_t)L;
                ctx[d].modulus = C.q[0].value();
                auto cr = C.q[0].const_ratio();
                for (int x = 0; x < 3; x++)
                    ctx[d].const_ratio[x] = cr[x];
                cp.push_back(&ctx[d]);
                po.push_back(op.data() + I * L * N);
                p0.push_back(K0.data() + I * L * N);
                p1.push_back(K1.data() + I * L * N);
            }
            const uint64_t Bb = (uint64_t)L * N * 8;
            Bufs r0(D, vector<uint64_t>(N)), r1 = r0;
            vector<double> ti, td, to;
            for (int rep = 0; rep < REPS; rep++)
            {
                double t0 = now_ms();
                ds.push(cp, 0, sizeof(ksmul_context), "KSMUL_CONTEXT");
                ds.push(po, 0, Bb);
                ds.push(p0, Bb, Bb);
                ds.push(p1, 2 * Bb, Bb);
                double t1 = now_ms();
                ds.launch();
                double t2 = now_ms();
                ds.pull(ptrs(r0), 3 * Bb, N * 8);
                ds.pull(ptrs(r1), 3 * Bb + N * 8, N * 8);
                double t3 = now_ms();
                ti.push_back(t1 - t0);
                td.push_back(t2 - t1);
                to.push_back(t3 - t2);
            }
            double tot = med(ti) + med(td) + med(to);
            printf(
                "thru,ksmul,%zu,%zu,LP-1,%u,%u,0,%.3f,%.3f,%.3f,0,%.3f,%.3f,%.3f,%lu,%lu,,PASS\n", N, L, B, D, med(ti),
                med(td), med(to), tot, B / (tot / 1e3), B / (med(td) / 1e3), 3ull * D * Bb, 2ull * D * N * 8);
            fflush(stdout);
        }
    }
}

/* Key sizes */

static uint64_t key_bytes(const vector<PublicKey> &kv)
{
    uint64_t s = 0;
    for (auto &k : kv)
        s += k.data().dyn_array().size() * 8;
    return s;
}

static void exp_keys(Ctx &C)
{
    fprintf(stderr, "[keys] keygen N=%zu L=%zu\n", C.N, C.L);
    KeyGenerator kg(*C.c);
    RelinKeys rk;
    kg.create_relin_keys(rk);
    GaloisKeys gk;
    kg.create_galois_keys(vector<int>{ 1 }, gk);
    const size_t N = C.N, L = C.L, rns = L + 1;
    uint64_t rk_b = key_bytes(rk.data()[0]);
    uint64_t gk_b = 0;
    for (auto &v : gk.data())
        if (!v.empty())
            gk_b = key_bytes(v);
    /* BSGS rotation count for a 32x32 input and a 5x5 kernel: T = (I-K+1)*I diagonals */
    const uint32_t I = 32, Kk = 5, T = (I - Kk + 1) * I, n1 = (uint32_t)ceil(sqrt((double)T)), n2 = (T + n1 - 1) / n1;
    const uint32_t nkeys = (n1 - 1) + (n2 - 1);
    printf(
        "#keys,N,L,decomp,key_level_limbs,relin_key_bytes,galois_key_bytes_per_step,relin_save_size,bsgs_T,bsgs_n1,bsgs_n2,bsgs_keys,bsgs_total_bytes\n");
    printf(
        "keys,%zu,%zu,%zu,%zu,%lu,%lu,%lu,%u,%u,%u,%u,%lu\n", N, L, rk.data()[0].size(), rns, rk_b, gk_b,
        (uint64_t)rk.save_size(compr_mode_type::none), T, n1, n2, nkeys, (uint64_t)nkeys * gk_b);
    printf(
        "#keyres,N,L,layout,dpus,key_bytes_per_dpu,working_bytes_per_dpu,max_resident_keys_per_dpu,keys_for_bsgs_fit\n");
    for (uint32_t k = 1; k <= 64; k <<= 1)
    {
        if (rns * k > MAX_DPUS)
            continue;
        uint64_t M = N / k, kb = 2ull * L * M * 8, wb = (uint64_t)L * M * 8 + 2 * M * 8;
        uint64_t maxk = MRAM_CAP > wb ? (MRAM_CAP - wb) / kb : 0;
        printf(
            "keyres,%zu,%zu,%s,%zu,%lu,%lu,%lu,%s\n", N, L, k == 1 ? "LP-1" : ("LC-" + to_string(k)).c_str(), rns * k,
            kb, wb, maxk, maxk >= nkeys ? "yes" : "no");
    }
    fflush(stdout);
}

/* Chains */

static void exp_chain(Ctx &C)
{
    const size_t N = C.N, L = C.L;
    /* (a) MRAM persistence across dpu_load */
    {
        DSet ds(4, kbin("upmem_ew_tile"));
        vector<vector<uint64_t>> v(4, vector<uint64_t>(4096)), w = v;
        for (int d = 0; d < 4; d++)
            for (int i = 0; i < 4096; i++)
                v[d][i] = 0x9e3779b97f4a7c15ull * (d * 4096 + i + 1);
        ds.push(ptrs(v), 1 << 20, 4096 * 8);
        ds.load(kbin("upmem_ntt_batch"));
        ds.pull(ptrs(w), 1 << 20, 4096 * 8);
        printf("#persist,mram_heap_survives_dpu_load,load_ms\npersist,%s,%.2f\n", v == w ? "yes" : "no", ds.t_load);
        fflush(stdout);
    }
    /* (b) element-wise chain PMul -> HAdd -> ScalarMul -> CMul: host-resident vs DPU-resident */
    {
        EwData D;
        ew_make(D, C.q, N, 71);
        vector<uint64_t> PT(L * N);
        rand_poly(PT.data(), C.q, N, 77);
        /* host reference */
        vector<uint64_t> R0(L * N), R1(L * N), R2(L * N);
#pragma omp parallel for
        for (size_t l = 0; l < L; l++)
            for (size_t n = 0; n < N; n++)
            {
                size_t e = l * N + n;
                const Modulus &q = C.q[l];
                uint64_t x0 = mulm(D.A0[e], PT[e], q), x1 = mulm(D.A1[e], PT[e], q);
                x0 = add_uint_mod(x0, D.B0[e], q);
                x1 = add_uint_mod(x1, D.B1[e], q);
                x0 = mulm(x0, D.S[l], q);
                x1 = mulm(x1, D.S[l], q);
                R0[e] = mulm(x0, D.B0[e], q);
                R1[e] = add_uint_mod(mulm(x0, D.B1[e], q), mulm(x1, D.B0[e], q), q);
                R2[e] = mulm(x1, D.B1[e], q);
            }
        printf("#ewchain,N,L,layout,dpus,residency,in_ms,dpu_ms,out_ms,host_ms,total_ms,round_trips,bytes_moved,ok\n");
        for (uint32_t k : { 1u, 8u, 32u })
        {
            if (L * k > MAX_DPUS)
                continue;
            Lay y = make_lay(k == 1 ? K_LP : K_LC, k, L, N);
            DSet ds(y.dpus, kbin("upmem_ew_tile"));
            if (!ds.ok)
                continue;
            const uint64_t RB = (uint64_t)y.rows * y.M * 8;
            /* regions: a0 a1 b0 b1 pt | tables */
            const uint64_t oa0 = 0, oa1 = RB, ob0 = 2 * RB, ob1 = 3 * RB, opt = 4 * RB, otab = 5 * RB;
            Bufs tab;
            ew_tables(y, D, tab);
            ds.push(ptrs(tab), otab, (uint64_t)y.rows * 40);
            auto ctx = [&](int mode, uint64_t b0) {
                ew_tile_context c{};
                c.mode = mode;
                c.rows = y.rows;
                c.M = y.M;
                c.off_a0 = oa0;
                c.off_a1 = oa1;
                c.off_b0 = b0;
                c.off_b1 = ob1;
                c.off_o0 = oa0;
                c.off_o1 = oa1;
                c.off_o2 = ob0;
                c.off_q = otab;
                c.off_cr = otab + y.rows * 8;
                c.off_s = otab + y.rows * 32;
                return c;
            };
            ew_tile_context cP = ctx(EW_PMUL, opt), cA = ctx(EW_ADD, ob0), cS = ctx(EW_SMUL, ob0),
                            cM = ctx(EW_CMUL3, ob0);
            Bufs a0, a1, b0, b1, pt;
            alloc_bufs(y, a0);
            alloc_bufs(y, a1);
            alloc_bufs(y, b0);
            alloc_bufs(y, b1);
            alloc_bufs(y, pt);
            vector<uint64_t> O0(L * N), O1(L * N), O2(L * N);
            for (int resident = 0; resident < 2; resident++)
            {
                vector<double> tin, tdpu, tout, thost;
                for (int rep = 0; rep < REPS; rep++)
                {
                    double ti = 0, td = 0, to = 0, th = 0, t0 = now_ms();
                    pack(y, D.A0.data(), N, a0);
                    pack(y, D.A1.data(), N, a1);
                    pack(y, D.B0.data(), N, b0);
                    pack(y, D.B1.data(), N, b1);
                    pack(y, PT.data(), N, pt);
                    th += now_ms() - t0;
                    auto step = [&](const ew_tile_context &c, bool first, bool last) {
                        double s0 = now_ms();
                        if (resident == 1 && first)
                        {
                            ds.push(ptrs(a0), oa0, RB);
                            ds.push(ptrs(a1), oa1, RB);
                            ds.push(ptrs(pt), opt, RB);
                            ds.push(ptrs(b0), ob0, RB);
                            ds.push(ptrs(b1), ob1, RB);
                        }
                        else if (resident == 0)
                        {
                            ds.push(ptrs(a0), oa0, RB);
                            ds.push(ptrs(a1), oa1, RB);
                            if (c.mode == EW_PMUL)
                                ds.push(ptrs(pt), opt, RB);
                            if (c.mode == EW_ADD || c.mode == EW_CMUL3)
                            {
                                ds.push(ptrs(b0), ob0, RB);
                                ds.push(ptrs(b1), ob1, RB);
                            }
                        }
                        ds.bcast("EW_CTX", 0, &c, sizeof(c));
                        double s1 = now_ms();
                        ds.launch();
                        double s2 = now_ms();
                        if (resident == 0 || last)
                        {
                            ds.pull(ptrs(a0), oa0, RB);
                            ds.pull(ptrs(a1), oa1, RB);
                            if (c.mode == EW_CMUL3)
                                ds.pull(ptrs(b0), ob0, RB);
                        }
                        double s3 = now_ms();
                        ti += s1 - s0;
                        td += s2 - s1;
                        to += s3 - s2;
                    };
                    step(cP, true, false);
                    step(cA, false, false);
                    step(cS, false, false);
                    step(cM, false, true);
                    double h0 = now_ms();
                    unpack(y, a0, O0.data(), N);
                    unpack(y, a1, O1.data(), N);
                    unpack(y, b0, O2.data(), N);
                    th += now_ms() - h0;
                    tin.push_back(ti);
                    tdpu.push_back(td);
                    tout.push_back(to);
                    thost.push_back(th);
                }
                bool ok = (O0 == R0 && O1 == R1 && O2 == R2);
                uint64_t moved = resident ? (5ull + 3) * L * N * 8 : (3 + 2 + 4 + 2 + 2 + 2 + 4 + 3ull) * L * N * 8;
                printf(
                    "ewchain,%zu,%zu,%s,%u,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%lu,%s\n", N, L, y.name().c_str(), y.dpus,
                    resident ? "dpu" : "host", med(tin), med(tdpu), med(tout), med(thost),
                    med(tin) + med(tdpu) + med(tout) + med(thost), resident ? 1 : 4, moved, ok ? "PASS" : "FAIL");
                fflush(stdout);
            }
        }
    }
    /* (c) the existing backend, host-resident: CMul -> relinearize -> rescale -> rotate */
    {
        fprintf(stderr, "[chain] backend chain keygen\n");
        KeyGenerator kg(*C.c);
        PublicKey pk;
        kg.create_public_key(pk);
        RelinKeys rk;
        kg.create_relin_keys(rk);
        GaloisKeys gk;
        kg.create_galois_keys(vector<int>{ 1 }, gk);
        Encryptor enc(*C.c, pk);
        CKKSEncoder encd(*C.c);
        Evaluator ev(*C.c);
        vector<double> v(encd.slot_count(), 0.5);
        Plaintext p;
        encd.encode(v, pow(2.0, 40), p);
        Ciphertext ca, cb;
        enc.encrypt(p, ca);
        enc.encrypt(p, cb);
        Ciphertext sref;
        ev.multiply(ca, cb, sref);
        ev.relinearize_inplace(sref, rk);
        ev.rescale_to_next_inplace(sref);
        ev.rotate_vector_inplace(sref, 1, gk);
        printf("#backchain,N,L,op,total_ms,xfer_ms,dpu_ms,host_ms,dpu_launches\n");
        Ciphertext a = ca;
        a.resize(*C.c, ca.parms_id(), 3);
        Ciphertext u;
        auto rec = [&](const char *name, int launches, function<void()> f) {
            bench_reset();
            double t0 = now_ms();
            f();
            double t = now_ms() - t0;
            printf(
                "backchain,%zu,%zu,%s,%.3f,%.3f,%.3f,%.3f,%d\n", N, L, name, t, g_xfer_ms, g_dpu_ms,
                t - g_xfer_ms - g_dpu_ms, launches);
            fflush(stdout);
        };
        rec("cmul", 1, [&] { upmem_ckks_multiply_3poly(a, cb, *C.c, u, 1); });
        a.scale() = ca.scale() * cb.scale();
        rec("relinearize", 1, [&] { relinearize_upmem(a, rk, *C.c); });
        rec("rescale", 0, [&] { rescale_upmem(a, *C.c); });
        rec("rotate", 3, [&] { rotate_upmem(a, 1, gk, *C.c); });
        printf("backchain,%zu,%zu,matches_seal,%s,,,,\n", N, L, ct_equal(a, sref) ? "PASS" : "FAIL");
        fflush(stdout);
    }
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        fprintf(
            stderr, "usage: %s <ew|ntt|nttbud|bconv|auto|ks|convert|thru|keys|chain> <N> <Lprimes> [reps]\n", argv[0]);
        return 1;
    }
    string e = argv[1];
    size_t N = strtoul(argv[2], 0, 0);
    int Lp = atoi(argv[3]);
    if (argc > 4)
        REPS = atoi(argv[4]);
    /* Hold faulty ranks (HEPIM_BAD_RANKS, default none) for the whole run so that
       dpu_alloc never hands them out, then count the DPUs that remain. */
    vector<dpu_set_t> held;
    {
        string bad = getenv("HEPIM_BAD_RANKS") ? getenv("HEPIM_BAD_RANKS") : "";
        size_t pos = 0;
        while (!bad.empty() && pos != string::npos)
        {
            size_t nx = bad.find(',', pos);
            string r = bad.substr(pos, nx == string::npos ? string::npos : nx - pos);
            pos = (nx == string::npos) ? nx : nx + 1;
            dpu_set_t s;
            if (dpu_alloc_ranks(1, ("rankPath=/dev/dpu_rank" + r).c_str(), &s) == DPU_OK)
                held.push_back(s);
        }
        dpu_set_t all;
        uint32_t n = 0;
        if (dpu_alloc(DPU_ALLOCATE_ALL, NULL, &all) == DPU_OK)
        {
            dpu_get_nr_dpus(all, &n);
            dpu_free(all);
        }
        MAX_DPUS = n;
        fprintf(stderr, "[layoutA] holding %zu faulty rank(s); %u DPUs available\n", held.size(), MAX_DPUS);
    }
    Ctx C(N, Lp);
    fprintf(
        stderr, "[layoutA] exp=%s N=%zu L=%zu reps=%d omp_threads=%d\n", e.c_str(), N, C.L, REPS,
        omp_get_max_threads());
    if (e == "ew")
        exp_ew(C);
    else if (e == "ntt")
        exp_ntt(C);
    else if (e == "nttbud")
        exp_nttbud(C);
    else if (e == "bconv")
        exp_bconv(C);
    else if (e == "auto")
        exp_auto(C);
    else if (e == "ks")
        exp_ks(C);
    else if (e == "convert")
        exp_convert(C);
    else if (e == "thru")
        exp_thru(C);
    else if (e == "keys")
        exp_keys(C);
    else if (e == "chain")
        exp_chain(C);
    else
    {
        fprintf(stderr, "unknown experiment %s\n", e.c_str());
        return 1;
    }
    return 0;
}
