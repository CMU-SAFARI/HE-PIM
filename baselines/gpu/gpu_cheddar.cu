/* State-of-the-art GPU baseline for the HE-PIM paper workloads on Cheddar
   (github.com/scale-snu/cheddar-fhe), with Cheddar's own 64-bit parameters
   (parameters/bootparam_40_64bit.json: N = 2^16, 26 main primes, 7 auxiliary
   primes, hybrid key switching with dnum = 4).

   The workloads are those of benchmarks/run_paper.cpp at a matched number of
   RNS limbs: Conv (MatVec in the paper, BSGS, 32x32 input), EvalMod (degree-4 product tree), and the
   primitives. Ciphertexts are encrypted at `level`, which holds level + 1 main
   primes (level 25 holds all 26).

   Usage: gpu_cheddar kernels <level>    warm-up, then the median of REPS runs
                                         (default 5); ONLY=<workload> runs one
          gpu_cheddar tab2 <level>       Table 4 operations on resident operands (see
                                         the tab2 block), warm-up, then REPS runs
                                         (default 11) timed with CUDA events and REPS
                                         more timed with the host clock + device sync
   CHEDDAR_AUX24=1 extends the auxiliary primes from 7 to 24 (17 more 57-bit
   NTT-friendly primes, so alpha = 24 and dnum = 2): at level 23 (24 main primes)
   ModUp is then one digit, a BConv from the 24 main primes to the 24 auxiliary primes.
   CSV on stdout: row,<workload>,limbs,gpu,ms,check
              or  tab2,<op>,limbs,gpu,median_ms,min_ms,max_ms,n,median_sync_ms,check */
#include "UserInterface.h"
#include "extension/Hoist.h"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace std;
using namespace cheddar;
using word = uint64_t;
using Ct = Ciphertext<word>;
using Pt = Plaintext<word>;
using Cst = Constant<word>;

/* name of the GPU, for the CSV output */
static const char *gpu_name()
{
    static cudaDeviceProp prop;
    if (!prop.name[0])
        cudaGetDeviceProperties(&prop, 0);
    return prop.name;
}

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

/* parameters/bootparam_40_64bit.json */
static const vector<word> MAIN{ 1125899908022273ull,  1099515691009ull,     1099523555329ull,     1099525128193ull,
                                1099526176769ull,     1099529060353ull,     1099535220737ull,     1099536138241ull,
                                1099537580033ull,     1099538104321ull,     1099540725761ull,     1099540856833ull,
                                1099543085057ull,     36028797019488257ull, 36028797023420417ull, 36028797024206849ull,
                                36028797025124353ull, 36028797032202241ull, 36028797033644033ull, 36028797037576193ull,
                                36028797048324097ull, 36028797048586241ull, 36028797049896961ull, 36028797051863041ull,
                                36028797053698049ull, 36028797054222337ull };
static const vector<word> AUX{ 72057594038321153ull, 72057594040680449ull, 72057594042646529ull, 72057594047889409ull,
                               72057594057195521ull, 72057594058375169ull, 72057594058899457ull };
/* CHEDDAR_AUX24: the next 17 primes p = 1 mod 2^17 above the last AUX prime */
static const vector<word> AUX_EXTRA{ 72057594061651969ull, 72057594062438401ull, 72057594062831617ull,
                                     72057594063093761ull, 72057594065453057ull, 72057594069123073ull,
                                     72057594070171649ull, 72057594070958081ull, 72057594072268801ull,
                                     72057594082099201ull, 72057594084065281ull, 72057594086031361ull,
                                     72057594087473153ull, 72057594088390657ull, 72057594092716033ull,
                                     72057594099269633ull, 72057594100580353ull };

int main(int argc, char **argv)
{
    if (argc < 3 || (string(argv[1]) != "kernels" && string(argv[1]) != "tab2"))
    {
        fprintf(stderr, "usage: gpu_cheddar kernels|tab2 <level>\n");
        return 1;
    }
    const bool tab2 = string(argv[1]) == "tab2";
    const int level = atoi(argv[2]);
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 5;
    const string only = getenv("ONLY") ? getenv("ONLY") : "";
    auto want = [&](const char *w) {
        return only.empty() || only == w;
    };
    const int img = 32, T = (img - 4) * img, t1 = (int)ceil(sqrt((double)T)), t2 = (T + t1 - 1) / t1;

    vector<pair<int, int>> level_config;
    for (int i = 1; i <= 26; i++)
        level_config.emplace_back(i, 0);
    const int default_enc_level = 13;
    vector<word> aux = AUX;
    if (getenv("CHEDDAR_AUX24"))
        aux.insert(aux.end(), AUX_EXTRA.begin(), AUX_EXTRA.end());
    Parameter<word> param(
        16, (double)(1ull << 40), default_enc_level, level_config, MAIN, aux, vector<word>{}, { 0, 0 });
    param.SetDenseHammingWeight(32768);
    param.SetSparseHammingWeight(32);
    if (level < 1 || level > param.max_level_)
    {
        fprintf(stderr, "level must be in [1, %d]\n", param.max_level_);
        return 1;
    }
    auto ctx = Context<word>::Create(param);
    double t0 = now_ms();
    UserInterface<word> ui(ctx);
    vector<int> steps;
    const bool bsgs = !tab2 && (only.empty() || only == "conv32");
    if (bsgs)
    {
        for (int i = 1; i < t1; i++)
            steps.push_back(i);
        for (int j = 1; j < t2; j++)
            steps.push_back(j * t1);
    }
    else
        steps.push_back(1);
    for (int s : steps)
        ui.PrepareRotationKey(s, level);
    cudaDeviceSynchronize();
    const int limbs = param.LevelToNP(level).GetNumQ();
    fprintf(
        stderr, "[cheddar] level=%d limbs=%d dnum=%d alpha=%d keygen %.0f ms (%zu rotation keys)\n", level, limbs,
        param.dnum_, param.alpha_, now_ms() - t0, steps.size());

    /* as Cheddar's tests: the rescale-prime product as the scale above the default encryption level */
    auto scale_at = [&](int l) {
        return l <= default_enc_level ? param.GetScale(l) : param.GetRescalePrimeProd(l);
    };
    const int slots = 1 << 15;
    vector<Complex> v(slots);
    for (int i = 0; i < slots; i++)
        v[i] = Complex(0.001 * (double)(i % 997), 0);
    Pt p;
    ctx->encoder_.Encode(p, level, scale_at(level), v);
    Ct ct;
    ui.Encrypt(ct, p);
    vector<Pt> pts(t1);
    for (int d = 0; d < t1; d++)
        ctx->encoder_.Encode(pts[d], level, scale_at(level), vector<Complex>(slots, Complex(0.01 * (d + 1), 0)));
    const auto &mk = ui.GetMultiplicationKey();

    /* Table 4 operations at `level` (np = level + 1 main primes), each on operands already in
       device memory, no ciphertext copy timed (kernels on the legacy default stream):
         ntt        NTTHandler::NTT (NTTPhase1 + NTTPhase2), montgomery_conversion = true as in
                    Cheddar's encoder, of each of the 2 polynomials, out of place
         intt       NTTHandler::INTT (INTTPhase1 + INTTPhase2), default montgomery_conversion,
                    of each of the 2 polynomials, out of place
         pmul       Context::Mult(Ct, Ct, Pt) (ElementWiseHandler::PMult), out of place
         automorph  ElementWiseHandler::Permute (the Permute kernel that HRot runs after MultKey)
                    of one polynomial (ax), rotation by one slot, out of place, no key switching
         bconv      ModSwitchHandler::ModUp of one polynomial (INTTAndMultConst, beta launches of
                    ModSwitchMatrixMult, NTTForModUp): Cheddar has no standalone BConv entry point.
                    With 7 auxiliary primes this is the hybrid ModUp (dnum = 4); with CHEDDAR_AUX24
                    at level 23 it is one 24 -> 24 BConv between INTT and NTT */
    if (tab2)
    {
        const int r = getenv("REPS") ? atoi(getenv("REPS")) : 11;
        const NPInfo np = ct.GetNP();
        const int nq = np.GetNumQ(), deg = param.degree_;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        fprintf(stderr, "[cheddar] tab2 level=%d nq=%d reps=%d\n", level, nq, r);
        printf("#tab2,workload,limbs,gpu,median_ms,min_ms,max_ms,n,median_sync_ms,check\n");
        auto stats = [&](const char *w, function<void()> f, function<double()> check) {
            if (!want(w))
                return;
            f();
            cudaDeviceSynchronize();
            vector<double> te, th;
            const bool prof = getenv("NCU_REGION") != nullptr; /* profile the measured runs only */
            if (prof)
                cudaProfilerStart();
            for (int i = 0; i < r; i++)
            {
                float ms;
                cudaEventRecord(e0, cudaStreamLegacy);
                f();
                cudaEventRecord(e1, cudaStreamLegacy);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                te.push_back(ms);
            }
            for (int i = 0; i < r; i++)
            {
                double t0 = now_ms();
                f();
                cudaDeviceSynchronize();
                th.push_back(now_ms() - t0);
            }
            if (prof)
                cudaProfilerStop();
            sort(te.begin(), te.end());
            sort(th.begin(), th.end());
            printf(
                "tab2,%s,%d,%s,%.4f,%.4f,%.4f,%d,%.4f,%.2e\n", w, nq, gpu_name(), te[r / 2], te.front(), te.back(), r,
                th[r / 2], check ? check() : 0.0);
            fflush(stdout);
        };
        /* mismatches between two device polynomials of nq limbs, compared mod each main prime */
        auto mismatch = [&](const word *a, const word *b) {
            cudaDeviceSynchronize();
            vector<word> ha((size_t)nq * deg), hb((size_t)nq * deg);
            cudaMemcpy(ha.data(), a, ha.size() * sizeof(word), cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), b, hb.size() * sizeof(word), cudaMemcpyDeviceToHost);
            size_t bad = 0;
            auto red = [&](word v, size_t k) { /* values may be signed or lazily reduced */
                                               const int64_t q = (int64_t)MAIN[k / deg], t = (int64_t)v % q;
                                               return t < 0 ? t + q : t;
            };
            for (size_t k = 0; k < ha.size(); k++)
                bad += red(ha[k], k) != red(hb[k], k);
            return (double)bad;
        };
        const auto &nt = ctx->ntt_handler_;
        DeviceVector<word> cb(nq * deg), ca(nq * deg), nb(nq * deg), na(nq * deg), z(nq * deg);
        DvView<word> vcb = cb.View(), vca = ca.View(), vnb = nb.View(), vna = na.View(), vz = z.View();
        stats(
            "intt",
            [&] {
                nt.INTT(vcb, np, ct.BxConstView());
                nt.INTT(vca, np, ct.AxConstView());
            },
            nullptr);
        /* check: NTT(INTT(ct)) == ct */
        stats(
            "ntt",
            [&] {
                nt.NTT(vnb, np, cb.ConstView(), true);
                nt.NTT(vna, np, ca.ConstView(), true);
            },
            [&] {
                return mismatch(nb.data(), ct.BxConstView().data()) + mismatch(na.data(), ct.AxConstView().data());
            });
        Ct x;
        stats("pmul", [&] { ctx->Mult(x, ct, pts[0]); }, nullptr);
        /* check: equal to the ax of Context::Permute of the whole ciphertext */
        stats(
            "automorph",
            [&] {
                vector<DvView<word>> d{ vz };
                ctx->elem_handler_.Permute(d, np, 1, { ct.AxConstView() });
            },
            [&] {
                Ct p;
                ctx->Permute(p, ct, 1);
                return mismatch(z.data(), p.AxConstView().data());
            });
        const int num_aux = param.alpha_, beta = (nq + num_aux - 1) / num_aux;
        fprintf(stderr, "[cheddar] tab2 bconv = ModUp num_q=%d num_aux=%d beta=%d\n", nq, num_aux, beta);
        vector<DeviceVector<word>> up;
        vector<DvView<word>> upv;
        for (int i = 0; i < beta; i++)
            up.emplace_back((nq + num_aux) * deg);
        for (int i = 0; i < beta; i++)
            upv.push_back(up[i].View(num_aux * deg));
        const auto &ms = ctx->mod_switch_handlers_.at(level);
        stats("bconv", [&] { ms.ModUp(upv, ct.AxConstView()); }, nullptr);
        return 0;
    }

    printf("#row,workload,limbs,gpu,ms,check\n");
    auto measure = [&](const char *w, function<void()> f, function<double()> check) {
        if (!want(w))
            return;
        f();
        cudaDeviceSynchronize();
        vector<double> t;
        const bool prof = getenv("NCU_REGION") != nullptr; /* ncu --profile-from-start off: measured runs only */
        if (prof)
            cudaProfilerStart();
        for (int i = 0; i < reps; i++)
        {
            double s = now_ms();
            f();
            cudaDeviceSynchronize();
            t.push_back(now_ms() - s);
        }
        if (prof)
            cudaProfilerStop();
        sort(t.begin(), t.end());
        printf("row,%s,%d,%s,%.3f,%.2e\n", w, limbs, gpu_name(), t[t.size() / 2], check ? check() : 0.0);
        fflush(stdout);
    };
    auto err = [&](const Ct &c, function<double(int)> expect) {
        Pt q;
        ui.Decrypt(q, c);
        vector<Complex> r;
        ctx->encoder_.Decode(r, q);
        double e = 0;
        for (int i = 0; i < 1024; i++)
        {
            const double d = fabs(r[i].real() - expect(i));
            if (!(d <= 1e300))
                return (double)INFINITY; /* NaN */
            e = max(e, d);
        }
        if (getenv("DBG"))
            fprintf(stderr, "[cheddar] slot 0: %.6f, expected %.6f\n", r[0].real(), expect(0));
        return e;
    };

    /* slot s of Conv: the sum over the T diagonals d of w_d * v[s + d] */
    auto conv_expect = [&](int s) {
        double e = 0;
        for (int d = 0; d < T; d++)
            e += 0.01 * (d % t1 + 1) * v[(s + d) % slots].real();
        return e;
    };

    Ct out;
    measure(
        "conv32",
        [&] {
            vector<Ct> baby(t1);
            ctx->Copy(baby[0], ct);
            for (int i = 1; i < t1; i++)
                ctx->HRot(baby[i], ct, ui.GetRotationKey(i), i);
            vector<Ct> giants(t2);
            for (int j = 0; j < t2; j++)
            {
                Ct inner, x;
                bool first = true;
                for (int i = 0; i < t1 && j * t1 + i < T; i++)
                {
                    if (first)
                    {
                        ctx->Mult(inner, baby[i], pts[(j * t1 + i) % t1]);
                        first = false;
                    }
                    else
                    {
                        ctx->Mult(x, baby[i], pts[(j * t1 + i) % t1]);
                        ctx->Add(inner, inner, x);
                    }
                }
                if (j > 0)
                    ctx->HRot(giants[j], inner, ui.GetRotationKey(j * t1), j * t1);
                else
                    ctx->Copy(giants[j], inner);
            }
            ctx->Copy(out, giants[0]);
            for (int j = 1; j < t2; j++)
                ctx->Add(out, out, giants[j]);
        },
        [&] { return err(out, conv_expect); });

    /* conv32_hoist: the same Conv with Cheddar's own HoistHandler (double hoisting: one ModUp for all
       baby steps, no ModDown before the final one). Its final ModDown includes the rescale. */
    if (want("conv32_hoist"))
    {
        PlainHoistMap map;
        for (int d = 0; d < T; d++)
            map[d / t1 * t1][d % t1] = Message(slots, Complex(0.01 * (d % t1 + 1), 0));
        HoistHandler<word> hoist(ctx, map, level, scale_at(level));
        EvkRequest req;
        hoist.AddRequiredRotations(req);
        ui.PrepareRotationKey(req);
        Ct y;
        measure(
            "conv32_hoist", [&] { hoist.Evaluate(ctx, y, ct, ui.GetEvkMap()); }, [&] { return err(y, conv_expect); });
    }

    const vector<double> ROOTS{ 0.3, -0.6, 1.1, 0.2 };
    measure(
        "evalmod",
        [&] {
            vector<Ct> lv(ROOTS.size());
            for (size_t k = 0; k < ROOTS.size(); k++)
            {
                Cst a;
                ctx->encoder_.EncodeConstant(a, level, ct.GetScale(), ROOTS[k]);
                ctx->Sub(lv[k], ct, a);
            }
            while (lv.size() > 1)
            {
                vector<Ct> nx(lv.size() / 2);
                for (size_t k = 0; k + 1 < lv.size(); k += 2)
                    ctx->HMult(nx[k / 2], lv[k], lv[k + 1], mk, true);
                lv = std::move(nx);
            }
            ctx->Copy(out, lv[0]);
        },
        [&] {
            return err(out, [&](int i) {
                double x = v[i].real();
                return (x - 0.3) * (x + 0.6) * (x - 1.1) * (x - 0.2);
            });
        });

    /* BConv: Cheddar's base conversion step of key switching, the ModUp of one polynomial
       (INTT, conversion of each of the dnum digits to the other primes, NTT) */
    if (want("bconv"))
    {
        const NPInfo np = param.LevelToNP(level);
        const int num_q = np.GetNumQ(), num_aux = param.alpha_, beta = (num_q + num_aux - 1) / num_aux;
        fprintf(stderr, "[cheddar] bconv ModUp num_q=%d num_aux=%d beta=%d\n", num_q, num_aux, beta);
        vector<DeviceVector<word>> up;
        vector<DvView<word>> upv;
        for (int i = 0; i < beta; i++)
            up.emplace_back((num_q + num_aux) * param.degree_);
        for (int i = 0; i < beta; i++)
            upv.push_back(up[i].View(num_aux * param.degree_));
        const auto &ms = ctx->mod_switch_handlers_.at(level);
        measure("bconv", [&] { ms.ModUp(upv, ct.AxConstView()); }, nullptr);
    }

    Ct m, x, y;
    ctx->Mult(m, ct, ct);
    measure(
        "prim_rotate", [&] { ctx->HRot(x, ct, ui.GetRotationKey(1), 1); },
        [&] { return err(x, [&](int i) { return v[(i + 1) % slots].real(); }); });
    measure("prim_pmul", [&] { ctx->Mult(x, ct, pts[0]); }, nullptr);
    measure("prim_hadd", [&] { ctx->Add(x, ct, ct); }, nullptr);
    measure("prim_cmul", [&] { ctx->Mult(x, ct, ct); }, nullptr);
    measure("prim_relin", [&] { ctx->Relinearize(x, m, mk); }, nullptr);
    measure("prim_rescale", [&] { ctx->Rescale(x, ct); }, nullptr);
    measure(
        "prim_hmult",
        [&] {
            ctx->Mult(x, ct, ct);
            ctx->Relinearize(m, x, mk);
            ctx->Rescale(y, m);
        },
        [&] { return err(y, [&](int i) { return v[i].real() * v[i].real(); }); });
    measure(
        "prim_hmult_fused", [&] { ctx->HMult(x, ct, ct, mk, true); },
        [&] { return err(x, [&](int i) { return v[i].real() * v[i].real(); }); });
    return 0;
}
