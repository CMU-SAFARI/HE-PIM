#pragma once
/* Split-limb data layout (LC-k) for the UPMEM backend.

   Every RNS limb of N coefficients is cut into k slices of N/k coefficients,
   one slice per DPU, so one limb occupies k DPUs and a ciphertext level with
   L limbs occupies L*k DPUs. At N = 2^16 and 25 limbs, LC-64 is 14 to 136
   times faster than one limb per DPU for the multiplication-based operations
   (Figure 4 of the paper).

   One DPU set is allocated on first use and kept, because allocating 1600 DPUs
   costs about 1 s while reloading a kernel costs about 9 ms. MRAM survives
   dpu_load, so NTT twiddle tables and key-switching keys stay resident.

   Environment:
     HEPIM_LC_K=<k>       slices per limb. Default: the largest power of two
                          k <= min(R, C) with (key-level limbs) x k <= available
                          DPUs, i.e. 64 at L = 25..30 and 256 at L = 5 for N = 2^16
     HEPIM_BAD_RANKS=a,b  DPU ranks to keep out of every allocation (default none).
                          List the faulty ranks of your system here */
#include <cstddef>
#include <cstdint>
#include <vector>
#include <map>
#include <string>
#include "seal/ciphertext.h"
#include "seal/context.h"
#include "seal/modulus.h"
#include "seal/publickey.h"
#include "seal/util/ntt.h"
#include "seal/upmem/support/ew_tile_context.h"

/* The backend keeps one DPU set and its host buffers as global state, so its functions must not be called from
   several threads at the same time. */
namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            namespace lc
            {

                /* Optimization switches (all on by default), for ablation:
                         HEPIM_NO_SHOUP=1   Barrett instead of Shoup for constant operands
                         HEPIM_NO_HOIST=1   no shared ModUp across rotations of one ciphertext
                         HEPIM_NO_DEFER=1   one ModDown per rotation instead of per rotation sum */
                bool use_shoup();
                bool use_hoist();
                bool use_defer();
                /* HEPIM_AUTO_DPU=1 runs the automorphism on the DPUs instead of the host. */
                bool automorph_on_dpus();
                /* Keep the faulty ranks out of all later dpu_alloc calls (idempotent). */
                void hold_bad_ranks();
                /* Slices per limb for degree N (0 if the split layout does not support N)
                   when `hint` limb groups must fit the DPUs at once. Once the DPU set
                   exists its k is kept while it still fits. hint = 0 gives the structural
                   default min(64, R, C). */
                std::uint32_t slices(std::size_t N, std::size_t hint = 0);
                /* slices per limb of the current DPU set (0 if none) */
                std::uint32_t pool_slices();
                /* First call of every operation: keeps the faulty ranks out of the DPU set and throws if the backend
                   does not support degree N. */
                void prepare(std::size_t N);
                /* Limb groups the DPU set is sized for: the key-level modulus count. */
                std::size_t groups_hint(const SEALContext &context);
                /* NTT-domain Galois automorphism out[i] = in[T[i]] of L limbs on the DPUs:
                   each DPU permutes its slice, and the host routes the slice to its
                   destination when it returns the result (HEPIM_AUTO_DPU=1). */
                void automorph(
                    const std::uint64_t *in, std::uint64_t *out, const std::uint32_t *T, std::size_t N, std::size_t L,
                    std::size_t hint);
                /* Release the DPU set (the next call allocates it again). */
                void release();

                /* Negacyclic NTT (inverse = false) or inverse NTT of limb polynomials, in
                   place. polys[j] holds N coefficients mod tabs[j]->modulus(). Input and
                   output use SEAL's order, and the results equal SEAL's bit for bit. */
                void ntt(
                    const std::vector<std::uint64_t *> &polys, const std::vector<const util::NTTTables *> &tabs,
                    bool inverse, std::size_t hint, const std::vector<const std::uint64_t *> *src = nullptr);
                /* With src, polys[j] receives the transform of src[j] (out of place); src[j] may equal polys[j]. */
                /* Persistent host scratch buffer `id` of at least `words` words (not cleared), so that the
                   large per-call buffers of key switching are allocated once per process */
                std::uint64_t *scratch(int id, std::size_t words);

                enum
                {
                    SCR_MODUP_T = 0,
                    SCR_MODUP_R,
                    SCR_KSOP,
                    SCR_DIV_T,
                    SCR_DIV_HQ,
                    SCR_BC_PART,
                    SCR_BC_FULL,
                    SCR_N
                };

                /* Element-wise operations on limb rows. Row r holds two operand limbs a0, a1
                   (overwritten with the result), second operands b0, b1, the modulus and a
                   scalar. Unused pointers may be null. Modes are the EW_* codes of
                   support/ew_tile_context.h; EW_CMUL3 writes its third output to o2. */
                struct Row
                {
                    std::uint64_t *a0 = nullptr, *a1 = nullptr;
                    const std::uint64_t *b0 = nullptr, *b1 = nullptr;
                    std::uint64_t *o2 = nullptr;
                    std::uint64_t *d0 = nullptr,
                                  *d1 = nullptr; /* optional destinations of a0, a1 (default: in place) */
                    const Modulus *q = nullptr;
                    std::uint64_t s = 0;
                };

                void ew(int mode, const std::vector<Row> &rows, std::size_t N, std::size_t hint);

                /* out rows (a0, a1) = sum over t of terms[t][r] (b0, b1), accumulated on
                   the DPUs: every term is pushed once and the sum is pulled once. */
                void accumulate(
                    const std::vector<Row> &out, const std::vector<std::vector<Row>> &terms, std::size_t N,
                    std::size_t hint);

                /* Divide and round by the last modulus, on the DPUs, as SEAL's
                   divide_and_round_q_last_ntt (rescale) and the ModDown of key switching.
                   For every polynomial c: last[c] is its last limb (NTT form, mod
                   last_tab's modulus) and is overwritten; limbs[c][i] (NTT form, mod
                   tabs[i]'s modulus) becomes (limbs[c][i] - round(last[c])) * inv[i], and
                   with add given it is then added into (*add)[c][i]. */
                void divide_last(
                    const std::vector<std::uint64_t *> &last, const util::NTTTables *last_tab,
                    const std::vector<std::vector<std::uint64_t *>> &limbs,
                    const std::vector<const util::NTTTables *> &tabs, const std::vector<std::uint64_t> &inv,
                    const std::vector<std::vector<std::uint64_t *>> *add, std::size_t N, std::size_t hint);

                /* Fast base conversion of the L limbs of in (base ibase) to K limbs of out
                   (base obase): one input-limb slice per DPU. The partial sums are added on the DPUs. */
                void bconv(
                    const std::uint64_t *in, std::uint64_t *out, const std::vector<Modulus> &ibase,
                    const std::vector<Modulus> &obase, std::size_t N, std::size_t hint);

                /* Key-switching operand in the split layout: for every output modulus I and
                   slice s, the decomp digit slices are contiguous, so each DPU's operand is
                   pushed straight from this buffer. */
                struct KsOperand
                {
                    std::size_t rns = 0, decomp = 0, N = 0, k = 0, M = 0;
                    std::uint64_t *buf = nullptr; /* [I][s][J][M], scratch SCR_KSOP (one operand alive at a time) */
                    KsOperand(std::size_t rns, std::size_t decomp, std::size_t N, std::size_t hint);
                    /* copy the N coefficients of digit J for output modulus I into place */
                    void scatter(std::size_t I, std::size_t J, const std::uint64_t *full);

                    const std::uint64_t *slice(std::size_t I, std::size_t s) const
                    {
                        return buf + (I * k + s) * decomp * M;
                    }
                };

                /* acc0[I*N..], acc1[I*N..] = sum_J op[I][J] * key[J].data(c)[key_index[I]] mod qs[I],
                   for every output modulus I. The key stays resident in MRAM after its first use. */
                void ksmul(
                    const KsOperand &op, const std::vector<PublicKey> &key, const std::vector<std::size_t> &key_index,
                    const std::vector<Modulus> &qs, std::uint64_t *acc0, std::uint64_t *acc1, std::size_t hint);

                /* BSGS inner sums of a linear transform, DPU-resident. The t baby-step
                   ciphertexts are pushed once; for every giant step j,
                         out[j] = sum_i baby[i] (x) diag[j][i]   (both polynomials),
                   pushing only the diagonals of step j (NTT-form plaintext data at the
                   babies' level, nullptr for an absent diagonal) and pulling one
                   ciphertext. out[j] must be size-2 ciphertexts at the babies' level.
                   Equals SEAL multiply_plain + add_many bit for bit. */
                void bsgs_inner(
                    const std::vector<const Ciphertext *> &baby,
                    const std::vector<std::vector<const std::uint64_t *>> &diag, std::vector<Ciphertext> &out,
                    const SEALContext &context);

                /* Ciphertext-level element-wise op for the backend entry points, in place
                   on a over its first `polys` polynomials: EW_ADD and EW_SUB take b, EW_PMUL
                   takes the NTT-form plaintext `plain`, EW_SMUL the integer `scalar`,
                   EW_CMUL3 writes (a0b0, a0b1+a1b0, a1b1) into a, which must hold 3 polys. */
                void ct_ew(
                    int mode, Ciphertext &a, const Ciphertext *b, std::size_t polys, const SEALContext &context,
                    const std::uint64_t *plain = nullptr, std::uint64_t scalar = 0);

                /* Per-call counters for the benchmarks (also added to g_xfer_ms, g_dpu_ms). */
                /* xchg_*: the host round trip of the NTT exchange between the slices of one
                   limb (pull, host transpose, push) and perm_*: the host automorphism
                   permutation. Both move data only among the DPUs of one limb, so a
                   rank-local network could carry them (bytes counted once per direction).
                   HEPIM_BIN_SUFFIX=_fast loads the hardware-multiplier stand-in kernels. */
                struct Stats
                {
                    double xfer_ms = 0, dpu_ms = 0, host_ms = 0, load_ms = 0, alloc_ms = 0;
                    std::uint64_t loads = 0, table_pushes = 0, key_pushes = 0, key_hits = 0;
                    double xchg_ms = 0, perm_ms = 0;
                    std::uint64_t xchg_bytes = 0, perm_bytes = 0;
                    std::uint64_t xfer_bytes = 0; /* bytes moved between host and MRAM, summed over DPUs */
                    /* Breakdown for Section VII. Every copy between host memory and MRAM is
                           charged to one category (CAT_*): its time, bytes summed over DPUs,
                           and number of copies. CAT_INIT holds the copies to the DPUs before
                           the first kernel launch after op_start(). */
                    double cat_ms[6] = {};
                    std::uint64_t cat_bytes[6] = {}, cat_copies[6] = {};
                    std::uint64_t launches = 0;
                    /* CPU rearrangement of the exchanges: within a limb (NTT transpose, host
                           automorphism of key-switching digits) and across limbs (ModUp digit
                           and ModDown last-limb replication, base-conversion partial sums) */
                    double rearr_intra_ms = 0, rearr_cross_ms = 0;
                    /* rearr_stage_ms: reordering of staged data between SEAL's layout and the
                           slice layout (NTT inputs and outputs, key-switching operand packing);
                           rearr_buf_ms: allocating and clearing the host buffers of the exchanges
                           across limbs (digit replicas, base-conversion partial sums) */
                    double rearr_stage_ms = 0, rearr_buf_ms = 0;
                    double key_host_ms = 0; /* CPU time preparing streamed keys (slice layout, Shoup factors) */
                    /* with HEPIM_COUNT_CYCLES=1: kernel body time measured on the DPUs (support/kcycles.h),
                           summed over launches: of the slowest DPU (body_ms) and the mean DPU (body_mean_ms),
                           and the host time spent reading the counters back (cyc_read_ms) */
                    double body_ms = 0, body_mean_ms = 0, cyc_read_ms = 0;
                    std::uint64_t route_bytes = 0; /* automorphism slice routing done by the result pull */
                    /* with HEPIM_COUNT_OPS=1 and the _cnt kernels: modular multiplications and
                           additions/subtractions summed over DPUs, and the maximum per DPU */
                    std::uint64_t mul_ops = 0, add_ops = 0, mul_ops_max = 0, add_ops_max = 0;
                };

                /* copy categories of Stats::cat_* */
                enum
                {
                    CAT_STAGE = 0,
                    CAT_INTRA,
                    CAT_CROSS,
                    CAT_KEY,
                    CAT_TABLE,
                    CAT_INIT,
                    CAT_N
                };

                /* Scoped category for the copies issued inside it (default CAT_STAGE). */
                struct CatScope
                {
                    int prev;
                    explicit CatScope(int c);
                    ~CatScope();
                };

                /* Scoped category for the operand pushes of ntt() and ew() only (the a0,
                   a1 operands), e.g. CAT_CROSS when the operands are limb copies that a
                   network would deliver from other DPUs. */
                struct InCatScope
                {
                    int prev;
                    explicit InCatScope(int c);
                    ~InCatScope();
                };

                /* Start of a timed operation: the pushes before its first launch are
                   charged to CAT_INIT (setup time). */
                void op_start();
                /* Median wall time (ms) of one launch of an empty kernel on the current
                   DPU set, over `reps` launches; p10 and p90 are returned too. */
                double launch_overhead_ms(int reps, double *p10 = nullptr, double *p90 = nullptr);
                Stats &stats();
                /* launch time (ms) and launches per DPU kernel name, cumulative */
                const std::map<std::string, std::pair<double, std::uint64_t>> &kernel_times();
                std::uint32_t pool_dpus();
            } // namespace lc
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
