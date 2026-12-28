// Multi-DPU BConv: one input limb per DPU, host aggregates the L partials.
#include "seal/upmem/host/bconv.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/support/bconv_partial_context.h"
#include <algorithm>
#include <vector>
#include <string>

namespace seal { namespace upmem { namespace upmem_backend {
static uint64_t mm2(uint64_t a, uint64_t b, uint64_t q) { return (uint64_t)(((unsigned __int128)a * b) % q); }

static uint64_t pw2(uint64_t a, uint64_t e, uint64_t q)
{
    uint64_t r = 1 % q;
    a %= q;
    while (e)
    {
        if (e & 1)
            r = mm2(r, a, q);
        a = mm2(a, a, q);
        e >>= 1;
    }
    return r;
}

static uint64_t iv2(uint64_t a, uint64_t q) { return pw2(a % q, q - 2, q); }

void bconv_multidpu(
    const uint64_t *in, uint64_t *out, const std::vector<Modulus> &ibase, const std::vector<Modulus> &obase,
    std::size_t N)
{
    lc::hold_bad_ranks();
    if (lc::active(N))
    {
        // Split-limb layout: one slice of one input limb per DPU, host sums the partials.
        lc::bconv(in, out, ibase, obase, N, std::max(ibase.size(), obase.size()));
        return;
    }
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_bconv_partial";
    const uint32_t L = (uint32_t)ibase.size(), K = (uint32_t)obase.size();
    std::vector<uint64_t> qi(L), pj(K), crq(3 * L), crp(3 * K), qhi(L), M((size_t)K * L);
    for (uint32_t i = 0; i < L; i++)
    {
        qi[i] = ibase[i].value();
        auto c = ibase[i].const_ratio();
        crq[3 * i] = c[0];
        crq[3 * i + 1] = c[1];
        crq[3 * i + 2] = c[2];
    }
    for (uint32_t j = 0; j < K; j++)
    {
        pj[j] = obase[j].value();
        auto c = obase[j].const_ratio();
        crp[3 * j] = c[0];
        crp[3 * j + 1] = c[1];
        crp[3 * j + 2] = c[2];
    }
    for (uint32_t i = 0; i < L; i++)
    {
        uint64_t h = 1 % qi[i];
        for (uint32_t k = 0; k < L; k++)
            if (k != i)
                h = mm2(h, qi[k] % qi[i], qi[i]);
        qhi[i] = iv2(h, qi[i]);
        for (uint32_t j = 0; j < K; j++)
        {
            uint64_t hp = 1 % pj[j];
            for (uint32_t k = 0; k < L; k++)
                if (k != i)
                    hp = mm2(hp, qi[k] % pj[j], pj[j]);
            M[(size_t)j * L + i] = hp;
        }
    }

    struct dpu_set_t set, dpu;
    DPU_ASSERT(dpu_alloc(L, NULL, &set));
    DPU_ASSERT(dpu_load(set, binary.c_str(), NULL));
    const uint64_t base_x = 0, base_out = (uint64_t)N * 8, base_M = base_out + (uint64_t)K * N * 8,
                   base_pj = base_M + (uint64_t)K * 8, base_crp = base_pj + (uint64_t)K * 8;
    // per-DPU context + inputs
    std::vector<bconv_partial_context> ctx(L);
    std::vector<std::vector<uint64_t>> mcol(L, std::vector<uint64_t>(K));
    for (uint32_t i = 0; i < L; i++)
    {
        ctx[i].N = (uint32_t)N;
        ctx[i].K = K;
        ctx[i].qi = qi[i];
        ctx[i].qiHatInv = qhi[i];
        ctx[i].cr_q[0] = crq[3 * i];
        ctx[i].cr_q[1] = crq[3 * i + 1];
        ctx[i].cr_q[2] = crq[3 * i + 2];
        for (uint32_t j = 0; j < K; j++)
            mcol[i][j] = M[(size_t)j * L + i];
    }
    uint32_t idx = 0;
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, &ctx[idx]));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, "BCONV_P_CONTEXT", 0, sizeof(ctx[0]), DPU_XFER_DEFAULT));
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, const_cast<uint64_t *>(in) + (uint64_t)idx * N));
    DPU_ASSERT(
        dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, base_x, (uint64_t)N * 8, DPU_XFER_DEFAULT));
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, mcol[idx].data()));
    DPU_ASSERT(
        dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, base_M, (uint64_t)K * 8, DPU_XFER_DEFAULT));
    DPU_ASSERT(
        dpu_broadcast_to(set, DPU_MRAM_HEAP_POINTER_NAME, base_pj, pj.data(), (uint64_t)K * 8, DPU_XFER_DEFAULT));
    DPU_ASSERT(
        dpu_broadcast_to(set, DPU_MRAM_HEAP_POINTER_NAME, base_crp, crp.data(), (uint64_t)K * 3 * 8, DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    // gather L partials
    std::vector<uint64_t> parts((size_t)L * K * N);
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, parts.data() + (size_t)idx * K * N));
    DPU_ASSERT(dpu_push_xfer(
        set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, base_out, (uint64_t)K * N * 8, DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_free(set));
    // aggregate across input limbs, mod p_j
    for (uint32_t j = 0; j < K; j++)
    {
        uint64_t q = pj[j];
        for (size_t n = 0; n < N; n++)
        {
            uint64_t s = 0;
            for (uint32_t i = 0; i < L; i++)
            {
                uint64_t a = parts[(size_t)i * K * N + (size_t)j * N + n];
                s += a;
                if (s >= q)
                    s -= q;
            }
            out[(size_t)j * N + n] = s;
        }
    }
}
}}} // namespace seal::upmem::upmem_backend
