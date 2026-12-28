#include "seal/upmem/host/bconv.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/bench.h"
#include <stdexcept>
#include <string>

namespace seal { namespace upmem { namespace upmem_backend {

// modular helpers (host, 128-bit)
static uint64_t mulm(uint64_t a, uint64_t b, uint64_t q) { return (uint64_t)(((unsigned __int128)a * b) % q); }

static uint64_t powm(uint64_t a, uint64_t e, uint64_t q)
{
    uint64_t r = 1 % q;
    a %= q;
    while (e)
    {
        if (e & 1)
            r = mulm(r, a, q);
        a = mulm(a, a, q);
        e >>= 1;
    }
    return r;
}

// inverse mod prime via Fermat
static uint64_t invm(uint64_t a, uint64_t q) { return powm(a % q, q - 2, q); }

void bconv(
    const uint64_t *in, uint64_t *out, const std::vector<Modulus> &ibase, const std::vector<Modulus> &obase,
    std::size_t N)
{
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_bconv";
    const uint32_t L = (uint32_t)ibase.size();
    const uint32_t K = (uint32_t)obase.size();

    std::vector<uint64_t> qi(L), pj(K), crq(3 * L), crp(3 * K), qhi(L), M((size_t)K * L);
    for (uint32_t i = 0; i < L; i++)
    {
        qi[i] = ibase[i].value();
        auto cr = ibase[i].const_ratio();
        crq[3 * i] = cr[0];
        crq[3 * i + 1] = cr[1];
        crq[3 * i + 2] = cr[2];
    }
    for (uint32_t j = 0; j < K; j++)
    {
        pj[j] = obase[j].value();
        auto cr = obase[j].const_ratio();
        crp[3 * j] = cr[0];
        crp[3 * j + 1] = cr[1];
        crp[3 * j + 2] = cr[2];
    }

    // QHat_i mod q_i and its inverse; QHat_i mod p_j
    for (uint32_t i = 0; i < L; i++)
    {
        uint64_t qh_qi = 1 % qi[i];
        for (uint32_t k = 0; k < L; k++)
            if (k != i)
                qh_qi = mulm(qh_qi, qi[k] % qi[i], qi[i]);
        qhi[i] = invm(qh_qi, qi[i]);
        for (uint32_t j = 0; j < K; j++)
        {
            uint64_t qh_pj = 1 % pj[j];
            for (uint32_t k = 0; k < L; k++)
                if (k != i)
                    qh_pj = mulm(qh_pj, qi[k] % pj[j], pj[j]);
            M[(size_t)j * L + i] = qh_pj;
        }
    }

    struct dpu_set_t set, dpu;
    lc::hold_bad_ranks();
    DPU_ASSERT(dpu_alloc(1, NULL, &set));
    DPU_ASSERT(dpu_load(set, binary.c_str(), NULL));

    double _t0 = bench_now();
    bconv_context ctx;
    ctx.N = (uint32_t)N;
    ctx.L = L;
    ctx.K = K;
    ctx._pad = 0;
    DPU_FOREACH(set, dpu) DPU_ASSERT(dpu_prepare_xfer(dpu, &ctx));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, "BCONV_CONTEXT", 0, sizeof(ctx), DPU_XFER_DEFAULT));

    const uint64_t xb = (uint64_t)L * N * sizeof(uint64_t);
    const uint64_t yb = (uint64_t)K * N * sizeof(uint64_t);
    uint64_t o = 0;
    DPU_FOREACH(set, dpu)
    {
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, const_cast<uint64_t *>(in), xb));
        o = xb + yb;
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, o, qhi.data(), L * sizeof(uint64_t)));
        o += L * sizeof(uint64_t);
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, o, M.data(), (size_t)K * L * sizeof(uint64_t)));
        o += (uint64_t)K * L * sizeof(uint64_t);
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, o, qi.data(), L * sizeof(uint64_t)));
        o += L * sizeof(uint64_t);
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, o, pj.data(), K * sizeof(uint64_t)));
        o += K * sizeof(uint64_t);
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, o, crq.data(), 3 * L * sizeof(uint64_t)));
        o += 3 * L * sizeof(uint64_t);
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, o, crp.data(), 3 * K * sizeof(uint64_t)));
        o += 3 * K * sizeof(uint64_t);
    }

    double _t1 = bench_now();
    g_xfer_ms += _t1 - _t0;
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    double _t2 = bench_now();
    g_dpu_ms += _t2 - _t1;

    DPU_FOREACH(set, dpu) DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, xb, out, yb));
    g_xfer_ms += bench_now() - _t2;
    DPU_ASSERT(dpu_free(set));
}

}}} // namespace seal::upmem::upmem_backend
