#include "seal/upmem/host/automorph.h"
#include <string>
#include <cstdlib>
#include "seal/upmem/host/lc_layout.h"

namespace seal { namespace upmem { namespace upmem_backend {
// NTT-domain Galois automorphism, one RNS limb per DPU (limb-level
// parallelism): allocates L DPUs, scatters one limb to each, broadcasts the
// shared permutation table, permutes in parallel, gathers.
void automorph(const uint64_t *in, uint64_t *out, const uint32_t *T, size_t N, size_t L)
{
    lc::hold_bad_ranks();
    if (lc::enabled() && std::getenv("HEPIM_AUTO_DPU") && lc::active(N))
    {
        // split-limb layout on the DPUs; hint = key-level modulus count
        lc::automorph(in, out, T, N, L, L + 1);
        return;
    }
    if (lc::enabled())
    {
        // Host-mediated automorphism, the fastest arrangement we measured:
        // a slot permutation has no arithmetic, so moving the data costs more
        // than permuting it where it already is.
#pragma omp parallel for
        for (size_t l = 0; l < L; l++)
            for (size_t i = 0; i < N; i++)
                out[l * N + i] = in[l * N + T[i]];
        return;
    }
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_automorph";
    struct dpu_set_t set, dpu;
    DPU_ASSERT(dpu_alloc(L, NULL, &set));
    DPU_ASSERT(dpu_load(set, binary.c_str(), NULL));
    automorph_context ctx;
    ctx.N = (uint32_t)N;
    ctx.L = 1; // one limb per DPU
    DPU_ASSERT(dpu_broadcast_to(set, "AUTOMORPH_CONTEXT", 0, &ctx, sizeof(ctx), DPU_XFER_DEFAULT));
    const uint64_t IS = (uint64_t)N * sizeof(uint64_t);
    // scatter input limbs (offset 0)
    uint32_t idx = 0;
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, const_cast<uint64_t *>(in) + (uint64_t)idx * N));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, IS, DPU_XFER_DEFAULT));
    // broadcast permutation table (offset 2*IS, per kernel layout with L=1)
    DPU_ASSERT(dpu_broadcast_to(
        set, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS, const_cast<uint32_t *>(T), N * sizeof(uint32_t), DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    // gather output limbs (offset IS = base_out)
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, out + (uint64_t)idx * N));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, IS, IS, DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_free(set));
}
}}} // namespace seal::upmem::upmem_backend
