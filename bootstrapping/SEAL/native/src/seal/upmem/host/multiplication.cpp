#include "seal/plaintext.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/multiplication.h"
#include "seal/upmem/host/bench.h"

namespace seal { namespace upmem { namespace upmem_backend {

void upmem_ckks_multiply_3poly(
    Ciphertext &encrypted1, const Ciphertext &encrypted2, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu)
{
    lc::hold_bad_ranks();
    if (lc::active(encrypted1.poly_modulus_degree()))
    {
        if (encrypted1.size() < 3)
            encrypted1.resize(context, encrypted1.parms_id(), 3);
        lc::ct_ew(EW_CMUL3, encrypted1, &encrypted2, 3, context);
        return;
    }

    std::string multiplication_binary = std::string(UPMEM_BINARY_DIR) + "/upmem_multiplication";

    // Verify parameters
    if (!context.parameters_set())
    {
        throw std::invalid_argument("encryption parameters are not set correctly");
    }
    auto &parms = context.first_context_data()->parms();
    auto &modulis = parms.coeff_modulus();
    size_t N = encrypted1.poly_modulus_degree();
    size_t L = encrypted1.coeff_modulus_size();

    uint64_t *qis = new uint64_t[modulis.size()];
    uint64_t *const_ratios = new uint64_t[modulis.size() * 3];
    extract_qi_and_const_ratios(modulis.data(), modulis.size(), qis, const_ratios);

    Ciphertext temp = encrypted2;

    if (limbs_per_dpu == 0 || limbs_per_dpu > L)
    {
        std::string msg = "limbs_per_dpu cannot be zero or greater than L=" + std::to_string(L) +
                          ". Current value: " + std::to_string(limbs_per_dpu);
        throw std::invalid_argument(msg);
    }

    // DPU allocation and load binary
    struct dpu_set_t dpu_set, dpu;
    uint32_t dpus_to_alloc = L / limbs_per_dpu; // one limb to one DPU
    uint32_t limbs_in_last_dpu = L % limbs_per_dpu;
    if (limbs_in_last_dpu > 0)
    {
        dpus_to_alloc += 1;
    }
    uint32_t tasklets_to_use = NR_TASKLETS;
    uint32_t nr_of_dpus;

#if UPMEM_ENERGY
    struct dpu_probe_t probe;
    DPU_ASSERT(dpu_probe_init("energy_probe", &probe));
#endif

    // Allocate DPUs and load binary
    DPU_ASSERT(dpu_alloc(dpus_to_alloc, NULL, &dpu_set));
    DPU_ASSERT(dpu_load(dpu_set, multiplication_binary.c_str(), NULL));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set, &nr_of_dpus));

    const uint64_t input_size_in_bytes = limbs_per_dpu * N * sizeof(uint64_t);
    const uint64_t input_size_in_bytes_last_dpu = limbs_in_last_dpu * N * sizeof(uint64_t);

    double _t0 = bench_now();
    multiplication_context mult_ctx[dpus_to_alloc];
    size_t context_branch = limbs_in_last_dpu ? nr_of_dpus - 1 : nr_of_dpus;
    for (uint64_t i = 0, j = 0; i < context_branch; i++, j = i % L)
    {
        mult_ctx[i].limb_count = limbs_per_dpu;
        mult_ctx[i].N = N;
        mult_ctx[i].size_in_bytes = input_size_in_bytes;
    }
    if (limbs_in_last_dpu)
    {
        mult_ctx[nr_of_dpus - 1].limb_count = limbs_in_last_dpu;
        mult_ctx[nr_of_dpus - 1].N = N;
        mult_ctx[nr_of_dpus - 1].size_in_bytes = input_size_in_bytes_last_dpu;
    }

    uint64_t dpu_iterator = 0;
    DPU_FOREACH(dpu_set, dpu, dpu_iterator) { DPU_ASSERT(dpu_prepare_xfer(dpu, &mult_ctx[dpu_iterator])); }
    DPU_ASSERT(
        dpu_push_xfer(dpu_set, DPU_XFER_TO_DPU, "MULTIPLICATION_CONTEXT", 0, sizeof(mult_ctx[0]), DPU_XFER_DEFAULT));

    if (limbs_in_last_dpu)
    {
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            if (dpu_iterator == nr_of_dpus - 1)
            {
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted1.data() + dpu_iterator * limbs_per_dpu * N,
                    input_size_in_bytes_last_dpu));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes_last_dpu,
                    encrypted1.data() + L * N + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes_last_dpu));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes_last_dpu,
                    temp.data() + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes_last_dpu));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * input_size_in_bytes_last_dpu,
                    temp.data() + L * N + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes_last_dpu));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 4 * input_size_in_bytes_last_dpu,
                    qis + dpu_iterator * limbs_per_dpu * sizeof(uint64_t), limbs_in_last_dpu * sizeof(uint64_t)));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME,
                    4 * input_size_in_bytes_last_dpu + limbs_in_last_dpu * sizeof(uint64_t),
                    const_ratios + dpu_iterator * limbs_per_dpu * 3 * sizeof(uint64_t),
                    limbs_in_last_dpu * 3 * sizeof(uint64_t)));
            }
            else
            {
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted1.data() + dpu_iterator * limbs_per_dpu * N,
                    input_size_in_bytes));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes,
                    encrypted1.data() + L * N + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes,
                    temp.data() + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * input_size_in_bytes,
                    temp.data() + L * N + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 4 * input_size_in_bytes,
                    qis + dpu_iterator * limbs_per_dpu * sizeof(uint64_t), limbs_per_dpu * sizeof(uint64_t)));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 4 * input_size_in_bytes + limbs_per_dpu * sizeof(uint64_t),
                    const_ratios + dpu_iterator * limbs_per_dpu * 3 * sizeof(uint64_t),
                    limbs_per_dpu * 3 * sizeof(uint64_t)));
            }
        }
    }
    else
    {
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, input_size_in_bytes, DPU_XFER_DEFAULT));

        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + L * N + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes, input_size_in_bytes,
            DPU_XFER_DEFAULT));

        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, temp.data() + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes, input_size_in_bytes,
            DPU_XFER_DEFAULT));

        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, temp.data() + L * N + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 3 * input_size_in_bytes, input_size_in_bytes,
            DPU_XFER_DEFAULT));

        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, qis + dpu_iterator * limbs_per_dpu));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 4 * input_size_in_bytes,
            limbs_per_dpu * sizeof(uint64_t), DPU_XFER_DEFAULT));

        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, const_ratios + dpu_iterator * limbs_per_dpu * 3));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME,
            4 * input_size_in_bytes + limbs_per_dpu * sizeof(uint64_t), limbs_per_dpu * 3 * sizeof(uint64_t),
            DPU_XFER_DEFAULT));
    }

#if UPMEM_ENERGY
    DPU_ASSERT(dpu_probe_start(&probe));
#endif

    double _t1 = bench_now();
    g_xfer_ms += _t1 - _t0;
    DPU_ASSERT(dpu_launch(dpu_set, DPU_SYNCHRONOUS));
    double _t2 = bench_now();
    g_dpu_ms += _t2 - _t1;

#if UPMEM_PRINT
    read_log(dpu_set);
#endif

#if UPMEM_ENERGY
    DPU_ASSERT(dpu_probe_stop(&probe));
#endif

    DPU_FOREACH(dpu_set, dpu, dpu_iterator)
    {
        DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + dpu_iterator * limbs_per_dpu * N));
    }
    DPU_ASSERT(dpu_push_xfer(
        dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, input_size_in_bytes, DPU_XFER_DEFAULT));

    DPU_FOREACH(dpu_set, dpu, dpu_iterator)
    {
        DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + L * N + dpu_iterator * limbs_per_dpu * N));
    }
    DPU_ASSERT(dpu_push_xfer(
        dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes, input_size_in_bytes,
        DPU_XFER_DEFAULT));

    DPU_FOREACH(dpu_set, dpu, dpu_iterator)
    {
        DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + 2 * L * N + dpu_iterator * limbs_per_dpu * N));
    }
    DPU_ASSERT(dpu_push_xfer(
        dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes, input_size_in_bytes,
        DPU_XFER_DEFAULT));

    free(qis);
    free(const_ratios);

    g_xfer_ms += bench_now() - _t2;
    DPU_ASSERT(dpu_free(dpu_set));
}

void pmult(
    Ciphertext &encrypted, const Plaintext &plaintext, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu)
{
    lc::hold_bad_ranks();
    if (lc::active(encrypted.poly_modulus_degree()))
    {
        lc::ct_ew(EW_PMUL, encrypted, nullptr, 2, context, plaintext.data());
        return;
    }

    // Plaintext-ciphertext multiply in NTT domain: (c0*pt, c1*pt).
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_pmult";
    if (!context.parameters_set())
        throw std::invalid_argument("encryption parameters are not set correctly");

    auto &parms = context.get_context_data(encrypted.parms_id())->parms();
    auto &modulis = parms.coeff_modulus();
    size_t N = encrypted.poly_modulus_degree();
    size_t L = encrypted.coeff_modulus_size();
    if (limbs_per_dpu == 0 || limbs_per_dpu > L || (L % limbs_per_dpu) != 0)
        throw std::invalid_argument("pmult: L must be divisible by limbs_per_dpu");

    uint64_t *qis = new uint64_t[L];
    uint64_t *const_ratios = new uint64_t[L * 3];
    extract_qi_and_const_ratios(modulis.data(), L, qis, const_ratios);

    struct dpu_set_t dpu_set, dpu;
    uint32_t dpus_to_alloc = L / limbs_per_dpu;
    uint32_t nr_of_dpus;
    DPU_ASSERT(dpu_alloc(dpus_to_alloc, NULL, &dpu_set));
    DPU_ASSERT(dpu_load(dpu_set, binary.c_str(), NULL));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set, &nr_of_dpus));

    const uint64_t IS = limbs_per_dpu * N * sizeof(uint64_t);
    multiplication_context ctx[dpus_to_alloc];
    for (uint32_t i = 0; i < dpus_to_alloc; i++)
    {
        ctx[i].limb_count = limbs_per_dpu;
        ctx[i].N = N;
        ctx[i].size_in_bytes = IS;
    }

    uint32_t it = 0;
    DPU_FOREACH(dpu_set, dpu, it) DPU_ASSERT(dpu_prepare_xfer(dpu, &ctx[it]));
    DPU_ASSERT(dpu_push_xfer(dpu_set, DPU_XFER_TO_DPU, "MULTIPLICATION_CONTEXT", 0, sizeof(ctx[0]), DPU_XFER_DEFAULT));

    DPU_FOREACH(dpu_set, dpu, it)
    {
        uint64_t base = (uint64_t)it * limbs_per_dpu * N;
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted.data() + base, IS));
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, encrypted.data() + L * N + base, IS));
        DPU_ASSERT(
            dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS, const_cast<uint64_t *>(plaintext.data()) + base, IS));
        DPU_ASSERT(dpu_copy_to(
            dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * IS, qis + it * limbs_per_dpu, limbs_per_dpu * sizeof(uint64_t)));
        DPU_ASSERT(dpu_copy_to(
            dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * IS + limbs_per_dpu * sizeof(uint64_t),
            const_ratios + it * limbs_per_dpu * 3, limbs_per_dpu * 3 * sizeof(uint64_t)));
    }

    DPU_ASSERT(dpu_launch(dpu_set, DPU_SYNCHRONOUS));

    DPU_FOREACH(dpu_set, dpu, it)
    {
        uint64_t base = (uint64_t)it * limbs_per_dpu * N;
        DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted.data() + base, IS));
        DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, encrypted.data() + L * N + base, IS));
    }

    DPU_ASSERT(dpu_free(dpu_set));
    delete[] qis;
    delete[] const_ratios;
    (void)size;
    (void)result;
}

void cmult(
    Ciphertext &encrypted, const uint64_t scalar, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu)
{
    lc::hold_bad_ranks();
    if (lc::active(encrypted.poly_modulus_degree()))
    {
        lc::ct_ew(EW_SMUL, encrypted, nullptr, 2, context, nullptr, scalar);
        return;
    }

    // Scalar-ciphertext multiply: (c0*s, c1*s), s reduced per limb.
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_cmult";
    if (!context.parameters_set())
        throw std::invalid_argument("encryption parameters are not set correctly");

    auto &parms = context.get_context_data(encrypted.parms_id())->parms();
    auto &modulis = parms.coeff_modulus();
    size_t N = encrypted.poly_modulus_degree();
    size_t L = encrypted.coeff_modulus_size();
    if (limbs_per_dpu == 0 || limbs_per_dpu > L || (L % limbs_per_dpu) != 0)
        throw std::invalid_argument("cmult: L must be divisible by limbs_per_dpu");

    uint64_t *qis = new uint64_t[L];
    uint64_t *const_ratios = new uint64_t[L * 3];
    extract_qi_and_const_ratios(modulis.data(), L, qis, const_ratios);
    uint64_t *scalars = new uint64_t[L];
    for (size_t l = 0; l < L; l++)
        scalars[l] = scalar % qis[l];

    struct dpu_set_t dpu_set, dpu;
    uint32_t dpus_to_alloc = L / limbs_per_dpu, nr_of_dpus;
    DPU_ASSERT(dpu_alloc(dpus_to_alloc, NULL, &dpu_set));
    DPU_ASSERT(dpu_load(dpu_set, binary.c_str(), NULL));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set, &nr_of_dpus));

    const uint64_t IS = limbs_per_dpu * N * sizeof(uint64_t);
    const uint64_t LB = limbs_per_dpu * sizeof(uint64_t);
    multiplication_context ctx[dpus_to_alloc];
    for (uint32_t i = 0; i < dpus_to_alloc; i++)
    {
        ctx[i].limb_count = limbs_per_dpu;
        ctx[i].N = N;
        ctx[i].size_in_bytes = IS;
    }

    uint32_t it = 0;
    DPU_FOREACH(dpu_set, dpu, it) DPU_ASSERT(dpu_prepare_xfer(dpu, &ctx[it]));
    DPU_ASSERT(dpu_push_xfer(dpu_set, DPU_XFER_TO_DPU, "MULTIPLICATION_CONTEXT", 0, sizeof(ctx[0]), DPU_XFER_DEFAULT));

    DPU_FOREACH(dpu_set, dpu, it)
    {
        uint64_t base = (uint64_t)it * limbs_per_dpu * N;
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted.data() + base, IS));
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, encrypted.data() + L * N + base, IS));
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS, scalars + it * limbs_per_dpu, LB));
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS + LB, qis + it * limbs_per_dpu, LB));
        DPU_ASSERT(dpu_copy_to(
            dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS + 2 * LB, const_ratios + it * limbs_per_dpu * 3,
            limbs_per_dpu * 3 * sizeof(uint64_t)));
    }
    DPU_ASSERT(dpu_launch(dpu_set, DPU_SYNCHRONOUS));
    DPU_FOREACH(dpu_set, dpu, it)
    {
        uint64_t base = (uint64_t)it * limbs_per_dpu * N;
        DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted.data() + base, IS));
        DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, encrypted.data() + L * N + base, IS));
    }
    DPU_ASSERT(dpu_free(dpu_set));
    delete[] qis;
    delete[] const_ratios;
    delete[] scalars;
    (void)size;
    (void)result;
}
}}} // namespace seal::upmem::upmem_backend
