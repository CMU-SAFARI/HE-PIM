#pragma once
#include <cstdint>
#include "seal/ciphertext.h"
#include "seal/plaintext.h"
#include "seal/context.h"
#include "seal/upmem/support/pmult_context.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            extern uint64_t g_barrett_cyc, g_shoup_cyc;
            void pmult_barrett_cyc(Ciphertext &, const Plaintext &, const SEALContext &);
            void pmult_shoup(Ciphertext &, const Plaintext &, const SEALContext &);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
