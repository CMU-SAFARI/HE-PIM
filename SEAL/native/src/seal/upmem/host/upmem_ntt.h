#pragma once
#include "seal/ciphertext.h"
#include "seal/context.h"

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            enum ntt_direction
            {
                forward = 0,
                inverse = 1
            };

            /* NTT or inverse NTT of every polynomial of a ciphertext, in place and in SEAL's order */
            void perform_ntt(Ciphertext &encrypted, const SEALContext &context, const ntt_direction ntt_type);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
