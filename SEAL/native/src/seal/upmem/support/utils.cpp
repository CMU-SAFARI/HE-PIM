#include "seal/upmem/support/utils.h"

namespace seal { namespace upmem { namespace upmem_backend {
void extract_qi_and_const_ratios(const Modulus *moduli, uint64_t count, uint64_t *qis, uint64_t *ratios)
{
    for (uint64_t i = 0; i < count; i++)
    {
        qis[i] = moduli[i].value();
        auto const_ratio = moduli[i].const_ratio();
        ratios[3 * i] = const_ratio[0]; // Lower 64 bits
        ratios[3 * i + 1] = const_ratio[1]; // Middle 64 bits
        ratios[3 * i + 2] = const_ratio[2]; // Upper 64 bits
    }
}
}}} // namespace seal::upmem::upmem_backend
