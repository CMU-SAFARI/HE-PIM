#include "seal/upmem/host/bconv.h"
#include "seal/upmem/host/lc_layout.h"
#include <algorithm>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            void bconv(
                const uint64_t *in, uint64_t *out, const std::vector<Modulus> &ibase, const std::vector<Modulus> &obase,
                std::size_t N)
            {
                lc::prepare(N);
                lc::bconv(in, out, ibase, obase, N, std::max(ibase.size(), obase.size()));
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
