/* BConv correctness: UPMEM DPU fast base conversion vs SEAL's BaseConverter. */
#include "seal/seal.h"
#include "seal/util/rns.h"
#include "seal/util/iterator.h"
#include <iostream>
#include <vector>
#include <cstdlib>
using namespace std;
using namespace seal;
using namespace seal::util;

namespace seal { namespace upmem { namespace upmem_backend {
void bconv(const uint64_t *, uint64_t *, const vector<Modulus> &, const vector<Modulus> &, size_t);
}}} // namespace seal::upmem::upmem_backend

int main()
{
    size_t N = 4096;
    auto ivec = CoeffModulus::Create(N, { 60, 40 });
    auto ovec = CoeffModulus::Create(N, { 59, 59 });
    for (auto &a : ivec)
        for (auto &b : ovec)
            if (a.value() == b.value())
            {
                cerr << "prime clash\n";
                return 3;
            }
    auto pool = MemoryManager::GetPool();
    RNSBase ibase(ivec, pool), obase(ovec, pool);
    BaseConverter bc(ibase, obase, pool);
    size_t L = ivec.size(), K = ovec.size();
    vector<uint64_t> in(L * N), ref(K * N, 0), dpu(K * N, 0);
    srand(12345);
    for (size_t i = 0; i < L; i++)
    {
        uint64_t q = ivec[i].value();
        for (size_t n = 0; n < N; n++)
            in[i * N + n] = (((uint64_t)rand() << 32) ^ (uint64_t)rand()) % q;
    }
    ConstRNSIter inp(in.data(), N);
    RNSIter outp(ref.data(), N);
    bc.fast_convert_array(inp, outp, pool);
    seal::upmem::upmem_backend::bconv(in.data(), dpu.data(), ivec, ovec, N);
    size_t total = K * N, mism = 0, firsti = 0;
    for (size_t i = 0; i < total; i++)
        if (dpu[i] != ref[i])
        {
            if (!mism)
                firsti = i;
            mism++;
        }
    cout << "BConv (Q->P, L=" << L << " K=" << K << ") vs SEAL BaseConverter over " << total
         << " coeffs: " << (mism ? "FAIL" : "PASS");
    if (mism)
        cout << "  (" << mism << " bad, first @" << firsti << ": dpu " << dpu[firsti] << " seal " << ref[firsti] << ")";
    cout << endl;
    return mism ? 2 : 0;
}
