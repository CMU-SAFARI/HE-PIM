# Bootstrapping and LeNet-ReLU

This directory runs the CKKS bootstrapping of [NEXUS](https://github.com/zju-abclab/NEXUS) on the UPMEM backend. It is independent of the rest of the repository and has its own copy of SEAL and of the backend, which is the version that we measured for the paper.

- `nexus/bootstrapping/` is the bootstrapping of NEXUS, unmodified. The other files in `nexus/` run it on the UPMEM system.
- `SEAL/` is SEAL 4.1.2 with the UPMEM backend and the extensions that NEXUS needs.

| Program | What it does | Result in the paper |
|---|---|---|
| `boot_pim16 [runs]` | Bootstraps one ciphertext on one CPU core and on the DPUs, and checks that both outputs are identical | §VI, standalone bootstrapping |
| `lenet_he16 [warm-up 0 or 1] [runs] [hoist]` | Runs LeNet-ReLU, which bootstraps once | Figure 6(b) |
| `test_dispatch` | Compares every operation that SEAL's `Evaluator` sends to the DPUs with SEAL on the CPU | |
| `test_lc` | Compares the kernels of the linear layers with SEAL on the CPU | |

## Build and run

The programs need the [UPMEM SDK 2023.1.0](https://github.com/CMU-SAFARI/UPMEM), CMake 3.13 or later, a C++17 compiler, and OpenMP. Build [NTL](https://libntl.org) before them. We use version 11.5.1 without GMP.

```bash
cd ntl-11.5.1/src
./configure PREFIX=<ntl-dir> NTL_GMP_LIP=off NATIVE=off TUNE=generic
make -j && make install
```

Then build and run the programs from this directory on a Linux system.

```bash
export NTL_DIR=<ntl-dir>
source <upmem-sdk>/upmem_env.sh
./build.sh
export HEPIM_BAD_RANKS=0,37,39   # only if your system has faulty ranks
build/nexus/test_dispatch && build/nexus/test_lc
build/nexus/boot_pim16 3
build/nexus/lenet_he16 1 3
```

Every program returns a nonzero exit code if a check fails. `LENET_DEBUG=1` compares the decrypted output of each layer of LeNet-ReLU with the cleartext network.

The CPU baseline of LeNet-ReLU is the same program without the UPMEM backend.

```bash
BACKEND=cpu ./build.sh
OMP_NUM_THREADS=1 build-cpu/nexus/lenet_he16 0 3
OMP_NUM_THREADS=1 build-cpu/nexus/lenet_he16 0 3 hoist
```

The paper reports the run with `hoist`, whose linear layers use the algorithm of the PIM backend (`hoisted_conv.h`, the same file as in `../baselines/cpu`). The first run uses the rotations of SEAL. Bootstrapping is the same in both runs.

`lenet_he16` occupies up to 183 GB of host memory, mostly for its 177 rotation keys. With `hoist`, it needs about 21 GB more, because the linear layers and bootstrapping then use separate copies of 23 keys. Both programs use N = 2^16 and occupy up to 2048 DPUs. The comment at the top of each program describes its parameters and output.

## Changes to SEAL

NEXUS needs sparse secret keys, sparse slots, and the rotation generator 5, which SEAL does not support. We add them to `SEAL/`, following the SEAL version that NEXUS distributes. The constructor of `Evaluator` takes a `CKKSEncoder` as its second argument, and `HEPIM_DISPATCH=1` sends every CKKS operation of the `Evaluator` to the DPUs. Code written for SEAL needs only the new constructor call to use the DPUs.

## License

This directory is under GPL-3.0 ([LICENSE](LICENSE)), because it includes code from NEXUS. Microsoft SEAL in `SEAL/` is under the MIT license, except for the extensions that come from NEXUS. [THIRD_PARTY.md](THIRD_PARTY.md) lists these files.
