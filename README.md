# HE-PIM: Homomorphic Encryption on a Real-World Processing-in-Memory System

HE-PIM is an implementation of the CKKS homomorphic encryption (HE) scheme on the first publicly-available real-world processing-in-memory (PIM) architecture, the [UPMEM](https://www.upmem.com/) PIM architecture.
The UPMEM PIM architecture combines traditional DRAM memory arrays with general-purpose in-order cores, called DRAM Processing Units (DPUs), integrated in the same chip.

HE-PIM extends Microsoft SEAL 4.1.2 with an `upmem` backend, which executes the arithmetic operations and the algorithmic subroutines of CKKS on the DPUs.
We use HE-PIM to characterize homomorphic operations, matrix-vector multiplication, polynomial evaluation, bootstrapping, and end-to-end neural networks on a UPMEM system with 2560 DPUs.
This repository also contains the baseline CPU and GPU implementations, our raw measurements, and the scripts that generate the tables and figures of the paper.

All arithmetic operations and algorithmic subroutines produce the same bits as SEAL on the CPU. Hoisted and deferred key switching change the noise, and their tests compare decrypted values.

## Citation

Please cite the following paper if you find this repository useful.

Harshita Gupta, Mayank Kabra, Priyam Mehta, Phillip Widdowson, Tathagata Barik, Nisa Bostancı, Konstantinos Kanellopoulos, Juan Gómez-Luna, Antonio J. Peña, Mohammad Sadrosadati, and Onur Mutlu, "HE-PIM: Demystifying Homomorphic Operations on a Real-World Processing-in-Memory System," 2026.

Bibtex entry for citation:
```
@misc{gupta2026hepim,
  title={{HE-PIM: Demystifying Homomorphic Operations on a Real-World Processing-in-Memory System}},
  author={Harshita Gupta and Mayank Kabra and Priyam Mehta and Phillip Widdowson and Tathagata Barik and Nisa Bostancı and Konstantinos Kanellopoulos and Juan Gómez-Luna and Antonio J. Peña and Mohammad Sadrosadati and Onur Mutlu},
  year={2026}
}
```

## Repository Structure

We point out next the repository structure and some important folders and files.

```
.
+-- LICENSE
+-- README.md
+-- THIRD_PARTY.md
+-- build.sh
+-- SEAL/
|   +-- native/src/seal/upmem/
|   |   +-- dpu/
|   |   +-- host/
|   |   +-- support/
+-- bootstrapping/
+-- benchmarks/
+-- baselines/
|   +-- cpu/
|   +-- gpu/
+-- experiments/
+-- results/
+-- analysis/
+-- docs/
|   +-- REPRODUCE.md
```

- `SEAL/native/src/seal/upmem/` is the UPMEM backend. `dpu/` has the kernels that run on the DPUs, `host/` has the code that allocates DPUs, moves data, and launches kernels, and `support/` has the headers that both sides share.
- `bootstrapping/` has the bootstrapping and LeNet-ReLU, with their own copy of the backend. [bootstrapping/README.md](bootstrapping/README.md) explains how to build and run them.
- `benchmarks/` has the correctness tests, the drivers of the paper's experiments, and a microbenchmark of modular multiplication (`modmul_width/`).
- `baselines/` has the CPU baseline on SEAL, and the GPU baselines on Phantom and Cheddar.
- `experiments/` has the scripts that run the experiments of the paper on a UPMEM system.
- `results/` has our raw measurements, and `analysis/` has the scripts that turn them into tables and figures.

The rest of `SEAL/` is SEAL 4.1.2. Our changes to it are limited to `evaluator.{h,cpp}` and the CMake files, and they take effect only when the UPMEM backend is enabled.

### Versions

The paper uses three versions of the backend. Use the version that belongs to the result you want to reproduce.

| Version | Used for | Contents |
|---|---|---|
| tag `section6` | §V-C and §VI | The characterized backend, unchanged since our measurements. |
| `main`, `SEAL/` | §VII | Radix-4 NTT, block transfers in base conversion, cycle counters, and the kernels that emulate a hardware multiplier. It is faster than `section6`. Use this version for new work, for the baselines, and for the analysis scripts. |
| `main`, `bootstrapping/` | Bootstrapping and LeNet-ReLU | The backend with the CKKS bootstrapping of NEXUS. This directory has its own build and is under GPL-3.0. |

## Installation

### Prerequisites

- UPMEM SDK (we use version 2023.1.0, which is available at the [SAFARI UPMEM repository](https://github.com/CMU-SAFARI/UPMEM)) and a UPMEM system
- CMake 3.13 or later, a C++17 compiler, and OpenMP
- Python 3 and matplotlib, for the tables and figures

The first build downloads the dependencies of SEAL (Microsoft GSL, zlib, and Zstandard).

### Getting Started

Clone the repository:
```bash
git clone https://github.com/CMU-SAFARI/HE-PIM.git
cd HE-PIM
```

Build the backend, the DPU kernels, and the benchmarks:
```bash
source <upmem-sdk>/upmem_env.sh
./build.sh
```

The benchmarks load the DPU binaries that `build.sh` installs. Rerun `build.sh` after each change to a kernel.

## Running HE-PIM

### Tests

The following script compares every operation of the backend with SEAL on the CPU.
```bash
export HEPIM_BAD_RANKS=0,37,39   # only if your system has faulty ranks
experiments/check.sh
```

The experiments of the paper use up to 1920 DPUs. Smaller systems can run smaller parameters. For example, the following command checks every operation at N = 4096 with 4 limbs. All programs exit with a nonzero status if a check fails.
```bash
build/benchmarks/seal_lc 4096 4
```

### Tables and Figures

The following commands generate the tables and figures of the paper from the raw measurements in `results/`. They do not need a UPMEM system. The figures appear in `figures/`.
```bash
pip install -r requirements.txt
python3 analysis/tables.py
for i in 4 5 6 7; do python3 analysis/figure$i.py; done
```

### Experiments

[docs/REPRODUCE.md](docs/REPRODUCE.md) maps every table and figure to its version, command, data, and script. [results/README.md](results/README.md) describes the format of the measurements.

## Extending HE-PIM

A kernel consists of `dpu/<kernel>.c`, a host function that launches it, and a context header in `support/` with its arguments.

`host/lc_layout.{h,cpp}` implements the split-limb data layout. It splits each limb of N coefficients into k slices, one per DPU, and L limbs therefore occupy L x k DPUs. The host performs every exchange between DPUs. The backend allocates the DPUs once and keeps the NTT tables and the key-switching keys in MRAM between operations.

The backend supports polynomial degrees from 4096 to 65536, one special prime, and 16 tasklets per DPU. It keeps the DPU set as global state, so only one host thread can call it at a time.

CMake compiles every kernel with `-fno-jump-tables`, because a jump table makes these DPU binaries fault at launch.

### Environment Variables

| Variable | Effect |
|---|---|
| `HEPIM_BAD_RANKS=a,b` | Keeps the listed DPU ranks out of every allocation. The default is none. |
| `HEPIM_LC_K=k` | Slices per limb. The default is the largest power of two that fits the available DPUs. |
| `HEPIM_AUTO_DPU=1` | Runs the automorphism on the DPUs. The default is the host. |
| `HEPIM_EW_BATCH=1` | Batches element-wise operations over many ciphertexts. |
| `HEPIM_NO_SHOUP=1`, `HEPIM_NO_HOIST=1`, `HEPIM_NO_DEFER=1` | Disables Shoup multiplication, hoisted ModUp, or deferred ModDown. |
| `HEPIM_COUNT_MRAM=1` | Counts the MRAM traffic of the kernels. |

The version in `SEAL/` adds `HEPIM_COUNT_CYCLES=1`, which measures the kernel time on the DPUs, `HEPIM_COUNT_OPS=1` with `HEPIM_BIN_SUFFIX=_cnt`, which counts modular operations, and three suffixes that emulate faster hardware. `HEPIM_BIN_SUFFIX=_fast` replaces every modular multiplication with one instruction, `_fn` also removes the modular additions, and `_fnd` also removes the MRAM accesses. These three are for timing and compute wrong results.

## Contributors

- Harshita Gupta ([harshitaaaaaa](https://github.com/harshitaaaaaa))
- Mayank Kabra ([mayank-kabra2001](https://github.com/mayank-kabra2001))

## Getting Help

If you have any suggestions for improvement, find a bug, or have further questions, please post an issue at the [issue page](https://github.com/CMU-SAFARI/HE-PIM/issues).

## License

Our code is under the MIT license ([LICENSE](LICENSE)). [THIRD_PARTY.md](THIRD_PARTY.md) lists the licenses of the software that we include, link, or compare against. The directory `bootstrapping/` is under GPL-3.0 ([bootstrapping/LICENSE](bootstrapping/LICENSE)), because it includes code from NEXUS.

The code is a research prototype. Do not use it to protect real data.
