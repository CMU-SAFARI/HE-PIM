# Raw measurements

Lines that start with `#` name the columns. Every latency is in milliseconds unless its column says otherwise. All runs use N = 2^16. The limb counts of the PIM and SEAL runs include the special prime, so 25 limbs are 24 data limbs and the special prime. Cheddar at level 24 holds 25 main primes.

## Row formats

| Prefix | Written by | Columns |
|---|---|---|
| `row` | `seal_paper` | workload, limbs, DPU budget, DPUs used, slices per limb k, variant, total, CPU-DPU transfer, DPU computation, CPU rearrangement, check, then counters |
| `brk` | `seal_timing` | operation, N, limbs, total, CPU-DPU transfer, DPU computation, CPU rearrangement, MRAM bytes |
| `prim`, `seq` | `seal_layoutbud` | layout, its parameters, operation, total, CPU-DPU transfer, DPU computation, CPU rearrangement, check |
| `step`, `stepcold` | `seal_layoutbud` | one step of an operation, after the warm-up and in the first run |
| `row` | CPU and GPU baselines | workload, limbs, threads or GPU, latency, then throughput or decryption error |
| `step`, `check` | `cpu_paper`, after `conv32_hoist` | part of Conv, limbs, latency, and the largest absolute error of the decrypted output |
| `tab2` | CPU and GPU baselines | operation, limbs, threads or GPU, median, minimum, maximum, runs |

The variant `cold` is the first run of a workload, which also loads kernels, tables, and keys. The paper reports `warm` runs.

## Rows marked FAIL

The last column of a check is `PASS` when the output matches SEAL. `pim/figure5_scaling` contains 39 rows marked `FAIL`, and no result of the paper uses a wrong output.

- **`prim_rescale` and `prim_hmult` (36 rows).** The operation is correct. The benchmark that wrote these files evaluated the check before the operation. The benchmark in this repository runs them in the right order, and the runs in `pim/table5` pass.
- **`evalmod` at 27 limbs with 1024 DPUs, 28 limbs with 512 DPUs, and 30 limbs with 1024 DPUs (3 rows).** A key overlapped a scratch buffer in MRAM. We fixed the backend and repeated these three configurations. `pim/figure5_scaling/rerun` has the correct runs, which `analysis/data.py` uses.

## Conv and the networks on the CPU

`conv32_hoist` performs the hoisted Conv of the PIM backend on one CPU core (`baselines/cpu/hoisted_conv.h`). The CPU results of the paper use it. `conv32` performs a complete key switching for every rotation, because SEAL has no hoisted rotation. The paper does not use it. The rows `lola_hoist` and `lenet_hoist` are the two networks with hoisted linear layers. Their other operations are those of `lola` and `lenet`, and the paper reports the hoisted networks.

## Conv on the GPU

`gpu/conv32_hoist.csv` holds Conv on Phantom and Cheddar, measured on an A100 PCIe (80 GB) with CUDA 12.8. Each row is the median of 20 runs, and the first column names the library. The paper reports the median of the three `conv32_hoist` rows of `phantom_nexus` and of `cheddar`.

- **`conv32_hoist`** shares one ModUp across the baby-step rotations, as the PIM backend does. Phantom has no function for this, so `gpu_phantom.cu` builds it from the key-switching functions of the library. Cheddar uses its own `HoistHandler`.
- **`conv32`** performs a complete key switching for every rotation. The paper does not use it.
- **`phantom_random_keys`** is Phantom with a corrected random number generator. The copy in NEXUS sets the uniform part of every key and encryption to 1 (see the FIXME in `src/prng.cu`), which is not secure. The latency differs by less than 1%.

The `conv32` row of `gpu/phantom_25.csv` is an older run without a check of the output. `add_many` of Phantom overflows when it adds more than 16 ciphertexts under a 60-bit prime, so the output of that run is wrong. `gpu_phantom.cu` now adds at most 16 ciphertexts per call. The latency changes by about 1%.

## Future PIM systems

`future/designs.csv` holds the latencies of Figure 7. `analysis/design_model.py` computes the PIM designs from the output of `experiments/figure7_future.sh`. Each design adds one change to the design above it.

| Design | Change |
|---|---|
| `PIM` | The measured backend of the `main` branch, without the time to load and start kernels |
| `Net` | A network within each rank with the bandwidth of PIMnet, 179.2 GB/s per rank |
| `Mul` | One pipelined 64-bit modular multiplier per DPU |
| `Benes` | A Beneš network in each rank, 26 GB/s across ranks, 4x CPU-DPU bandwidth, and ciphertexts that stay in MRAM |
| `Ideal` | An ideal network, so only DPU computation without multiplication time remains |
| `Clock` | The 1.41 GHz clock of the A100 |
| `2x` | Twice the DPUs |

`conv64` is Conv on a 64 x 64 input at 30 limbs. Its `PIM` value scales the latency measured on the `section6` backend (416.7 s) by the speedup of the `main` backend on the 32 x 32 input, and it excludes the time to load and start kernels. The designs keep their speedup on the 32 x 32 input. The GPU values scale the 32 x 32 latencies by the CPU ratio, and Phantom also streams 41 GB of keys over PCIe 4.0 at 25 GB/s.

`future/h100_estimate.csv` estimates Cheddar on the NVIDIA H100 from the Nsight Compute profiles in `gpu/ncu`. `analysis/h100_estimate.py` writes it.
