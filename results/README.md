# Raw measurements

Lines that start with `#` name the columns. Every latency is in milliseconds unless its column says otherwise. All runs use N = 2^16. The limb counts of the PIM and SEAL runs include the special prime, so 25 limbs are 24 data limbs and the special prime. Cheddar at level 24 holds 25 main primes.

## Row formats

| Prefix | Written by | Columns |
|---|---|---|
| `row` | `seal_paper` | workload, limbs, DPU budget, DPUs used, slices per limb k, variant, total, CPU-DPU transfer, DPU computation, CPU rearrangement, check, then counters |
| `brk` | `seal_timing` | operation, N, limbs, total, CPU-DPU transfer, DPU computation, CPU rearrangement, MRAM bytes |
| `prim`, `seq` | `seal_layout_study` | layout, its parameters, operation, total, CPU-DPU transfer, DPU computation, CPU rearrangement, check |
| `convert` | `seal_layout_convert` | N, limbs, the two layouts and their DPUs, time to pull, reorder, and push a ciphertext, total, bytes, check |
| `nttscale` | `seal_nttscale` | N, DPUs, slices per limb k, limb groups, number of transforms, latency, transforms per second, check |
| `tab` | `seal_paper tables` | operation, run, total, then the breakdown that the `#tab` line names |
| `ktime`, `launch0` | `seal_paper tables` | time and launches per kernel, and the time to launch an empty kernel |
| `step`, `stepcold` | `seal_layout_study` | one step of an operation, after the warm-up and in the first run |
| `row` | CPU and GPU baselines | workload, limbs, threads or GPU, latency, then throughput or decryption error (0 if the operation has no check) |
| `step`, `check` | `cpu_paper`, after `conv32_hoist` | part of MatVec, limbs, latency, and the largest absolute error of the decrypted output |
| `tab2` | CPU and GPU baselines | operation, limbs, threads or GPU, median, minimum, maximum, runs |

The rows of `seal_timing` include the copy of an operand in host memory when the operation works in place. Their fifth column is the number of data limbs in our measurements, and the number of DPUs in the current program.

The variant `cold` is the first run of a workload, which also loads kernels, tables, and keys. The paper reports `warm` runs.

## Rows marked FAIL

The last column of a check is `PASS` when the output matches SEAL. `pim/figure5_scaling` contains 39 rows marked `FAIL`, and no result of the paper uses a wrong output.

- **`prim_rescale` and `prim_hmult` (36 rows).** The operation is correct. The benchmark that wrote these files evaluated the check before the operation. The benchmark in this repository runs them in the right order, and the runs in `pim/table5` pass.
- **`evalmod` at 27 limbs with 1024 DPUs, 28 limbs with 512 DPUs, and 30 limbs with 1024 DPUs (3 rows).** A key overlapped a scratch buffer in MRAM. We fixed the backend and repeated these three configurations. `pim/figure5_scaling/rerun` has the correct runs. The paper uses the runs in `pim/figure5_scaling/polyeval` instead.

## Other PIM results

- **`pim/figure5_scaling/polyeval`** has the PolyEval runs of Figure 5, each on a fresh DPU set. In the `evalmod` rows of `pim/figure5_scaling/kernels_*.csv` and `rerun`, PolyEval ran after MatVec, whose rotation keys fill the key region of MRAM, so most configurations transferred the relinearization key again for every multiplication. The paper does not use these rows.
- **`pim/figure5_scaling/convimg_30_64.csv` and `convimg_30_64_r2.csv`** are two runs of MatVec on a 64 x 64 input, which take 417 s and 395 s. The paper compares the estimated latency with both.
- **`pim/figure6_lenet` and `pim/bootstrapping`** come from the programs in `bootstrapping/`. In the bootstrapping results, `pim` rows are latencies in seconds.
- **`pim/modmul_width`** has the DPU cycles of one modular multiplication with 32-bit and 64-bit moduli.
- **`pim/table4`** converts between two bases that share 23 primes in the `bconv_KL` rows. The current program uses distinct primes. On the PIM system, a conversion between distinct primes takes 630 to 660 ms, compared to 650 ms in these files.
- **BConv in `pim/figure4_layout`** is faster than in `pim/table4`, because the layout study writes the partial sums from the DPUs directly to their final position in host memory, and the backend copies them on the host.

## MatVec and the networks on the CPU

`cpu/conv_validation` has MatVec on 64 x 64 and 128 x 128 inputs, which validates the estimated CPU latency. `cpu/bootstrapping.txt` is the output of three bootstrappings of NEXUS on one core.


`conv32_hoist` performs the hoisted MatVec of the PIM backend on one CPU core (`baselines/cpu/hoisted_conv.h`). The CPU results of the paper use it. `conv32` performs a complete key switching for every rotation, because SEAL has no hoisted rotation. The paper does not use it. The rows `lola_hoist` and `lenet_hoist` are the two networks with hoisted linear layers. Their other operations are those of `lola` and `lenet`, and the paper reports the hoisted networks.

## Element-wise operations on the CPU

The paper reports the arithmetic operations on the CPU from the `tab2` rows of `cpu/operations_25_r1.csv` to `cpu/operations_25_r3.csv`, as the median of the three files. These rows exclude the copy of the ciphertext that an operation overwrites. The `prim_hadd`, `prim_pmul`, and `prim_cmul` rows of `cpu/kernels_*.csv` include this copy.

`cpu/counters` has two files each for HAdd and CMul, `.0` and `.1`, because the hardware cannot count all events at once. Each file covers 101 runs. The files of the other operations cover three runs.

## MatVec on the GPU

`gpu/conv32_hoist.csv` holds MatVec on Phantom and Cheddar, measured on an A100 PCIe (80 GB) with CUDA 12.8. Each row is the median of 20 runs, and the first column names the library. The paper reports the median of the three `conv32_hoist` rows of `phantom_nexus` and of `cheddar`.

- **`conv32_hoist`** shares one ModUp across the baby-step rotations, as the PIM backend does. Phantom has no function for this, so `gpu_phantom.cu` builds it from the key-switching functions of the library. Cheddar uses its own `HoistHandler`.
- **`conv32`** performs a complete key switching for every rotation. The paper does not use it.
- **`phantom_random_keys`** is Phantom with a corrected random number generator. The copy in NEXUS sets the uniform part of every key and encryption to 1 (see the FIXME in `src/prng.cu`), which is not secure. The latency differs by less than 1%.

The `conv32` row of `gpu/phantom_25.csv` is an older run without a check of the output. `add_many` of Phantom overflows when it adds more than 16 ciphertexts under a 60-bit prime, so the output of that run is wrong. `gpu_phantom.cu` now adds at most 16 ciphertexts per call. The latency changes by about 1%.

## Element-wise operations on the GPU

The paper reports HAdd, PMul, and CMul on Phantom from the `tab2` rows of `gpu/phantom_operations_25.csv`, which exclude the copy of the ciphertext that an operation overwrites. The `prim_hadd`, `prim_pmul`, and `prim_cmul` rows of `gpu/phantom_25.csv` include this copy. Cheddar writes its results to a separate ciphertext and performs no copy.

The GPU latencies of CAdd and ScalarMul in Figure 6(a) are modeled. DRAM bandwidth limits both operations, so `analysis/figure6.py` multiplies the bytes they move by the time per byte of the measured HAdd, PMul, and CMul.

## Future PIM systems

`future/designs.csv` holds the latencies of Figure 7. `analysis/design_model.py` computes the PIM designs from the output of `experiments/figure7_future.sh`. Each design adds one change to the design above it. `future/raw` has our measurements in this format. `sw_r1.csv` and `sw_r2.csv` are two sessions with the kernels of the backend, `fast.csv` replaces every modular multiplication with one instruction, and `cnt.csv` counts the modular operations. `python3 analysis/design_model.py results/future/raw <output csv>` computes the PIM designs of Figure 7 and prints the numbers that the text of §VII uses. The model runs on each of the ten measured runs, and the figure shows the median.

| Design | Change |
|---|---|
| `PIM` | The measured backend in `SEAL/`, without the time to load and start kernels |
| `Net` | A network within each rank with the bandwidth of PIMnet, 179.2 GB/s per rank |
| `Mul` | One pipelined 64-bit modular multiplier per DPU |
| `Benes` | A Beneš network in each rank, 26 GB/s across ranks, 4x CPU-DPU bandwidth, and ciphertexts that stay in MRAM |
| `Ideal` | An ideal network, so only DPU computation without multiplication time remains |
| `Clock` | The 1.41 GHz clock of the A100 |
| `2x` | Twice the DPUs |

`conv64` is MatVec on a 64 x 64 input at 30 limbs. Its `PIM` value scales the latency measured on the `section6` backend (416.7 s) by the speedup of the `main` backend on the 32 x 32 input, and it excludes the time to load and start kernels. The designs keep their speedup on the 32 x 32 input. The GPU values scale the 32 x 32 latencies by the CPU ratio, and Phantom also streams 41 GB of keys over PCIe 4.0 at 25 GB/s.

`future/h100_estimate.csv` estimates Cheddar on the NVIDIA H100 from the Nsight Compute profiles in `gpu/ncu`. `analysis/h100_estimate.py` writes it.
