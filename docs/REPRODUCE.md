# Reproducing the paper

Every result has three steps. An experiment script measures it and writes to `out/`, our raw measurements are in `results/`, and a script in `analysis/` turns the measurements into the table or figure. To analyze your own measurements, copy them over the files of the same name in a copy of `results/`, delete `pim/figure5_scaling/rerun` and `pim/figure5_scaling/polyeval` from the copy, and set `HEPIM_RESULTS=<copy>`.

The version in the table applies to the experiment script. Run the scripts in `baselines/` and `analysis/` from `main`.

| Result | Version | Experiment | Data | Script |
|---|---|---|---|---|
| Table 1 | `main` | `baselines/cpu/run.sh counters`, `baselines/gpu/run.sh counters` | `cpu/counters`, `gpu/ncu` | `tables.py` |
| Table 4 | `section6` | `experiments/table4.sh`, `experiments/table5.sh` | `pim/table4`, `pim/table5` | `tables.py` |
| Table 5 | `section6` | `experiments/table5.sh` | `pim/table5` | `tables.py` |
| Tables 4 and 5, CPU | `main` | `baselines/cpu/run.sh latency` | `cpu` | `tables.py` |
| MatVec on the CPU | `main` | `baselines/cpu/run.sh conv_hoist` | `cpu` | `tables.py`, `figure5.py` |
| Tables 4 and 5, GPU | `main` | `baselines/gpu/run.sh latency` | `gpu` | `tables.py` |
| §III, throughput | `main` | `baselines/cpu/run.sh throughput` | `cpu/throughput` | `tables.py` |
| Figure 4(a), (b) | `section6` | `experiments/figure4_layout.sh` | `pim/figure4_layout` | `figure4.py` |
| Figure 4(c), (d) | `section6` | `experiments/figure4_sweeps.sh` | `pim/figure4_sweeps` | `figure4.py` |
| Figure 5 | `section6` | `experiments/figure5_scaling.sh` | `pim/figure5_scaling`, `cpu` | `figure5.py` |
| Figure 6(a) | `section6` | `experiments/figure6_elementwise.sh`, `experiments/table5.sh` | `pim/figure6_elementwise`, `gpu` | `figure6.py` |
| Figure 6(b), LoLA-x² | `section6` | `experiments/figure6_lola.sh`, `baselines/cpu/run.sh lola_hoist` | `pim/figure6_lola`, `cpu` | `figure6.py` |
| Figure 6(b), LeNet-ReLU | `bootstrapping/` | see `bootstrapping/README.md` | `pim/figure6_lenet`, `cpu/lenet_hoist.csv` | `figure6.py` |
| §VI, bootstrapping | `bootstrapping/` | see `bootstrapping/README.md` | `pim/bootstrapping` | `tables.py` |
| Cost of 32-bit and 64-bit modular multiplication | `main` | `benchmarks/modmul_width/build_run.sh` | `pim/modmul_width` | none |
| Figure 7 | `main` | `experiments/figure7_future.sh` | `future/raw`, `future` | `design_model.py`, then `figure7.py` |

The names in the code differ from those in the paper for four workloads. `bconv` is BasisExt, `bconv_KL` is BConv, `evalmod` is PolyEval, and `conv32` is MatVec, a dense matrix-vector product, on a 32 x 32 input.

## Systems of the paper

| System | Hardware |
|---|---|
| PIM | 20 UPMEM modules with 2560 DPUs at 350 MHz, 2 Intel Xeon Silver 4215, 256 GB DDR4, UPMEM SDK 2023.1.0 |
| CPU | One core of an AMD EPYC 7742, 1 TB DDR4 |
| GPU | NVIDIA A100 PCIe with 80 GB, CUDA 12.2 (12.8 for MatVec and Table 4 on Phantom) |

Three of the 40 ranks of our PIM system have faulty DPUs, so our runs set `HEPIM_BAD_RANKS=0,37,39`. A budget of 2048 DPUs needs at least 32 working ranks.

## Expected variation

The PIM latencies differ by a median of 4.5% across runs. CPU-DPU transfer and CPU rearrangement vary more than DPU computation, whose variation is below 1%. Stop other programs on the host before a measurement, because both use the memory channels of the host.
