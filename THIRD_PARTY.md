# Third-party software

| Software | License | How we use it |
|---|---|---|
| [Microsoft SEAL 4.1.2](https://github.com/microsoft/SEAL) | MIT | Included and modified in `SEAL/`. `SEAL/LICENSE` and `SEAL/NOTICE` apply. The headers `cuintarith.h`, `cuintarithsmallmod.h`, and `cnumth.h` in `SEAL/native/src/seal/upmem/support/` are C versions of code from SEAL. |
| [UPMEM SDK 2023.1.0](https://github.com/CMU-SAFARI/UPMEM) | UPMEM license | Compiles and runs the DPU kernels. Not included. |
| [PhantomFHE](https://github.com/encryptorion-lab/phantom-fhe), the copy in [NEXUS](https://github.com/zju-abclab/NEXUS) | GPL-3.0 | GPU baseline. Not included. `baselines/gpu/build.sh` compiles it from your checkout, and the resulting program is under GPL-3.0. |
| [Cheddar](https://github.com/scale-snu/cheddar-fhe) | MIT | GPU baseline. Not included. |

The directory `bootstrapping/` also includes the bootstrapping of NEXUS (GPL-3.0) and links [NTL](https://libntl.org) (LGPL-2.1 or later). See [bootstrapping/THIRD_PARTY.md](bootstrapping/THIRD_PARTY.md).
