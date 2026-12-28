# Third-party software

| Software | License | How we use it |
|---|---|---|
| [Microsoft SEAL 4.1.2](https://github.com/microsoft/SEAL) | MIT | Included and modified in `SEAL/`. `SEAL/LICENSE` and `SEAL/NOTICE` apply. |
| [UPMEM SDK 2023.1.0](https://github.com/CMU-SAFARI/UPMEM) | UPMEM license | Compiles and runs the DPU kernels. Not included. |
| [NEXUS](https://github.com/zju-abclab/NEXUS) | GPL-3.0 | Its bootstrapping is in `nexus/bootstrapping/`, and its extensions of SEAL are in `SEAL/`. Their comments name the authors, J.-W. Lee and E.-S. Lee. |
| [NTL 11.5.1](https://libntl.org) | LGPL-2.1 or later | Linked by the bootstrapping. Not included. |

The files of SEAL that contain extensions of NEXUS are `ckks.{h,cpp}`, `encryptionparams.h`, `evaluator.{h,cpp}`, `keygenerator.cpp`, `util/galois.h`, `util/hestdparms.h`, and `util/rlwe.{h,cpp}` in `SEAL/native/src/seal/`. We added the extensions to SEAL 4.1.2 in 2026.
