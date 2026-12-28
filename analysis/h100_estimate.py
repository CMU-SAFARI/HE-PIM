"""H100 estimate of Cheddar latency from the A100-80GB Nsight Compute profiles.

Per kernel k (Nsight Compute, gpu__time_duration and dram__bytes on the A100):
  t_mem,k  = DRAM bytes / peak A100 HBM bandwidth (1935 GB/s)
  f_mem,k  = min(1, t_mem,k / t_k)       memory-bound fraction
  f_comp,k = 1 - f_mem,k                 compute-bound (and on-chip) fraction
  t_H100   = sum_k t_k * (f_comp,k * P_A100/P_H100 + f_mem,k * BW_A100/BW_H100)
P = SMs x boost clock x 64 INT32 IMAD per SM per clock (CUDA C++ Best Practices
Guide 13.4, Table 5: 64 for CC 8.0 and 9.0), BW = HBM bandwidth (NVIDIA specs).
The estimate scales each workload's measured A100 latency (Table 5) by the
profile-weighted ratio t_H100 / t_A100 of its kernels.
Boost clocks and SM counts are those of NVIDIA's specifications. The H100 SXM5 clock (1980 MHz) follows from its FP32 rate.
Usage: python3 analysis/h100_estimate.py [output.csv]     (default: figures/h100_estimate.csv)"""
import csv
import os
import sys
from collections import defaultdict

import data
import style

NCU = data.path("gpu", "ncu")
OUT = sys.argv[1] if len(sys.argv) > 1 else style.output("h100_estimate.csv")
GPU = {
    'A100-80GB-PCIe': dict(sm=108, mhz=1410, bw=1935e9),
    'H100-PCIe': dict(sm=114, mhz=1755, bw=2000e9),
    'H100-SXM5': dict(sm=132, mhz=1980, bw=3350e9),
}
P = {g: v['sm'] * v['mhz'] * 1e6 * 64 for g, v in GPU.items()}
A = 'A100-80GB-PCIe'


def kernels(path):
    """kernel instances: (name, time_s, dram_bytes)"""
    rows = defaultdict(dict)
    with open(path) as f:
        lines = [l for l in f if l.startswith('"')]
    for r in csv.reader(lines):
        if r[0] == 'ID':
            continue
        key = (r[0], r[4])
        v = float(r[-1].replace(',', ''))
        rows[key][r[-3]] = v
    out = []
    for (i, name), m in rows.items():
        t = m.get('gpu__time_duration.sum', 0) * 1e-9
        b = m.get('dram__bytes_read.sum', 0) + m.get('dram__bytes_write.sum', 0)
        out.append((name, t, b))
    return out


MEASURED, OPERATIONS = data.gpu("cheddar_lv24.csv"), data.operations("gpu", "cheddar_operations_lv24.csv")
# workload: the profile that represents it, and its measured latency on the A100 (ms)
WL = {
    'hmult': ('cheddar_prim_hmult_lv24.csv', MEASURED['prim_hmult']),
    'relin': ('cheddar_prim_relin_lv24.csv', MEASURED['prim_relin']),
    'hrot': ('cheddar_prim_rotate_lv24.csv', MEASURED['prim_rotate']),
    'conv32': ('cheddar_prim_rotate_lv24.csv', data.gpu_conv('cheddar')),  # no Conv profile: its 58 rotations dominate
    'polyeval': ('cheddar_evalmod_lv24.csv', MEASURED['evalmod']),
    'basisext': ('cheddar_prim_relin_lv24.csv', data.gpu('cheddar_bconv_lv24.csv')['bconv']),  # key switching kernels
    'hadd': ('cheddar_prim_hadd_lv24.csv', MEASURED['prim_hadd']),
    'cmul': ('cheddar_prim_cmul_lv24.csv', MEASURED['prim_cmul']),
    'pmul': ('cheddar_prim_pmul_lv24.csv', OPERATIONS['pmul']),
}
rows = []
for w, (f, ms) in WL.items():
    ks = kernels(os.path.join(NCU, f))
    tA = sum(t for _, t, _ in ks)
    fm = sum(t * min(1.0, b / GPU[A]['bw'] / t) for _, t, b in ks if t > 0) / tA
    for g in ('H100-PCIe', 'H100-SXM5'):
        tH = sum(t * ((1 - min(1, b / GPU[A]['bw'] / t)) * P[A] / P[g] + min(1, b / GPU[A]['bw'] / t) * GPU[A]['bw'] / GPU[g]['bw'])
                 for _, t, b in ks if t > 0)
        rows.append(dict(workload=w, gpu=g, profile=f, kernels=len(ks), a100_profile_ms=round(tA * 1e3, 4), f_memory=round(fm, 3),
                         speedup=round(tA / tH, 3), a100_ms=ms, est_ms=round(ms * tH / tA, 4)))
with open(OUT, 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
for r in rows:
    print(r)
