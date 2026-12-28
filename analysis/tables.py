"""Prints Tables 1, 4, and 5 of the paper from the raw measurements. Usage: python3 analysis/tables.py"""
import collections
import csv
import glob
import io
import statistics

import data

MIB, GIB = 2 ** 20, 2 ** 30


def show(title, head, body):
    width = [max(len(str(r[i])) for r in [head] + body) for i in range(len(head))]
    print(f"\n{title}")
    for r in [head] + body:
        print("  " + "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, width))))


def ms(x, digits=1):
    return "--" if x is None else f"{x + 1e-9:,.{digits}f}"        # 0.045 rounds to 0.05


def split(v):
    return [f"{100 * v[k] / v['total']:.0f}%" for k in ("dpu", "xfer", "host")]


# Table 1
def cpu_counters(w):
    # HAdd and CMul have one file per group of events
    ev, files = {}, sorted(glob.glob(data.path("cpu", "counters", f"{w}_25*.perf")))
    for line in (line for f in files for line in open(f)):
        f = line.strip().split(",")
        if len(f) > 3 and f[0][:1].isdigit():
            ev[f[2]] = float(f[0])
    r = data.rows(files[0].replace(".perf", ".csv"))[0]
    latency, runs = float(r[4]) / 1e3, int(r[7]) if r[0] == "tab2" else 3
    refills = ("ls_refills_from_sys.ls_mabresp_lcl_dram", "ls_refills_from_sys.ls_mabresp_rmt_dram",
               "ls_hw_pf_dc_fill.ls_mabresp_lcl_dram", "ls_hw_pf_dc_fill.ls_mabresp_rmt_dram", "l2_pf_miss_l2_l3")
    dram = 64 * sum(ev[e] for e in refills) / runs  # bytes
    return [f"{ev['instructions'] / ev['cycles']:.2f}", f"{dram / GIB:.2f}", f"{dram / 1e9 / latency:.1f}"]


def gpu_counters(name):
    text = open(data.path("gpu", "ncu", name)).read()
    launches = collections.defaultdict(dict)
    for r in csv.DictReader(io.StringIO(text[text.index('"ID"'):])):
        launches[r["ID"], r["Kernel Name"]][r["Metric Name"]] = (r["Metric Unit"], float(r["Metric Value"].replace(",", "")))
    scale = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1}
    time = l2 = dram = hits = 0.0
    for m in launches.values():
        get = lambda k: scale[m[k][0]] * m[k][1]
        time += get("gpu__time_duration.sum")
        dram += get("dram__bytes_read.sum") + get("dram__bytes_write.sum")
        l2 += get("lts__t_bytes.sum")
        hits += get("lts__t_bytes.sum") * m["lts__t_sector_hit_rate.pct"][1]
    return [f"{dram / GIB:.2f}", f"{hits / l2:.0f}", f"{dram / 1e9 / time:,.0f}"]


def table1():
    ops = [("HAdd", "prim_hadd"), ("CMul", "prim_cmul"), ("Relinearization", "prim_relin"), ("HRot", "prim_rotate"),
           ("HMult", "prim_hmult"), ("PolyEval", "evalmod")]
    cpu = {"prim_hadd": "hadd", "prim_cmul": "cmul"}
    body = [[n] + cpu_counters(cpu.get(w, w)) + gpu_counters(f"phantom_{w}_25.csv") + gpu_counters(f"cheddar_{w}_lv24.csv") for n, w in ops]
    show("Table 1: cache behavior of the CPU (SEAL), Phantom (Ph.), and Cheddar (Ch.) at 25 limbs. GB is 2^30 bytes, GB/s is 10^9 bytes/s.",
         ["Operation", "CPU IPC", "CPU GB", "CPU GB/s", "Ph. GB", "Ph. L2 %", "Ph. GB/s", "Ch. GB", "Ch. L2 %", "Ch. GB/s"], body)


# Tables 4 and 5
def table4():
    t5 = data.table5_pim()
    seal_op = data.operations("cpu", "operations_25_r*.csv")
    ph_op, ch_op = data.operations("gpu", "phantom_operations_25.csv"), data.operations("gpu", "cheddar_operations_lv24.csv")
    ch = data.gpu("cheddar_lv24.csv")
    traffic = lambda op, f="mram_all.csv": data.timing(f"table4/{f}", op)[0]["mram"] / MIB
    own = lambda files, op: data.median_run(data.timing(f"table4/{files}", op))
    body = []
    for name, pim, mram, c, p, k in (
            ("NTT", own("ntt_p*.csv", "ntt"), traffic("ntt"), seal_op["ntt"], ph_op["ntt"], ch_op["ntt"]),
            ("INTT", own("ntt_p*.csv", "intt"), traffic("intt"), seal_op["intt"], ph_op["intt"], ch_op["intt"]),
            ("HAdd", t5["prim_hadd"], traffic("hadd"), seal_op["hadd"], ph_op["hadd"], ch["prim_hadd"]),
            ("PMul", t5["prim_pmul"], traffic("pmul"), seal_op["pmul"], ph_op["pmul"], ch_op["pmul"]),
            ("CMul", t5["prim_cmul"], traffic("cmul"), seal_op["cmul"], ph_op["cmul"], ch["prim_cmul"]),
            ("Automorphism", own("automorph_p*.csv", "automorph"), traffic("automorph", "mram_automorph.csv"),
             seal_op["automorph"], ph_op["automorph"], ch_op["automorph"]),
            ("BConv", own("bconv_p*.csv", "bconv_KL"), traffic("bconv_KL"), seal_op["bconv"], ph_op["bconv"], None)):
        body.append([name, ms(pim["total"])] + split(pim) + [ms(mram), ms(c), ms(p, 2), ms(k, 2)])
    show("Table 4: arithmetic operations at N = 2^16 and 25 limbs (ms)",
         ["Operation", "PIM", "DPU", "CPU-DPU", "CPU rearr.", "MRAM MB", "CPU", "Phantom", "Cheddar"], body)


def table5():
    pim, seal = data.table5_pim(), data.cpu(25)
    ph, ch = data.gpu("phantom_25.csv"), data.gpu("cheddar_lv24.csv")
    ph["bconv"], ch["bconv"] = data.gpu("phantom_bconv_25.csv")["bconv"], data.gpu("cheddar_bconv_lv24.csv")["bconv"]
    ph["evalmod"] = data.gpu("phantom_evalmod59_25.csv")["evalmod"]
    ph["conv32"], ch["conv32"] = data.gpu_conv("phantom_nexus"), data.gpu_conv("cheddar")
    body = [[n, ms(pim[w]["total"])] + split(pim[w]) + [ms(seal[w]), ms(ph[w], 2), ms(ch[w], 2)]
            for n, w in (("BasisExt", "bconv"), ("Relinearization", "prim_relin"), ("HRot", "prim_rotate"),
                         ("HMult", "prim_hmult"), ("MatVec 32x32", "conv32"), ("PolyEval", "evalmod"))]
    show("Table 5: algorithmic subroutines at N = 2^16 and 25 limbs (ms)",
         ["Operation", "PIM", "DPU", "CPU-DPU", "CPU rearr.", "CPU", "Phantom", "Cheddar"], body)


def text():
    print("\nIn-text numbers")
    for op in ("pmul", "relin"):
        t = {int(r[3]): float(r[5]) for r in data.rows(data.path("cpu", "throughput", f"thru_25_{op}.csv"), "row")}
        print(f"  Section III: throughput of {op} on 32 cores is {t[32] / t[1]:.1f}x that of one core")
    c, p, ks = data.lola()
    print(f"  Section VI: LoLA-x^2 takes {p:.0f} s on PIM and {c:.1f} s on the CPU, key switching is {100 * ks / p:.0f}%")
    c, p, ks, boot, boot_ks = data.lenet()
    print(f"  Section VI: LeNet-ReLU takes {p:.0f} s on PIM and {c:.1f} s on the CPU, key switching is {100 * ks / p:.0f}%, "
          f"bootstrapping is {boot:.0f} s, of which {boot_ks:.0f} s is key switching")
    b = statistics.median(float(r[2]) for r in data.rows(data.path("pim", "bootstrapping", "bootstrapping.csv"), "boot") if r[1] == "pim")
    print(f"  Section VI: standalone bootstrapping takes {b / 1e3:.0f} s on PIM")


if __name__ == "__main__":
    table1()
    table4()
    table5()
    text()
