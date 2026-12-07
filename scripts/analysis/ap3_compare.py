#!/usr/bin/env python3
"""Make docs/report/ap3/resume.md: AP3 tables (data only, no deep analysis).

Use: python3 scripts/analysis/ap3_compare.py
Run scripts/compile_data.py first.
"""
import os

from common import REPORT_AP3, SIZES, load_ap3

OMP_THREADS = [1, 2, 4, 8, 16]
HYBRID = [(1, 4), (2, 2), (1, 8), (2, 4), (4, 2), (1, 16), (2, 8), (4, 4), (8, 2)]
FULL = [(16, 1), (8, 2), (4, 4), (2, 8), (1, 16)]
WEAK = [(1024, 1), (2048, 4), (4096, 16)]  # same pixels per rank (1024^2)
P_CORE_RANKS = 8  # 1 thread per rank: ranks 0-7 on P-cores (+HT), 8-15 on E-cores


def pick(d, n, binary, ranks=None, threads=None, weighted=None):
    for r in d:
        if (r["binary_name"] == binary and r["matrix_size"] == n
                and (ranks is None or r["ranks"] == ranks)
                and (threads is None or r["threads"] == threads)
                and (weighted is None or (r["weighted"] or 0) == weighted)):
            return r
    return None


def omp(d, n, t):
    return pick(d, n, "parallel_omp", threads=t)


def mpi(d, n, p, w=0):
    return pick(d, n, "mpi_pure", p, 1, w)


def hyb(d, n, p, t, w=0):
    return pick(d, n, "hybrid_mpi_omp", p, t, w)


def full(d, n, p, t):
    return pick(d, n, "mpi_pure_full" if t == 1 else "hybrid_mpi_omp_full", p, t)


def cores(r):
    return int((r["ranks"] or 1) * (r["threads"] or 1))


def t_of(r):
    return r["execution_time_s_median"] if r else None


def name(r):
    b = r["binary_name"]
    if b in ("baseline_no_o3", "simd_aligned"):
        return {"baseline_no_o3": "Sequential (baseline -O0)", "simd_aligned": "simd_aligned (AP1)"}[b]
    if b == "parallel_omp":
        return f"OpenMP (AP2) T={int(r['threads'])}"
    kind = {"mpi_pure": "MPI", "hybrid_mpi_omp": "MPI+OpenMP",
            "mpi_pure_full": "MPI full", "hybrid_mpi_omp_full": "MPI+OpenMP full"}[b]
    w = " weighted" if r["weighted"] else ""
    return f"{kind} {int(r['ranks'])}x{int(r['threads'])}{w}"


def metrics(d, n, r):
    """Derived metrics of one row (speedups vs the references of the same session)."""
    base, simd = pick(d, n, "baseline_no_o3"), pick(d, n, "simd_aligned")
    t = t_of(r)
    c = cores(r)
    o = omp(d, n, c)
    comm = r.get("comm_max_s_median")
    cmax, cmin = r.get("compute_max_s_median"), r.get("compute_min_s_median")
    return {
        "t_ms": t * 1e3,
        "s_seq": t_of(base) / t if base else None,
        "s_simd": t_of(simd) / t if simd else None,
        "eff": t_of(simd) / t / c if simd else None,
        "s_omp": t_of(o) / t if o else None,
        "comm": 100 * comm / t if comm is not None else None,
        "imb": cmax / cmin if cmax and cmin else None,
        "w": r["power_watts_median"],
        "mj": r["energy_joules_median"] * 1e3,
        "mfw": r["mflops_per_watt_median"],
        "l3_proc": r["l3_misses_median"] / (r["ranks"] or 1) if r["l3_misses_median"] else None,
    }


def f(v, fmt):
    return format(v, fmt) if v is not None else "-"


COLS = ("| Version | Cores | Time (ms) | S seq | S AP1 | Eff | S OMP | Comm % | Imb | "
        "Power (W) | Energy (mJ) | MFLOPS/W |")
SEP = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"


def line(d, n, r, label=None):
    m = metrics(d, n, r)
    return (f"| {label or name(r)} | {cores(r)} | {f(m['t_ms'], '.4f')} | {f(m['s_seq'], '.1f')} | "
            f"{f(m['s_simd'], '.2f')} | {f(m['eff'], '.2f')} | {f(m['s_omp'], '.2f')} | "
            f"{f(m['comm'], '.0f')} | {f(m['imb'], '.2f')} | {f(m['w'], '.1f')} | "
            f"{f(m['mj'], '.3f')} | {f(m['mfw'], '.0f')} |")


def table(d, n, rows):
    rows = [r for r in rows if r]
    return "\n".join([COLS, SEP] + [line(d, n, r) for r in rows]) + "\n" if rows else "No data.\n"


def best_table(d, n):
    out = [COLS, SEP]
    for b in ("baseline_no_o3", "simd_aligned"):
        r = pick(d, n, b)
        if r:
            out.append(line(d, n, r))
    groups = [("OpenMP", [omp(d, n, t) for t in OMP_THREADS]),
              ("MPI", [mpi(d, n, p, w) for p in range(1, 17) for w in (0, 1)]),
              ("MPI+OpenMP", [hyb(d, n, p, t, w) for p, t in HYBRID for w in (0, 1)]),
              ("Full mode", [full(d, n, p, t) for p, t in FULL])]
    for g, rows in groups:
        rows = [r for r in rows if r]
        if not rows:
            continue
        fast = min(rows, key=t_of)
        eff = max(rows, key=lambda r: r["mflops_per_watt_median"] or 0)
        out.append(line(d, n, fast, f"{g} fastest: {name(fast)}"))
        out.append(line(d, n, eff, f"{g} best MFLOPS/W: {name(eff)}"))
    return "\n".join(out) + "\n"


def split_table(d, n):
    """Pure MPI, equal vs weighted split per rank count."""
    out = ["| P | Time eq (ms) | Time w (ms) | Gain w | Comm % eq | Comm % w | Imb eq | Imb w | "
           "Energy eq (mJ) | Energy w (mJ) | MFLOPS/W eq | MFLOPS/W w | L3 miss / proc |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in range(1, 17):
        e, w = mpi(d, n, p), mpi(d, n, p, 1)
        if not e:
            continue
        me = metrics(d, n, e)
        mw = metrics(d, n, w) if w else {}
        gain = t_of(e) / t_of(w) if w else None
        out.append(f"| {p} | {f(me['t_ms'], '.4f')} | {f(mw.get('t_ms'), '.4f')} | {f(gain, '.2f')} | "
                   f"{f(me['comm'], '.0f')} | {f(mw.get('comm'), '.0f')} | {f(me['imb'], '.2f')} | "
                   f"{f(mw.get('imb'), '.2f')} | {f(me['mj'], '.3f')} | {f(mw.get('mj'), '.3f')} | "
                   f"{f(me['mfw'], '.0f')} | {f(mw.get('mfw'), '.0f')} | {f(me['l3_proc'], '.3g')} |")
    return "\n".join(out) + "\n"


def combos_table(d, n):
    """16 cores split as P x T: equal and weighted, relative to OpenMP T=16."""
    o = omp(d, n, 16)
    out = ["| P x T | Time eq (ms) | Time w (ms) | S OMP16 eq | S OMP16 w | Energy eq (mJ) | "
           "Energy w (mJ) | MFLOPS/W eq | MFLOPS/W w |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if o:
        out.append(f"| OpenMP T=16 | {t_of(o) * 1e3:.4f} | - | 1.00 | - | "
                   f"{o['energy_joules_median'] * 1e3:.3f} | - | {o['mflops_per_watt_median']:.0f} | - |")
    for p, t in FULL[::-1]:
        get = (lambda w: mpi(d, n, p, w)) if t == 1 else (lambda w: hyb(d, n, p, t, w))
        e, w = get(0), get(1)
        if not e:
            continue
        s = lambda r: t_of(o) / t_of(r) if r and o else None
        mj = lambda r: r["energy_joules_median"] * 1e3 if r else None
        mfw = lambda r: r["mflops_per_watt_median"] if r else None
        out.append(f"| {p}x{t} | {t_of(e) * 1e3:.4f} | {f(w and t_of(w) * 1e3, '.4f')} | "
                   f"{f(s(e), '.2f')} | {f(s(w), '.2f')} | {f(mj(e), '.3f')} | {f(mj(w), '.3f')} | "
                   f"{f(mfw(e), '.0f')} | {f(mfw(w), '.0f')} |")
    return "\n".join(out) + "\n"


def halo_full_table(d, n):
    """Same 16-core split, halo mode vs full mode (Scatterv + Gatherv every step)."""
    out = ["| P x T | Time halo (ms) | Time full (ms) | Time x | Energy halo (mJ) | "
           "Energy full (mJ) | Energy x | Comm % full |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p, t in FULL:
        h = mpi(d, n, p) if t == 1 else hyb(d, n, p, t)
        u = full(d, n, p, t)
        if not h or not u:
            continue
        eh, eu = h["energy_joules_median"], u["energy_joules_median"]
        out.append(f"| {p}x{t} | {t_of(h) * 1e3:.4f} | {t_of(u) * 1e3:.4f} | "
                   f"{t_of(u) / t_of(h):.1f} | {eh * 1e3:.3f} | {eu * 1e3:.3f} | {eu / eh:.1f} | "
                   f"{100 * u['comm_max_s_median'] / t_of(u):.0f} |")
    return "\n".join(out) + "\n"


def weak_table(d):
    out = ["| N | P (MPI) | Pixels / rank | Time eq (ms) | Weak eff eq | Time w (ms) | Weak eff w | "
           "Energy eq (mJ) |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    t1 = t_of(mpi(d, *WEAK[0]))
    for n, p in WEAK:
        e, w = mpi(d, n, p), mpi(d, n, p, 1)
        if not e:
            continue
        out.append(f"| {n} | {p} | {n * n // p} | {t_of(e) * 1e3:.4f} | {f(t1 / t_of(e), '.3f')} | "
                   f"{f(t_of(w) and t_of(w) * 1e3, '.4f')} | {f(w and t1 / t_of(w), '.3f')} | "
                   f"{e['energy_joules_median'] * 1e3:.3f} |")
    return "\n".join(out) + "\n"


def rank_misses_table(d):
    """L3 misses per process at 16x1: P-core (+HT) ranks vs E-core ranks."""
    out = ["| N | Split | L3 / proc P-core ranks | L3 / proc E-core ranks | Rows P-core rank | "
           "Rows E-core rank | Compute P (ms) | Compute E (ms) |",
           "|---:|---|---:|---:|---:|---:|---:|---:|"]
    avg = lambda xs: sum(xs) / len(xs) if xs else None
    for n in SIZES:
        for w in (0, 1):
            r = mpi(d, n, 16, w)
            if not r or not r["rank_l3_misses_median"]:
                continue
            l3 = [float(x) for x in r["rank_l3_misses_median"].split(";")]
            rows = [float(x) for x in r["rank_rows_median"].split(";")]
            comp = [float(x) for x in r["rank_compute_s_median"].split(";")]
            k = P_CORE_RANKS
            out.append(f"| {n} | {'weighted' if w else 'equal'} | {avg(l3[:k]):.3g} | {avg(l3[k:]):.3g} | "
                       f"{avg(rows[:k]):.0f} | {avg(rows[k:]):.0f} | {avg(comp[:k]) * 1e3:.4f} | "
                       f"{avg(comp[k:]) * 1e3:.4f} |")
    return "\n".join(out) + "\n"


def main():
    d = load_ap3()
    out = ["# AP3 result summary\n",
           "Data only. Values are the median of 10 runs, all measured in one session "
           "(`hybrid/scripts/hybrid_mpi.sh`).",
           "S seq = time(baseline_no_o3 row) / time. S AP1 = time(simd_aligned) / time. "
           "Eff = S AP1 / cores. S OMP = time(OpenMP AP2, same core count) / time.",
           "Comm % = slowest rank communication time / time (includes the wait caused by load "
           "imbalance). Imb = slowest / fastest rank compute time.",
           "Halo mode (default): every step = halo exchange + convolution (iterative blur). "
           "Full mode: every step = Scatterv + halo + convolution + Gatherv.",
           "Placement p-ht-e: P-cores (CPU 2,4,6,0), HT siblings (3,5,7,1), E-cores (8-15). "
           "Weighted: rows per rank = 1 / median compute time of the equal run.",
           "Energy = RAPL package per call. Misses are per call, sum of all processes.",
           "Source: `docs/data/compiled/summary.csv`. Generated by "
           "`scripts/analysis/ap3_compare.py`.\n"]
    for n in SIZES:
        out += [f"## N = {n}\n",
                "### Best of each approach\n", best_table(d, n),
                "### OpenMP (AP2, p-ht-e, static)\n", table(d, n, [omp(d, n, t) for t in OMP_THREADS]),
                "### Pure MPI: equal vs weighted split\n", split_table(d, n),
                "### MPI + OpenMP (P x T)\n",
                table(d, n, [hyb(d, n, p, t, w) for p, t in HYBRID for w in (0, 1)]),
                "### 16 cores: P x T split\n", combos_table(d, n),
                "### 16 cores: halo mode vs full mode\n", halo_full_table(d, n),
                "### Full mode (16 cores)\n", table(d, n, [full(d, n, p, t) for p, t in FULL])]
    out += ["## Weak scaling (pure MPI, 1024^2 pixels per rank)\n", weak_table(d),
            "## Misses per process (pure MPI 16x1)\n", rank_misses_table(d)]
    os.makedirs(REPORT_AP3, exist_ok=True)
    path = os.path.join(REPORT_AP3, "resume.md")
    with open(path, "w") as fh:
        fh.write("\n".join(out))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
