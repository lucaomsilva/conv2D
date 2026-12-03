#!/usr/bin/env python3
"""Make AP3 graphs in docs/report/ap3/figures/ (needs matplotlib). Labels in Portuguese.

Use: python3 scripts/analysis/ap3_plots.py
"""
import glob
import os
import sys

from ap3_compare import HYBRID, OMP_THREADS, WEAK, hyb, mpi, omp, pick, t_of
from common import FIGURES_AP3, SIZES, load_ap2, load_ap3

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is not installed. Run: make install/analysis-tools")

CORES = list(range(1, 17))
XLABEL = "Núcleos usados\n(OpenMP: threads · MPI: processos · híbrido: processos × threads)"
REGIONS = [(0.5, 4.5, "P-cores"), (4.5, 8.5, "+ 2º thread HT"), (8.5, 16.5, "+ E-cores")]
STYLE = {"omp": ("OpenMP (AP2)", "tab:blue", "o"),
         "mpi": ("MPI puro (melhor divisão)", "tab:red", "s"),
         "hyb": ("MPI + OpenMP (melhor P×T)", "tab:green", "D")}


def shade(ax):
    for i, (a, b, txt) in enumerate(REGIONS):
        ax.axvspan(a, b, color="0.9" if i % 2 == 0 else "0.97", zorder=0)
        ax.text((a + b) / 2, 0.98, txt, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color="0.35")
    ax.set_xlim(0.5, 16.5)
    ax.set_xticks(CORES)
    ax.set_xlabel(XLABEL, fontsize=9)


def save(fig, name):
    os.makedirs(FIGURES_AP3, exist_ok=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIGURES_AP3, name), dpi=130)
    plt.close(fig)


def fastest(rows):
    rows = [r for r in rows if r]
    return min(rows, key=t_of) if rows else None


def series(d, n):
    """Approach -> [(cores, row)]: OpenMP, best MPI split, best hybrid P x T per core count."""
    hcores = sorted({p * t for p, t in HYBRID})
    out = {
        "omp": [(t, omp(d, n, t)) for t in OMP_THREADS],
        "mpi": [(p, fastest([mpi(d, n, p, 0), mpi(d, n, p, 1)])) for p in CORES],
        "hyb": [(c, fastest([hyb(d, n, p, t, w) for p, t in HYBRID if p * t == c for w in (0, 1)]))
                for c in hcores],
    }
    return {k: [(c, r) for c, r in v if r] for k, v in out.items()}


def simd_t(d, n):
    return t_of(pick(d, n, "simd_aligned"))


def plot_lines(d, rows_of_panels, fname, title):
    """rows_of_panels: [(value(d, n, r), ylabel, log, ref)] -> one row of 3 panels (N) each."""
    nrows = len(rows_of_panels)
    fig, axes = plt.subplots(nrows, 3, figsize=(16, 6.4 * nrows), squeeze=False)
    for i, (value, ylabel, log, ref) in enumerate(rows_of_panels):
        for ax, n in zip(axes[i], SIZES):
            for k, pts in series(d, n).items():
                lab, color, mk = STYLE[k]
                ax.plot([c for c, _ in pts], [value(d, n, r) for _, r in pts],
                        color=color, marker=mk, ms=5, label=lab)
            if ref == "ideal":
                ax.plot(CORES, CORES if value is speedup else [1] * 16, "k:", lw=1, label="ideal")
            elif ref == "simd":
                ax.axhline(value(d, n, pick(d, n, "simd_aligned")), color="0.3", ls="--", lw=1,
                           label="SIMD AP1 (1 núcleo)")
            shade(ax)
            if log:
                ax.set_yscale("log")
            ax.set_title(f"N = {n}")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[i][0].legend(fontsize=8)
    fig.suptitle(title)
    save(fig, fname)


def speedup(d, n, r):
    return simd_t(d, n) / t_of(r)


def efficiency(d, n, r):
    return speedup(d, n, r) / ((r["ranks"] or 1) * (r["threads"] or 1))


KEY = ("Rótulo: OpenMP = threads / places / schedule · MPI = processos × threads "
       "(pond. = divisão ponderada)")
NAMES = ["Sequencial", "SIMD (AP1)", "OpenMP (AP2)", "MPI puro", "MPI + OpenMP"]
COLORS = ["0.6", "tab:purple", "tab:blue", "tab:red", "tab:green"]


def groups(d, ap2, n):
    """Candidate rows of each approach in NAMES order (OpenMP: all 216 AP2 configs)."""
    g = [[pick(d, n, "baseline_no_o3")], [pick(d, n, "simd_aligned")],
         [r for r in ap2 if r["matrix_size"] == n],
         [mpi(d, n, p, w) for p in CORES for w in (0, 1)],
         [hyb(d, n, p, t, w) for p, t in HYBRID for w in (0, 1)]]
    return [[r for r in x if r] for x in g]


def best_energy(g):
    return max(g, key=lambda r: r["mflops_per_watt_median"])


def config(r):
    """Short label of the configuration behind one bar."""
    b = r["binary_name"]
    if b in ("baseline_no_o3", "simd_aligned"):
        return "1 núcleo"
    if b == "parallel_omp":
        return f"T={int(r['threads'])}\n{r['places']}\n{r['schedule'].replace('dynamic', 'dyn')}"
    w = "\npond." if r["weighted"] else ""
    return f"{int(r['ranks'])}×{int(r['threads'])}{w}"


def bars(ax, values, fmt, ylabel, rows=None, fs=6.5):
    """values[i][k]: size i, approach k. Grouped log-scale bars with value (+ config) labels."""
    width = 0.16
    for i, vals in enumerate(values):
        for k, v in enumerate(vals):
            x = i + (k - 2) * width
            ax.bar(x, v, width, color=COLORS[k], label=NAMES[k] if i == 0 else None)
            txt = fmt(v) + (f"\n{config(rows[i][k])}" if rows else "")
            ax.text(x, v, txt, ha="center", va="bottom", fontsize=fs, linespacing=1.1)
    axis_n(ax, ylabel)
    ax.grid(alpha=0.3, axis="y")


def axis_n(ax, ylabel):
    ax.set_yscale("log")
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels([f"N = {n}" for n in SIZES])
    ax.set_ylabel(ylabel)


def ms(v):
    return f"{v:.3f}" if v < 1 else f"{v:.2f}" if v < 10 else f"{v:.1f}"


def mj(v):
    return f"{v:.1f}" if v < 100 else f"{v:.0f}"


def plot_summary(d, ap2):
    """Best of each approach per N: speedup (fastest) and energy (best MFLOPS/W) over sequential."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.6))
    sp, en, rs, re = [], [], [], []
    for n in SIZES:
        g = groups(d, ap2, n)
        base = t_of(g[0][0])
        rs.append([fastest(x) for x in g])
        re.append([best_energy(x) for x in g])
        sp.append([base / t_of(r) for r in rs[-1]])
        en.append([r["energy_joules_median"] * 1e3 for r in re[-1]])
    bars(axes[0], sp, lambda v: f"{v:.0f}x", "Speedup sobre o sequencial", rs)
    bars(axes[1], en, mj, "Energia (mJ, config. com melhor MFLOPS/W)", re)
    for ax in axes:
        ax.set_ylim(top=ax.get_ylim()[1] * 8)
    axes[0].legend(fontsize=8)
    fig.suptitle("Melhor configuração de cada abordagem (mediana de 10 execuções)")
    fig.text(0.5, 0.01, KEY, ha="center", fontsize=9, color="0.3")
    save(fig, "resumo_abordagens.png")


def plot_best(d, ap2, pick_row, value, fmt, ylabel, title, fname):
    rows = [[pick_row(x) for x in groups(d, ap2, n)] for n in SIZES]
    fig, ax = plt.subplots(figsize=(13, 5.8))
    bars(ax, [[value(r) for r in rs] for rs in rows], fmt, ylabel, rows, fs=8.5)
    ax.legend(fontsize=9, ncol=5, loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] * 12)
    ax.set_title(title)
    fig.text(0.5, 0.01, KEY, ha="center", fontsize=9, color="0.3")
    save(fig, fname)


def plot_time(d, ap2):
    plot_best(d, ap2, fastest, lambda r: t_of(r) * 1e3, ms, "Tempo (ms, escala log)",
              "Tempo de 1 convolução: configuração mais rápida de cada abordagem",
              "tempo_abordagens.png")


def plot_energy(d, ap2):
    plot_best(d, ap2, best_energy, lambda r: r["energy_joules_median"] * 1e3, mj,
              "Energia (mJ, escala log)",
              "Energia de 1 convolução: configuração com melhor MFLOPS/W de cada abordagem",
              "energia_abordagens.png")


def plot_split(d):
    """Pure MPI, equal vs weighted split: one figure for time, one for imbalance (3 N each)."""
    styles = [("Divisão igual", "tab:orange", "o"), ("Divisão ponderada", "tab:red", "s")]
    note = ("Igual: todos os processos recebem o mesmo nº de linhas. "
            "Ponderada: nº de linhas proporcional à velocidade medida do núcleo.")
    figs = [("divisao_ponderada_tempo.png", "Tempo (ms)",
             lambda r: t_of(r) * 1e3, "MPI puro: tempo com divisão igual x ponderada"),
            ("divisao_ponderada_desequilibrio.png",
             "Desequilíbrio (cálculo do processo\nmais lento / mais rápido)",
             lambda r: r["compute_max_s_median"] / r["compute_min_s_median"],
             "MPI puro: desequilíbrio de carga com divisão igual x ponderada")]
    for fname, ylabel, value, title in figs:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        for ax, n in zip(axes, SIZES):
            for w, (lab, color, mk) in enumerate(styles):
                rows = [(p, mpi(d, n, p, w)) for p in CORES[1:]]
                rows = [(p, r) for p, r in rows if r]
                ax.plot([p for p, _ in rows], [value(r) for _, r in rows], marker=mk, ms=5,
                        color=color, label=lab)
            if "desequilibrio" in fname:
                ax.axhline(1, color="k", ls=":", lw=1, label="equilíbrio perfeito")
            shade(ax)
            ax.set_xlabel("Processos MPI (1 thread cada)", fontsize=9)
            ax.set_title(f"N = {n}")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=9)
        fig.suptitle(f"{title}\n{note}", fontsize=11)
        save(fig, fname)


def plot_weak(d):
    """Weak scaling: problem grows with the ranks; ideal = same time as 1 rank."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    t1 = t_of(mpi(d, *WEAK[0])) * 1e3
    for i, (n, p) in enumerate(WEAK):
        r = fastest([mpi(d, n, p, 0), mpi(d, n, p, 1)])
        t = t_of(r) * 1e3
        ax.bar(i, t, 0.5, color="tab:red", label="tempo medido" if i == 0 else None)
        ax.text(i, t, f"{t:.2f} ms\n({t / t1:.1f}x o ideal)" if i else f"{t:.2f} ms",
                ha="center", va="bottom", fontsize=9)
    ax.axhline(t1, color="k", ls="--", lw=1.2, label=f"ideal: igual a 1 processo ({t1:.2f} ms)")
    ax.set_xticks(range(len(WEAK)))
    ax.set_xticklabels([f"N = {n} ({n * n // 2**20} M pixels)\n{p} processo{'s' if p > 1 else ''}"
                        for n, p in WEAK])
    ax.set_ylabel("Tempo (ms)")
    ax.set_ylim(0, 4.6)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("Escalabilidade fraca (MPI puro, 1 M pixels por processo)")
    save(fig, "escalabilidade_fraca.png")


def plot_misses(d):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, n in enumerate(SIZES):
        rows = [(p, mpi(d, n, p)) for p in CORES]
        rows = [(p, r) for p, r in rows if r and r["l3_misses_median"]]
        ax.plot([p for p, _ in rows], [r["l3_misses_median"] / p for p, r in rows],
                marker="o", ms=5, color=f"C{i}", label=f"N = {n}")
    shade(ax)
    ax.set_xlabel("Processos MPI (1 thread cada)", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("Misses de L3 por processo")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Misses de L3 por processo (MPI puro, divisão igual)")
    save(fig, "misses_l3_por_processo.png")


def main():
    d = load_ap3()
    for old in glob.glob(os.path.join(FIGURES_AP3, "*.png")):
        os.remove(old)  # generated folder: drop figures that were renamed
    ap2 = [r for r in load_ap2() if r["binary_name"] == "parallel_omp"]
    plot_summary(d, ap2)
    plot_time(d, ap2)
    plot_energy(d, ap2)
    plot_lines(d, [(lambda d, n, r: t_of(r) * 1e3, "Tempo (ms, escala log)", True, "simd")],
               "forte_tempo.png", "Escalabilidade forte (N fixo): tempo")
    plot_lines(d, [(speedup, "Speedup sobre SIMD AP1 (1 núcleo)", False, "ideal")],
               "forte_speedup.png", "Escalabilidade forte (N fixo): speedup")
    plot_lines(d, [(efficiency, "Eficiência paralela (speedup / núcleos)", False, None)],
               "forte_eficiencia.png", "Escalabilidade forte (N fixo): eficiência paralela")
    plot_lines(d, [(lambda d, n, r: r["mflops_per_watt_median"], "MFLOPS/W",
                    False, "simd")],
               "eficiencia_energetica.png", "Eficiência energética (MFLOPS por watt)")
    plot_lines(d, [(lambda d, n, r: r["power_watts_median"], "Potência média do pacote (W)",
                    False, "simd")],
               "potencia.png", "Potência média do pacote (RAPL)")
    for lvl in ("l1", "l2", "l3"):
        plot_lines(d, [(lambda d, n, r, c=f"{lvl}_misses_median": r[c],
                        f"Misses de L{lvl[1]} (escala log)", True, "simd")],
                   f"cache_{lvl}.png",
                   f"Cache misses de L{lvl[1]} em 1 convolução (soma de todos os núcleos)")
    plot_split(d)
    plot_weak(d)
    plot_misses(d)
    print(f"Wrote figures to {FIGURES_AP3}")


if __name__ == "__main__":
    main()
