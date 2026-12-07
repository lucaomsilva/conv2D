#!/usr/bin/env python3
"""MPI / MPI + OpenMP profiler: mpiexec + pin_rank.sh, one perf stat per rank.

Writes one CSV row per run. Counters and energy are per call (divided by reps).
Per-rank lists (rows, compute time, misses) are ';'-joined in one column each.
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
import time

TEMP_LIMIT_C = 60.0
TEMP_MAX_WAIT_S = 60
MPIEXEC = os.environ.get("MPIEXEC", "/usr/lib64/mpich/bin/mpiexec")
PIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pin_rank.sh")

# Same event semantics on P-cores (cpu_core) and E-cores (cpu_atom), as in AP2
EVENTS = {
    "l1_misses": ["mem_load_retired.l1_miss", "mem_load_uops_retired.l1_miss"],
    "l2_misses": ["l2_request.miss"],
    "l3_misses": ["longest_lat_cache.miss"],
    "cycles": ["cycles"],
    "instructions": ["instructions"],
}
PERF_EVENTS = ",".join(e for evs in EVENTS.values() for e in evs)
COUNTERS = list(EVENTS)

HEADER = ["binary_name", "matrix_size", "mode", "mode_name", "execution_time_s",
          "l1_misses", "l2_misses", "l3_misses", "instructions", "cycles", "cpi",
          "mflops", "energy_joules", "power_watts", "mflops_per_watt",
          "start_temp_c", "threads", "schedule", "chunk", "places",
          "ranks", "weighted", "experiment", "comm_max_s", "comm_avg_s",
          "compute_max_s", "compute_min_s", "scatter_time_s", "gather_time_s",
          "rank_rows", "rank_compute_s", "rank_l1_misses", "rank_l2_misses",
          "rank_l3_misses", "row_weights"]


def parse_args():
    p = argparse.ArgumentParser(description="MPI / hybrid 2D convolution profiler")
    p.add_argument("--binary", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--order", required=True, help="CPU order, space separated")
    p.add_argument("--places-name", required=True)
    p.add_argument("--schedule", default="static")
    p.add_argument("--experiment", required=True)
    p.add_argument("--weights", default="", help="ROW_WEIGHTS value")
    p.add_argument("--weights-from", default="",
                   help="CSV of the equal-split run: weights = 1 / median rank compute time")
    p.add_argument("--output-csv", required=True)
    p.add_argument("--runs", type=int, default=10)
    return p.parse_args()


def weights_from_csv(path, ranks):
    """1 / median compute time of every rank, scaled so the fastest rank = 1."""
    per_rank = [[] for _ in range(ranks)]
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            vals = [float(v) for v in r["rank_compute_s"].split(";") if v]
            if len(vals) == ranks:
                for i, v in enumerate(vals):
                    per_rank[i].append(v)
    if not all(per_rank):
        sys.exit(f"Error: no per-rank compute times for {ranks} ranks in {path}")
    w = [1.0 / st.median(v) for v in per_rank]
    return ",".join(f"{x / max(w):.4f}" for x in w)


def find_pkg_temp_path():
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        with open(os.path.join(zone, "type")) as f:
            if f.read().strip() == "x86_pkg_temp":
                return os.path.join(zone, "temp")
    return None


def read_temp_c(path):
    with open(path) as f:
        return int(f.read().strip()) / 1000.0


def wait_for_cooldown(path):
    """Waits until the CPU package is at or below TEMP_LIMIT_C (max TEMP_MAX_WAIT_S)."""
    if path is None:
        return 0.0
    start = time.monotonic()
    temp = read_temp_c(path)
    while temp > TEMP_LIMIT_C and time.monotonic() - start < TEMP_MAX_WAIT_S:
        time.sleep(1)
        temp = read_temp_c(path)
    if temp > TEMP_LIMIT_C:
        print(f"    Warning: {temp:.1f} C after {TEMP_MAX_WAIT_S} s, running anyway")
    return temp


def parse_json(stdout_text):
    for line in stdout_text.splitlines():
        if line.startswith("JSON_METRICS:"):
            try:
                return json.loads(line[len("JSON_METRICS:"):])
            except json.JSONDecodeError:
                break
    return {}


def parse_perf_file(path):
    """perf stat -x, output -> {counter: value}; cpu_core + cpu_atom summed."""
    out = {c: 0 for c in COUNTERS}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            fields = line.strip().split(",")
            if len(fields) < 3 or not fields[0].isdigit():
                continue  # comment, empty or <not counted>
            event = fields[2]
            for c, names in EVENTS.items():
                if any(f"/{n}/" in event or event.startswith(n) for n in names):
                    out[c] += int(fields[0])
                    break
    return out


def run_once(args, weights, temp_path):
    start_temp_c = wait_for_cooldown(temp_path)
    with tempfile.TemporaryDirectory() as d:
        for r in range(args.ranks):
            os.mkfifo(os.path.join(d, f"ctl.{r}"))
            os.mkfifo(os.path.join(d, f"ack.{r}"))
        env = {k: v for k, v in os.environ.items()
               if k not in ("PERF_CTL_FIFO", "PERF_ACK_FIFO", "ROW_WEIGHTS")}
        env.update(PERF_FIFO_DIR=d, PERF_EVENTS=PERF_EVENTS, OMP_SCHEDULE=args.schedule)
        if weights:
            env["ROW_WEIGHTS"] = weights
        cmd = [MPIEXEC, "-n", str(args.ranks), PIN, str(args.threads),
               *args.order.split(), "--", args.binary, str(args.size), str(args.threads)]
        # mpiexec forwards stdin to rank 0: keep it closed
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=env)
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            sys.exit(f"Error: mpiexec exited with {proc.returncode}")
        ranks = [parse_perf_file(os.path.join(d, f"perf.{r}")) for r in range(args.ranks)]
    return parse_json(proc.stdout), ranks, start_temp_c


def build_row(args, j, ranks, start_temp_c, weights):
    n = args.size
    reps = max(int(j.get("reps", 1)), 1)
    t = j.get("kernel_time_s", 0.0)
    total = {c: sum(r[c] for r in ranks) for c in COUNTERS}
    per_call = {c: round(total[c] / reps) for c in COUNTERS}
    cpi = per_call["cycles"] / per_call["instructions"] if per_call["instructions"] else 0.0
    mflops = (n - 2) ** 2 * 17.0 / 1e6 / t if t > 0 else 0.0
    loop_j = j.get("energy_j", -1.0)
    energy = loop_j / reps if loop_j > 0 else 0.0
    power = loop_j / j["total_time_s"] if loop_j > 0 and j.get("total_time_s") else 0.0
    sched, _, chunk = args.schedule.partition(",")
    join = lambda xs, fmt: ";".join(format(x, fmt) for x in xs)
    return {
        "binary_name": os.path.basename(args.binary), "matrix_size": n,
        "mode": 0, "mode_name": j.get("mode", ""),
        "execution_time_s": f"{t:.9f}",
        **{c: per_call[c] for c in COUNTERS},
        "cpi": f"{cpi:.4f}", "mflops": f"{mflops:.4f}",
        "energy_joules": f"{energy:.9f}", "power_watts": f"{power:.4f}",
        "mflops_per_watt": f"{mflops / power:.4f}" if power > 0 else "0.0000",
        "start_temp_c": f"{start_temp_c:.1f}",
        "threads": j.get("threads", args.threads), "schedule": sched, "chunk": chunk,
        "places": args.places_name, "ranks": j.get("ranks", args.ranks),
        "weighted": j.get("weighted", 0), "experiment": args.experiment,
        **{k: f"{j.get(k, 0.0):.9f}" for k in ("comm_max_s", "comm_avg_s", "compute_max_s",
                                                 "compute_min_s", "scatter_time_s",
                                                 "gather_time_s")},
        "rank_rows": join(j.get("rank_rows", []), "d"),
        "rank_compute_s": join(j.get("rank_compute_s", []), ".9f"),
        **{f"rank_{c}": join((round(r[c] / reps) for r in ranks), "d")
           for c in ("l1_misses", "l2_misses", "l3_misses")},
        "row_weights": weights.replace(",", ";"),
    }


def main():
    args = parse_args()
    if not os.access(args.binary, os.X_OK):
        sys.exit(f"Error: binary '{args.binary}' not found or not executable")
    weights = weights_from_csv(args.weights_from, args.ranks) if args.weights_from else args.weights
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    new = not os.path.exists(args.output_csv) or os.path.getsize(args.output_csv) == 0
    temp_path = find_pkg_temp_path()

    print(f"=== {os.path.basename(args.binary)} | N={args.size} | {args.ranks}x{args.threads} | "
          f"places={args.places_name} | sched={args.schedule} | weights={weights or 'equal'} ===")
    with open(args.output_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        if new:
            w.writeheader()
        for i in range(args.runs):
            j, ranks, temp = run_once(args, weights, temp_path)
            row = build_row(args, j, ranks, temp, weights)
            w.writerow(row)
            f.flush()
            print(f"    Run {i + 1}/{args.runs}: Time={float(row['execution_time_s']) * 1e3:.4f} ms"
                  f" | comm={float(row['comm_max_s']) * 1e3:.4f} ms | MFLOPS={float(row['mflops']):.0f}"
                  f" | E={float(row['energy_joules']) * 1e3:.3f} mJ | P={float(row['power_watts']):.1f} W"
                  f" | L3={row['l3_misses']} | Start={temp:.1f}C")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
