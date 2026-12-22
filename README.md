# 2D Convolution (Stencil) Performance and Energy Efficiency Optimization

This repository contains a 3x3 2D convolution (Gaussian blur stencil) used to evaluate and optimize computational performance and energy efficiency. It has three coursework activities (PPAD - PPGCC):

- **AP1:** isolated and combined impacts of **memory affinity (cache optimization)**, **SIMD vectorization** and **memory tiling (blocking)**, plus a comparison with **OpenCV**.
- **AP2:** **multi-thread parallelization with OpenMP** of the best AP1 version, with performance and energy measured as the thread count increases.
- **AP3:** **distributed-memory parallelization with MPI** (pure MPI and hybrid MPI + OpenMP) of the AP2 version, with the cost of communication in time and energy.

Target CPU: Intel Core i5-12500H (hybrid: 4 P-cores with HT = CPUs 0-7, 8 E-cores = CPUs 8-15; AVX2 + FMA, no AVX-512).

## Project Structure

Each exercise is a self-contained module with its own `Makefile`, `src/`, `tests/`, `scripts/` and `bin/`:

| Module | Activity | Exercise | Language | Binaries |
|---|---|---|---|---|
| `baseline/` | AP1 | 1. Row-major vs column-major, vectorization off | C11 | `baseline_o3`, `baseline_no_o3` |
| `vectorize/` | AP1 | 2. SIMD with pragmas and alignment | C11 | `simd_autovec`, `simd_unaligned`, `simd_aligned` |
| `blocking/` | AP1 | 3. Loop tiling, alone and combined with SIMD | C11 | `blocking_seq`, `blocking_simd` |
| `library/` | AP1 | 4. OpenCV `cv::filter2D` | C++17 | `library_o3` |
| `parallel/` | AP2 | OpenMP threads + SIMD (best AP1 version) | C11 | `parallel_omp` |
| `hybrid/` | AP3 | MPI (1D row decomposition, halo rows) + the AP2 kernel | C11 (MPICH) | `mpi_pure`, `hybrid_mpi_omp`, `mpi_pure_full`, `hybrid_mpi_omp_full` |

Other folders:

| Path | Content |
|---|---|
| `scripts/compile_data.py` | Merges all benchmark CSVs into `docs/data/compiled/` |
| `scripts/analysis/` | Tables and graphs (`compare.py`, `plot_results.py` for AP1; `ap2_compare.py`, `ap2_plots.py` for AP2; `ap3_compare.py`, `ap3_plots.py` for AP3) |
| `docs/report/ap1/`, `docs/report/ap2/`, `docs/report/ap3/` | Report of each activity (`report.md`, `resume.md` tables, figures) |
| `docs/report/ap3/methodology.md` | AP3 measurement method and the limits of the data |
| `docs/project/` | Activity statements (PDF) |

## AP1: Memory Affinity, Vectorization and Tiling

### 1. Memory Affinity (Loop Reorganization) - Baseline
- **Goal:** Understand the impact of memory access patterns.
- **Details:** Baseline 3x3 Gaussian blur in C with two traversal orders:
  - **Row-Major:** Contiguous memory access.
  - **Column-Major:** Non-contiguous memory access.
- **Configuration:** Compiler vectorization disabled (`-fno-tree-vectorize`).
- **Measurements:** Matrix sizes $1024 \times 1024$, $2048 \times 2048$ and $4096 \times 4096$. Metrics: processing time, cache misses (L1, L2, L3), MFLOPS, CPI, average power (W), energy (J) and energy efficiency (MFLOPS/W).

### 2. Isolated Vectorization (SIMD Pragmas)
- **Goal:** Measure the gain of SIMD instructions without loop tiling.
- **Details:** Row-major loop with `#pragma omp simd`, `aligned(...: 32)`, `__restrict__` and `aligned_alloc`.
- **Configuration:** `-O3 -mavx2 -mfma -fopenmp-simd`.

### 3. Memory Tiling (Blocking) - Isolated and Combined
- **Isolated Tiling:** Block sizes $8, 16, 32$ and $64$ on the sequential version.
- **Combined (Tiling + Vectorization):** SIMD pragmas from Exercise 2 inside the tiled loops.

### 4. Comparison with Optimized Libraries
- **Details:** Same convolution with OpenCV `cv::filter2D`, fixed to 1 thread (same condition as the custom kernels).

## AP2: OpenMP Parallelization with Energy Efficiency

- **Goal:** Parallelize the best AP1 version with OpenMP and measure scalability and energy efficiency as the thread count increases.
- **Base version:** `simd_aligned` (AP1 Exercise 2). Tiling is not used because it was not significantly faster.
- **Pragmas:** `#pragma omp parallel for schedule(runtime) firstprivate(k)` on the rows + `#pragma omp simd aligned(input, output: 32)` on the columns. Flags: `-O3 -mavx2 -mfma -fopenmp`.
- **Experiments** (`parallel/scripts/parallel_omp.sh`, N = 1024, 2048, 4096, 10 runs each):

| Experiment | Configuration | Threads |
|---|---|---|
| `reference` | `simd_aligned` and OpenCV, 1 thread on CPU 2 (same session) | 1 |
| `main` | Placement `p-ht-e` (P-cores, then HT siblings, then E-cores), `static` | 1-16 |
| `places` | Placements `ht-p-e`, `p-e-ht`, `none` (no binding), `static` | 1, 2, 4, ..., 16 |
| `schedules` | Schedules `dynamic,1`, `dynamic,16`, `guided`, placement `p-ht-e` | 1, 2, 4, ..., 16 |

- **Metrics:** total time, speedup ($T_1 / T_p$), parallel efficiency ($S / p$), L1/L2/L3 misses (P-cores + E-cores), MFLOPS, average power (W), energy (J) and MFLOPS/W.
- OpenCV `cv::filter2D` does not use more than one core for this filter, so it stays at 1 thread (see `docs/report/ap2/report.md`).

## AP3: MPI and Hybrid MPI + OpenMP

- **Goal:** Parallelize the AP2 version with MPI (pure MPI and MPI + OpenMP). Measure speedup, efficiency, strong and weak scalability, and the cost of communication in time and energy.
- **Base version:** `parallel_omp` (AP2): `omp parallel for schedule(runtime)` on the rows + `omp simd aligned` on the columns.
- **Decomposition:** 1D by rows. `MPI_Cart_create` (1D, not periodic) gives the up/down neighbors. Each rank owns its rows plus 2 halo rows. `MPI_Scatterv` / `MPI_Gatherv` move the rows; the halo exchange uses `MPI_Isend` / `MPI_Irecv` / `MPI_Waitall`.
- **Versions** (one source, `-D` macros):
  - `mpi_pure`: `-fopenmp-simd` (no threads, SIMD kept).
  - `hybrid_mpi_omp`: `-fopenmp` + `MPI_Init_thread(MPI_THREAD_FUNNELED)`.
  - Halo mode (default): each step is halo exchange + convolution + swap (iterative blur).
  - `*_full` (`-DCOMM_FULL`): each step is `Scatterv` + halo + convolution + `Gatherv`. It shows the cost of moving the full image.
- **Placement:** `hybrid/scripts/pin_rank.sh` pins rank r and its threads to the CPUs of the `p-ht-e` order and sets `OMP_PLACES` / `OMP_PROC_BIND`. `OMP_SCHEDULE=static`.
- **Weighted split:** `ROW_WEIGHTS=w0,w1,...` splits the rows in proportion to the speed of each rank (weight = 1 / median compute time in the equal-split run). It helps when ranks run on E-cores or HT siblings.
- **Experiments** (`hybrid/scripts/hybrid_mpi.sh`, N = 1024, 2048, 4096, 10 runs each):

| Experiment | Configuration | P x T |
|---|---|---|
| `reference` | `baseline_no_o3`, `simd_aligned`, `parallel_omp` (same session) | 1; T = 1, 2, 4, 8, 16 |
| `mpi` | `mpi_pure`, equal split | P = 1-16, T = 1 |
| `hybrid` | `hybrid_mpi_omp`, equal split | 1x4, 2x2, 1x8, 2x4, 4x2, 1x16, 2x8, 4x4, 8x2 |
| weighted (`WEIGHTED=1`, default) | `mpi_pure` and `hybrid_mpi_omp`, weighted split, run after each equal split | every `mpi` and `hybrid` config with P >= 2 |
| `full` | `mpi_pure_full`, `hybrid_mpi_omp_full` | 16x1, 8x2, 4x4, 2x8, 1x16 |

- **Metrics:** AP2 metrics plus communication time (`comm_max_s`, `comm_avg_s`), compute time of the slowest and fastest rank, load imbalance, `Scatterv` / `Gatherv` time and per-rank rows and compute time. Every rank runs under its own `perf stat`; the total is the sum. Rank 0 reads RAPL.
- **Main results** (details in `docs/report/ap3/report.md`):
  - N = 1024: pure MPI (13x1, weighted split) is the fastest: 0.047 ms, 354x the sequential, 4.9x `simd_aligned`, 1.58x the best OpenMP.
  - N = 4096: memory is the limit. OpenMP, MPI and hybrid all give about 2x `simd_aligned`. OpenMP with 8 threads uses the least energy.
  - The hybrid version was not the fastest at any N. It used the least energy at N = 2048 (2x4), by a small margin.
  - The weighted split gave up to 1.49x (N = 1024). It does not help when memory is the limit.
  - Full mode costs up to 12.8x the time and 12.1x the energy of halo mode.

## How to Run

### Prerequisites
- Fedora (DNF) with GCC/G++, `make`, `perf`, OpenCV (`opencv-devel`) and Python 3. Install them with:
  ```bash
  make install/tools
  ```
- Python libraries for the analysis (`requirements.txt`: matplotlib), installed in a local `.venv`:
  ```bash
  make install/analysis-tools     # create .venv and pip install -r requirements.txt
  make uninstall/analysis-tools   # remove .venv
  ```
  The benchmark profilers run with `sudo python3` and use only the standard library, so they do not need the `.venv`.
- `sudo` access: the benchmarks read RAPL energy (root only) and AP2 switches the `tuned` power profile.

### Build and Test
```bash
make build          # all modules
make test           # all unit tests
make <module>-build # one module, e.g. make parallel-build
make <module>-test  # one module, e.g. make parallel-test
make hybrid-test    # AP3 tests with mpiexec -n 1..4
```

Binary CLI:

| Module | Command |
|---|---|
| `baseline` | `bin/<binary> <N> <mode>` (0 = row, 1 = col) |
| `vectorize`, `library` | `bin/<binary> <N>` |
| `blocking` | `bin/<binary> <N> <B>` |
| `parallel` | `bin/parallel_omp <N> <threads>` (placement and schedule from `OMP_PLACES`, `OMP_PROC_BIND`, `OMP_SCHEDULE`) |
| `hybrid` | `mpiexec -n <P> [scripts/pin_rank.sh <T> <cpu order> --] bin/<binary> <N> [T]` (optional `ROW_WEIGHTS`; run with stdin closed) |

Each binary prints a `JSON_METRICS:{...}` line with the time per call, repetitions and energy.

### AP1 Benchmarks
```bash
make baseline-run vectorize-run blocking-run library-run
make analysis/ap1   # compile data + docs/report/ap1/resume.md + docs/report/ap1/figures/
```

### AP2 Benchmarks
The AP2 script switches the `tuned` profile to `throughput-performance` (governor, EPP and `platform_profile` = performance) and restores the previous profile at the end, also on Ctrl+C.

```bash
make parallel-build vectorize-build-aligned library-build

# Quick check (~1 min): look for "Power profile : tuned=throughput-performance" and energy > 0
EXPERIMENTS=main SIZES=1024 THREADS="1 16" RUNS=2 make parallel-run

# Full run: 216 configurations x 10 runs (~2 h 25)
make parallel-run

make analysis/ap2   # compile data + docs/report/ap2/resume.md + docs/report/ap2/figures/
```

Environment variables to change the AP2 run: `EXPERIMENTS` (`reference main places schedules`), `SIZES`, `THREADS` (main experiment), `CMP_THREADS` (places and schedules), `RUNS`, `ALT_PLACES`, `ALT_SCHEDULES`.

### AP3 Benchmarks
MPI comes from MPICH (`mpich`, `mpich-devel`, installed by `make install/tools`; binaries in `/usr/lib64/mpich/bin`). The script switches the `tuned` profile as in AP2.

```bash
make hybrid-build parallel-build vectorize-build-aligned baseline-build

# Quick check
EXPERIMENTS="mpi hybrid" SIZES=1024 RANKS="1 16" HYBRID="4x4" RUNS=2 make hybrid-run

# Full run: 174 configurations x 10 runs (~2 h)
make hybrid-run

make analysis/ap3   # compile data + docs/report/ap3/resume.md + docs/report/ap3/figures/
```

Environment variables to change the AP3 run: `EXPERIMENTS` (`reference mpi hybrid full`), `SIZES`, `RANKS`, `HYBRID`, `FULL`, `OMP_THREADS`, `WEIGHTED`, `RUNS`. CSVs go to `docs/data/hybrid/`.

`make analysis` runs all three analyses. `make analysis/data` only merges the CSVs into `docs/data/compiled/`.

### Measurement Method
Each binary does one untimed call, calibrates the repetitions so the measured loop lasts about 1 s, and measures time, RAPL energy and `perf` counters around the same loop. Before each run, the profiler waits until the CPU package is at or below 60 °C. AP1 runs are pinned to CPU 2 (a P-core); AP2 places the threads with `OMP_PLACES`; AP3 pins each rank with `pin_rank.sh`. Details: the report of each activity in `docs/report/` and `docs/report/ap3/methodology.md`.

## Deliverables
- **AP1:** source code of all versions (baseline, vectorized, tiled, library) and the report in `docs/report/ap1/`.
- **AP2:** source code of the base version (`vectorize/`, `simd_aligned`) and of the parallel version (`parallel/`), the input data set (generated in the program with a fixed seed: `srand(42)`, values 0-255), and the report in `docs/report/ap2/`.
- **AP3:** source code of the MPI and MPI + OpenMP versions (`hybrid/`) and the report in `docs/report/ap3/`.
