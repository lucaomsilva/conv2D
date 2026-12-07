#!/bin/bash

# Resolve hybrid and root directories
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HYBRID_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$HYBRID_DIR/.." && pwd)"

BIN="$HYBRID_DIR/bin"
PROFILER="$SCRIPT_DIR/profile_metrics.py"
BASE_BINARY="$ROOT_DIR/baseline/bin/baseline_no_o3"
SIMD_BINARY="$ROOT_DIR/vectorize/bin/simd_aligned"
OMP_BINARY="$ROOT_DIR/parallel/bin/parallel_omp"
OUT_DIR="$ROOT_DIR/docs/data/hybrid"

for b in "$BIN/mpi_pure" "$BIN/hybrid_mpi_omp" "$BIN/mpi_pure_full" "$BIN/hybrid_mpi_omp_full" \
  "$BASE_BINARY" "$SIMD_BINARY" "$OMP_BINARY"; do
  if [ ! -f "$b" ]; then
    echo "Error: Binary $b not found. Run 'make hybrid-build parallel-build vectorize-build-aligned baseline-build' first."
    exit 1
  fi
done

mkdir -p "$OUT_DIR"

# Override any list from the environment, e.g. EXPERIMENTS="mpi" SIZES="1024" RUNS=2
# reference: sequential base, AP1 best and AP2 OpenMP, same session
# mpi: pure MPI, P ranks x 1 thread | hybrid: P x T with T >= 2
# full: Scatterv + halo + conv + Gatherv in every step (16 cores)
# WEIGHTED=1: after every equal split with P >= 2, the same config with ROW_WEIGHTS
EXPERIMENTS=(${EXPERIMENTS:-reference mpi hybrid full})
SIZES=(${SIZES:-1024 2048 4096})
RANKS=(${RANKS:-$(seq 1 16)})
HYBRID=(${HYBRID:-1x4 2x2 1x8 2x4 4x2 1x16 2x8 4x4 8x2})
FULL=(${FULL:-16x1 8x2 4x4 2x8 1x16})
OMP_THREADS=(${OMP_THREADS:-1 2 4 8 16})
WEIGHTED=${WEIGHTED:-1}
RUNS=${RUNS:-10}

# Same placement as AP2 main (p-ht-e): P-cores, HT siblings, E-cores. CPU 2 first.
ORDER="2 4 6 0 3 5 7 1 8 9 10 11 12 13 14 15"
OMP_PLACES_PHTE="{2},{4},{6},{0},{3},{5},{7},{1},{8},{9},{10},{11},{12},{13},{14},{15}"

# ------------------------------------------------------------------------------
# Power profile: tuned throughput-performance (as in AP1/AP2), restored at the end
# ------------------------------------------------------------------------------
PERF_PROFILE=throughput-performance
SAVED_PROFILE=""
RESTORED=0

show_policy() {
  local p=/sys/devices/system/cpu/cpufreq/policy0
  echo " $1: tuned=$(tuned-adm active | sed 's/.*: //') governor=$(cat $p/scaling_governor)" \
    "epp=$(cat $p/energy_performance_preference 2>/dev/null)" \
    "platform_profile=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null)"
}

power_performance_on() {
  SAVED_PROFILE=$(tuned-adm active | sed 's/.*: //')
  sudo tuned-adm profile "$PERF_PROFILE" || exit 1
  show_policy "Power profile "
}

power_restore() {
  [ "$RESTORED" = 1 ] || [ -z "$SAVED_PROFILE" ] && return
  RESTORED=1
  sudo tuned-adm profile "$SAVED_PROFILE"
  show_policy "Power profile restored"
}

trap power_restore EXIT
trap 'exit 130' INT TERM

# ------------------------------------------------------------------------------
# Runners
# ------------------------------------------------------------------------------
run_mpi() { # <binary> <N> <P> <T> <experiment>
  local name=$1 N=$2 P=$3 T=$4 exp=$5
  local csv="$OUT_DIR/${name}_${N}_p${P}_t${T}.csv"
  rm -f "$csv"
  echo "--- $exp | $name | N=$N | ${P}x${T} | equal split"
  sudo python3 "$PROFILER" --binary "$BIN/$name" --size "$N" --ranks "$P" --threads "$T" \
    --order "$ORDER" --places-name p-ht-e --schedule static --experiment "$exp" \
    --output-csv "$csv" --runs "$RUNS" || exit 1
  if [ "$WEIGHTED" = 1 ] && [ "$P" -ge 2 ] && [ "$exp" != full ]; then
    local wcsv="$OUT_DIR/${name}_${N}_p${P}_t${T}_weighted.csv"
    rm -f "$wcsv"
    echo "--- $exp | $name | N=$N | ${P}x${T} | weighted split"
    sudo python3 "$PROFILER" --binary "$BIN/$name" --size "$N" --ranks "$P" --threads "$T" \
      --order "$ORDER" --places-name p-ht-e --schedule static --experiment weighted \
      --weights-from "$csv" --output-csv "$wcsv" --runs "$RUNS" || exit 1
  fi
}

run_reference() { # <N>: sequential base, AP1 best (CPU 2) and AP2 OpenMP (p-ht-e static)
  local N=$1 csv T
  csv="$OUT_DIR/baseline_no_o3_${N}.csv"
  rm -f "$csv"
  echo "--- reference | baseline_no_o3 (sequential, row) | N=$N"
  sudo python3 "$ROOT_DIR/baseline/scripts/profile_metrics.py" --binary "$BASE_BINARY" \
    --size "$N" --mode 0 --output-csv "$csv" --runs "$RUNS"
  csv="$OUT_DIR/simd_aligned_${N}.csv"
  rm -f "$csv"
  echo "--- reference | simd_aligned (AP1 best) | N=$N"
  sudo python3 "$ROOT_DIR/vectorize/scripts/profile_metrics.py" --binary "$SIMD_BINARY" \
    --size "$N" --mode 0 --output-csv "$csv" --runs "$RUNS"
  for T in "${OMP_THREADS[@]}"; do
    csv="$OUT_DIR/parallel_omp_p-ht-e_static_${N}_t${T}.csv"
    rm -f "$csv"
    echo "--- reference | parallel_omp (AP2) | N=$N | T=$T"
    sudo python3 "$ROOT_DIR/parallel/scripts/profile_metrics.py" --binary "$OMP_BINARY" \
      --size "$N" --mode 0 --threads "$T" --places "$OMP_PLACES_PHTE" --places-name p-ht-e \
      --bind close --schedule static --output-csv "$csv" --runs "$RUNS"
  done
}

count_configs() {
  local n=0 e p w=0
  for e in "${EXPERIMENTS[@]}"; do
    case $e in
      reference) n=$((n + ${#SIZES[@]} * (2 + ${#OMP_THREADS[@]}))) ;;
      mpi)
        n=$((n + ${#SIZES[@]} * ${#RANKS[@]}))
        for p in "${RANKS[@]}"; do [ "$p" -ge 2 ] && w=$((w + ${#SIZES[@]})); done ;;
      hybrid)
        n=$((n + ${#SIZES[@]} * ${#HYBRID[@]}))
        for p in "${HYBRID[@]}"; do [ "${p%x*}" -ge 2 ] && w=$((w + ${#SIZES[@]})); done ;;
      full) n=$((n + ${#SIZES[@]} * ${#FULL[@]})) ;;
    esac
  done
  [ "$WEIGHTED" = 1 ] && n=$((n + w))
  echo $n
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
sudo -v || exit 1
CONFIGS=$(count_configs)

echo "=========================================================="
echo " hybrid benchmarks (MPI and MPI + OpenMP, MPICH)"
echo " Experiments   : ${EXPERIMENTS[*]} | weighted=$WEIGHTED"
echo " Ranks (mpi)   : ${RANKS[*]}"
echo " PxT (hybrid)  : ${HYBRID[*]} | full: ${FULL[*]}"
echo " Configurations: $CONFIGS x $RUNS runs (~4 s each => ~$((CONFIGS * RUNS * 4 / 60)) min)"
power_performance_on
echo "=========================================================="

for e in "${EXPERIMENTS[@]}"; do
  echo "=================== Experiment: $e ==================="
  for N in "${SIZES[@]}"; do
    case $e in
      reference) run_reference "$N" ;;
      mpi) for P in "${RANKS[@]}"; do run_mpi mpi_pure "$N" "$P" 1 mpi; done ;;
      hybrid)
        for c in "${HYBRID[@]}"; do run_mpi hybrid_mpi_omp "$N" "${c%x*}" "${c#*x}" hybrid; done ;;
      full)
        for c in "${FULL[@]}"; do
          b=hybrid_mpi_omp_full
          [ "${c#*x}" = 1 ] && b=mpi_pure_full
          run_mpi "$b" "$N" "${c%x*}" "${c#*x}" full
        done ;;
      *) echo "Unknown experiment: $e"; exit 1 ;;
    esac
  done
done

echo "=========================================================="
echo " All hybrid benchmarks completed successfully!            "
echo "=========================================================="
