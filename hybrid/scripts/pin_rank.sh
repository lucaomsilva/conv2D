#!/bin/bash
# Usage: mpiexec -n P pin_rank.sh <T> <cpu order...> -- <cmd>
# Rank r is pinned to cpus order[r*T .. r*T+T-1]; its threads get one cpu each.
T=$1
shift
order=()
while [ "$1" != "--" ]; do
    order+=("$1")
    shift
done
shift
r=${MPI_LOCALRANKID:?not started by mpiexec (MPICH hydra)}
cpus=$(IFS=,; echo "${order[*]:$((r * T)):$T}")
export OMP_NUM_THREADS=$T OMP_PLACES="{${cpus//,/\},\{}}" OMP_PROC_BIND=close
exec taskset -c "$cpus" "$@"
