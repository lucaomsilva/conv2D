#!/bin/bash
# Usage: mpiexec -n P pin_rank.sh <T> <cpu order...> -- <cmd>
# Rank r is pinned to cpus order[r*T .. r*T+T-1]; its threads get one cpu each.
# PERF_FIFO_DIR + PERF_EVENTS set: each rank runs under its own perf stat
# (control FIFOs ctl.<r>/ack.<r>, output perf.<r>), so counters are per process.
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

# A FIFO without a perf reader blocks the binary
unset PERF_CTL_FIFO PERF_ACK_FIFO
if [ -n "$PERF_FIFO_DIR" ] && [ -n "$PERF_EVENTS" ]; then
    export PERF_CTL_FIFO="$PERF_FIFO_DIR/ctl.$r" PERF_ACK_FIFO="$PERF_FIFO_DIR/ack.$r"
    exec taskset -c "$cpus" perf stat -D -1 -x, -o "$PERF_FIFO_DIR/perf.$r" \
        --control "fifo:$PERF_CTL_FIFO,$PERF_ACK_FIFO" -e "$PERF_EVENTS" -- "$@"
fi
exec taskset -c "$cpus" "$@"
