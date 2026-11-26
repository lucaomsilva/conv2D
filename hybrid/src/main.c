#include "./conv/conv2d.h"
#include "./dist/dist.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <mpi.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// Minimum duration of the measured loop (RAPL updates about every 1 ms)
#define TARGET_TIME_S 1.0
#define AUX_CALLS     5

#define RAPL_DIR "/sys/class/powercap/intel-rapl:0"

#ifdef COMM_FULL
#define MODE_NAME "full"
#else
#define MODE_NAME "halo"
#endif

// Returns -1 if not readable (root only on most systems)
static long long read_sysfs_ll(const char *path) {
    long long value = -1;
    FILE *f = fopen(path, "r");
    if (f) {
        if (fscanf(f, "%lld", &value) != 1) {
            value = -1;
        }
        fclose(f);
    }
    return value;
}

// Send "enable" / "disable" to perf stat through the control FIFO
static void perf_control(const char *cmd) {
    const char *ctl_path = getenv("PERF_CTL_FIFO");
    const char *ack_path = getenv("PERF_ACK_FIFO");
    if (!ctl_path || !ack_path) {
        return;
    }
    int ctl_fd = open(ctl_path, O_WRONLY);
    int ack_fd = open(ack_path, O_RDONLY);
    if (ctl_fd >= 0 && ack_fd >= 0) {
        char ack[8];
        dprintf(ctl_fd, "%s\n", cmd);
        if (read(ack_fd, ack, sizeof(ack)) <= 0) {
            fprintf(stderr, "Warning: no ack from perf for '%s'\n", cmd);
        }
    }
    if (ctl_fd >= 0) {
        close(ctl_fd);
    }
    if (ack_fd >= 0) {
        close(ack_fd);
    }
}

// ROW_WEIGHTS="w0,w1,..." (one per rank). NULL = equal split.
static double *parse_weights(int P) {
    const char *env = getenv("ROW_WEIGHTS");
    if (!env || !*env) {
        return NULL;
    }
    double *w = malloc(P * sizeof(double));
    char *copy = strdup(env), *save = NULL, *tok = strtok_r(copy, ",", &save);
    int n = 0;
    for (; tok && n < P; tok = strtok_r(NULL, ",", &save)) {
        w[n++] = atof(tok);
    }
    free(copy);
    if (n != P) {
        fprintf(stderr, "Error: ROW_WEIGHTS has %d values for %d ranks\n", n,
                P);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return w;
}

typedef struct {
    float *in, *out;          // local strips (L + 2 rows)
    const float *g_in;        // root global input (full mode)
    float *g_out;             // root global output (full mode)
    double comm_s, compute_s; // accumulated per rank
} state_t;

// One measured step. halo: ghost zone exchange + convolution, then swap
// (iterative blur). full: Scatterv + halo + convolution + Gatherv.
static void step(const dist_t *d, state_t *s) {
    double t0 = MPI_Wtime();
#ifdef COMM_FULL
    dist_scatter(d, s->g_in, s->in);
#endif
    dist_halo(d, s->in);
    double t1 = MPI_Wtime();
    dist_conv(d, s->in, s->out, GAUSSIAN_KERNEL);
    double t2 = MPI_Wtime();
#ifdef COMM_FULL
    dist_gather(d, s->out, s->g_out);
#else
    float *tmp = s->in;
    s->in = s->out;
    s->out = tmp;
#endif
    double t3 = MPI_Wtime();
    s->comm_s += (t1 - t0) + (t3 - t2);
    s->compute_s += t2 - t1;
}

// Mean time of one collective call, slowest rank
static double time_collective(const dist_t *d, int scatter, const float *g,
                              float *loc, float *gout) {
    MPI_Barrier(d->comm);
    double t0 = MPI_Wtime();
    for (int i = 0; i < AUX_CALLS; i++) {
        if (scatter) {
            dist_scatter(d, g, loc);
        } else {
            dist_gather(d, loc, gout);
        }
    }
    double t = (MPI_Wtime() - t0) / AUX_CALLS, tmax;
    MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, d->comm);
    return tmax;
}

int main(int argc, char *argv[]) {
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "Error: MPI_THREAD_FUNNELED not supported\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#else
    MPI_Init(&argc, &argv);
#endif
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int T = (argc > 2) ? atoi(argv[2]) : 1;
    int P;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (N <= 2 || T < 1 || N < P) {
        fprintf(stderr, "Usage: mpiexec -n <P> %s <N> [threads]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#ifdef _OPENMP
    omp_set_num_threads(T);
#else
    T = 1;
#endif

    double *weights = parse_weights(P);
    dist_t d;
    dist_init(&d, N, weights);
    const int root = (d.rank == 0);

    float *g_in = NULL, *g_out = NULL;
    if (root) {
        size_t bytes = (((size_t)N * N * sizeof(float) + 31) / 32) * 32;
        g_in = aligned_alloc(32, bytes);
        g_out = aligned_alloc(32, bytes);
        if (!g_in || !g_out) {
            fprintf(stderr, "Error: Memory allocation failed!\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        memset(g_out, 0, bytes);
        // Same input as AP1/AP2: random values 0-255, fixed seed
        srand(42);
        for (size_t i = 0; i < (size_t)N * N; i++) {
            g_in[i] = (float)(rand() % 256);
        }
    }

    state_t s = {dist_alloc(&d), dist_alloc(&d), g_in, g_out, 0.0, 0.0};
    dist_scatter(&d, g_in, s.in);

    // Untimed step: page faults, caches, OpenMP pool, MPI connections
    step(&d, &s);

    // Calibration: slowest rank decides the repetitions
    MPI_Barrier(d.comm);
    double t0 = MPI_Wtime();
    step(&d, &s);
    double single = MPI_Wtime() - t0, single_max;
    MPI_Allreduce(&single, &single_max, 1, MPI_DOUBLE, MPI_MAX, d.comm);
    int reps = (int)(TARGET_TIME_S / single_max) + 1;

    // Measured loop: rank 0 controls perf and reads RAPL for the package
    s.comm_s = s.compute_s = 0.0;
    long long e0 = -1, e1 = -1;
    MPI_Barrier(d.comm);
    if (root) {
        perf_control("enable");
        e0 = read_sysfs_ll(RAPL_DIR "/energy_uj");
    }
    MPI_Barrier(d.comm);
    t0 = MPI_Wtime();
    for (int i = 0; i < reps; i++) {
        step(&d, &s);
    }
    MPI_Barrier(d.comm);
    double total_s = MPI_Wtime() - t0;
    if (root) {
        e1 = read_sysfs_ll(RAPL_DIR "/energy_uj");
        perf_control("disable");
    }

    double energy_j = -1.0;
    if (e0 >= 0 && e1 >= 0) {
        long long delta = e1 - e0;
        if (delta < 0) {
            delta += read_sysfs_ll(RAPL_DIR "/max_energy_range_uj");
        }
        energy_j = delta / 1e6;
    }

    // Per-rank breakdown: max = critical path, min shows load imbalance
    double comm_max, comm_avg, comp_max, comp_min;
    MPI_Reduce(&s.comm_s, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, d.comm);
    MPI_Reduce(&s.comm_s, &comm_avg, 1, MPI_DOUBLE, MPI_SUM, 0, d.comm);
    MPI_Reduce(&s.compute_s, &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, d.comm);
    MPI_Reduce(&s.compute_s, &comp_min, 1, MPI_DOUBLE, MPI_MIN, 0, d.comm);
    // Per-rank compute time: input for the ROW_WEIGHTS calibration
    double *rank_comp = root ? malloc(P * sizeof(double)) : NULL;
    MPI_Gather(&s.compute_s, 1, MPI_DOUBLE, rank_comp, 1, MPI_DOUBLE, 0,
               d.comm);

    // Distribution cost, measured apart (like pack/unpack in blocking)
    double scatter_s = time_collective(&d, 1, g_in, s.in, g_out);
    double gather_s = time_collective(&d, 0, g_in, s.in, g_out);

    if (root) {
        printf("===========================================\n");
        printf("  2D Convolution MPI%s (%s mode)\n", T > 1 ? " + OpenMP" : "",
               MODE_NAME);
        printf("===========================================\n");
        printf("Matrix Size   : %d x %d\n", N, N);
        printf("Ranks x Thr   : %d x %d\n", P, T);
        printf("Rows per rank : %d..%d\n", d.counts[P - 1], d.counts[0]);
        printf("Repetitions   : %d\n", reps);
        printf("Execution Time: %.6f seconds (per call)\n", total_s / reps);
        printf("Comm (max)    : %.6f seconds (per call)\n", comm_max / reps);
        printf("Total Energy  : %.6f J\n", energy_j);
        printf("===========================================\n");
        printf("JSON_METRICS:{\"kernel_time_s\": %.9f, \"reps\": %d, "
               "\"total_time_s\": %.6f, \"energy_j\": %.6f, \"ranks\": %d, "
               "\"threads\": %d, \"mode\": \"%s\", \"weighted\": %d, "
               "\"comm_max_s\": %.9f, \"comm_avg_s\": %.9f, "
               "\"compute_max_s\": %.9f, \"compute_min_s\": %.9f, "
               "\"scatter_time_s\": %.9f, \"gather_time_s\": %.9f, "
               "\"rank_rows\": [",
               total_s / reps, reps, total_s, energy_j, P, T, MODE_NAME,
               weights != NULL, comm_max / reps, comm_avg / P / reps,
               comp_max / reps, comp_min / reps, scatter_s, gather_s);
        for (int p = 0; p < P; p++) {
            printf("%s%d", p ? ", " : "", d.counts[p]);
        }
        printf("], \"rank_compute_s\": [");
        for (int p = 0; p < P; p++) {
            printf("%s%.9f", p ? ", " : "", rank_comp[p] / reps);
        }
        printf("]}\n");
        free(rank_comp);
    }

    free(s.in);
    free(s.out);
    free(g_in);
    free(g_out);
    free(weights);
    dist_free(&d);
    MPI_Finalize();
    return 0;
}
