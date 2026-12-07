#include "../src/conv/conv2d.h"
#include "../src/dist/dist.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define EPSILON 1e-4f

static const int SIZES[] = {10, 64, 65};
static const int ITERS[] = {1, 3};

// Scalar ground truth of one step
static void scalar_reference(const float *in, float *out, int N,
                             const float k[3][3]) {
    for (int r = 1; r < N - 1; r++) {
        for (int c = 1; c < N - 1; c++) {
            float sum = 0.0f;
            for (int kr = -1; kr <= 1; kr++) {
                for (int kc = -1; kc <= 1; kc++) {
                    sum += in[(r + kr) * N + (c + kc)] * k[kr + 1][kc + 1];
                }
            }
            out[r * N + c] = sum;
        }
    }
}

static void test_split(int N, const double *w, int P) {
    dist_t d;
    dist_init(&d, N, w);
    int sum = 0;
    for (int p = 0; p < P; p++) {
        assert(d.counts[p] >= 1 && "Every rank needs one row");
        assert(d.starts[p] == sum && "Rows must be contiguous");
        sum += d.counts[p];
    }
    assert(sum == N && "Split must cover all rows");
    dist_free(&d);
}

// iters steps of halo + conv + swap, gathered and compared on rank 0
static void test_dist(int N, int iters, const double *w, const char *wname,
                      const float k[3][3], int threads) {
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    if (rank == 0) {
        printf("[TEST] P=%d T=%d N=%d iters=%d weights=%s...\n", P, threads, N,
               iters, wname);
    }

    size_t n = (size_t)N * N;
    float *g_in = NULL, *g_out = NULL, *a = NULL, *b = NULL;
    if (rank == 0) {
        g_in = malloc(n * sizeof(float));
        g_out = malloc(n * sizeof(float));
        a = malloc(n * sizeof(float));
        b = calloc(n, sizeof(float));
        assert(g_in && g_out && a && b && "Allocation failed");
        for (size_t i = 0; i < n; i++) {
            g_in[i] = (float)(rand() % 256);
        }
        memcpy(a, g_in, n * sizeof(float));
        // Same ping-pong as the distributed loop
        for (int it = 0; it < iters; it++) {
            scalar_reference(a, b, N, k);
            float *t = a;
            a = b;
            b = t;
        }
    }

    dist_t d;
    dist_init(&d, N, w);
    float *in = dist_alloc(&d), *out = dist_alloc(&d);
    dist_scatter(&d, g_in, in);
    for (int it = 0; it < iters; it++) {
        dist_halo(&d, in);
        dist_conv(&d, in, out, k);
        float *t = in;
        in = out;
        out = t;
    }
    dist_gather(&d, in, g_out);

    if (rank == 0) {
        for (size_t i = 0; i < n; i++) {
            assert(fabsf(g_out[i] - a[i]) < EPSILON &&
                   "Distributed output deviated from scalar reference!");
        }
        printf("       -> PASSED\n");
        free(g_in);
        free(g_out);
        free(a);
        free(b);
    }
    free(in);
    free(out);
    dist_free(&d);
}

int main(int argc, char *argv[]) {
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    assert(provided >= MPI_THREAD_FUNNELED);
    const int threads[] = {1, 3};
#else
    MPI_Init(&argc, &argv);
    const int threads[] = {1};
#endif
    const int n_thr = sizeof(threads) / sizeof(threads[0]);
    int P;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    srand(7);

    // Skewed weights: rank p gets weight p + 1
    double *skew = malloc(P * sizeof(double));
    for (int p = 0; p < P; p++) {
        skew[p] = p + 1;
    }

    for (size_t s = 0; s < sizeof(SIZES) / sizeof(SIZES[0]); s++) {
        test_split(SIZES[s], NULL, P);
        test_split(SIZES[s], skew, P);
    }
    for (size_t s = 0; s < sizeof(SIZES) / sizeof(SIZES[0]); s++) {
        for (size_t i = 0; i < sizeof(ITERS) / sizeof(ITERS[0]); i++) {
            for (int t = 0; t < n_thr; t++) {
                test_dist(SIZES[s], ITERS[i], NULL, "equal", GAUSSIAN_KERNEL,
                          threads[t]);
                test_dist(SIZES[s], ITERS[i], skew, "skewed", BOX_KERNEL,
                          threads[t]);
            }
        }
    }

    free(skew);
    MPI_Finalize();
    return 0;
}
