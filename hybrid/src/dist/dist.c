#include "../conv/conv2d.h"
#include "dist.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static void split_rows(int N, int P, const double *w, int *counts) {
    double total = 0.0;
    for (int p = 0; p < P; p++) {
        total += w ? w[p] : 1.0;
    }
    int used = 0;
    for (int p = 0; p < P; p++) {
        counts[p] = (int)(N * (w ? w[p] : 1.0) / total);
        if (counts[p] < 1) {
            counts[p] = 1;
        }
        used += counts[p];
    }
    // Remainder (or excess) spread one row at a time from rank 0
    for (int p = 0; used != N; p = (p + 1) % P) {
        if (used < N) {
            counts[p]++;
            used++;
        } else if (counts[p] > 1) {
            counts[p]--;
            used--;
        }
    }
}

void dist_init(dist_t *d, int N, const double *weights) {
    int world;
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    assert(N >= world && "Need at least one row per rank");

    int dims[1] = {world}, periods[1] = {0};
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &d->comm);
    MPI_Comm_rank(d->comm, &d->rank);
    MPI_Comm_size(d->comm, &d->size);
    MPI_Cart_shift(d->comm, 0, 1, &d->up, &d->down);

    d->N = N;
    d->counts = malloc(d->size * sizeof(int));
    d->starts = malloc(d->size * sizeof(int));
    d->cnt_el = malloc(d->size * sizeof(int));
    d->dsp_el = malloc(d->size * sizeof(int));
    assert(d->counts && d->starts && d->cnt_el && d->dsp_el);

    split_rows(N, d->size, weights, d->counts);
    for (int p = 0, s = 0; p < d->size; s += d->counts[p], p++) {
        d->starts[p] = s;
        d->cnt_el[p] = d->counts[p] * N;
        d->dsp_el[p] = s * N;
    }
    d->L = d->counts[d->rank];
    d->start = d->starts[d->rank];
}

void dist_free(dist_t *d) {
    free(d->counts);
    free(d->starts);
    free(d->cnt_el);
    free(d->dsp_el);
    MPI_Comm_free(&d->comm);
}

float *dist_alloc(const dist_t *d) {
    size_t bytes = (size_t)(d->L + 2) * d->N * sizeof(float);
    bytes = ((bytes + 31) / 32) * 32;
    float *buf = aligned_alloc(32, bytes);
    assert(buf && "Local buffer allocation failed");
    memset(buf, 0, bytes);
    return buf;
}

void dist_scatter(const dist_t *d, const float *global, float *local) {
    MPI_Scatterv(global, d->cnt_el, d->dsp_el, MPI_FLOAT, local + d->N,
                 d->cnt_el[d->rank], MPI_FLOAT, 0, d->comm);
}

void dist_gather(const dist_t *d, const float *local, float *global) {
    MPI_Gatherv(local + d->N, d->cnt_el[d->rank], MPI_FLOAT, global, d->cnt_el,
                d->dsp_el, MPI_FLOAT, 0, d->comm);
}

void dist_halo(const dist_t *d, float *local) {
    const int N = d->N, L = d->L;
    MPI_Request req[4];
    MPI_Irecv(local, N, MPI_FLOAT, d->up, 0, d->comm, &req[0]);
    MPI_Irecv(local + (size_t)(L + 1) * N, N, MPI_FLOAT, d->down, 1, d->comm,
              &req[1]);
    MPI_Isend(local + N, N, MPI_FLOAT, d->up, 1, d->comm, &req[2]);
    MPI_Isend(local + (size_t)L * N, N, MPI_FLOAT, d->down, 0, d->comm,
              &req[3]);
    MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
}

void dist_conv(const dist_t *d, const float *in, float *out,
               const float kernel[3][3]) {
    int r0 = (d->start == 0) ? 2 : 1;
    int r1 = (d->start + d->L == d->N) ? d->L : d->L + 1;
    if (r0 < r1) {
        conv2d_rows(in, out, d->N, r0, r1, kernel);
    }
}
