#ifndef DIST_H
#define DIST_H

#include <mpi.h>

// 1D row decomposition of an N x N matrix over a 1D Cartesian communicator.
// Local buffer: L + 2 rows of N floats. Row 0 and row L + 1 are the halo
// (ghost zone), rows 1..L are the rows this rank owns.
typedef struct {
    MPI_Comm comm;
    int rank, size;
    int up, down; // neighbor ranks (MPI_PROC_NULL at the matrix edges)
    int N;
    int L, start;         // local rows, first global row
    int *counts, *starts; // rows and first row of every rank
    int *cnt_el, *dsp_el; // the same in elements, for Scatterv/Gatherv
} dist_t;

// weights: one per rank (NULL = equal split). Rows are split in proportion.
void dist_init(dist_t *d, int N, const double *weights);
void dist_free(dist_t *d);

// 32-byte aligned, zeroed local buffer of (L + 2) x N floats
float *dist_alloc(const dist_t *d);

// Root (rank 0) global N x N <-> owned rows of every rank
void dist_scatter(const dist_t *d, const float *global, float *local);
void dist_gather(const dist_t *d, const float *local, float *global);

// Ghost zone exchange: own first/last row -> neighbor halo rows
void dist_halo(const dist_t *d, float *local);

// Convolution of the owned rows, except global rows 0 and N - 1
void dist_conv(const dist_t *d, const float *in, float *out,
               const float kernel[3][3]);

#endif // DIST_H
