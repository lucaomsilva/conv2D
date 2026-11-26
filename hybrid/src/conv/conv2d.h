#ifndef CONV2D_H
#define CONV2D_H

#include <stddef.h>

// 3x3 Gaussian Blur Kernel
static const float GAUSSIAN_KERNEL[3][3] = {{1.0f / 16, 2.0f / 16, 1.0f / 16},
                                            {2.0f / 16, 4.0f / 16, 2.0f / 16},
                                            {1.0f / 16, 2.0f / 16, 1.0f / 16}};

// 3x3 Box Blur Kernel
static const float BOX_KERNEL[3][3] = {{1.0f / 9, 1.0f / 9, 1.0f / 9},
                                       {1.0f / 9, 1.0f / 9, 1.0f / 9},
                                       {1.0f / 9, 1.0f / 9, 1.0f / 9}};

// Row-major convolution of rows [r0, r1) of a strip with N columns.
// Reads rows r-1..r+1, writes columns 1..N-2. OpenMP threads over rows (if
// built with -fopenmp) + SIMD over columns.
void conv2d_rows(const float *__restrict__ input, float *__restrict__ output,
                 int N, int r0, int r1, const float kernel[3][3]);

#endif // CONV2D_H
