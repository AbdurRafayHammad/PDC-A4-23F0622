/* Program 2C: y = A.x with MPI_Bcast (x), MPI_Scatter (rows of A), MPI_Gather (y) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#define M 8

int main(int argc, char **argv) {
    int rank, p;
    double A[M][M], x[M], y[M], yser[M];
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (M % p != 0) { if (!rank) fprintf(stderr, "M must be divisible by p\n"); MPI_Finalize(); return 1; }
    int rows = M / p;
    if (rank == 0)
        for (int i = 0; i < M; i++) { x[i] = i + 1; for (int j = 0; j < M; j++) A[i][j] = i + j; }
    double myA[M][M], ly[M];                                   /* myA holds `rows` rows */
    MPI_Bcast(x, M, MPI_DOUBLE, 0, MPI_COMM_WORLD);            /* everyone gets full x */
    MPI_Scatter(A, rows * M, MPI_DOUBLE, myA, rows * M, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    for (int i = 0; i < rows; i++) {                           /* local multiply */
        ly[i] = 0;
        for (int j = 0; j < M; j++) ly[i] += myA[i][j] * x[j];
    }
    MPI_Gather(ly, rows, MPI_DOUBLE, y, rows, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        int ok = 1;
        for (int i = 0; i < M; i++) {                          /* serial check */
            yser[i] = 0; for (int j = 0; j < M; j++) yser[i] += A[i][j] * x[j];
            if (yser[i] != y[i]) ok = 0;
        }
        printf("p=%d  y = [", p);
        for (int i = 0; i < M; i++) printf("%.0f%s", y[i], i < M-1 ? ", " : "");
        printf("]\nSerial check: %s\n", ok ? "MATCH" : "MISMATCH");
    }
    MPI_Finalize();
    return 0;
}
