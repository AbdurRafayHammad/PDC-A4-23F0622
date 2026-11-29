/* Program 2A: parallel array sum with MPI_Scatter + MPI_Reduce */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#define N 1000000L

int main(int argc, char **argv) {
    int rank, p;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (N % p != 0) { if (!rank) fprintf(stderr, "N must be divisible by p\n"); MPI_Finalize(); return 1; }
    long chunk = N / p;
    int *arr = NULL, *loc = malloc(chunk * sizeof(int));
    if (!loc) MPI_Abort(MPI_COMM_WORLD, 1);
    if (rank == 0) {
        arr = malloc(N * sizeof(int));
        if (!arr) MPI_Abort(MPI_COMM_WORLD, 1);
        for (long i = 0; i < N; i++) arr[i] = (int)(i + 1);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();                                   /* start timing parallel section */
    MPI_Scatter(arr, (int)chunk, MPI_INT, loc, (int)chunk, MPI_INT, 0, MPI_COMM_WORLD);
    long long lsum = 0, gsum = 0;
    for (long i = 0; i < chunk; i++) lsum += loc[i];           /* local partial sum */
    MPI_Reduce(&lsum, &gsum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    if (rank == 0) {
        long long expect = (long long)N * (N + 1) / 2;
        printf("p=%d  global sum=%lld  expected=%lld  %s  time=%.6f s\n",
               p, gsum, expect, gsum == expect ? "PASS" : "FAIL", t1 - t0);
    }
    free(loc); free(arr);
    MPI_Finalize();
    return 0;
}
