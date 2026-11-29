/* Program 2B: distributed prime counter using MPI_Bcast + MPI_Gather
   usage: mpirun -np 4 ./p2b_primes a b */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static int is_prime(long n) {
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0) return 0;
    for (long d = 3; d * d <= n; d += 2) if (n % d == 0) return 0;
    return 1;
}

int main(int argc, char **argv) {
    int rank, p;
    long ab[2] = {0, 0};
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (rank == 0) {
        if (argc != 3) { fprintf(stderr, "usage: %s a b\n", argv[0]); MPI_Abort(MPI_COMM_WORLD, 1); }
        ab[0] = atol(argv[1]); ab[1] = atol(argv[2]);
    }
    MPI_Bcast(ab, 2, MPI_LONG, 0, MPI_COMM_WORLD);             /* one Bcast of packed {a,b} */
    long a = ab[0], b = ab[1], total_n = b - a + 1;
    long chunk = (total_n + p - 1) / p;                        /* ceil so the last rank covers the remainder */
    long lo = a + rank * chunk, hi = a + (rank + 1) * chunk - 1;
    if (hi > b) hi = b;
    long cnt = 0;
    for (long n = lo; n <= hi; n++) cnt += is_prime(n);
    long *counts = NULL;
    if (rank == 0) counts = malloc(p * sizeof(long));
    MPI_Gather(&cnt, 1, MPI_LONG, counts, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        long total = 0;
        for (int r = 0; r < p; r++) {
            long l = a + r * chunk, h = a + (r + 1) * chunk - 1; if (h > b) h = b;
            printf("Process %d: range [%ld, %ld] -> %ld primes\n", r, l, h, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %ld and %ld: %ld\n", a, b, total);
        free(counts);
    }
    MPI_Finalize();
    return 0;
}
