/* Program 1A: Point-to-point message chain (run with exactly 4 processes) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    int rank, size, x;
    MPI_Status st;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) { fprintf(stderr, "MPI_Init failed\n"); return 1; }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   /* my id */
    MPI_Comm_size(MPI_COMM_WORLD, &size);   /* total processes */
    if (size != 4) {
        if (rank == 0) fprintf(stderr, "Error: run with exactly 4 processes\n");
        MPI_Finalize(); return 1;
    }
    if (rank == 0) {
        x = 42;
        printf("P0: initialised x = %d, sending to P1\n", x);
        MPI_Send(&x, 1, MPI_INT, 1, 100, MPI_COMM_WORLD);          /* tag 100: P0->P1 */
    } else if (rank == 1) {
        MPI_Recv(&x, 1, MPI_INT, 0, 100, MPI_COMM_WORLD, &st);     /* receive from P0 */
        int r = x * 2;
        printf("P1: received %d, multiplied by 2 -> sending %d to P2\n", x, r);
        MPI_Send(&r, 1, MPI_INT, 2, 101, MPI_COMM_WORLD);          /* tag 101: P1->P2 */
    } else if (rank == 2) {
        MPI_Recv(&x, 1, MPI_INT, 1, 101, MPI_COMM_WORLD, &st);     /* receive from P1 */
        int r = x + 10;
        printf("P2: received %d, added 10 -> sending %d to P3\n", x, r);
        MPI_Send(&r, 1, MPI_INT, 3, 102, MPI_COMM_WORLD);          /* tag 102: P2->P3 */
    } else {
        MPI_Recv(&x, 1, MPI_INT, 2, 102, MPI_COMM_WORLD, &st);     /* receive from P2 */
        printf("P3: received %d. Final value = %d  (42 -> 84 -> 94)\n", x, x);
    }
    MPI_Finalize();                                                /* shut down MPI */
    return 0;
}
