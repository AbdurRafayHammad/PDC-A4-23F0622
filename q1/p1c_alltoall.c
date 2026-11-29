/* Program 1C: all-to-all exchange using only MPI_Send / MPI_Recv */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    int rank, p;
    MPI_Status st;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int *local_data = malloc(p * sizeof(int)), *recv_buf = malloc(p * sizeof(int));
    if (!local_data || !recv_buf) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    for (int i = 0; i < p; i++) local_data[i] = rank * 10 + i;
    recv_buf[rank] = local_data[rank];            /* keep own element locally */

    /* Deadlock-free strategy: in step k, pair up with partner j.
       The lower rank of each pair sends first, the higher rank receives first,
       so no two processes ever wait on each other with blocking sends. */
    for (int j = 0; j < p; j++) {
        if (j == rank) continue;
        if (rank < j) {
            MPI_Send(&local_data[j], 1, MPI_INT, j, 0, MPI_COMM_WORLD);
            MPI_Recv(&recv_buf[j],   1, MPI_INT, j, 0, MPI_COMM_WORLD, &st);
        } else {
            MPI_Recv(&recv_buf[j],   1, MPI_INT, j, 0, MPI_COMM_WORLD, &st);
            MPI_Send(&local_data[j], 1, MPI_INT, j, 0, MPI_COMM_WORLD);
        }
    }
    /* Print rank by rank so output is not interleaved */
    for (int r = 0; r < p; r++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (r == rank) {
            printf("Process %d recv_buf: [", rank);
            for (int i = 0; i < p; i++) printf("%d%s", recv_buf[i], i < p-1 ? ", " : "");
            int ok = 1; for (int i = 0; i < p; i++) if (recv_buf[i] != i*10 + rank) ok = 0;
            printf("]  verify(recv_buf[i]==i*10+%d): %s\n", rank, ok ? "OK" : "FAIL");
            fflush(stdout);
        }
    }
    free(local_data); free(recv_buf);
    MPI_Finalize();
    return 0;
}
