/* Program 1B Version 1: ring using blocking MPI_Send/MPI_Recv, ordered to avoid deadlock */
#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    int rank, p, val, sent;
    MPI_Status st;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int next = (rank + 1) % p, prev = (rank - 1 + p) % p;
    sent = rank;
    /* Even ranks send first then receive; odd ranks receive first then send.
       This breaks the circular wait, so no deadlock even if MPI_Send blocks. */
    if (rank % 2 == 0) {
        MPI_Send(&sent, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
        MPI_Recv(&val, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &st);
    } else {
        MPI_Recv(&val, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &st);
        MPI_Send(&sent, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
    }
    printf("Process %d: sent %d to P%d, received %d from P%d\n", rank, sent, next, val, prev);
    MPI_Finalize();
    return 0;
}
