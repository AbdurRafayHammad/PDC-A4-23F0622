/* Program 1B Version 2: ring using MPI_Isend / MPI_Irecv / MPI_Waitall (always safe) */
#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    int rank, p, val, sent;
    MPI_Request req[2];
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int next = (rank + 1) % p, prev = (rank - 1 + p) % p;
    sent = rank;
    MPI_Irecv(&val,  1, MPI_INT, prev, 0, MPI_COMM_WORLD, &req[0]);  /* post receive, returns immediately */
    MPI_Isend(&sent, 1, MPI_INT, next, 0, MPI_COMM_WORLD, &req[1]);  /* post send, returns immediately */
    MPI_Waitall(2, req, MPI_STATUSES_IGNORE);                        /* complete both */
    printf("Process %d: sent %d to P%d, received %d from P%d\n", rank, sent, next, val, prev);
    MPI_Finalize();
    return 0;
}
