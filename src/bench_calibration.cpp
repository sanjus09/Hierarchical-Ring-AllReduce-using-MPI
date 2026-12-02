#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2) {
        if (rank == 0) printf("Run with exactly 2 processes (-np 2)\n");
        MPI_Finalize();
        return 1;
    }

    char host[MPI_MAX_PROCESSOR_NAME];
    int host_len;
    MPI_Get_processor_name(host, &host_len);

    char peer_host[MPI_MAX_PROCESSOR_NAME];
    if (rank == 1) {
        MPI_Send(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, 99, MPI_COMM_WORLD);
    } else {
        MPI_Recv(peer_host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        printf("# Rank 0 host: %s | Rank 1 host: %s\n", host, peer_host);
        printf("Bytes,OneWay_us,Bandwidth_GBps,Beta_s_per_Byte\n");
    }

    std::vector<size_t> sizes = {
        1, 8, 64, 512,
        1024, 4096, 16384, 65536,
        262144, 1048576, 4194304, 16777216, 33554432
    };

    std::vector<char> buf(sizes.back(), 1);

    for (size_t s : sizes) {
        int warmup = (s <= 65536) ? 50 : 5;
        int iters  = (s <= 65536) ? 1000 : (s <= 4194304 ? 100 : 20);

        for (int i = 0; i < warmup; i++) {
            if (rank == 0) {
                MPI_Send(buf.data(), s, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf.data(), s, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buf.data(), s, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf.data(), s, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        for (int i = 0; i < iters; i++) {
            if (rank == 0) {
                MPI_Send(buf.data(), s, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf.data(), s, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buf.data(), s, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf.data(), s, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
        }

        double t1 = MPI_Wtime();
        if (rank == 0) {
            double one_way_s = (t1 - t0) / (2.0 * iters);
            double one_way_us = one_way_s * 1e6;
            double bw_gbps = (s / one_way_s) / 1e9;
            double beta = one_way_s / s;
            printf("%zu,%.3f,%.4f,%.4e\n", s, one_way_us, bw_gbps, beta);
        }
    }

    MPI_Finalize();
    return 0;
}
