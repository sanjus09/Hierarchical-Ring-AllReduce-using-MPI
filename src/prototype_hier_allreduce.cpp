#include <mpi.h>
#include <iostream>
#include <vector>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <cstdlib>

// ============================================================================
// Primitive 1: Ring Reduce-Scatter along a 1D sub-communicator
// Input:  buf of size `count` floats
// Output: Fully reduced slice of size `count / p` placed at the start of `buf`
// ============================================================================
void ring_reduce_scatter(float* buf, int count, MPI_Comm comm) {
    int r, p;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &p);
    if (p == 1) return;

    int chunk = count / p;
    int left  = (r - 1 + p) % p;
    int right = (r + 1) % p;
    std::vector<float> recv_tmp(chunk);

    for (int k = 0; k < p - 1; ++k) {
        int send_idx = (r - 1 - k + 2 * p) % p;
        int recv_idx = (r - 2 - k + 2 * p) % p;

        MPI_Sendrecv(buf + send_idx * chunk, chunk, MPI_FLOAT, right, 0,
                     recv_tmp.data(), chunk, MPI_FLOAT, left, 0,
                     comm, MPI_STATUS_IGNORE);

        float* dst = buf + recv_idx * chunk;
        for (int i = 0; i < chunk; ++i) {
            dst[i] += recv_tmp[i];
        }
    }

    // Move this rank's final reduced chunk (index `r`) to the front of `buf`
    // so the next hierarchical dimension can operate on a contiguous slice
    if (r != 0) {
        std::copy(buf + r * chunk, buf + (r + 1) * chunk, buf);
    }
}

// ============================================================================
// Primitive 2: Ring AllGather along a 1D sub-communicator
// Input:  Contiguous slice of size `count / p` at the start of `buf`
// Output: Reconstructed array of size `count` in `buf`
// ============================================================================
void ring_allgather(float* buf, int count, MPI_Comm comm) {
    int r, p;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &p);
    if (p == 1) return;

    int chunk = count / p;
    int left  = (r - 1 + p) % p;
    int right = (r + 1) % p;

    // Place this rank's starting slice into its rightful slot `r`
    if (r != 0) {
        std::copy_backward(buf, buf + chunk, buf + (r + 1) * chunk);
    }

    for (int k = 0; k < p - 1; ++k) {
        int send_idx = (r - k + 2 * p) % p;
        int recv_idx = (r - 1 - k + 2 * p) % p;

        MPI_Sendrecv(buf + send_idx * chunk, chunk, MPI_FLOAT, right, 1,
                     buf + recv_idx * chunk, chunk, MPI_FLOAT, left, 1,
                     comm, MPI_STATUS_IGNORE);
    }
}

// ============================================================================
// Generalized N-Dimensional Hierarchical Ring-AllReduce (Ueno & Yokota Fig. 1)
// ============================================================================
void hierarchical_ring_allreduce(float* buf, int total_count,
                                 const std::vector<MPI_Comm>& dim_comms) {
    int h = dim_comms.size();
    std::vector<int> slice_counts(h);
    int curr_count = total_count;

    // Phase 1: Hierarchical Reduce-Scatter down the dimensions (1 .. h-1)
    for (int d = 0; d < h - 1; ++d) {
        slice_counts[d] = curr_count;
        int dim_size;
        MPI_Comm_size(dim_comms[d], &dim_size);
        ring_reduce_scatter(buf, curr_count, dim_comms[d]);
        curr_count /= dim_size;
    }

    // Phase 2: Innermost Dimension Ring AllReduce (Reduce-Scatter + AllGather)
    slice_counts[h - 1] = curr_count;
    ring_reduce_scatter(buf, curr_count, dim_comms[h - 1]);
    ring_allgather(buf, curr_count, dim_comms[h - 1]);

    // Phase 3: Hierarchical AllGather back up the dimensions (h-2 down to 0)
    for (int d = h - 2; d >= 0; --d) {
        ring_allgather(buf, slice_counts[d], dim_comms[d]);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Parse hierarchy dimensions from command line: e.g., ./hier_allreduce 4 2
    std::vector<int> dims;
    int prod = 1;
    for (int i = 1; i < argc; ++i) {
        int d = std::atoi(argv[i]);
        dims.push_back(d);
        prod *= d;
    }
    if (dims.empty() || prod != world_size) {
        if (world_rank == 0) {
            std::cerr << "Usage: mpirun -np P ./hier_allreduce d1 d2 ... (where d1*d2*... == P)\n";
        }
        MPI_Finalize();
        return 1;
    }

    // Build Cartesian sub-communicators for each dimension (x, y, z, ...)
    int h = dims.size();
    std::vector<int> periods(h, 1);
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, h, dims.data(), periods.data(), 0, &cart_comm);

    std::vector<MPI_Comm> dim_comms(h);
    for (int d = 0; d < h; ++d) {
        std::vector<int> remain(h, 0);
        remain[d] = 1;
        MPI_Cart_sub(cart_comm, remain.data(), &dim_comms[d]);
    }

    // Test with 16 MB float buffer (4,194,304 floats) - divisible by powers of 2
    int count = 4 * 1024 * 1024; 
    std::vector<float> buf(count, 1.0f);

    // Warmup
    hierarchical_ring_allreduce(buf.data(), count, dim_comms);
    MPI_Barrier(MPI_COMM_WORLD);

    // Timed benchmark (10 iterations)
    int iters = 10;
    double start = MPI_Wtime();
    for (int i = 0; i < iters; ++i) {
        std::fill(buf.begin(), buf.end(), 1.0f);
        hierarchical_ring_allreduce(buf.data(), count, dim_comms);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double elapsed_ms = ((MPI_Wtime() - start) / iters) * 1000.0;

    // Verify correctness: every element should equal world_size
    bool ok = (std::fabs(buf[0] - world_size) < 1e-3 &&
               std::fabs(buf[count - 1] - world_size) < 1e-3);

    if (world_rank == 0) {
        double msg_mb = (count * sizeof(float)) / (1024.0 * 1024.0);
        std::cout << "Topology: ";
        for (size_t i = 0; i < dims.size(); ++i)
            std::cout << dims[i] << (i + 1 < dims.size() ? "x" : "");
        std::cout << " | Msg: " << msg_mb << " MiB"
                  << " | Avg Time: " << std::fixed << std::setprecision(3) << elapsed_ms << " ms"
                  << " | Verified: " << (ok ? "PASS" : "FAIL") << "\n";
    }

    for (int d = 0; d < h; ++d) MPI_Comm_free(&dim_comms[d]);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}