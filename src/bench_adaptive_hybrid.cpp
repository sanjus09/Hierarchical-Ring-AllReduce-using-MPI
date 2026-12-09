#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const size_t MAX_BYTES = 128UL * 1024UL * 1024UL;
static const int MAX_LOCAL_RANKS = 32;

struct HybridContext {
    MPI_Comm shm_comm, inter_comm;
    MPI_Win win_in, win_out;
    float *in_ptrs[MAX_LOCAL_RANKS];
    float *out_ptr;
    float *ring_tmp;
    int shm_rank, shm_size;
    int inter_rank, inter_size;
    size_t max_padded;
};

static HybridContext g_ctx;

static void parallel_memcpy(float *__restrict__ dst, const float *__restrict__ src, size_t count) {
    if (count < 16384) {
        std::memcpy(dst, src, count * sizeof(float));
        return;
    }
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();
        size_t chunk = count / (size_t)nt;
        size_t start = (size_t)tid * chunk;
        size_t end = (tid == nt - 1) ? count : start + chunk;
        if (end > start) {
            std::memcpy(dst + start, src + start, (end - start) * sizeof(float));
        }
    }
}

static void hybrid_init(int world_rank) {
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &g_ctx.shm_comm);
    MPI_Comm_rank(g_ctx.shm_comm, &g_ctx.shm_rank);
    MPI_Comm_size(g_ctx.shm_comm, &g_ctx.shm_size);

    if (g_ctx.shm_size > MAX_LOCAL_RANKS) {
        if (world_rank == 0) std::fprintf(stderr, "Exceeded MAX_LOCAL_RANKS\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Comm_split(MPI_COMM_WORLD, g_ctx.shm_rank, world_rank, &g_ctx.inter_comm);
    MPI_Comm_rank(g_ctx.inter_comm, &g_ctx.inter_rank);
    MPI_Comm_size(g_ctx.inter_comm, &g_ctx.inter_size);

    size_t max_floats = MAX_BYTES / sizeof(float);
    size_t total_p = (size_t)g_ctx.shm_size * (size_t)g_ctx.inter_size;
    g_ctx.max_padded = ((max_floats + total_p - 1) / total_p) * total_p;

    float *local_in = NULL, *local_out = NULL;
    MPI_Aint in_bytes = (MPI_Aint)(g_ctx.max_padded * sizeof(float));
    MPI_Win_allocate_shared(in_bytes, sizeof(float), MPI_INFO_NULL,
                            g_ctx.shm_comm, &local_in, &g_ctx.win_in);

    MPI_Aint out_bytes = (g_ctx.shm_rank == 0) ? in_bytes : 0;
    MPI_Win_allocate_shared(out_bytes, sizeof(float), MPI_INFO_NULL,
                            g_ctx.shm_comm, &local_out, &g_ctx.win_out);

    MPI_Aint sz;
    int disp;
    for (int r = 0; r < g_ctx.shm_size; r++) {
        MPI_Win_shared_query(g_ctx.win_in, r, &sz, &disp, &g_ctx.in_ptrs[r]);
    }
    MPI_Win_shared_query(g_ctx.win_out, 0, &sz, &disp, &g_ctx.out_ptr);

    MPI_Win_lock_all(0, g_ctx.win_in);
    MPI_Win_lock_all(0, g_ctx.win_out);

    // NUMA-aware parallel first-touch
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < g_ctx.max_padded; i++) local_in[i] = 0.0f;

    size_t s_slice = g_ctx.max_padded / (size_t)g_ctx.shm_size;
    size_t s_start = (size_t)g_ctx.shm_rank * s_slice;
    size_t s_end = (g_ctx.shm_rank == g_ctx.shm_size - 1) ? g_ctx.max_padded : s_start + s_slice;
    #pragma omp parallel for schedule(static)
    for (size_t i = s_start; i < s_end; i++) g_ctx.out_ptr[i] = 0.0f;

    size_t max_chunk = (g_ctx.max_padded / (size_t)g_ctx.shm_size) / (size_t)g_ctx.inter_size;
    g_ctx.ring_tmp = (float *)std::malloc(max_chunk * sizeof(float));
    MPI_Barrier(MPI_COMM_WORLD);
}

static void hybrid_finalize() {
    std::free(g_ctx.ring_tmp);
    MPI_Win_unlock_all(g_ctx.win_in);
    MPI_Win_unlock_all(g_ctx.win_out);
    MPI_Win_free(&g_ctx.win_in);
    MPI_Win_free(&g_ctx.win_out);
    MPI_Comm_free(&g_ctx.inter_comm);
    MPI_Comm_free(&g_ctx.shm_comm);
}

static void hybrid_allreduce(const float *src, float *dst, size_t count,
                             bool adaptive_l2, double &t_rs, double &t_ring, double &t_ag) {
    int L = g_ctx.shm_size, r = g_ctx.shm_rank;
    int N = g_ctx.inter_size, ir = g_ctx.inter_rank;
    size_t total_p = (size_t)L * (size_t)N;
    size_t padded = ((count + total_p - 1) / total_p) * total_p;
    size_t slice1 = padded / (size_t)L;
    size_t start = (size_t)r * slice1;
    size_t end = start + slice1;

    // Phase 1: Intra-Node SHM Copy-In + OpenMP Reduce-Scatter (Assignment 4)
    double t0 = MPI_Wtime();
    parallel_memcpy(g_ctx.in_ptrs[r], src, count);
    for (size_t i = count; i < padded; i++) g_ctx.in_ptrs[r][i] = 0.0f;

    MPI_Win_sync(g_ctx.win_in);
    MPI_Barrier(g_ctx.shm_comm);

    float *__restrict__ out = g_ctx.out_ptr;
    if (L == 2) {
        const float *__restrict__ in0 = g_ctx.in_ptrs[0];
        const float *__restrict__ in1 = g_ctx.in_ptrs[1];
        #pragma omp parallel for schedule(static) if(slice1 >= 16384)
        for (size_t i = start; i < end; i++) out[i] = in0[i] + in1[i];
    } else if (L == 4) {
        const float *__restrict__ in0 = g_ctx.in_ptrs[0];
        const float *__restrict__ in1 = g_ctx.in_ptrs[1];
        const float *__restrict__ in2 = g_ctx.in_ptrs[2];
        const float *__restrict__ in3 = g_ctx.in_ptrs[3];
        #pragma omp parallel for schedule(static) if(slice1 >= 16384)
        for (size_t i = start; i < end; i++) out[i] = in0[i] + in1[i] + in2[i] + in3[i];
    } else {
        #pragma omp parallel for schedule(static) if(slice1 >= 16384)
        for (size_t i = start; i < end; i++) {
            float sum = 0.0f;
            for (int k = 0; k < L; k++) sum += g_ctx.in_ptrs[k][i];
            out[i] = sum;
        }
    }
    double t1 = MPI_Wtime();

    // Phase 2: Inter-Node OpenMP-Accelerated Ring-AllReduce across N nodes
    if (N > 1) {
        size_t chunk = slice1 / (size_t)N;
        size_t chunk_bytes = chunk * sizeof(float);
        float *my_slice = out + start;
        bool use_tree_l2 = adaptive_l2 && ((chunk_bytes < 8192) || (chunk_bytes >= 262144 && chunk_bytes <= 524288));
        if (use_tree_l2) {
            MPI_Allreduce(MPI_IN_PLACE, my_slice, (int)slice1, MPI_FLOAT, MPI_SUM, g_ctx.inter_comm);
        } else {
        float *__restrict__ tmp = g_ctx.ring_tmp;
        int left = (ir - 1 + N) % N;
        int right = (ir + 1) % N;

        for (int step = 0; step < N - 1; step++) {
            int s_idx = (ir - step + 2 * N) % N;
            int r_idx = (ir - step - 1 + 2 * N) % N;
            MPI_Sendrecv(my_slice + (size_t)s_idx * chunk, (int)chunk, MPI_FLOAT, right, 0,
                         tmp, (int)chunk, MPI_FLOAT, left, 0, g_ctx.inter_comm, MPI_STATUS_IGNORE);
            float *__restrict__ d = my_slice + (size_t)r_idx * chunk;
            #pragma omp parallel for schedule(static) if(chunk >= 16384)
            for (size_t i = 0; i < chunk; i++) d[i] += tmp[i];
        }
        for (int step = 0; step < N - 1; step++) {
            int s_idx = (ir - step + 1 + 2 * N) % N;
            int r_idx = (ir - step + 2 * N) % N;
            MPI_Sendrecv(my_slice + (size_t)s_idx * chunk, (int)chunk, MPI_FLOAT, right, 1,
                         my_slice + (size_t)r_idx * chunk, (int)chunk, MPI_FLOAT, left, 1,
                         g_ctx.inter_comm, MPI_STATUS_IGNORE);
        }
        }
    }
    double t2 = MPI_Wtime();

    // Phase 3: Intra-Node SHM AllGather Copy-Out (drops padded tail)
    MPI_Win_sync(g_ctx.win_out);
    MPI_Barrier(g_ctx.shm_comm);
    parallel_memcpy(dst, out, count);
    MPI_Barrier(g_ctx.shm_comm);
    double t3 = MPI_Wtime();

    t_rs = (t1 - t0) * 1000.0;
    t_ring = (t2 - t1) * 1000.0;
    t_ag = (t3 - t2) * 1000.0;
}

static double median_val(std::vector<double> &v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    size_t msg_bytes = (argc > 1) ? std::strtoull(argv[1], NULL, 10) : MAX_BYTES;
    std::string mode = (argc > 2) ? argv[2] : "hybrid";
    size_t count = msg_bytes / sizeof(float);

    int threads = omp_get_max_threads();
    MPI_Comm tmp_shm;
    int ppn = 1;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &tmp_shm);
    MPI_Comm_size(tmp_shm, &ppn);
    MPI_Comm_free(&tmp_shm);
    int nodes = world_size / ppn;
    int total_cores = world_size * threads;

    std::vector<float> sendbuf(count), recv_mpi(count, 0.0f), recv_hyb(count, 0.0f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; i++) {
        sendbuf[i] = (float)((world_rank % 7) + 1) * 0.25f + (float)(i % 13) * 0.01f;
    }

    const int WARMUP = 3;
    const int ITERS = (msg_bytes >= 16UL * 1024UL * 1024UL) ? 9 : 15;

    for (int w = 0; w < WARMUP; w++) {
        MPI_Allreduce(sendbuf.data(), recv_mpi.data(), (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    }
    std::vector<double> nat_times;
    for (int it = 0; it < ITERS; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Allreduce(sendbuf.data(), recv_mpi.data(), (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        double dt = (MPI_Wtime() - t0) * 1000.0, max_dt = 0.0;
        MPI_Reduce(&dt, &max_dt, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (world_rank == 0) nat_times.push_back(max_dt);
    }
    if (world_rank == 0 && mode != "adaptive") {
        const char *lbl = (mode == "native_pure") ? "NativeMPI_Pure" : "NativeMPI_Hybrid";
        std::printf("%d,%d,%d,%d,%zu,%s,0,%.4f,0,0,0,0.00e+00\n",
                    nodes, ppn, threads, total_cores, msg_bytes, lbl, median_val(nat_times));
        std::fflush(stdout);
    }
    if (mode != "native_pure") {
        hybrid_init(world_rank);

        double rs = 0, rg = 0, ag = 0;
        hybrid_allreduce(sendbuf.data(), recv_hyb.data(), count, (mode == "adaptive"), rs, rg, ag);

        double local_err = 0.0, global_err = 0.0;
        for (size_t i = 0; i < count; i++) {
            double e = std::fabs((double)recv_hyb[i] - (double)recv_mpi[i]);
            if (e > local_err) local_err = e;
        }
        MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        for (int w = 0; w < WARMUP; w++) {
            hybrid_allreduce(sendbuf.data(), recv_hyb.data(), count, (mode == "adaptive"), rs, rg, ag);
        }
        std::vector<double> tot_t, rs_t, rg_t, ag_t;
        for (int it = 0; it < ITERS; it++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            hybrid_allreduce(sendbuf.data(), recv_hyb.data(), count, (mode == "adaptive"), rs, rg, ag);
            double dt = (MPI_Wtime() - t0) * 1000.0;
            double m_dt = 0, m_rs = 0, m_rg = 0, m_ag = 0;
            MPI_Reduce(&dt, &m_dt, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(&rs, &m_rs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(&rg, &m_rg, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(&ag, &m_ag, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (world_rank == 0) {
                tot_t.push_back(m_dt); rs_t.push_back(m_rs);
                rg_t.push_back(m_rg);  ag_t.push_back(m_ag);
            }
        }
        size_t pad = ((count + (size_t)world_size - 1) / (size_t)world_size) * (size_t)world_size - count;
        if (world_rank == 0) {
            const char *hlbl = (mode == "adaptive") ? "Hybrid_Adaptive" : "Hybrid_Fixed_Ring";
            std::printf("%d,%d,%d,%d,%zu,%s,%zu,%.4f,%.4f,%.4f,%.4f,%.2e\n",
                        nodes, ppn, threads, total_cores, msg_bytes, hlbl, pad,
                        median_val(tot_t), median_val(rs_t), median_val(rg_t),
                        median_val(ag_t), global_err);
            std::fflush(stdout);
        }
        hybrid_finalize();
    }

    MPI_Finalize();
    return 0;
}
