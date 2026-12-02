#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void ring_reduce_scatter(float* buf, size_t count, MPI_Comm comm, std::vector<float>& tmp) {
    int p, r;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    if (p <= 1) return;
    size_t chunk = count / p;
    int right = (r + 1) % p, left = (r - 1 + p) % p;
    for (int step = 0; step < p - 1; ++step) {
        int s_idx = (r - step + p) % p;
        int r_idx = (r - step - 1 + p) % p;
        MPI_Sendrecv(buf + s_idx * chunk, (int)chunk, MPI_FLOAT, right, 0,
                     tmp.data(),          (int)chunk, MPI_FLOAT, left,  0,
                     comm, MPI_STATUS_IGNORE);
        float* dst = buf + r_idx * chunk;
        for (size_t i = 0; i < chunk; ++i) dst[i] += tmp[i];
    }
    int f_idx = (r + 1) % p;
    if (f_idx != 0) std::memmove(buf, buf + f_idx * chunk, chunk * sizeof(float));
}

void ring_allgather(float* buf, size_t count, MPI_Comm comm) {
    int p, r;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &r);
    if (p <= 1) return;
    size_t chunk = count / p;
    int right = (r + 1) % p, left = (r - 1 + p) % p, f_idx = (r + 1) % p;
    if (f_idx != 0) std::memmove(buf + f_idx * chunk, buf, chunk * sizeof(float));
    for (int step = 0; step < p - 1; ++step) {
        int s_idx = (f_idx - step + p) % p;
        int r_idx = (f_idx - step - 1 + p) % p;
        MPI_Sendrecv(buf + s_idx * chunk, (int)chunk, MPI_FLOAT, right, 1,
                     buf + r_idx * chunk, (int)chunk, MPI_FLOAT, left,  1,
                     comm, MPI_STATUS_IGNORE);
    }
}

void hier_allreduce(float* buf, size_t count, const std::vector<MPI_Comm>& comms,
                    const std::vector<int>& dims, std::vector<float>& tmp,
                    double& t_rs, double& t_ar, double& t_ag) {
    int h = (int)dims.size();
    size_t curr = count;
    double t0 = MPI_Wtime();
    for (int d = 0; d < h - 1; ++d) {
        ring_reduce_scatter(buf, curr, comms[d], tmp);
        curr /= dims[d];
    }
    double t1 = MPI_Wtime();
    ring_reduce_scatter(buf, curr, comms[h - 1], tmp);
    ring_allgather(buf, curr, comms[h - 1]);
    double t2 = MPI_Wtime();
    for (int d = h - 2; d >= 0; --d) {
        curr *= dims[d];
        ring_allgather(buf, curr, comms[d]);
    }
    double t3 = MPI_Wtime();
    t_rs += (t1 - t0); t_ar += (t2 - t1); t_ag += (t3 - t2);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 4) {
        if (rank == 0) printf("Usage: %s <msg_bytes> <iters> <p1> [p2] ...\n", argv[0]);
        MPI_Finalize(); return 1;
    }
    size_t msg_bytes = std::strtoull(argv[1], nullptr, 10);
    int iters = std::atoi(argv[2]);
    size_t count = msg_bytes / sizeof(float);

    std::vector<int> dims;
    int prod = 1;
    std::string topo;
    for (int i = 3; i < argc; ++i) {
        int d = std::atoi(argv[i]);
        dims.push_back(d); prod *= d;
        if (!topo.empty()) topo += "x";
        topo += std::to_string(d);
    }
    if (prod != size || count % size != 0) {
        if (rank == 0) printf("Error: product(%d)!=size(%d) or count not divisible\n", prod, size);
        MPI_Finalize(); return 1;
    }

    int h = (int)dims.size();
    std::vector<int> cdims(dims.rbegin(), dims.rend()), periods(h, 1);
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, h, cdims.data(), periods.data(), 0, &cart);
    std::vector<MPI_Comm> comms(h);
    for (int d = 0; d < h; ++d) {
        std::vector<int> rem(h, 0); rem[h - 1 - d] = 1;
        MPI_Cart_sub(cart, rem.data(), &comms[d]);
    }

    char my_h[MPI_MAX_PROCESSOR_NAME], root_h[MPI_MAX_PROCESSOR_NAME];
    int hlen; MPI_Get_processor_name(my_h, &hlen);
    std::strcpy(root_h, my_h);
    MPI_Bcast(root_h, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, comms[0]);
    int same = (std::strcmp(my_h, root_h) == 0) ? 1 : 0, l1_intra = 0;
    MPI_Allreduce(&same, &l1_intra, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    std::vector<float> orig(count), buf(count), ref(count), tmp(count);
    for (size_t i = 0; i < count; ++i) orig[i] = (float)((rank + 1) * 0.5f + (i % 7) * 0.1f);

    MPI_Allreduce(orig.data(), ref.data(), (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int it = 0; it < iters; ++it)
        MPI_Allreduce(orig.data(), ref.data(), (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double nat_ms = ((MPI_Wtime() - t0) / iters) * 1000.0;

    double d1 = 0, d2 = 0, d3 = 0, lerr = 0, merr = 0;
    buf = orig;
    hier_allreduce(buf.data(), count, comms, dims, tmp, d1, d2, d3);
    for (size_t i = 0; i < count; ++i) {
        double e = std::fabs((double)buf[i] - (double)ref[i]);
        if (e > lerr) lerr = e;
    }
    MPI_Reduce(&lerr, &merr, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double t_rs = 0, t_ar = 0, t_ag = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    for (int it = 0; it < iters; ++it)
        hier_allreduce(buf.data(), count, comms, dims, tmp, t_rs, t_ar, t_ag);
    MPI_Barrier(MPI_COMM_WORLD);
    double h_ms = ((MPI_Wtime() - t1) / iters) * 1000.0;

    if (rank == 0)
        printf("%d,%s,%zu,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.2fx,%.2e\n",
               size, topo.c_str(), msg_bytes, l1_intra ? "YES" : "NO",
               nat_ms, h_ms, (t_rs / iters) * 1e3, (t_ar / iters) * 1e3,
               (t_ag / iters) * 1e3, nat_ms / h_ms, merr);

    for (int d = 0; d < h; ++d) MPI_Comm_free(&comms[d]);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
