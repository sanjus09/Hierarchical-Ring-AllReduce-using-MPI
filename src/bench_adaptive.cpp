#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "topo_selector.hpp"

void ring_rs(float* buf, size_t count, MPI_Comm comm, std::vector<float>& tmp) {
    int p, r; MPI_Comm_size(comm, &p); MPI_Comm_rank(comm, &r);
    if (p <= 1) return;
    size_t chunk = count / p;
    int right = (r + 1) % p, left = (r - 1 + p) % p;
    for (int s = 0; s < p - 1; ++s) {
        int si = (r - s + p) % p, ri = (r - s - 1 + p) % p;
        MPI_Sendrecv(buf + si * chunk, (int)chunk, MPI_FLOAT, right, 0,
                     tmp.data(),       (int)chunk, MPI_FLOAT, left,  0,
                     comm, MPI_STATUS_IGNORE);
        float* dst = buf + ri * chunk;
        for (size_t i = 0; i < chunk; ++i) dst[i] += tmp[i];
    }
    int fi = (r + 1) % p;
    if (fi != 0) std::memmove(buf, buf + fi * chunk, chunk * sizeof(float));
}

void ring_ag(float* buf, size_t count, MPI_Comm comm) {
    int p, r; MPI_Comm_size(comm, &p); MPI_Comm_rank(comm, &r);
    if (p <= 1) return;
    size_t chunk = count / p;
    int right = (r + 1) % p, left = (r - 1 + p) % p, fi = (r + 1) % p;
    if (fi != 0) std::memmove(buf + fi * chunk, buf, chunk * sizeof(float));
    for (int s = 0; s < p - 1; ++s) {
        int si = (fi - s + p) % p, ri = (fi - s - 1 + p) % p;
        MPI_Sendrecv(buf + si * chunk, (int)chunk, MPI_FLOAT, right, 1,
                     buf + ri * chunk, (int)chunk, MPI_FLOAT, left,  1,
                     comm, MPI_STATUS_IGNORE);
    }
}

void hier_run(float* buf, size_t count, const std::vector<MPI_Comm>& comms,
              const std::vector<int>& dims, std::vector<float>& tmp) {
    int h = (int)dims.size(); size_t curr = count;
    for (int d = 0; d < h - 1; ++d) { ring_rs(buf, curr, comms[d], tmp); curr /= dims[d]; }
    ring_rs(buf, curr, comms[h - 1], tmp);
    ring_ag(buf, curr, comms[h - 1]);
    for (int d = h - 2; d >= 0; --d) { curr *= dims[d]; ring_ag(buf, curr, comms[d]); }
}

std::string topo_to_str(const std::vector<int>& d) {
    std::string s;
    for (size_t i = 0; i < d.size(); ++i) { if (i) s += "x"; s += std::to_string(d[i]); }
    return s;
}

double eval_hier(const std::vector<int>& dims, const std::vector<float>& orig,
                 const std::vector<float>& ref, std::vector<float>& buf,
                 std::vector<float>& tmp, int iters, double& max_err) {
    int h = (int)dims.size();
    std::vector<int> cd(dims.rbegin(), dims.rend()), per(h, 1);
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, h, cd.data(), per.data(), 0, &cart);
    std::vector<MPI_Comm> comms(h);
    for (int d = 0; d < h; ++d) {
        std::vector<int> rem(h, 0); rem[h - 1 - d] = 1;
        MPI_Cart_sub(cart, rem.data(), &comms[d]);
    }
    buf = orig;
    hier_run(buf.data(), orig.size(), comms, dims, tmp); // warmup + verify
    double lerr = 0.0;
    for (size_t i = 0; i < orig.size(); ++i)
        lerr = std::max(lerr, std::fabs((double)buf[i] - (double)ref[i]));
    MPI_Reduce(&lerr, &max_err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<double> times(iters);
    for (int it = 0; it < iters; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        hier_run(buf.data(), orig.size(), comms, dims, tmp);
        double dt = (MPI_Wtime() - t0) * 1000.0, gdt = 0.0;
        MPI_Allreduce(&dt, &gdt, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        times[it] = gdt;
    }
    for (int d = 0; d < h; ++d) MPI_Comm_free(&comms[d]);
    MPI_Comm_free(&cart);
    std::sort(times.begin(), times.end());
    return times[iters / 2];
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 3) { MPI_Finalize(); return 1; }
    size_t msg_bytes = std::strtoull(argv[1], nullptr, 10);
    int iters = std::atoi(argv[2]);
    size_t count = msg_bytes / sizeof(float);

    MPI_Comm shm; int ppn = 1;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
    MPI_Comm_size(shm, &ppn); MPI_Comm_free(&shm);

    std::vector<float> orig(count), buf(count), ref(count), tmp(count);
    for (size_t i = 0; i < count; ++i) orig[i] = (float)((rank + 1) * 0.5f + (i % 7) * 0.1f);

    // Native MPI median
    MPI_Allreduce(orig.data(), ref.data(), (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    std::vector<double> ntimes(iters);
    for (int it = 0; it < iters; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Allreduce(orig.data(), ref.data(), (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        double dt = (MPI_Wtime() - t0) * 1000.0, gdt = 0.0;
        MPI_Allreduce(&dt, &gdt, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        ntimes[it] = gdt;
    }
    std::sort(ntimes.begin(), ntimes.end());
    double nat_med = ntimes[iters / 2];
    if (rank == 0) printf("%zu,NativeMPI,native,%.4f,1.00x,0.00e+00\n", msg_bytes, nat_med);

    std::vector<std::pair<std::string, std::vector<int>>> modes = {
        {"Fixed_Flat",   {64}},
        {"Fixed_16x4",   {16, 4}},
        {"Fixed_8x8",    {8, 8}},
        {"Fixed_8x2x4",  {8, 2, 4}},
        {"Fixed_4x4x4",  {4, 4, 4}},
        {"Fixed_Raben",  {2, 2, 2, 2, 2, 2}},
        {"Adaptive",     select_best_topology(size, ppn, msg_bytes)}
    };
    for (size_t m = 0; m < modes.size(); ++m) {
        double merr = 0.0;
        double med = eval_hier(modes[m].second, orig, ref, buf, tmp, iters, merr);
        if (rank == 0)
            printf("%zu,%s,%s,%.4f,%.2fx,%.2e\n", msg_bytes, modes[m].first.c_str(),
                   topo_to_str(modes[m].second).c_str(), med, nat_med / med, merr);
    }
    MPI_Finalize();
    return 0;
}
