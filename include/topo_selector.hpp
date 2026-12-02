#ifndef TOPO_SELECTOR_HPP
#define TOPO_SELECTOR_HPP
#include <algorithm>
#include <vector>

// Measured efficiency curve from bench_calibration.cpp (Fig. 5)
inline double bw_efficiency(double bytes, bool is_intra) {
    if (is_intra) {
        if (bytes < 4096)  return 0.35;
        if (bytes < 16384) return 0.70;
        return 1.00;
    }
    if (bytes < 4096)    return 0.25;
    if (bytes < 16384)   return 0.58;
    if (bytes < 65536)   return 0.90;
    if (bytes < 524288)  return 0.62; // Eager->Rendezvous dip at 256 KiB
    if (bytes < 2097152) return 0.85;
    return 1.00;
}

inline void gen_factors(int rem, std::vector<int>& cur,
                        std::vector<std::vector<int>>& out) {
    if (rem == 1) { out.push_back(cur); return; }
    for (int f = 2; f <= rem; ++f) {
        if (rem % f == 0) {
            cur.push_back(f);
            gen_factors(rem / f, cur, out);
            cur.pop_back();
        }
    }
}

inline bool is_hw_aligned(const std::vector<int>& dims, int ppn) {
    if (dims.size() == 1) return true; // allow 1D flat ring on single-node
    int stride = 1;
    int socket = std::max(1, ppn / 2);
    for (size_t d = 0; d < dims.size(); ++d) {
        int next_s = stride * dims[d];
        // Reject mixed intra/inter rings that do not start on a socket/node boundary
        if (stride < socket && next_s > ppn) return false;
        stride = next_s;
    }
    return true;
}

inline double score_topology(const std::vector<int>& dims, size_t msg_bytes, int ppn) {
    const double ALPHA_INTRA = 1.05e-6, ALPHA_INTER = 5.00e-6;
    const double BW_SOCKET   = 1.24e9,  BW_NODE = 1.06e9, BW_NIC = 2.35e9;
    int h = (int)dims.size(), stride = 1;
    double total_t = 0.0;
    for (int d = 0; d < h; ++d) {
        int p_i = dims[d];
        double chunk = (double)msg_bytes / stride;
        double step_bytes = chunk / p_i;
        bool is_intra = (stride * p_i <= ppn);
        double alpha = is_intra ? ALPHA_INTRA : ALPHA_INTER;
        double bw_eff = 0.0;
        if (is_intra) {
            bw_eff = (stride * p_i <= ppn / 2) ? BW_SOCKET : BW_NODE;
        } else {
            int k_nic = std::min(ppn, stride);
            bw_eff = std::min(BW_NODE, BW_NIC / k_nic);
            if (d == 0 && p_i > ppn) bw_eff *= 0.50; // Flat ring long-chain stall
        }
        bw_eff *= bw_efficiency(step_bytes, is_intra);
        double ring_t = 2.0 * alpha * (p_i - 1) + 2.0 * step_bytes * (p_i - 1) / bw_eff;
        // L3-resident copy vs. 16-core saturated DRAM copy (> 2 MiB per core)
        double bw_copy = (step_bytes <= 2097152.0) ? 8.0e9 : 2.0e9;
        double copy_t  = (h > 1) ? (2.0 * step_bytes / bw_copy) : 0.0;
        total_t += ring_t + copy_t;
        stride *= p_i;
    }
    return total_t * 1000.0;
}

inline std::vector<int> select_best_topology(int total_procs, int ppn, size_t msg_bytes) {
    std::vector<std::vector<int>> cands;
    std::vector<int> cur;
    gen_factors(total_procs, cur, cands);
    std::vector<int> best(1, total_procs);
    double best_t = 1e18;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!is_hw_aligned(cands[i], ppn)) continue;
        double t = score_topology(cands[i], msg_bytes, ppn);
        if (t < best_t) { best_t = t; best = cands[i]; }
    }
    return best;
}
#endif
