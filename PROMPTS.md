# Development & AI Assistance Log

## Workflow Summary
1. **Cluster Discovery & Calibration:** Checked hardware (`lscpu`, `ibstat`, `pbsnodes`) and built `src/bench_calibration.cpp` to extract intra-node and inter-node alpha/beta curves.
2. **Multi-Node Replication:** Built `src/bench_allreduce.cpp` with reversed `MPI_Cart_create` axis ordering so Layer 1 maps to contiguous intra-node ranks, plus phase timers (`RS`, `AR`, `AG`) and verification against `MPI_Allreduce`.
3. **Analytical Modeling:** Implemented Ueno & Yokota's alpha-beta model in `scripts/plot_replication.py`, correcting NIC contention scaling (`k_nic = min(ppn, stride)`) and sustained 16-core intra-node bandwidth.
4. **Adaptive Extension:** Built `include/topo_selector.hpp` and `src/bench_adaptive.cpp` using median timing across iterations to dynamically select hardware-aligned topologies from 16 KiB to 128 MiB.

## Manual Debugging & Key Fixes Applied
- **PBS Routing & Launch Fix:** Discovered `~/bin/qsub` routes jobs through `student3` and Intel MPI requires `-bootstrap ssh -hosts` rather than `-bootstrap pbs`.
- **Node Isolation:** Diagnosed silent multi-node hangs to SSH auth failure on `compute07.local`; pinned jobs to `compute00`–`compute03`.
- **Selector Refinement:** Fixed an early scoring bug where mixed rings (`2x32`) gamed NIC sharing by enforcing socket/node alignment and modeling L3 vs. DRAM copy costs.
