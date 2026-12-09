# Hierarchical Ring-AllReduce in MPI & Hybrid SHM+OpenMP (CPU + InfiniBand)

Replication and CPU-native extension of Ueno & Yokota (2019), *"Exhaustive Study of Hierarchical AllReduce Patterns for Large Messages Between GPUs"*, implemented from scratch in C++, Intel MPI, and OpenMP on a 7-node Xeon + InfiniBand FDR10 cluster.

## Overview & Contributions

1. **Pure-MPI Paper Replication (4 Nodes, 64 Cores):** Replicated Ueno & Yokota's N-dimensional hierarchical Ring-AllReduce and calibrated $\alpha$–$\beta$ performance model across 16–64 processes at 128 MiB, achieving **1.37×** speedup over 1D Flat Ring and **1.56×** over Native Intel MPI (~89% of the analytical hardware ceiling).
2. **Extension 1 — Pure-MPI Dynamic Topology Selector:** Built an analytical, hardware-aligned topology selector (`include/topo_selector.hpp`) adapting ring hierarchies across message sizes (16 KiB–128 MiB), exposing how unmodeled InfiniBand Eager→Rendezvous transitions degrade mid-size ring chunks.
3. **Extension 2 — Hybrid MPI-3 Shared Memory + OpenMP & Non-Power-of-2 Scaling (7 Nodes, 140 Cores):** Replaced intra-node MPI message passing (Layer 1) with persistent MPI-3 shared memory (`MPI_Win_allocate_shared`) and OpenMP threads (2 NUMA-pinned ranks/node × 10 threads), paired with lightweight zero-padding (4–12 floats) on Layer 2 to utilize all 7 healthy nodes (20–140 cores) and bypass Intel MPI's odd-node sawtooth penalty.
4. **Unified Adaptive Hybrid AllReduce:** Added a Rendezvous- and latency-aware Layer-2 selector to the hybrid engine (`src/bench_adaptive_hybrid.cpp`), eliminating the 4 MiB InfiniBand Rendezvous dip (**16.60 ms → 7.23 ms**, **2.30×** faster than fixed hybrid and **1.55×** over Native MPI).

## Hardware & Interconnect Calibration

- **Cluster Nodes:** 7 healthy compute nodes (`compute00`–`compute06`; `compute07` unreachable via SSH), 2× Intel Xeon E5-2630 v4 per node (20 cores/node, 2 NUMA sockets × 10 cores, **140 total cores**).
  - Power-of-2 pure-MPI replication uses 4 nodes × 16 cores (`compute00`–`compute03`, 64 cores).
  - Hybrid + zero-padded extension scales across 1–7 nodes × 20 cores (20–140 cores).
- **Interconnect:** Mellanox ConnectX-3 InfiniBand FDR10 (40 Gbps).
- **Measured Ping-Pong Parameters (`results/calibration_pingpong.csv`):**
  - **Intra-node (Shared RAM):** $\alpha = 1.05\ \mu\text{s}$, peak BW $= 3.48\ \text{GB/s}$.
  - **Inter-node (InfiniBand FDR10):** $\alpha = 1.43\ \mu\text{s}$, peak BW $= 3.14\ \text{GB/s}$, with an **Eager→Rendezvous bandwidth dip to 1.82 GB/s at 256 KiB**.

## Key Results

### 1. Pure-MPI Replication at 128 MiB (4 Nodes, 64 Cores)
- **Native Intel MPI (median):** `528.52 ms`
- **1D Flat Ring (`64`):** `464.65 ms`
- **Best Hierarchical (`4×4×2×2` / `8×2×4` / `8×8`):** `338.07 ms` (**1.37×** vs. Flat Ring, **1.56×** vs. Native MPI; analytical model: `300.8 ms`)

### 2. Hybrid SHM+OpenMP + Zero-Padding Scaling at 128 MiB (1–7 Nodes, 20–140 Cores)

| Nodes (Cores) | Pad (Floats) | Native MPI (Pure 20 ppn) | Native MPI (Hybrid 2 ppn) | **Hybrid SHM+Ring (Ours)** | Speedup vs. Native Hybrid | Speedup vs. Native Pure |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (20)** | 0 | 285.29 ms | 89.39 ms | **21.32 ms** | **4.19×** | **13.38×** |
| **2 (40)** | 0 | 600.71 ms | 235.95 ms | **102.57 ms** | **2.30×** | **5.86×** |
| **3 (60)** | 4 | 740.54 ms | 370.42 ms | **122.64 ms** | **3.02×** | **6.04×** |
| **4 (80)** | 0 | 830.88 ms | 265.15 ms | **141.85 ms** | **1.87×** | **5.86×** |
| **5 (100)** | 8 | 906.89 ms | 416.91 ms | **151.12 ms** | **2.76×** | **6.00×** |
| **6 (120)** | 4 | 844.59 ms | 392.05 ms | **161.73 ms** | **2.42×** | **5.22×** |
| **7 (140)** | 12 | 1018.60 ms | 420.95 ms | **178.33 ms** | **2.36×** | **5.71×** |

At 4 nodes, Hybrid SHM+OpenMP (`141.85 ms` on 80 cores) is **2.38× faster** than our best pure-MPI hierarchical implementation (`338.07 ms` on 64 cores) while utilizing 25% more cores.

### 3. Unified Adaptive Hybrid Sweep at 140 Cores (Before vs. After Layer-2 Selector)

| Message Size | Native Intel MPI (14×10T) | Hybrid Fixed Ring (Before) | **Unified Adaptive Hybrid (After)** | Speedup vs. Native | Max Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **16 KiB** | 0.057 ms | 0.066 ms | **0.059 ms** | 0.97× | `0.00e+00` |
| **64 KiB** | 0.180 ms | 0.125 ms | **0.135 ms** | **1.33×** | `0.00e+00` |
| **256 KiB** | 0.624 ms | 0.256 ms | **0.258 ms** | **2.42×** | `1.91e-06` |
| **1 MiB** | 3.205 ms | 0.827 ms | **0.813 ms** | **3.94×** | `1.91e-06` |
| **4 MiB** | 11.214 ms | 16.600 ms *(dip)* | **7.225 ms** | **1.55×** *(2.30× vs. Fixed)* | `0.00e+00` |
| **16 MiB** | 51.145 ms | 47.784 ms | **44.645 ms** | **1.15×** | `1.91e-06` |
| **64 MiB** | 242.026 ms | 119.088 ms | **124.452 ms** | **1.94×** | `1.91e-06` |
| **128 MiB** | 416.188 ms | 159.658 ms | **178.092 ms** | **2.34×** | `1.91e-06` |

## Repository Structure

```text
├── include/
│   └── topo_selector.hpp          # Analytical hardware-aligned topology selector (Pure-MPI)
├── src/
│   ├── prototype_hier_allreduce.cpp # Week 1–2 single-node hierarchical prototype
│   ├── bench_calibration.cpp      # Point-to-point intra/inter-node ping-pong calibration
│   ├── bench_allreduce.cpp        # Pure-MPI N-dimensional hierarchical replication benchmark
│   ├── bench_adaptive.cpp         # Pure-MPI adaptive selector benchmark (median timing)
│   ├── bench_hybrid.cpp           # Hybrid MPI-3 SHM + OpenMP + zero-padded ring (1–7 nodes)
│   └── bench_adaptive_hybrid.cpp  # Unified Adaptive Hybrid benchmark (Rendezvous-aware L2)
├── pbs/                           # PBS cluster job scripts for all benchmarks & node checks
├── results/                       # Raw CSV outputs (size_sweep_64p.csv = early mean-timed run)
├── scripts/                       # Python/Matplotlib scripts to regenerate all figures
├── plots/                         # All 6 publication-ready PNG figures
├── Makefile                       # Builds all 5 benchmark binaries and regenerates all 6 plots
└── PROMPTS.md                     # Development and debugging log
```

## Build & Run

```bash
# Compile all 5 C++ / MPI / OpenMP binaries into bin/
make

# Submit benchmarks on the PBS cluster
qsub pbs/run_calib.pbs
qsub pbs/run_replication.pbs
qsub pbs/run_adaptive.pbs
qsub pbs/run_hybrid.pbs
qsub pbs/run_adaptive_hybrid.pbs

# Regenerate all 6 PNG figures in plots/ from results/*.csv
make plots
```

## Generated Figures

| Figure | Source CSV(s) | Description |
| :--- | :--- | :--- |
| `plots/fig5_calibration.png` | `calibration_pingpong.csv` | Intra-node RAM vs. InfiniBand FDR10 bandwidth curves & 256 KiB Rendezvous dip |
| `plots/fig3_scaling_128mb.png` | `paper_replication_128mb.csv` | 16–64 process scaling at 128 MiB vs. analytical model & Native MPI |
| `plots/fig4_breakdown_64p.png` | `paper_replication_128mb.csv` | 64-process stacked phase breakdown (`RS`, `AR`, `AG`) across 11 topologies |
| `plots/fig_extension_adaptive.png` | `adaptive_64p.csv` | Pure-MPI dynamic topology selector across 16 KiB–128 MiB (64 cores) |
| `plots/fig_extension_hybrid.png` | `hybrid_scaling_128mb.csv`, `hybrid_sizes_140c.csv` | 1–7 node (20–140 core) hybrid scaling & fixed-ring 140-core size sweep |
| `plots/fig_extension_adaptive_hybrid.png` | `adaptive_hybrid_140c.csv` | Before vs. After Layer-2 adaptive selector at 140 cores (4 MiB dip fixed) |
