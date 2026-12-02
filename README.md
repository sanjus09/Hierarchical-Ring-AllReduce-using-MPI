# Hierarchical Ring-AllReduce in Pure MPI (CPU + InfiniBand)

Replication and extension of Ueno & Yokota (2019), *"Exhaustive Study of Hierarchical
AllReduce Patterns for Large Messages Between GPUs"*, implemented from scratch in pure
C++ / Intel MPI on a multi-node Xeon + InfiniBand FDR10 cluster.

## Hardware & Calibration
- **Nodes:** 4 healthy compute nodes (`compute00`–`compute03`), 2x Intel Xeon E5-2630 v4 (20 cores/node, 2 NUMA sockets)
- **Interconnect:** Mellanox ConnectX-3 InfiniBand FDR10 (40 Gbps)
- **Measured Parameters:** Intra-node `alpha = 1.05 us, BW = 3.48 GB/s`; Inter-node `alpha = 1.43 us, BW = 3.14 GB/s`

## Build & Run
```bash
make                 # Compiles all binaries into bin/
qsub pbs/run_calib.pbs
qsub pbs/run_replication.pbs
qsub pbs/run_adaptive.pbs
make plots           # Regenerates all 4 PNG figures in plots/
