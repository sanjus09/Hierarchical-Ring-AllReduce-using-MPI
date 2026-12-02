import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Plot 1: Figure 5 Calibration (Bandwidth vs Message Size) ---
kb, intra_bw, inter_bw = [], [], []
with open("results/calibration_pingpong.csv") as f:
    for r in csv.DictReader(f):
        b = int(r["Bytes"])
        if b >= 64:
            kb.append(b / 1024.0)
            intra_bw.append(float(r["Intra_GBps"]))
            inter_bw.append(float(r["Inter_GBps"]))

plt.figure(figsize=(7.5, 4.8))
plt.plot(kb, intra_bw, "o-", linewidth=2, label="Intra-node (Shared RAM)")
plt.plot(kb, inter_bw, "s--", linewidth=2, label="Inter-node (InfiniBand FDR10)")
plt.annotate("Eager -> Rendezvous dip\n(256 KiB: 1.82 GB/s)",
             xy=(256, 1.82), xytext=(380, 1.15),
             arrowprops=dict(arrowstyle="->", color="crimson"),
             fontsize=9, color="crimson")
plt.xscale("log", base=2)
plt.xticks([0.0625, 1, 16, 256, 4096, 32768], ["64B", "1K", "16K", "256K", "4M", "32M"])
plt.xlabel("Message Size [KiB]")
plt.ylabel("Effective Bandwidth [GB/s]")
plt.title("Cluster Point-to-Point Calibration (Fig. 5 Equivalent)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("plots/fig5_calibration.png", dpi=200)

# --- Plot 2: Extension (Adaptive vs Fixed vs Native MPI across sizes) ---
data = {}
with open("results/adaptive_64p.csv") as f:
    for r in csv.DictReader(f):
        sz = int(r["MsgBytes"])
        data.setdefault(sz, {})[r["Mode"]] = (float(r["Median_ms"]), r["ChosenTopo"])

sizes = sorted(data.keys())
labels = ["16K", "64K", "256K", "1M", "4M", "16M", "64M", "128M"]
x = list(range(len(sizes)))

modes = [
    ("NativeMPI",   "Native Intel MPI",   "k:",  "x"),
    ("Fixed_Flat",  "Fixed Flat (64)",    "C0--","s"),
    ("Fixed_8x8",   "Fixed NUMA (8x8)",   "C2-.", "^"),
    ("Fixed_Raben", "Fixed Raben (2^6)",  "C1--","d"),
    ("Adaptive",    "Adaptive Selector",  "C3-", "o"),
]

plt.figure(figsize=(9, 5.2))
for key, lbl, sty, mk in modes:
    ys = [data[s][key][0] for s in sizes]
    lw = 2.6 if key == "Adaptive" else 1.5
    plt.plot(x, ys, sty, marker=mk, linewidth=lw, label=lbl)

# Annotate Adaptive's chosen topology at each size
for i, s in enumerate(sizes):
    t_ms, topo = data[s]["Adaptive"]
    short = "2^6" if topo == "2x2x2x2x2x2" else ("4x2^4" if topo == "4x2x2x2x2" else topo)
    dy = [-14, -15, -15, 10, -15, -15, -15, -15][i]
    plt.annotate(short, (i, t_ms), textcoords="offset points",
                 xytext=(0, dy), ha="center", fontsize=8, fontweight="bold", color="C3")

plt.yscale("log")
plt.ylim(0.018, 950)
plt.xticks(x, labels)
plt.xlabel("Message Size (64 Processes = 4 Nodes x 16 Cores)")
plt.ylabel("Median AllReduce Time [ms] (log scale)")
plt.title("Extension: Adaptive Topology Selector vs. Fixed Topologies & Native MPI")
plt.grid(True, which="both", alpha=0.25)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("plots/fig_extension_adaptive.png", dpi=200)
print("Saved plots/fig5_calibration.png and plots/fig_extension_adaptive.png")
