import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "Nodes": int(r["Nodes"]),
                "Cores": int(r["TotalCores"]),
                "Bytes": int(r["MsgBytes"]),
                "Mode": r["Mode"],
                "ms": float(r["Median_ms"]),
            })
    return rows

scale = load_csv("results/hybrid_scaling_128mb.csv")
sizes = load_csv("results/hybrid_sizes_140c.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

# --- Panel A: 128 MiB Scaling from 20 to 140 cores (1 to 7 nodes) ---
cores = sorted(set(r["Cores"] for r in scale))
def get_series(data, key, mode):
    m = {r[key]: r["ms"] for r in data if r["Mode"] == mode}
    return [m[k] for k in sorted(m.keys())]

y_pure = get_series(scale, "Cores", "NativeMPI_Pure")
y_nhyb = get_series(scale, "Cores", "NativeMPI_Hybrid")
y_hyb  = get_series(scale, "Cores", "Hybrid_SHM_Ring")

ax1.plot(cores, y_pure, "s--", color="#d62728", lw=2, ms=6, label="Native Intel MPI (20 ranks/node)")
ax1.plot(cores, y_nhyb, "^--", color="#ff7f0e", lw=2, ms=7, label="Native Intel MPI (2 ranks/node)")
ax1.plot(cores, y_hyb,  "o-",  color="#1f77b4", lw=2.5, ms=7, label="Hybrid SHM+OpenMP Ring (Ours)")

# Reference point: previous Pure-MPI Hierarchical best (64 cores, 4 nodes = ~338 ms)
ax1.scatter([64], [338.0], color="#2ca02c", marker="D", s=70, zorder=5,
            label="Prev. Pure-MPI Hier. (64c, 4 nodes)")

offsets = {20: (14, -4), 60: (0, -26), 80: (0, 14), 100: (0, -26), 140: (-4, -26)}
for c, yh, yn, yp in zip(cores, y_hyb, y_nhyb, y_pure):
    if c in offsets:
        dx, dy = offsets[c]
        ax1.annotate(f"{yn/yh:.1f}x\n({yp/yh:.1f}x pure)",
                     xy=(c, yh), xytext=(dx, dy),
                     textcoords="offset points", ha="left" if c == 20 else "center",
                     fontsize=7.5, color="#1f77b4", fontweight="bold")

ax1.set_title("128 MiB Scaling Across All 7 Nodes (Non-Power-of-2 Included)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Total CPU Cores (20 cores/node: 2 NUMA sockets x 10 cores)")
ax1.set_ylabel("Median AllReduce Time (ms) — Lower is Better")
ax1.set_xticks(cores)
ax1.set_xticklabels([f"{c}\n({c//20}N)" for c in cores])
ax1.set_ylim(0, max(y_pure) * 1.12)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

# --- Panel B: 140-Core Message Size Sweep (256 KiB to 128 MiB) ---
b_list = sorted(set(r["Bytes"] for r in sizes))
b_labels = ["256 KiB", "1 MiB", "4 MiB", "16 MiB", "64 MiB", "128 MiB"]
s_nhyb = get_series(sizes, "Bytes", "NativeMPI_Hybrid")
s_hyb  = get_series(sizes, "Bytes", "Hybrid_SHM_Ring")

x = np.arange(len(b_list))
w = 0.36
ax2.bar(x - w/2, s_nhyb, w, color="#ff7f0e", alpha=0.85, label="Native Intel MPI (14 ranks x 10T)")
ax2.bar(x + w/2, s_hyb,  w, color="#1f77b4", alpha=0.95, label="Hybrid SHM+OpenMP Ring (Ours)")

for i, (yn, yh) in enumerate(zip(s_nhyb, s_hyb)):
    sp = yn / yh
    col = "#1f77b4" if sp >= 1.0 else "#d62728"
    ax2.text(i, max(yn, yh) * 1.18, f"{sp:.2f}x", ha="center", fontsize=8.5,
             fontweight="bold", color=col)

ax2.set_yscale("log")
ax2.set_title("7-Node (140-Core) Message Size Sweep (Log Scale)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Message Size")
ax2.set_ylabel("Median AllReduce Time (ms, log scale)")
ax2.set_xticks(x)
ax2.set_xticklabels(b_labels)
ax2.set_ylim(0.1, max(s_nhyb) * 3.0)
ax2.grid(True, which="both", axis="y", linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

plt.tight_layout()
plt.savefig("plots/fig_extension_hybrid.png", dpi=200)
print("Saved plots/fig_extension_hybrid.png")
