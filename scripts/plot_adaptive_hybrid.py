import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = []
with open("results/adaptive_hybrid_140c.csv", newline="") as f:
    for r in csv.DictReader(f):
        rows.append({
            "Bytes": int(r["MsgBytes"]),
            "Mode": r["Mode"],
            "ms": float(r["Median_ms"]),
        })

sizes = sorted(set(r["Bytes"] for r in rows))
labels = ["16 KiB", "64 KiB", "256 KiB", "1 MiB", "4 MiB", "16 MiB", "64 MiB", "128 MiB"]

def get_vals(mode):
    m = {r["Bytes"]: r["ms"] for r in rows if r["Mode"] == mode}
    return [m[b] for b in sizes]

y_nat = get_vals("NativeMPI_Hybrid")
y_fix = get_vals("Hybrid_Fixed_Ring")
y_adp = get_vals("Hybrid_Adaptive")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=200)

# Panel A: Latency across 16 KiB - 128 MiB (log scale)
x = np.arange(len(sizes))
ax1.plot(x, y_nat, "^--", color="#ff7f0e", lw=2, ms=7, label="Native Intel MPI (14 ranks x 10T)")
ax1.plot(x, y_fix, "s:",  color="#d62728", lw=2, ms=6.5, label="Hybrid Fixed Ring (Before Selector)")
ax1.plot(x, y_adp, "o-",  color="#1f77b4", lw=2.5, ms=7, label="Unified Adaptive Hybrid (After Selector)")

# Highlight the 4 MiB Rendezvous fix
idx_4m = sizes.index(4194304)
ax1.annotate("Rendezvous Dip Fixed\n16.6 ms -> 7.2 ms (2.30x)",
             xy=(idx_4m, y_adp[idx_4m]), xytext=(idx_4m - 1.9, y_adp[idx_4m] * 0.14),
             arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.6),
             fontsize=8.5, fontweight="bold", color="#1f77b4",
             bbox=dict(boxstyle="round,pad=0.3", fc="#eef5fc", ec="#1f77b4", lw=0.8))

ax1.set_yscale("log")
ax1.set_title("140-Core AllReduce Latency: Before vs. After Adaptive Layer-2", fontsize=11, fontweight="bold")
ax1.set_xlabel("Message Size (7 Nodes x 2 Sockets x 10 OpenMP Threads)")
ax1.set_ylabel("Median AllReduce Time (ms, log scale)")
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.grid(True, which="both", linestyle=":", alpha=0.6)
ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

# Panel B: Speedup over Native Intel MPI (Before vs. After)
sp_fix = [n / f for n, f in zip(y_nat, y_fix)]
sp_adp = [n / a for n, a in zip(y_nat, y_adp)]

w = 0.36
ax2.bar(x - w/2, sp_fix, w, color="#d62728", alpha=0.8, label="Hybrid Fixed Ring (Before)")
ax2.bar(x + w/2, sp_adp, w, color="#1f77b4", alpha=0.95, label="Unified Adaptive Hybrid (After)")
ax2.axhline(1.0, color="black", linestyle="--", lw=1.2, label="Native Intel MPI Baseline (1.0x)")

for i, (sf, sa) in enumerate(zip(sp_fix, sp_adp)):
    ax2.text(i + w/2, sa + 0.08, f"{sa:.2f}x", ha="center", va="bottom",
             fontsize=8, fontweight="bold", color="#1f77b4")
    if i == idx_4m:
        ax2.text(i - w/2, sf + 0.08, f"{sf:.2f}x", ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color="#d62728")

ax2.set_title("Speedup vs. Native Intel MPI at 140 Cores (Higher is Better)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Message Size")
ax2.set_ylabel("Speedup over Native Intel MPI")
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_ylim(0, max(max(sp_fix), max(sp_adp)) * 1.18)
ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

plt.tight_layout()
plt.savefig("plots/fig_extension_adaptive_hybrid.png", dpi=200)
print("Saved plots/fig_extension_adaptive_hybrid.png")
