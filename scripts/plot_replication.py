import csv

# Measured cluster parameters
ALPHA_INTRA    = 1.05e-6   # s (ping-pong)
ALPHA_INTER    = 1.43e-6   # s (ping-pong)
BW_INTRA_16C   = 1.17e9    # B/s per core (sustained 16-core intra-node + unpipelined add)
BW_NIC_DUPLEX  = 2.35e9    # B/s per direction (full-duplex Sendrecv on 3.14 GB/s IB FDR10)

def predict_ms(dims, msg_bytes, ppn=16, s=1):
    total_t = 0.0
    stride = 1
    for p_i in dims:
        chunk = msg_bytes / stride
        is_intra = (stride * p_i <= ppn)
        alpha = ALPHA_INTRA if is_intra else ALPHA_INTER
        if is_intra:
            bw_eff = BW_INTRA_16C
        else:
            k_nic = min(ppn, stride)  # exact ranks/node crossing InfiniBand
            bw_eff = min(BW_INTRA_16C, BW_NIC_DUPLEX / k_nic)
        total_t += 2.0 * s * alpha * (p_i - 1) + 2.0 * (chunk / p_i) * (p_i - 1) / bw_eff
        stride *= p_i
    return total_t * 1000.0

rows = []
with open("results/paper_replication_128mb.csv") as f:
    for r in csv.DictReader(f):
        dims = [int(x) for x in r["Topology"].split("x")]
        r["Procs"] = int(r["Procs"])
        r["MsgBytes"] = int(r["MsgBytes"])
        for k in ["NativeMPI_ms", "HierTotal_ms", "RS_ms", "AR_ms", "AG_ms"]:
            r[k] = float(r[k])
        r["Pred_ms"] = predict_ms(dims, r["MsgBytes"])
        r["Dims"] = dims
        rows.append(r)

print(f"{'Procs':>5} {'Topology':<12} {'Actual_ms':>10} {'Model_ms':>10} {'Native_ms':>10} {'Err%':>7}")
for r in rows:
    err = 100.0 * (r["Pred_ms"] - r["HierTotal_ms"]) / r["HierTotal_ms"]
    print(f"{r['Procs']:>5} {r['Topology']:<12} {r['HierTotal_ms']:>10.2f} {r['Pred_ms']:>10.2f} {r['NativeMPI_ms']:>10.2f} {err:>+6.1f}%")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Figure 4: 64-process stacked phase breakdown + model markers
r64 = [r for r in rows if r["Procs"] == 64]
labels = [r["Topology"] for r in r64]
rs = [r["RS_ms"] for r in r64]
ar = [r["AR_ms"] for r in r64]
ag = [r["AG_ms"] for r in r64]
pred64 = [r["Pred_ms"] for r in r64]
x = range(len(labels))

plt.figure(figsize=(10, 5))
plt.bar(x, rs, label="Reduce-Scatter", color="#2b6cb0")
plt.bar(x, ar, bottom=rs, label="AllReduce (Outer)", color="#dd6b20")
plt.bar(x, ag, bottom=[a+b for a,b in zip(rs, ar)], label="AllGather", color="#2f855a")
plt.plot(x, pred64, "ko-", linewidth=1.5, label="Analytical Model")
nat_med = sorted(r["NativeMPI_ms"] for r in r64)[len(r64)//2]
plt.axhline(nat_med, color="red", linestyle="--", label=f"Native MPI Median ({nat_med:.0f} ms)")
plt.xticks(x, labels, rotation=35, ha="right")
plt.ylabel("Time [ms]")
plt.ylim(0, 630)
plt.title("64-Process Hierarchical Ring-AllReduce Breakdown (128 MiB)")
plt.legend()
plt.tight_layout()
plt.savefig("plots/fig4_breakdown_64p.png", dpi=200)

# Figure 3: Scaling (16, 32, 64 procs)
procs_list = [16, 32, 64]
flat_act, hier_act, hier_mod, nat_act = [], [], [], []
for p in procs_list:
    sub = [r for r in rows if r["Procs"] == p]
    flat = [r for r in sub if len(r["Dims"]) == 1][0]
    best = min([r for r in sub if len(r["Dims"]) > 1], key=lambda z: z["HierTotal_ms"])
    flat_act.append(flat["HierTotal_ms"])
    hier_act.append(best["HierTotal_ms"])
    hier_mod.append(best["Pred_ms"])
    nat_act.append(sorted(r["NativeMPI_ms"] for r in sub)[len(sub)//2])

plt.figure(figsize=(7, 5))
plt.plot(procs_list, nat_act, "s--", label="Native Intel MPI")
plt.plot(procs_list, flat_act, "o--", label="Flat Ring-AllReduce (1D)")
plt.plot(procs_list, hier_act, "o-", label="Best Hierarchical (Measured)")
plt.plot(procs_list, hier_mod, "^-", label="Performance Model (Predicted)")
plt.xticks(procs_list)
plt.xlabel("# of Processes")
plt.ylabel("Time [ms]")
plt.title("Scaling Comparison at 128 MiB (16 to 64 Processes)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/fig3_scaling_128mb.png", dpi=200)
print("\nUpdated plots/fig3_scaling_128mb.png and plots/fig4_breakdown_64p.png")
