import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
CA = os.path.join(ROOT, "results", "cross_arch")
PLOTS = os.path.join(ROOT, "results", "plots")
os.makedirs(PLOTS, exist_ok=True)


def load_phase2(gpu_dir):
    path = os.path.join(CA, gpu_dir, f"final_phase2_{gpu_dir}.csv")
    with open(path) as f:
        return list(csv.DictReader(f))


def best_row(rows, batch, kernel):
    sub = [r for r in rows if int(r["batch"]) == batch and r["kernel"] == kernel]
    return min(sub, key=lambda r: float(r["median_us"]))


def get_row(rows, batch, kernel, splits=None):
    for r in rows:
        if int(r["batch"]) == batch and r["kernel"] == kernel:
            if splits is None or int(r["splits"]) == splits:
                return r
    raise KeyError((batch, kernel, splits))


def plot_b32_headline(p2):
    gpus = [("a100_sm80", "A100 80GB PCIe\n(sm_80)"),
            ("h100_sm90", "H100 80GB HBM3\n(sm_90)"),
            ("b200_sm100", "NVIDIA B200\n(sm_100)")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(gpus))
    w = 0.14

    series = [
        ("int8_loadonly", "INT8 Load-Only Floor", "#2ca02c"),
        ("reg_prefetch",  "INT8 dp4a reg_prefetch (best sp)", "#d94801"),
        ("orig_dp4a",     "INT8 dp4a orig (best sp)", "#fdae6b"),
        ("flashinfer_best", "FlashInfer FP16 (best SIMT/TC)", "#08519c"),
        ("padded_tc_fp16",  "Padded TC FP16", "#6baed6"),
        ("pytorch_sdpa_fp16", "PyTorch SDPA (enable_gqa)", "#7f7f7f"),
    ]

    vals = {k: [] for k, _, _ in series}
    best_fp16 = []
    for gdir, _ in gpus:
        rows = p2[gdir]
        vals["int8_loadonly"].append(float(get_row(rows, 32, "int8_loadonly")["median_us"]))
        vals["reg_prefetch"].append(float(best_row(rows, 32, "reg_prefetch")["median_us"]))
        vals["orig_dp4a"].append(float(best_row(rows, 32, "orig_dp4a")["median_us"]))
        fi_s = float(get_row(rows, 32, "flashinfer_fp16_simt")["median_us"])
        fi_t = float(get_row(rows, 32, "flashinfer_fp16_tc")["median_us"])
        vals["flashinfer_best"].append(min(fi_s, fi_t))
        ptc = float(get_row(rows, 32, "padded_tc_fp16")["median_us"])
        sdpa = float(get_row(rows, 32, "pytorch_sdpa_fp16")["median_us"])
        vals["padded_tc_fp16"].append(ptc)
        vals["pytorch_sdpa_fp16"].append(sdpa)
        best_fp16.append(min(fi_s, fi_t, ptc, sdpa))

    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series))
    for (k, lbl, col), off in zip(series, offsets):
        bars = ax1.bar(x + off, vals[k], width=w, label=lbl, color=col, edgecolor="#222", lw=0.5)
        for bar, v in zip(bars, vals[k]):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 10, f"{v:.0f}",
                     ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[1] for g in gpus], fontsize=9.5)
    ax1.set_ylabel("Cold Latency (µs, B=32, S=8192)", fontsize=10)
    ax1.set_title("B=32 Batched Decode: Best-vs-Best Across HBM GPUs", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(vals["pytorch_sdpa_fp16"]) * 1.18)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel 2: Speedup vs Best FP16 & % of INT8 load floor
    speedups = [fp / rp for fp, rp in zip(best_fp16, vals["reg_prefetch"])]
    floor_pct = [100.0 * ld / rp for ld, rp in zip(vals["int8_loadonly"], vals["reg_prefetch"])]

    b_sp = ax2.bar(x - 0.18, speedups, width=0.34, color="#d94801", edgecolor="#222", lw=0.6,
                   label="Speedup vs Best FP16 Baseline")
    ax2.axhline(1.0, color="#333", ls="--", lw=1.1, label="Parity (1.0×)")
    ax2_r = ax2.twinx()
    b_fl = ax2_r.bar(x + 0.18, floor_pct, width=0.34, color="#2ca02c", edgecolor="#222", lw=0.6,
                     label="% of INT8 Load-Only Floor")

    for bar, v in zip(b_sp, speedups):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}×",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color="#a63603")
    for bar, v in zip(b_fl, floor_pct):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%",
                   ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1b7837")

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[1] for g in gpus], fontsize=9.5)
    ax2.set_ylabel("Speedup vs Best FP16 Baseline", fontsize=10, color="#a63603")
    ax2_r.set_ylabel("INT8 Bus Efficiency (% of Load Floor)", fontsize=10, color="#1b7837")
    ax2.set_ylim(0, 2.05)
    ax2_r.set_ylim(0, 105)
    ax2.set_title("Wins on A100 (1.53×) & H100 (1.62×), Loses on B200 (0.80×)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    plt.tight_layout()
    out = os.path.join(PLOTS, "final_b32_cross_arch.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("saved", out)


def plot_diagnosis_and_ncu(p2):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: 5-rung ladder on H100 & B200 (B=32, sp=8) + reg_prefetch
    def load_ladder(gdir):
        p = os.path.join(CA, gdir, f"ladder_{gdir}.csv")
        with open(p) as f:
            rs = [r for r in csv.DictReader(f) if int(r["batch"]) == 32]
        return {r["rung"]: float(r["us"]) for r in rs}

    lh, lb = load_ladder("h100_sm90"), load_ladder("b200_sm100")
    rungs = ["r1_load_only", "r2_load_unpack_v", "r3_dp4a_qk", "r4_online_softmax", "r5_full_dp4a_attn"]
    rlbls = ["R1:\nLoad Only", "R2:\n+V Unpack", "R3:\n+dp4a QK", "R4:\n+Softmax", "R5:\nFull orig", "Fix:\nreg_prefetch"]
    yh = [lh[r] for r in rungs] + [float(get_row(p2["h100_sm90"], 32, "reg_prefetch", 8)["median_us"])]
    yb = [lb[r] for r in rungs] + [float(get_row(p2["b200_sm100"], 32, "reg_prefetch", 8)["median_us"])]

    x = np.arange(len(rlbls))
    b1 = ax1.bar(x - 0.18, yh, width=0.35, color="#3182bd", edgecolor="#222", lw=0.6, label="H100 (sm_90)")
    b2 = ax1.bar(x + 0.18, yb, width=0.35, color="#e6550d", edgecolor="#222", lw=0.6, label="B200 (sm_100)")
    for bar, v in list(zip(b1, yh)) + list(zip(b2, yb)):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 6, f"{v:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rlbls, fontsize=8.5)
    ax1.set_ylabel("Latency (µs, B=32, sp=8)", fontsize=10)
    ax1.set_title("5-Rung Cost Ladder vs. Register Prefetch Fix", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 410)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=9)

    # Right: NCU before/after (verified final_phase2 *_ncu.txt values)
    gpus = ["A100 PCIe", "H100 HBM3", "B200"]
    ls_orig = [63.15, 69.00, 71.41]
    ls_pref = [35.31, 46.19, 24.73]
    iss_orig = [41.81, 37.89, 30.53]
    iss_pref = [53.05, 64.59, 58.09]

    x2 = np.arange(len(gpus))
    w = 0.19
    bars = [
        (x2 - 1.5 * w, ls_orig,  "#de2d26", "long_scoreboard (orig)"),
        (x2 - 0.5 * w, ls_pref,  "#fc9272", "long_scoreboard (prefetch)"),
        (x2 + 0.5 * w, iss_orig, "#9ecae1", "issue_active (orig)"),
        (x2 + 1.5 * w, iss_pref, "#08519c", "issue_active (prefetch)"),
    ]
    for pos, vals, col, lbl in bars:
        bs = ax2.bar(pos, vals, width=w, color=col, edgecolor="#222", lw=0.5, label=lbl)
        for bar, v in zip(bs, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(gpus, fontsize=9.5)
    ax2.set_ylabel("% of Warp / Issue Cycles (ncu, B=32, sp=8)", fontsize=10)
    ax2.set_title("Nsight Compute: Prefetch Cuts Scoreboard Stalls", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 85)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    out = os.path.join(PLOTS, "final_diagnosis_ladder_ncu.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("saved", out)


def plot_b1_and_splits(p2):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: B=1 cold gap decomposition vs FlashInfer & SDPA
    gpus = [("a100_sm80", "A100 PCIe"), ("h100_sm90", "H100 HBM3"), ("b200_sm100", "B200")]
    ld, s1_ov, s2_gap, fi, sd = [], [], [], [], []
    for gdir, _ in gpus:
        rows = p2[gdir]
        l_v = float(get_row(rows, 1, "int8_loadonly")["median_us"])
        s1_v = float(get_row(rows, 1, "reg_pref_stage1_alone")["median_us"])
        fu_v = float(get_row(rows, 1, "reg_pref_full_kernel")["median_us"])
        ld.append(l_v)
        s1_ov.append(s1_v - l_v)
        s2_gap.append(fu_v - s1_v)
        fi.append(float(get_row(rows, 1, "flashinfer_fp16")["median_us"]))
        sd.append(float(get_row(rows, 1, "pytorch_sdpa_fp16")["median_us"]))

    x = np.arange(len(gpus))
    ax1.bar(x - 0.22, ld, width=0.28, color="#2ca02c", edgecolor="#222", lw=0.5, label="INT8 Load-Only Floor")
    ax1.bar(x - 0.22, s1_ov, bottom=ld, width=0.28, color="#fd8d3c", edgecolor="#222", lw=0.5, label="Stage 1 Overhead")
    ax1.bar(x - 0.22, s2_gap, bottom=np.array(ld) + np.array(s1_ov), width=0.28, color="#e31a1c", edgecolor="#222", lw=0.5, label="Stage 2 + Launch Gap")
    ax1.bar(x + 0.10, fi, width=0.22, color="#08519c", edgecolor="#222", lw=0.5, label="FlashInfer FP16")
    ax1.bar(x + 0.34, sd, width=0.22, color="#7f7f7f", edgecolor="#222", lw=0.5, label="PyTorch SDPA FP16")

    for i in range(len(gpus)):
        tot = ld[i] + s1_ov[i] + s2_gap[i]
        ax1.text(x[i] - 0.22, tot + 0.8, f"{tot:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.text(x[i] + 0.10, fi[i] + 0.8, f"{fi[i]:.1f}", ha="center", va="bottom", fontsize=8.2)
        ax1.text(x[i] + 0.34, sd[i] + 0.8, f"{sd[i]:.1f}", ha="center", va="bottom", fontsize=8.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[1] for g in gpus], fontsize=9.5)
    ax1.set_ylabel("Cold Latency (µs, B=1, S=8192)", fontsize=10)
    ax1.set_title("B=1 Cold: Stage 2 + Launch Gap Causes Loss vs. FP16", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 48)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8)

    # Right: B=32 split sweep (orig vs reg_prefetch)
    splits = [2, 4, 8, 16, 32, 64]
    styles = [
        ("a100_sm80",  "A100", "#1f77b4"),
        ("h100_sm90",  "H100", "#2ca02c"),
        ("b200_sm100", "B200", "#d94801"),
    ]
    for gdir, name, col in styles:
        rows = p2[gdir]
        y_o = [float(get_row(rows, 32, "orig_dp4a", sp)["median_us"]) for sp in splits]
        y_p = [float(get_row(rows, 32, "reg_prefetch", sp)["median_us"]) for sp in splits]
        ax2.plot(splits, y_o, marker="o", ls="--", color=col, alpha=0.55, lw=1.6, label=f"{name} orig")
        ax2.plot(splits, y_p, marker="s", ls="-", color=col, lw=2.2, label=f"{name} reg_prefetch")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(splits)
    ax2.set_xticklabels([str(sp) for sp in splits])
    ax2.set_xlabel("Split-K Count (B=32, S=8192)", fontsize=10)
    ax2.set_ylabel("Latency (µs, log scale)", fontsize=10)
    ax2.set_title("B=32 Split Sweep: sp=8 (H100/B200) & sp=32 (A100) Optimal", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(ncol=2, fontsize=8, loc="upper right")

    plt.tight_layout()
    out = os.path.join(PLOTS, "final_b1_and_splits.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    p2 = {g: load_phase2(g) for g in ("a100_sm80", "h100_sm90", "b200_sm100")}
    plot_b32_headline(p2)
    plot_diagnosis_and_ncu(p2)
    plot_b1_and_splits(p2)