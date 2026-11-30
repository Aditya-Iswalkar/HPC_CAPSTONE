
"""Generate all graphs and an auto-filled results summary from the raw CSVs.

    python plot_results.py
    python plot_results.py --cpu-csv ../../member_1_resnet_cpu/results/experiment_results.csv
    python plot_results.py --cpu-epoch-time 412.5 --cpu-label "Apple M4, 10 threads"

Every number in every graph comes from results/*.csv - nothing is typed in.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

# Fixed colour per entity (never by rank), colour-blind-checked palette
COLORS = {"FP32": "#257de0", "AMP_FP16": "#f47230", "AMP_BF16": "#00b894", "CPU": "#6a4ce2"}
LABELS = {"FP32": "GPU FP32", "AMP_FP16": "GPU AMP FP16", "AMP_BF16": "GPU AMP BF16"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def _save(fig, name):
    os.makedirs(config.GRAPHS_DIR, exist_ok=True)
    path = os.path.join(config.GRAPHS_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def _order(precisions):
    pref = ["FP32", "AMP_FP16", "AMP_BF16"]
    return [p for p in pref if p in set(precisions)]


def bar_chart(names, values, errors, colors, ylabel, title, fname, fmt="{:.1f}", subtitle=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, yerr=errors, color=colors, width=0.55, capsize=5,
                  edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT, "elinewidth": 1})
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    color=TEXT, fontsize=9, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=18 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=8, va="bottom")
    ax.grid(axis="x", visible=False)
    top = max(values) if len(values) else 0
    ax.set_ylim(0, top * 1.18 if top > 0 else 1)
    _save(fig, fname)


def plot_main(epochs, summary, comp, gpu):
    precs = _order(summary["precision"])
    names = [LABELS[p] for p in precs]
    cols = [COLORS[p] for p in precs]
    c = comp.set_index("precision").loc[precs]
    sub = f"{gpu} | batch 128 | mean of epochs 2-N, error bar = std"

    err = c["std_epoch_time_within_run_s"].fillna(0).values
    bar_chart(names, c["mean_epoch_time_s"].values, err, cols, "Seconds per epoch",
              "Training time per epoch (lower is better)", "01_epoch_time_fp32_vs_amp.png",
              "{:.1f} s", sub)
    bar_chart(names, c["throughput_img_s"].values, None, cols, "Images / second",
              "Training throughput (higher is better)", "02_throughput_fp32_vs_amp.png",
              "{:,.0f}", sub)
    bar_chart(names, c["peak_mem_allocated_mb"].values, None, cols, "Peak allocated memory (MB)",
              "Peak GPU memory during training (lower is better)", "03_peak_memory_fp32_vs_amp.png",
              "{:,.0f} MB", "torch.cuda.max_memory_allocated(), batch 128")
    if "speedup_vs_fp32" in c:
        bar_chart(names, c["speedup_vs_fp32"].values, None, cols, "Speedup vs FP32 (x)",
                  "Speedup over the FP32 baseline", "04_speedup_vs_fp32.png", "{:.2f}x",
                  "speedup = FP32 epoch time / mode epoch time")

    # Per-epoch curves (trial 1 of each precision)
    first = epochs[epochs["trial"] == epochs["trial"].min()]
    for metric, ylabel, title, fname in [
        ("train_time_s", "Seconds", "Epoch time across training", "05_epoch_time_per_epoch.png"),
        ("train_loss", "Cross-entropy loss", "Training loss by epoch", "06_training_loss.png"),
        ("test_acc_pct", "Test accuracy (%)", "Test accuracy by epoch", "07_test_accuracy.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for p in precs:
            d = first[first["precision"] == p].sort_values("epoch")
            ax.plot(d["epoch"], d[metric], color=COLORS[p], lw=2, marker="o", ms=5, label=LABELS[p])
            last = d.iloc[-1]
            ax.annotate(f"{last[metric]:.2f}", (last["epoch"], last[metric]), xytext=(6, 0),
                        textcoords="offset points", va="center", color=TEXT, fontsize=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.set_xticks(sorted(first["epoch"].unique()))
        ax.legend(loc="best")
        _save(fig, fname)

    # Where does an epoch go: data wait vs compute (host-side estimate)
    fig, ax = plt.subplots(figsize=(6, 4))
    steady = first[first["epoch"] > 1] if first["epoch"].max() > 1 else first
    g = steady.groupby("precision")[["train_time_s", "data_wait_s"]].mean().loc[precs]
    ax.bar(names, g["train_time_s"] - g["data_wait_s"], color=cols, width=0.55,
           edgecolor="white", linewidth=2, label="GPU compute + launch (rest of epoch)")
    ax.bar(names, g["data_wait_s"], bottom=g["train_time_s"] - g["data_wait_s"], color="#9c9c9c",
           width=0.55, edgecolor="white", linewidth=2, label="Waiting for next batch (DataLoader)")
    for i, (t, w) in enumerate(zip(g["train_time_s"], g["data_wait_s"])):
        ax.annotate(f"{100*w/t:.0f}% waiting", (i, t), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=8)
    ax.set_ylabel("Seconds per epoch")
    ax.set_title("Epoch time breakdown", loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, g["train_time_s"].max() * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    _save(fig, "08_epoch_breakdown_data_wait.png")


def plot_gpu_monitor(summary):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    drew = False
    main_runs = summary[summary["trial"] == summary["trial"].min()]
    for _, r in main_runs.iterrows():
        f = os.path.join(config.GPU_MONITOR_DIR, f"{r['run_id']}.csv")
        if not os.path.exists(f):
            continue
        m = pd.read_csv(f, skipinitialspace=True)
        if m.empty:
            continue
        util = pd.to_numeric(m["gpu_util_pct"], errors="coerce")
        secs = range(len(util))
        ax.plot([s * config.GPU_SAMPLE_INTERVAL_MS / 1000 for s in secs], util, lw=1.5,
                color=COLORS.get(r["precision"], MUTED), label=LABELS.get(r["precision"], r["precision"]))
        drew = True
    if not drew:
        plt.close(fig)
        return
    ax.set_ylim(0, 105)
    ax.set_xlabel("Seconds since training started (includes per-epoch evaluation)")
    ax.set_ylabel("GPU utilisation (%)")
    ax.set_title("GPU utilisation over the run (nvidia-smi, 1 s samples)", loc="left")
    ax.legend(loc="lower right")
    _save(fig, "09b_gpu_utilisation_timeline.png")


def plot_sweep():
    f = os.path.join(config.RESULTS_DIR, "throughput_sweep.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for p in _order(s["precision"]):
        d = s[s["precision"] == p].sort_values("batch_size")
        ax.errorbar(d["batch_size"], d["throughput_mean_img_s"], yerr=d["throughput_std_img_s"],
                    color=COLORS[p], lw=2, marker="o", ms=6, capsize=4, label=LABELS[p])
    if {"FP32", "AMP_FP16"} <= set(s["precision"]):
        f = s[s["precision"] == "FP32"].set_index("batch_size")["throughput_mean_img_s"]
        a = s[s["precision"] == "AMP_FP16"].set_index("batch_size")["throughput_mean_img_s"]
        for bs in a.index.intersection(f.index):
            ax.annotate(f"{a[bs]/f[bs]:.2f}x", (bs, a[bs]), xytext=(0, 8), textcoords="offset points",
                        ha="center", color=TEXT, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(s["batch_size"].unique()))
    ax.set_ylim(0, s["throughput_mean_img_s"].max() * 1.15)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Images / second")
    ax.set_title("Compute-only throughput vs batch size", loc="left", pad=18)
    ax.text(0, 1.015, "synthetic data already on the GPU: no DataLoader, no host-to-device copy",
            transform=ax.transAxes, color=MUTED, fontsize=8, va="bottom")
    ax.legend()
    _save(fig, "10_throughput_vs_batch_size.png")


def plot_gpu_util_bars(summary):
    if "gpu_util_mean_pct" not in summary or summary["gpu_util_mean_pct"].isna().all():
        return
    precs = _order(summary["precision"])
    g = summary.groupby("precision")["gpu_util_mean_pct"].mean().loc[precs]
    bar_chart([LABELS[p] for p in precs], list(g.values), None, [COLORS[p] for p in precs],
              "Mean GPU utilisation (%)", "GPU utilisation during training",
              "09_gpu_utilisation_mean.png", "{:.1f}%",
              "nvidia-smi utilization.gpu, 1 s samples, mean over the whole run")


def plot_workers(results_dir):
    """Optional experiment: DataLoader workers 2 (main) vs 0 (workers0)."""
    path = os.path.join(results_dir, "run_summary.csv")
    s = pd.read_csv(path)
    w0, main = s[s["tag"] == "workers0"], s[s["tag"] == "main"]
    if w0.empty or main.empty:
        return
    precs = [p for p in _order(w0["precision"]) if p in set(main["precision"])]
    import numpy as np
    x = np.arange(len(precs))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for off, data, lab, alpha in [(-0.17, main, "2 workers + pinned memory (main runs)", 1.0),
                                  (0.17, w0, "0 workers (Member 1's setting)", 0.45)]:
        vals = [data[data["precision"] == p]["mean_epoch_time_s"].mean() for p in precs]
        bars = ax.bar(x + off, vals, width=0.32, color=[COLORS[p] for p in precs], alpha=alpha,
                      edgecolor="white", linewidth=2, label=lab)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f} s", (b.get_x() + b.get_width() / 2, v), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=TEXT, fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[p] for p in precs])
    ax.set_ylabel("Seconds per epoch")
    ax.set_title("Effect of DataLoader workers on epoch time", loc="left", pad=18)
    ax.text(0, 1.015, "lighter bar = images prepared in the main process; mean of epochs 2-N",
            transform=ax.transAxes, color=MUTED, fontsize=8, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8)
    _save(fig, "12_dataloader_workers_effect.png")


def plot_kernel_breakdown():
    path = os.path.join(config.PROFILING_DIR, "profile_kernel_breakdown.csv")
    if not os.path.exists(path):
        return
    d = pd.read_csv(path).set_index("precision")
    precs = _order(d.index)
    parts = [("tensor_core_ms", "Tensor Core kernels (FP16)", "#f47230"),
             ("gemm_fp32_ms", "FP32 GEMM kernels (CUDA cores)", "#257de0"),
             ("winograd_fp32_ms", "FP32 Winograd conv kernels", "#6a4ce2"),
             ("layout_transpose_ms", "NCHW<->NHWC layout transposes", "#ec4647"),
             ("batchnorm_ms", "BatchNorm kernels", "#00b894"),
             ("other_ms", "Other kernels (ReLU, add, optimiser, ...)", "#9c9c9c")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bottom = [0.0] * len(precs)
    for col, lab, colr in parts:
        vals = [d.loc[p, col] / d.loc[p, "steps"] for p in precs]
        if sum(vals) == 0:
            continue
        ax.bar([LABELS[p] for p in precs], vals, bottom=bottom, color=colr, width=0.5,
               edgecolor="white", linewidth=2, label=lab)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, t in enumerate(bottom):
        ax.annotate(f"{t:.1f} ms/step", (i, t), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=9, fontweight="bold")
    ax.set_ylabel("GPU kernel time per training step (ms)")
    ax.set_title("Where the GPU time goes (PyTorch Profiler)", loc="left", pad=18)
    ax.text(0, 1.015, "5 profiled steps, batch 128; profiler annotations excluded",
            transform=ax.transAxes, color=MUTED, fontsize=8, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    _save(fig, "13_profiler_kernel_breakdown.png")


def plot_bf16_emulated(results_dir):
    """BF16 on a GPU without BF16 Tensor Cores (e.g. T4) - kept out of the main comparison."""
    s = pd.read_csv(os.path.join(results_dir, "run_summary.csv"))
    bf = s[s["tag"].astype(str).str.startswith("bf16")]
    main = s[s["tag"] == "main"]
    if bf.empty or main.empty:
        return
    rows = [(LABELS[p], main[main["precision"] == p]["mean_epoch_time_s"].mean(), COLORS[p])
            for p in _order(main["precision"])]
    rows.append(("GPU AMP BF16\n(emulated on this GPU)", bf["mean_epoch_time_s"].mean(), COLORS["AMP_BF16"]))
    bar_chart([r[0] for r in rows], [r[1] for r in rows], None, [r[2] for r in rows],
              "Seconds per epoch", "BF16 without BF16 Tensor Cores", "14_bf16_emulated.png", "{:.1f} s",
              f"{bf['gpu_name'].iloc[0]}: no native BF16 support, so BF16 is far slower than FP32")


def load_cpu_baseline(args):
    """Return (label, epoch_time_s) for Member 1's best CPU result, if given."""
    if args.cpu_epoch_time:
        return args.cpu_label or "CPU (Member 1)", float(args.cpu_epoch_time)
    if args.cpu_csv and os.path.exists(args.cpu_csv):
        d = pd.read_csv(args.cpu_csv)
        cols = {c.lower(): c for c in d.columns}
        tcol = next((cols[c] for c in cols if "average_epoch" in c or "avg_epoch" in c
                     or "mean_epoch" in c), None)
        if tcol is None:
            print("Could not find an average-epoch-time column in", args.cpu_csv)
            return None
        best = d.loc[d[tcol].idxmin()]
        thr = next((cols[c] for c in cols if "thread" in c), None)
        label = f"CPU best ({int(best[thr])} threads)" if thr else "CPU best"
        return args.cpu_label or label, float(best[tcol])
    return None


def plot_cpu_vs_gpu(comp, cpu):
    if cpu is None:
        return None
    label, cpu_t = cpu
    precs = _order(comp["precision"])
    c = comp.set_index("precision").loc[precs]
    names = [label] + [LABELS[p] for p in precs]
    times = [cpu_t] + list(c["mean_epoch_time_s"])
    cols = [COLORS["CPU"]] + [COLORS[p] for p in precs]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, times, color=cols, width=0.55, edgecolor="white", linewidth=2)
    for b, t in zip(bars, times):
        ax.annotate(f"{t:.1f} s\n{cpu_t/t:.1f}x", (b.get_x() + b.get_width() / 2, t), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=TEXT, fontsize=8, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylabel("Seconds per epoch (log scale)")
    ax.set_title("CPU vs GPU: time per epoch (x = speedup vs CPU)", loc="left", pad=18)
    ax.set_ylim(min(times) / 2, max(times) * 4)
    ax.text(0, 1.015, "different hardware: Member 1 Apple M4 CPU vs Colab NVIDIA GPU; same model & settings",
            transform=ax.transAxes, color=MUTED, fontsize=8, va="bottom")
    ax.grid(axis="x", visible=False)
    _save(fig, "11_cpu_vs_gpu_epoch_time.png")
    rows = [{"device": n, "epoch_time_s": round(t, 3), "speedup_vs_cpu": round(cpu_t / t, 2)}
            for n, t in zip(names, times)]
    pd.DataFrame(rows).to_csv(os.path.join(config.RESULTS_DIR, "cpu_vs_gpu.csv"), index=False)
    return rows


def write_summary_md(comp, gpu, cpu_rows):
    lines = [f"# Results summary (auto-generated from results/*.csv)\n",
             f"GPU: **{gpu}**. Steady-state values are the mean of epochs 2 to N.\n",
             "| Mode | Epoch time (s) | Throughput (img/s) | Speedup vs FP32 | Peak alloc (MB) | "
             "Final test acc (%) | Best test acc (%) | Best-acc diff vs FP32 (pp) | Mean GPU util (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    comp = comp.set_index("precision").loc[_order(comp["precision"])].reset_index()
    for _, r in comp.iterrows():
        lines.append(f"| {LABELS.get(r['precision'], r['precision'])} | {r['mean_epoch_time_s']:.2f} "
                     f"± {r['std_epoch_time_within_run_s']:.2f} | {r['throughput_img_s']:,.0f} | "
                     f"{r.get('speedup_vs_fp32', float('nan')):.2f}x | {r['peak_mem_allocated_mb']:,.0f} | "
                     f"{r['final_test_acc_pct']:.2f} | {r['best_test_acc_pct']:.2f} | "
                     f"{r.get('best_test_acc_diff_pp', float('nan')):+.2f} | "
                     f"{r.get('gpu_util_mean_pct', float('nan'))} |")
    lines.append("\nPeak memory = max over epochs 2-N (epoch 1 of a fresh process also holds a one-off "
                 "cuDNN autotuning workspace). Test accuracy swings by several points between epochs "
                 "(fixed learning rate, no schedule), so the best-epoch value is the fairer comparison.")
    if cpu_rows:
        lines += ["\n## CPU vs GPU\n", "| Device | Epoch time (s) | Speedup vs CPU |", "|---|---:|---:|"]
        lines += [f"| {r['device']} | {r['epoch_time_s']:.2f} | {r['speedup_vs_cpu']:.1f}x |" for r in cpu_rows]
    path = os.path.join(config.RESULTS_DIR, "results_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--cpu-csv", default=None, help="Member 1 results CSV")
    p.add_argument("--cpu-epoch-time", type=float, default=None, help="Member 1 best avg epoch time (s)")
    p.add_argument("--cpu-label", default=None)
    a = p.parse_args()

    epochs = pd.read_csv(os.path.join(config.RESULTS_DIR, "epoch_metrics.csv"))
    summary = pd.read_csv(os.path.join(config.RESULTS_DIR, "run_summary.csv"))
    epochs, summary = epochs[epochs["tag"] == a.tag], summary[summary["tag"] == a.tag]
    # Always rebuild the comparison so late runs (e.g. optional BF16) are included
    from benchmark import build_comparison
    comp = build_comparison(config.RESULTS_DIR, a.tag)
    gpu = summary["gpu_name"].iloc[0]

    plot_main(epochs, summary, comp, gpu)
    plot_gpu_monitor(summary)
    plot_gpu_util_bars(summary)
    plot_sweep()
    plot_workers(config.RESULTS_DIR)
    plot_kernel_breakdown()
    plot_bf16_emulated(config.RESULTS_DIR)
    cpu_rows = plot_cpu_vs_gpu(comp, load_cpu_baseline(a))
    write_summary_md(comp, gpu, cpu_rows)


if __name__ == "__main__":
    main()
