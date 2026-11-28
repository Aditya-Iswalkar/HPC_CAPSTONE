"""Main experiment: GPU FP32 vs GPU AMP FP16 (optionally BF16).

Runs every precision for config.NUM_TRIALS full trainings with identical
settings, then writes results/comparison.csv with speedup, time reduction,
memory saving and accuracy difference relative to the FP32 baseline.

    python benchmark.py                     # FP32 + AMP_FP16, 10 epochs each
    python benchmark.py --trials 2          # repeat each configuration twice
    python benchmark.py --include-bf16      # add the optional BF16 run
"""

import argparse
import os

import pandas as pd
import torch

import config
from train import run_training
from utils import native_bf16_supported


def build_comparison(results_dir, tag="main"):
    path = os.path.join(results_dir, "run_summary.csv")
    df = pd.read_csv(path)
    df = df[df["tag"] == tag]
    if df.empty:
        return None
    g = df.groupby("precision").agg(
        runs=("run_id", "count"),
        mean_epoch_time_s=("mean_epoch_time_s", "mean"),
        std_epoch_time_within_run_s=("std_epoch_time_s", "mean"),
        std_epoch_time_across_runs_s=("mean_epoch_time_s", "std"),
        total_train_time_s=("total_train_time_s", "mean"),
        throughput_img_s=("mean_throughput_img_s", "mean"),
        final_test_acc_pct=("final_test_acc_pct", "mean"),
        best_test_acc_pct=("best_test_acc_pct", "mean"),
        final_train_loss=("final_train_loss", "mean"),
        peak_mem_allocated_mb=("peak_mem_allocated_mb", "mean"),
        peak_mem_reserved_mb=("peak_mem_reserved_mb", "mean"),
    ).reset_index()
    if "gpu_util_mean_pct" in df:
        g = g.merge(df.groupby("precision")["gpu_util_mean_pct"].mean().reset_index(), on="precision")
    if "FP32" in set(g["precision"]):
        base = g[g["precision"] == "FP32"].iloc[0]
        g["speedup_vs_fp32"] = (base["mean_epoch_time_s"] / g["mean_epoch_time_s"]).round(3)
        g["time_reduction_pct"] = ((base["mean_epoch_time_s"] - g["mean_epoch_time_s"])
                                   / base["mean_epoch_time_s"] * 100).round(2)
        g["memory_reduction_pct"] = ((base["peak_mem_allocated_mb"] - g["peak_mem_allocated_mb"])
                                     / base["peak_mem_allocated_mb"] * 100).round(2)
        g["test_acc_diff_pp"] = (g["final_test_acc_pct"] - base["final_test_acc_pct"]).round(3)
        g["best_test_acc_diff_pp"] = (g["best_test_acc_pct"] - base["best_test_acc_pct"]).round(3)
    g = g.round(3)
    out = os.path.join(results_dir, f"comparison_{tag}.csv")
    g.to_csv(out, index=False)
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=config.NUM_TRIALS)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--include-bf16", action="store_true")
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--tag", default="main")
    p.add_argument("--max-steps", type=int, default=None, help="debug only")
    p.add_argument("--device", default=config.DEVICE)
    a = p.parse_args()

    precisions = list(config.PRECISIONS)
    if a.include_bf16:
        if native_bf16_supported():
            precisions.append("AMP_BF16")
        else:
            print("No BF16 Tensor Cores on this GPU (needs Ampere or newer) - skipping the optional BF16 run.")

    # Interleave precisions (FP32, AMP, FP32, AMP...) so that slow drifts in a
    # shared cloud GPU (thermals, neighbours) affect both modes equally.
    for trial in range(1, a.trials + 1):
        for prec in precisions:
            print(f"\n===== Trial {trial}/{a.trials} | {prec} =====")
            run_training(precision=prec, epochs=a.epochs, trial=trial,
                         num_workers=a.num_workers, tag=a.tag, max_steps=a.max_steps,
                         device_name=a.device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    comp = build_comparison(config.RESULTS_DIR, a.tag)
    print("\n===== Comparison (steady-state epochs 2..N) =====")
    print(comp.to_string(index=False) if comp is not None else "no results")


if __name__ == "__main__":
    main()
