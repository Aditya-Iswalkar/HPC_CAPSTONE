"""Compute-only throughput sweep: batch size x precision.

Uses synthetic images that already live in GPU memory, so the DataLoader
and host-to-device copies are removed. This isolates how fast the GPU
itself trains ResNet-18 in FP32 vs AMP, and shows how larger batches
improve GPU utilisation. Each point = SWEEP_REPEATS timed repeats of
SWEEP_STEPS training steps after a warm-up; mean and std are saved.

    python throughput_sweep.py
"""

import argparse
import os
import statistics as st
import time

import torch
import torch.nn as nn

import config
from model import build_resnet18
from utils import append_csv, configure_tf32, cuda_sync, precision_settings, set_seed


def time_steps(batch_size, precision, steps, repeats, warmup=10, device="cuda"):
    device = torch.device(device)
    use_amp, amp_dtype, use_scaler = precision_settings(precision)
    set_seed(config.RANDOM_SEED)
    model = build_resnet18().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE,
                          momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    crit = nn.CrossEntropyLoss()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (batch_size,), device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = crit(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else:
            loss.backward(); opt.step()

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        step()
    cuda_sync()
    rates = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(steps):
            step()
        end.record()
        cuda_sync()
        secs = start.elapsed_time(end) / 1000.0
        rates.append(batch_size * steps / secs)
    peak = torch.cuda.max_memory_allocated(device) / 1024**2
    del model, opt
    torch.cuda.empty_cache()
    return rates, peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-sizes", type=int, nargs="+", default=config.SWEEP_BATCH_SIZES)
    p.add_argument("--steps", type=int, default=config.SWEEP_STEPS)
    p.add_argument("--repeats", type=int, default=config.SWEEP_REPEATS)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for the throughput sweep.")
    configure_tf32(config.ALLOW_TF32)
    torch.backends.cudnn.benchmark = config.CUDNN_BENCHMARK
    gpu = torch.cuda.get_device_name(0)
    out = os.path.join(config.RESULTS_DIR, "throughput_sweep.csv")
    for bs in a.batch_sizes:
        for prec in config.PRECISIONS:
            try:
                rates, peak = time_steps(bs, prec, a.steps, a.repeats)
            except torch.cuda.OutOfMemoryError:
                print(f"bs={bs} {prec}: out of memory - skipped")
                torch.cuda.empty_cache()
                continue
            row = {"gpu_name": gpu, "batch_size": bs, "precision": prec,
                   "steps_per_repeat": a.steps, "repeats": a.repeats,
                   "throughput_mean_img_s": round(st.mean(rates), 1),
                   "throughput_std_img_s": round(st.stdev(rates), 1) if len(rates) > 1 else 0.0,
                   "trial_values": ";".join(f"{r:.1f}" for r in rates),
                   "peak_mem_allocated_mb": round(peak, 1)}
            append_csv(out, row)
            print(f"bs={bs:4d} {prec:9s} {row['throughput_mean_img_s']:9.1f} +- "
                  f"{row['throughput_std_img_s']:6.1f} img/s | peak {peak:7.1f} MB")


if __name__ == "__main__":
    main()
