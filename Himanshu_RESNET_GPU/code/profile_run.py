"""PyTorch Profiler evidence for FP32 vs AMP FP16.

Profiles a handful of real training steps for each precision and saves:
  profiling/<precision>_top_ops.txt      operator table sorted by GPU time
  profiling/<precision>_top_kernels.txt  CUDA kernels by GPU time (look for
                                         Tensor Core kernels in AMP, e.g.
                                         names containing 'h884', 'h1688',
                                         '16816', 'tensorop', 'hmma', 'xmma')
  profiling/<precision>_trace.json       open in chrome://tracing or Perfetto
  profiling/profile_summary.csv          GPU time split: conv / gemm / other

    python profile_run.py
"""

import os

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, schedule

import config
from dataset import get_cifar10_loaders
from model import build_resnet18
from utils import append_csv, configure_tf32, precision_settings, set_seed

# Kernel-name fragments that indicate Tensor Core (HMMA) kernels
TENSOR_CORE_HINTS = ("h884", "h1688", "s1688", "16816", "tensorop", "hmma", "xmma", "tensor16x8")


def _dev_time(evt):
    for name in ("device_time_total", "cuda_time_total", "self_device_time_total"):
        v = getattr(evt, name, None)
        if v:
            return v
    return 0


def profile_precision(precision, loader, steps=5):
    device = torch.device("cuda")
    use_amp, amp_dtype, use_scaler = precision_settings(precision)
    set_seed(config.RANDOM_SEED)
    model = build_resnet18().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE,
                          momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    crit = nn.CrossEntropyLoss()
    model.train()
    sched = schedule(wait=1, warmup=3, active=steps, repeat=1)
    total = 1 + 3 + steps
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=sched,
                 record_shapes=True, profile_memory=True) as prof:
        for i, (images, labels) in enumerate(loader):
            if i >= total:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss = crit(model(images), labels)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            torch.cuda.synchronize()
            prof.step()

    out = config.PROFILING_DIR
    os.makedirs(out, exist_ok=True)
    tag = precision.lower()
    ka = prof.key_averages()
    sort_key = "device_time_total" if hasattr(ka[0], "device_time_total") else "cuda_time_total"
    with open(os.path.join(out, f"{tag}_top_ops.txt"), "w") as f:
        f.write(f"# {precision} | {torch.cuda.get_device_name(0)} | {steps} profiled steps | "
                f"batch {config.BATCH_SIZE}\n")
        f.write(ka.table(sort_by=sort_key, row_limit=30))
    prof.export_chrome_trace(os.path.join(out, f"{tag}_trace.json"))

    # Kernel-level view from the raw events (device-side events only)
    kernels = {}
    for e in prof.events():
        dev_type = str(getattr(e, "device_type", ""))
        # Skip profiler/user annotations (ProfilerStep*, Optimizer.step#...):
        # they appear on the GPU timeline but are ranges, not kernels.
        if e.name.startswith(("ProfilerStep", "Optimizer.")) or "#" in e.name:
            continue
        if "CUDA" in dev_type:
            kernels[e.name] = kernels.get(e.name, 0) + _dev_time(e)
    total_us = sum(kernels.values()) or 1
    top = sorted(kernels.items(), key=lambda kv: -kv[1])
    tc_us = sum(v for k, v in kernels.items() if any(h in k.lower() for h in TENSOR_CORE_HINTS))
    layout_us = sum(v for k, v in kernels.items() if "nchwtonhwc" in k.lower() or "nhwctonchw" in k.lower())
    conv_us = sum(v for k, v in kernels.items() if any(h in k.lower() for h in ("conv", "implicit", "wgrad", "dgrad", "fprop")))
    gemm_us = sum(v for k, v in kernels.items() if "gemm" in k.lower())
    with open(os.path.join(out, f"{tag}_top_kernels.txt"), "w") as f:
        f.write(f"# {precision}: top CUDA kernels by GPU time over {steps} steps\n")
        f.write(f"# total kernel time {total_us/1000:.2f} ms | "
                f"Tensor-Core/half-precision-looking kernels {100*tc_us/total_us:.1f}% (name heuristic)\n\n")
        for name, us in top[:25]:
            f.write(f"{us/1000:10.3f} ms  {100*us/total_us:5.1f}%  {name[:160]}\n")
    row = {"precision": precision, "gpu_name": torch.cuda.get_device_name(0), "steps": steps,
           "total_kernel_ms": round(total_us / 1000, 3),
           "kernel_ms_per_step": round(total_us / 1000 / steps, 3),
           "conv_like_pct": round(100 * conv_us / total_us, 1),
           "gemm_like_pct": round(100 * gemm_us / total_us, 1),
           "tensor_core_like_pct": round(100 * tc_us / total_us, 1),
           "layout_transpose_pct": round(100 * layout_us / total_us, 1),
           "num_distinct_kernels": len(kernels)}
    append_csv(os.path.join(out, "profile_summary.csv"), row)
    print(row)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for profiling.")
    configure_tf32(config.ALLOW_TF32)
    torch.backends.cudnn.benchmark = config.CUDNN_BENCHMARK
    loader, _ = get_cifar10_loaders(config.DATA_DIR, config.BATCH_SIZE,
                                    config.NUM_WORKERS, config.PIN_MEMORY)
    for prec in config.PRECISIONS:
        profile_precision(prec, loader)


if __name__ == "__main__":
    main()
