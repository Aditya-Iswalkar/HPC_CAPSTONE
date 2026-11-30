
"""Train the adapted ResNet-18 on CIFAR-10 on an NVIDIA GPU, in FP32 or
with Automatic Mixed Precision (FP16 / optional BF16), and record
benchmark measurements.

Example (from the code/ folder):
    python train.py --precision FP32
    python train.py --precision AMP_FP16

Timing boundaries (identical for every run):
    * Dataset download, model creation and GPU warm-up are NOT timed.
    * "train_time_s" = one full pass over the 50,000 training images,
      measured with time.perf_counter() between two torch.cuda.synchronize()
      calls (GPU work is asynchronous, so we wait for it to finish).
      It includes data loading, host-to-device copies, forward, backward
      and optimiser step.
    * "cuda_event_time_s" = the same interval measured by CUDA events
      on the GPU itself (a cross-check of the host timer).
    * Test-set evaluation is timed separately ("eval_time_s") and is not
      part of the training time or throughput.
"""

import argparse
import copy
import os
import time
from datetime import datetime

import torch
import torch.nn as nn

import config
from dataset import get_cifar10_loaders
from model import build_resnet18
from utils import (GPUMonitor, append_csv, configure_tf32, cuda_sync,
                   get_logger, native_bf16_supported, precision_settings,
                   save_environment, set_seed)


def gpu_warmup(model, optimizer, scaler, criterion, device, use_amp, amp_dtype,
               batch_size, steps, channels_last=False):
    """Run a few training steps on synthetic data so that CUDA context
    creation, cuDNN algorithm selection (cudnn.benchmark) and memory-pool
    growth happen BEFORE the timed epochs. Uses random tensors (not the
    DataLoader) so the training-data shuffle order is not disturbed."""
    if steps <= 0:
        return
    model.train()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    y = torch.randint(0, 10, (batch_size,), device=device)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = criterion(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
    cuda_sync()


def evaluate(model, loader, criterion, device, use_amp, amp_dtype,
             channels_last=False, max_steps=None):
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    seen = 0
    with torch.no_grad():
        for step, (images, labels) in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if channels_last:
                images = images.to(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            total_loss += loss.float() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum()
            seen += labels.size(0)
    return (total_loss / seen).item(), 100.0 * correct.item() / seen


def run_training(precision="FP32", epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                 trial=1, num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
                 warmup_steps=config.WARMUP_STEPS, allow_tf32=config.ALLOW_TF32,
                 channels_last=False, device_name=config.DEVICE, data_dir=config.DATA_DIR,
                 results_dir=config.RESULTS_DIR, tag="main", max_steps=None):
    """Run one complete training experiment and return its summary dict."""

    device = torch.device(device_name if (device_name != "cuda" or torch.cuda.is_available()) else "cpu")
    use_amp, amp_dtype, use_scaler = precision_settings(precision)
    if device.type != "cuda" and precision.upper() != "FP32":
        # Allows a CPU smoke test of the code path; real AMP runs need CUDA.
        amp_dtype = torch.bfloat16
        use_scaler = False

    if precision.upper() == "AMP_BF16" and device.type == "cuda" and not native_bf16_supported():
        print("WARNING: this GPU has no BF16 Tensor Cores (needs compute capability >= 8.0). "
              "BF16 will be emulated and very slow; results are tagged separately.")
        if tag == "main":
            tag = "bf16_emulated"

    run_id = (f"{tag}_{precision.lower()}_bs{batch_size}_w{num_workers}_t{trial}_"
              f"{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    log_dir = os.path.join(results_dir, "training_logs")
    logger = get_logger(run_id, log_dir)

    # ---- environment and settings
    env = save_environment(results_dir)
    configure_tf32(allow_tf32)
    torch.backends.cudnn.benchmark = config.CUDNN_BENCHMARK
    set_seed(config.RANDOM_SEED)

    logger.info(f"Run ID: {run_id}")
    logger.info(f"Device: {device} | GPU: {env.get('gpu_name')} | torch {env['torch']} | "
                f"CUDA {env.get('cuda_runtime')} | cuDNN {env.get('cudnn')}")
    logger.info(f"Precision: {precision} (autocast={use_amp}, dtype={amp_dtype}, "
                f"GradScaler={use_scaler}) | TF32 allowed: {allow_tf32} | "
                f"cudnn.benchmark: {config.CUDNN_BENCHMARK} | channels_last: {channels_last}")
    logger.info(f"Batch size {batch_size} | epochs {epochs} | lr {config.LEARNING_RATE} | "
                f"momentum {config.MOMENTUM} | wd {config.WEIGHT_DECAY} | seed {config.RANDOM_SEED} | "
                f"workers {num_workers} | pin_memory {pin_memory}")

    # ---- data (download is outside the timed region)
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=data_dir, batch_size=batch_size,
        num_workers=num_workers, pin_memory=pin_memory)
    n_train = len(train_loader.dataset)

    # ---- model: built on CPU with seed 42 -> same initial weights as Member 1
    model = build_resnet18(num_classes=config.NUM_CLASSES)
    initial_state = copy.deepcopy(model.state_dict())
    model = model.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()

    def make_optimizer():
        return torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE,
                               momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)

    def make_scaler():
        return torch.amp.GradScaler("cuda") if use_scaler else None

    # ---- warm-up, then restore the exact initial weights and fresh optimiser
    optimizer, scaler = make_optimizer(), make_scaler()
    t = time.perf_counter()
    gpu_warmup(model, optimizer, scaler, criterion, device, use_amp, amp_dtype,
               batch_size, warmup_steps, channels_last)
    logger.info(f"Warm-up: {warmup_steps} synthetic steps in {time.perf_counter() - t:.2f} s (not timed)")
    model.load_state_dict(initial_state)
    optimizer, scaler = make_optimizer(), make_scaler()

    monitor = GPUMonitor(os.path.join(results_dir, "gpu_monitor", f"{run_id}.csv"),
                         config.GPU_SAMPLE_INTERVAL_MS).start()

    epoch_csv = os.path.join(results_dir, "epoch_metrics.csv")
    epoch_rows = []
    total_train_time = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)

        # Accumulate on the GPU: calling loss.item() every step would force a
        # CPU-GPU synchronisation per batch and slow training down.
        running_loss = torch.zeros((), device=device)
        running_correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0
        skipped_steps = 0
        data_wait = 0.0

        cuda_sync()
        t0 = time.perf_counter()
        if device.type == "cuda":
            start_evt.record()

        t_fetch = time.perf_counter()
        for step, (images, labels) in enumerate(train_loader):
            data_wait += time.perf_counter() - t_fetch
            if max_steps is not None and step >= max_steps:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if channels_last:
                images = images.to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if scaler is not None:
                scale_before = scaler.get_scale() if step % 50 == 0 else None
                scaler.scale(loss).backward()
                scaler.step(optimizer)     # skips the step if grads contain inf/NaN
                scaler.update()
                if scale_before is not None and scaler.get_scale() < scale_before:
                    skipped_steps += 1     # sampled every 50 steps (get_scale syncs)
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.detach().float() * labels.size(0)
            running_correct += (outputs.detach().argmax(1) == labels).sum()
            seen += labels.size(0)
            t_fetch = time.perf_counter()

        if device.type == "cuda":
            end_evt.record()
        cuda_sync()
        train_time = time.perf_counter() - t0
        event_time = start_evt.elapsed_time(end_evt) / 1000.0 if device.type == "cuda" else train_time
        total_train_time += train_time

        peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else 0.0

        train_loss = (running_loss / seen).item()
        train_acc = 100.0 * running_correct.item() / seen

        t_eval = time.perf_counter()
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, use_amp, amp_dtype,
                                       channels_last, max_steps)
        cuda_sync()
        eval_time = time.perf_counter() - t_eval

        row = {
            "run_id": run_id, "tag": tag, "trial": trial, "precision": precision,
            "gpu_name": env.get("gpu_name"), "batch_size": batch_size, "num_workers": num_workers,
            "epoch": epoch, "images": seen,
            "train_time_s": round(train_time, 4),
            "cuda_event_time_s": round(event_time, 4),
            "data_wait_s": round(data_wait, 4),
            "throughput_img_s": round(seen / train_time, 2),
            "train_loss": round(train_loss, 5), "train_acc_pct": round(train_acc, 3),
            "test_loss": round(test_loss, 5), "test_acc_pct": round(test_acc, 3),
            "eval_time_s": round(eval_time, 4),
            "peak_mem_allocated_mb": round(peak_alloc, 1),
            "peak_mem_reserved_mb": round(peak_reserved, 1),
            "grad_scale": scaler.get_scale() if scaler is not None else "",
            "scale_drops_sampled": skipped_steps if scaler is not None else "",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        append_csv(epoch_csv, row)
        epoch_rows.append(row)
        logger.info(f"Epoch {epoch:2d}/{epochs} | train {train_time:7.2f}s "
                    f"(events {event_time:7.2f}s, data wait {data_wait:5.2f}s) | "
                    f"{row['throughput_img_s']:8.1f} img/s | loss {train_loss:.4f} | "
                    f"train acc {train_acc:6.2f}% | test acc {test_acc:6.2f}% | "
                    f"peak alloc {peak_alloc:7.1f} MB | reserved {peak_reserved:7.1f} MB")

    monitor.stop()
    gpu_stats = monitor.summary()

    # ---- run summary. Epoch 1 is reported but excluded from the steady-state
    # mean because it can still include one-off costs (worker start-up, caches).
    import statistics as st
    times = [r["train_time_s"] for r in epoch_rows]
    steady = times[1:] if len(times) > 1 else times
    summary = {
        "run_id": run_id, "tag": tag, "trial": trial, "precision": precision,
        "gpu_name": env.get("gpu_name"), "batch_size": batch_size, "num_workers": num_workers,
        "epochs": epochs, "allow_tf32": allow_tf32, "channels_last": channels_last,
        "total_train_time_s": round(total_train_time, 3),
        "first_epoch_time_s": times[0],
        "mean_epoch_time_s": round(st.mean(steady), 4),
        "std_epoch_time_s": round(st.stdev(steady), 4) if len(steady) > 1 else 0.0,
        "mean_throughput_img_s": round(st.mean(r["throughput_img_s"] for r in epoch_rows[1:] or epoch_rows), 2),
        "final_train_loss": epoch_rows[-1]["train_loss"],
        "final_train_acc_pct": epoch_rows[-1]["train_acc_pct"],
        "final_test_acc_pct": epoch_rows[-1]["test_acc_pct"],
        "best_test_acc_pct": max(r["test_acc_pct"] for r in epoch_rows),
        # Steady-state peak (epochs 2..N). Epoch 1 of a fresh process can include
        # a one-off cuDNN autotuning workspace (cudnn.benchmark), reported separately.
        "peak_mem_allocated_mb": max(r["peak_mem_allocated_mb"] for r in (epoch_rows[1:] or epoch_rows)),
        "peak_mem_reserved_mb": max(r["peak_mem_reserved_mb"] for r in (epoch_rows[1:] or epoch_rows)),
        "first_epoch_peak_alloc_mb": epoch_rows[0]["peak_mem_allocated_mb"],
        "mean_data_wait_s": round(st.mean(r["data_wait_s"] for r in epoch_rows), 3),
        **gpu_stats,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    append_csv(os.path.join(results_dir, "run_summary.csv"), summary)
    logger.info(f"SUMMARY | {precision} | total train {total_train_time:.1f}s | "
                f"mean epoch (2..N) {summary['mean_epoch_time_s']:.2f} +- {summary['std_epoch_time_s']:.2f}s | "
                f"{summary['mean_throughput_img_s']:.0f} img/s | final test acc {summary['final_test_acc_pct']:.2f}% | "
                f"peak alloc {summary['peak_mem_allocated_mb']:.0f} MB | "
                f"GPU util mean {gpu_stats.get('gpu_util_mean_pct', 'n/a')}%")
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="ResNet-18 CIFAR-10 GPU training (FP32 / AMP)")
    p.add_argument("--precision", default="FP32", choices=["FP32", "AMP_FP16", "AMP_BF16"])
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--trial", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS)
    p.add_argument("--allow-tf32", action="store_true", help="let FP32 convs use TF32 on Ampere+")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--device", default=config.DEVICE)
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results-dir", default=config.RESULTS_DIR)
    p.add_argument("--tag", default="main", help="label for the experiment group")
    p.add_argument("--max-steps", type=int, default=None, help="debug only: limit batches per epoch")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_training(precision=a.precision, epochs=a.epochs, batch_size=a.batch_size, trial=a.trial,
                 num_workers=a.num_workers, pin_memory=not a.no_pin_memory,
                 warmup_steps=a.warmup_steps, allow_tf32=a.allow_tf32,
                 channels_last=a.channels_last, device_name=a.device, data_dir=a.data_dir,
                 results_dir=a.results_dir, tag=a.tag, max_steps=a.max_steps)
