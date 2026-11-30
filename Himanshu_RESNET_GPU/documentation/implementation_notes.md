# Member 2 — ResNet-18 GPU Acceleration and Mixed Precision
## Implementation Notes

## 1. Implementation Overview

This module trains the same adapted ResNet-18 as Member 1 on CIFAR-10, but on an NVIDIA GPU, and compares FP32 with FP16 Automatic Mixed Precision. It is written in Python with PyTorch and runs on Google Colab through one notebook.

## 2. Code Organisation (mirrors Member 1)

| File | Purpose | Relation to Member 1 |
|---|---|---|
| `config.py` | All settings in one place | Same shared values; adds GPU settings |
| `dataset.py` | CIFAR-10 loaders | Same preprocessing and seeded shuffle; adds `pin_memory` and persistent workers |
| `model.py` | Adapted ResNet-18 | Identical |
| `test_config.py`, `test_dataset.py`, `test_model.py` | Sanity checks | Same checks, run on GPU |
| `test_gpu.py` | GPU, AMP and BF16 checks | New |
| `utils.py` | Seeding, environment capture, logging, CSV, nvidia-smi monitor | New (Member 1 lists `utils.py` as planned) |
| `train.py` | One complete training run with all measurements | New (Member 1 lists `train.py` as planned) |
| `benchmark.py` | FP32 vs AMP experiment loop + comparison table | New (Member 1 lists `benchmark.py` as planned) |
| `throughput_sweep.py` | Compute-only throughput vs batch size | New |
| `profile_run.py` | PyTorch Profiler evidence | New |
| `plot_results.py` | Graphs and `results_summary.md` from the CSVs | New |

## 3. Moving Work to the GPU

```python
device = torch.device("cuda")
model = build_resnet18().to(device)                 # weights in GPU memory
images = images.to(device, non_blocking=True)       # batch copied CPU -> GPU
labels = labels.to(device, non_blocking=True)
```

`pin_memory=True` in the DataLoader puts each batch in page-locked host memory, which lets the copy run asynchronously (`non_blocking=True`) and faster through DMA.

## 4. Automatic Mixed Precision

```python
scaler = torch.amp.GradScaler("cuda")
for images, labels in train_loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(images)              # convs / matmuls in FP16 on Tensor Cores
        loss = criterion(outputs, labels)    # loss kept in FP32 by autocast
    scaler.scale(loss).backward()            # multiply loss by S so small grads don't underflow
    scaler.step(optimizer)                   # unscale grads; skip step if inf/NaN found
    scaler.update()                          # lower S after overflow, raise it slowly otherwise
```

- Master weights and SGD momentum stay FP32; only the compute is FP16.
- The current loss scale is logged each epoch (`grad_scale` column). A fall in scale means some steps were skipped because of overflow; this is sampled every 50 steps (`scale_drops_sampled`).

## 5. Avoiding Hidden Synchronisation

Loss and accuracy are accumulated **as GPU tensors** during the epoch and converted with `.item()` once at the end. Calling `loss.item()` every step would force the CPU to wait for the GPU 391 times per epoch and slow training.

## 6. Correct GPU Timing

```python
torch.cuda.synchronize(); t0 = time.perf_counter(); start_evt.record()
... one epoch ...
end_evt.record(); torch.cuda.synchronize(); train_time = time.perf_counter() - t0
```

CUDA calls return before the GPU finishes, so the code synchronises before reading the clock. CUDA events give a second, GPU-side measurement of the same interval.

## 7. Warm-up Without Changing the Experiment

The first CUDA calls pay one-off costs (context creation, cuDNN algorithm selection because `cudnn.benchmark=True`, memory-pool growth). The code runs 20 steps on random tensors, then **restores the saved seed-42 weights** and creates a fresh optimiser and GradScaler. Random tensors are used instead of the DataLoader so the real shuffle order (seeded generator) is the same as Member 1's.

## 8. Memory Measurement

`torch.cuda.reset_peak_memory_stats()` at the start of each epoch, then:

- `max_memory_allocated()` — the most memory actually used by tensors (weights, activations, gradients, optimiser state).
- `max_memory_reserved()` — what PyTorch's caching allocator held from the driver (≥ allocated).
- nvidia-smi `memory.used` — whole-process view including the CUDA context (≥ reserved).

The report uses `max_memory_allocated()` as the main memory metric and states this.

## 9. GPU Utilisation Monitoring

`utils.GPUMonitor` runs `nvidia-smi --query-gpu=... -lms=1000` in the background during each run and saves utilisation, memory, power, temperature and SM clock to `results/gpu_monitor/<run_id>.csv`.

## 10. Profiling

`profile_run.py` uses `torch.profiler` (CPU + CUDA activities, 1 wait, 3 warm-up, 5 active steps) for each precision and saves operator tables, a kernel list, a Chrome trace and a summary CSV. Kernel names show whether Tensor Core kernels (e.g. `h1688`, `16816`, `tensorop`, `xmma`) are used in AMP.

## 11. Outputs

| File | Content |
|---|---|
| `results/epoch_metrics.csv` | one row per epoch per run (raw values) |
| `results/run_summary.csv` | one row per run |
| `results/comparison_main.csv` | FP32 vs AMP: speedup, time/memory reduction, accuracy difference |
| `results/throughput_sweep.csv` | batch-size sweep with every repeat |
| `results/training_logs/*.log` | full chronological log per run |
| `results/gpu_monitor/*.csv` | nvidia-smi samples per run |
| `results/results_summary.md` | auto-generated table for the report |
| `graphs/*.png` | all graphs, generated only from the CSVs |
| `profiling/*` | profiler tables, kernel lists, traces |

## 12. Verification Done Before the GPU Run

The full pipeline (tests, benchmark, comparison, all graphs) was executed end-to-end on a CPU with a small dummy dataset to check the code paths. No numbers from that check are used anywhere; all reported results come from the Colab GPU run.

## 13. Fixes Made After the First GPU Run

The first full run on the T4 showed three things the code now handles:

1. **BF16 check.** `torch.cuda.is_bf16_supported()` returned True on the T4, but the T4 has no BF16 Tensor Cores, so BF16 was emulated and took 236.9 s per epoch (6.5× slower than FP32). The code now checks compute capability ≥ 8.0 (`utils.native_bf16_supported()`) and tags an emulated BF16 run separately, so it never enters the FP32-vs-AMP comparison.
2. **Memory metric.** In a fresh process the first FP32 epoch peaked at 3,181 MB because cuDNN's autotuner (`cudnn.benchmark`) allocates large temporary workspaces while it tries algorithms for new input shapes. Later epochs used 746–749 MB. The summary now reports the steady-state peak (epochs 2–10) and the first-epoch peak in its own column.
3. **Profiler totals.** The profiler's kernel list included annotation ranges (`ProfilerStep*`, `Optimizer.step#SGD.step`), which are not kernels. They are now excluded. The kernel breakdown from the run was recomputed without them (`profiling/profile_kernel_breakdown.csv`).

## 14. Implementation Status

| Activity | Status |
|---|---|
| Code (mirrors Member 1 + GPU training/benchmarking) | Completed |
| Pipeline check on CPU with dummy data | Completed |
| Colab T4 runs: FP32 vs AMP FP16 (2 trials), sweep, profiler, workers-0 test, BF16 | Completed, 28 Nov 2026 |
| Graphs and analysis | Completed (`graphs/`, `documentation/observations.md`) |
| CPU vs GPU graph | Pending Member 1's CPU results |
