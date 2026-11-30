# Member 2 — ResNet-18 GPU Acceleration and Mixed Precision
## Experiment Methodology

## 1. Experiment Objective

Evaluate ResNet-18 training on CIFAR-10 on an NVIDIA GPU and compare:

1. **GPU FP32** (baseline) vs **GPU FP16 Automatic Mixed Precision (AMP)**.
2. GPU results vs Member 1's CPU results (same model and settings, different hardware).

Measured: epoch time, total training time, throughput, training loss, training and test accuracy, peak GPU memory, GPU utilisation, and profiler evidence.

## 2. Dataset

Identical to Member 1: torchvision CIFAR-10, 50,000 training and 10,000 test images, 32 × 32 × 3, 10 classes, normalised with the standard CIFAR-10 mean and standard deviation, no augmentation. The training shuffle uses a generator seeded with 42. The test set is used only for evaluation after each epoch, never for tuning.

## 3. Model Architecture

Identical to Member 1 (`code/model.py` is the same file): torchvision ResNet-18 with a 3 × 3 stride-1 first convolution, no initial max-pool, and a 10-class final layer. 11,173,962 parameters. Weights are randomly initialised on the CPU with seed 42 and then copied to the GPU, so the starting weights are the same as Member 1's.

## 4. Training Configuration

| Parameter | Value (same as Member 1) |
|---|---|
| Batch size | 128 |
| Epochs | 10 |
| Optimiser | SGD, lr 0.1, momentum 0.9, weight decay 5e-4 |
| Loss | Cross-entropy |
| Seed | 42 |

## 5. Variables

| Experiment | Variable | Fixed |
|---|---|---|
| Main | Precision: FP32 vs AMP FP16 (BF16 optional) | everything else |
| Throughput sweep | Batch size 64, 128, 256, 512 × precision | synthetic data on GPU |
| Data-loader test (optional) | DataLoader workers 0 vs 2 | 3 epochs |

**Documented deviation:** Member 1 uses `num_workers=0`. On a GPU a single process cannot prepare images fast enough, so the main GPU runs use 2 workers (Colab has 2 vCPUs) and pinned memory. This changes only how batches are delivered, not their content or order. The optional `workers0` experiment measures the effect.

**FP32 means real FP32:** on Ampere and newer GPUs PyTorch may run "FP32" convolutions in TF32. TF32 is disabled (`allow_tf32 = False`) so the baseline is true FP32. A T4 has no TF32, so nothing changes there.

## 6. Precision Modes

| Mode | How it is implemented |
|---|---|
| FP32 | Plain training; all weights, activations and gradients in float32 |
| AMP FP16 | `torch.autocast(device_type="cuda", dtype=torch.float16)` around forward + loss; `torch.amp.GradScaler("cuda")` scales the loss before `backward()` and unscales before `optimizer.step()` |
| AMP BF16 (optional) | `torch.autocast(..., dtype=torch.bfloat16)`, no GradScaler (BF16 has the FP32 exponent range) |

In AMP, master weights and the optimiser stay FP32. Autocast runs convolutions and matrix multiplications in FP16 (Tensor Cores) and keeps precision-sensitive operations such as the loss, softmax and reductions in FP32.

## 7. Benchmarking Procedure (per run)

1. Record hardware and software inventory (`results/environment.json`, `nvidia_smi.txt`).
2. Disable TF32, enable `cudnn.benchmark`, set seed 42.
3. Load CIFAR-10 (download not timed).
4. Build the model on the CPU with seed 42, save its initial weights, move it to the GPU.
5. **Warm-up:** 20 training steps on synthetic data (CUDA context, cuDNN algorithm search, memory pool). Not timed. Synthetic data is used so the real data's shuffle order is untouched.
6. Restore the saved initial weights, create a fresh optimiser and GradScaler.
7. Start nvidia-smi sampling (1 s).
8. For each epoch: `torch.cuda.synchronize()` → start timer and CUDA start event → train over all 50,000 images → CUDA end event → `synchronize()` → stop timer. Then evaluate on the test set (timed separately).
9. Save the epoch row to CSV and the log line to the run log.

Runs are **interleaved** (FP32, AMP, FP32, AMP) so slow changes in a shared cloud GPU affect both modes equally.

## 8. Timing Boundaries

| Measured | Includes | Excludes |
|---|---|---|
| `train_time_s` (host timer) | data loading, CPU→GPU copy, forward, backward, optimiser step | download, model build, warm-up, evaluation |
| `cuda_event_time_s` | the same interval, timed on the GPU | — |
| `data_wait_s` | host time spent waiting for the next batch from the DataLoader | — |
| `eval_time_s` | test-set evaluation | training |

GPU work is asynchronous: without `synchronize()` the timer would stop before the GPU finished. Both timers must agree; a large gap would indicate a timing error.

## 9. Repetitions and Statistics

- Main experiment: 10 epochs × 2 trials per precision (run on 28 Nov 2026 exactly like this).
- Epoch 1 is reported but excluded from the steady-state mean (it can still include one-off costs such as worker start-up).
- Reported: mean ± standard deviation of epochs 2–10 within a run, and the spread across trials. All raw epoch values stay in `results/epoch_metrics.csv`.
- Throughput sweep: 3 repeats × 50 steps per point, every repeat kept in `trial_values`.

## 10. Metrics

| Metric | Definition |
|---|---|
| Epoch time | `train_time_s` for one epoch |
| Throughput | images trained ÷ epoch time (images/s) |
| Speedup | T(FP32) ÷ T(AMP); for CPU vs GPU, T(CPU) ÷ T(GPU) |
| Time reduction | (T(FP32) − T(AMP)) ÷ T(FP32) × 100 % |
| Peak memory | `torch.cuda.max_memory_allocated()` (tensors) and `max_memory_reserved()` (allocator cache), reset each epoch |
| GPU utilisation | nvidia-smi `utilization.gpu`, % of time a kernel was running, sampled each second |
| Accuracy | correct ÷ total × 100 % on the 10,000 test images |

## 11. Limitations

- Colab GPUs are shared and the GPU type can change between sessions; the GPU model is recorded with every run.
- CPU (Apple M4) vs GPU (Colab) compares different machines, operating systems and memory systems.
- nvidia-smi utilisation shows that *a* kernel was running, not how fully the GPU's cores were used.
- 10 epochs is a short training budget; accuracy is used as a sanity check that AMP does not hurt learning, not as a state-of-the-art result.
