# Member 2 — ResNet-18 GPU Acceleration and Mixed Precision
## Experiment Observations and Results

Every number below comes from `results/epoch_metrics.csv`, `results/run_summary.csv`, `results/comparison_main.csv`, `results/throughput_sweep.csv` or `profiling/`. Steady-state values are the mean of epochs 2–10 (epoch 1 is reported separately).

## 1. Purpose

Record measured results of ResNet-18 training on CIFAR-10 on an NVIDIA GPU in FP32 and FP16 AMP, and compare them with Member 1's CPU results.

## 2. Experiment Status

| Activity | Status |
|---|---|
| Environment setup (Colab, Tesla T4) | Completed, 28 Nov 2026 |
| Sanity tests | Passed |
| Main experiment FP32 vs AMP FP16 (10 epochs × 2 trials each) | Completed |
| Throughput sweep (batch 64–512) | Completed |
| Profiling | Completed |
| Optional: DataLoader workers 0 test | Completed |
| Optional: BF16 | Ran; emulated on T4, reported separately |
| CPU vs GPU comparison | **Pending Member 1's CPU results** |

GPU used: **NVIDIA Tesla T4** (Turing, compute capability 7.5, 40 SMs, 15 GB, 70 W), PyTorch 2.14.1, CUDA 13.0, cuDNN 9.28.

## 3. Main Results (steady state, epochs 2–10, mean of 2 trials)

| Mode | Epoch time (s) | Total train time, 10 epochs (s) | Throughput (img/s) | Peak alloc memory (MB) | Best test acc (%) | Final test acc (%) | Final train loss | Mean GPU util (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU FP32 | 36.68 ± 0.25 | 366.1 | 1,363 | 747 | 79.20 | 74.21 | 0.292 | 98.5 |
| GPU AMP FP16 | 19.57 ± 0.51 | 196.5 | 2,557 | 443 | 78.71 | 78.71 | 0.298 | 79.7 |

± is the standard deviation of epochs 2–10 within a run, averaged over the 2 trials. The two trials' mean epoch times differed by only 0.16 s (FP32: 36.60 vs 36.76 s) and 0.32 s (AMP: 19.41 vs 19.73 s).

## 4. FP32 vs AMP Comparison

| Metric | Value |
|---|---:|
| Speedup (FP32 epoch time ÷ AMP epoch time) | **1.87×** |
| Epoch-time reduction | 46.6 % |
| Steady-state peak memory reduction (allocated) | 40.7 % (747 → 443 MB) |
| Reserved memory reduction | 44.6 % (968 → 536 MB) |
| Best test accuracy difference (AMP − FP32) | −0.49 percentage points |
| Final training loss | 0.292 (FP32) vs 0.298 (AMP) |
| Loss scale | 65,536 at start, doubled to 131,072 in epoch 6; no overflow-driven drop seen in the sampled steps |
| Mean board power (nvidia-smi) | 66.7 W (FP32) vs 65.2 W (AMP) |
| Energy per epoch (power × epoch time, approximate) | ≈ 2.4 kJ (FP32) vs ≈ 1.3 kJ (AMP) |

## 5. CPU vs GPU

**Not yet available.** Member 1 has not yet published CPU timings. When Member 1 gives the best average epoch time (same settings, batch 128), run:

```bash
python plot_results.py --cpu-epoch-time <seconds> --cpu-label "Apple M4, <n> threads"
```

This adds `graphs/11_cpu_vs_gpu_epoch_time.png`, `results/cpu_vs_gpu.csv` and a CPU section in `results/results_summary.md`.

| Configuration | Epoch time (s) | Speedup vs best CPU |
|---|---:|---:|
| Member 1 best CPU (__ threads) | | 1.0× |
| GPU FP32 (T4) | 36.68 | |
| GPU AMP FP16 (T4) | 19.57 | |

Note: different hardware (Apple M4 vs Colab T4), and the GPU runs use 2 DataLoader workers.

## 6. Throughput Sweep (compute-only, synthetic data already on the GPU)

| Batch size | FP32 (img/s) | AMP FP16 (img/s) | AMP speedup | FP32 peak MB | AMP peak MB |
|---:|---:|---:|---:|---:|---:|
| 64 | 1,274.5 ± 3.2 | 2,508.5 ± 3.0 | 1.97× | 2,966 | 293 |
| 128 | 1,344.0 ± 5.7 | 2,809.6 ± 21.3 | 2.09× | 3,659 | 527 |
| 256 | 1,412.1 ± 3.9 | 3,088.8 ± 9.2 | 2.19× | 5,048 | 955 |
| 512 | 1,426.8 ± 0.4 | 3,158.9 ± 11.4 | 2.21× | 7,824 | 1,584 |

3 repeats × 50 steps per point. The sweep's peak memory includes cuDNN autotuning workspace, because each point builds a fresh model.

## 7. Profiler Observations (5 training steps, batch 128)

Recomputed without profiler annotation ranges (`profiling/profile_kernel_breakdown.csv`):

| Precision | GPU kernel time per step | Measured step time (epoch time ÷ 391) | GPU busy (kernel ÷ step) |
|---|---:|---:|---:|
| FP32 | 91.2 ms | 93.8 ms | ≈ 97 % |
| AMP FP16 | 38.6 ms | 50.1 ms | ≈ 77 % |

- **FP32:** the largest kernels are `volta_sgemm_*` (FP32 matrix multiply on CUDA cores, 27.5 % of kernel time) and cuDNN `winograd_nonfused` convolution kernels (27.2 %). No Tensor Core kernels.
- **AMP FP16:** convolutions run as `sm75_xmma_*_implicit_gemm_f16f16_f16f32_f32_..._tensor16x8x8` and `turing_s1688cudnn_fp16` kernels, i.e. **Tensor Core** kernels with FP16 inputs and FP32 accumulation (at least 34 % of kernel time).
- **AMP FP16:** `nchwToNhwcKernel` / `nhwcToNchwKernel` layout conversions take **23.7 %** of AMP kernel time. The Tensor Core kernels want channels-last (NHWC) data, but the model's tensors are in PyTorch's default NCHW layout, so cuDNN converts back and forth around each convolution.

## 8. Observations (measured fact → likely explanation → evidence)

1. **AMP FP16 trains 1.87× faster than FP32 on the T4 (36.68 → 19.57 s per epoch).**
   *Explanation:* in AMP the convolutions run on Tensor Cores in FP16; in FP32 they run on ordinary CUDA cores.
   *Evidence:* graphs 01, 02, 04; kernel names in `profiling/*_top_kernels.txt`; graph 13.

2. **The end-to-end AMP gain (1.87×) is smaller than the compute-only gain (2.09× at batch 128), and the GPU is busy only ~77–80 % of the time with AMP vs ~98 % with FP32.**
   *Explanation:* once the convolutions get faster, the parts that did not speed up (layout transposes, BatchNorm, element-wise ops, kernel launches, data feeding from a 2-vCPU host) take a bigger share of each step (Amdahl's law).
   *Evidence:* graph 09 (GPU utilisation 98.5 % vs 79.7 %), graph 10 (sweep), graph 13 (kernel time 38.6 ms of a 50.1 ms step).

3. **The data pipeline matters more after AMP.** With 0 DataLoader workers (Member 1's setting) FP32 was unchanged (36.56 s) but AMP slowed from 19.57 s to 27.10 s (+38 %), the AMP speedup fell to 1.35×, and GPU utilisation fell to 53.5 %.
   *Explanation:* the main process spends about 12 s per epoch preparing images. FP32 GPU work (≈36 s) hides that time because the GPU runs asynchronously; AMP GPU work (≈15 s of kernels) cannot.
   *Evidence:* graph 12; `results/comparison_workers0.csv`; `data_wait_s` ≈ 12.1 s per epoch.

4. **AMP uses 40.7 % less GPU memory (747 → 443 MB), not 50 %.**
   *Explanation:* activations saved for the backward pass are FP16, but the master weights, gradients and SGD momentum stay FP32.
   *Evidence:* graph 03; `peak_mem_allocated_mb` in `results/epoch_metrics.csv`.

5. **AMP does not hurt learning.** Training-loss curves almost overlap (final 0.292 vs 0.298) and the best test accuracy is 79.20 % (FP32) vs 78.71 % (AMP), a 0.49-point gap.
   *Explanation:* autocast keeps the loss and reductions in FP32 and the GradScaler prevents gradient underflow. The loss scale grew from 65,536 to 131,072, so the scaler found no overflow problems.
   *Evidence:* graphs 06 and 07; `grad_scale` column.
   *Caution:* test accuracy jumps by several points from epoch to epoch (for example FP32 trial 1: 79.52 % at epoch 8, 72.50 % at epoch 10) because the learning rate stays at 0.1 with no schedule. Final-epoch accuracy is therefore not a reliable way to compare modes.

6. **Larger batches help AMP more than FP32.** From batch 64 to 512, FP32 throughput rose 12 % and AMP 26 %, so the AMP speedup grew from 1.97× to 2.21×.
   *Explanation:* FP32 already keeps the T4 near its FP32 limit at batch 64; larger batches give the Tensor Cores bigger matrices and spread per-step overheads over more images.
   *Evidence:* graph 10.

7. **BF16 is 6.5× slower than FP32 on the T4 (236.9 s per epoch).** The test accuracy was normal (best 79.81 %).
   *Explanation:* the T4 (compute capability 7.5) has no BF16 Tensor Cores. PyTorch still reports BF16 as "supported", but runs it through slow fallback paths. BF16 only pays off on Ampere or newer GPUs.
   *Evidence:* graph 14; `results/run_summary.csv` (tag `bf16_t4`).

8. **The first FP32 epoch of a fresh process peaked at 3,181 MB, compared with 746–749 MB afterwards.**
   *Explanation:* `cudnn.benchmark` tries several convolution algorithms with large temporary workspaces when it first sees new input shapes (for example the last, smaller batch of 80 images and the evaluation batches). The second trial in the same process reused the cached choices and peaked at 746 MB from epoch 1.
   *Evidence:* `first_epoch_peak_alloc_mb` in `results/run_summary.csv`.

9. **Timing is reliable.** Host timer and CUDA-event times agree to within 1 ms per epoch for every FP32 and AMP epoch; the two trials differ by 0.4 % (FP32) and 1.7 % (AMP) in mean epoch time.

## 9. Challenges and Limitations

- The CIFAR-10 download on Colab took about 29 minutes (≈ 97 kB/s), which was outside all timed regions.
- Colab GPUs are shared and can vary. Only one GPU type (T4) was tested.
- CPU (Apple M4) and GPU (Colab T4) are different machines; the CPU comparison is pending Member 1's results.
- 10 epochs with a fixed learning rate is a short training budget, so test accuracy is noisy.
- The profiler kernel breakdown uses the top 25 kernels, so the Tensor Core share is a lower bound.
- nvidia-smi utilisation shows that a kernel was running, not how fully the GPU was used.

## 10. Final Findings

- **Best configuration:** GPU AMP FP16, 19.57 s per epoch (2,557 images/s) on a Tesla T4.
- **Speedup over GPU FP32:** 1.87× end-to-end (2.09× compute-only at batch 128, up to 2.21× at batch 512).
- **Memory:** 40.7 % less GPU memory.
- **Accuracy:** no meaningful change (best test accuracy within 0.5 points; training loss almost identical).
- **Main bottleneck after AMP:** non-Tensor-Core work and data feeding: layout transposes (23.7 % of AMP kernel time) and a 2-vCPU host.
- **Key learnings:** use the precision the hardware has Tensor Cores for (FP16 on T4, not BF16); synchronise before timing; keep the input pipeline fast enough, or a faster GPU kernel will just wait.
- **Future work:** `channels_last` memory format to remove the layout transposes; larger batches with learning-rate scaling; a learning-rate schedule for a fair final-accuracy comparison; `torch.compile` to fuse element-wise kernels; testing on an Ampere GPU for BF16 and TF32.
