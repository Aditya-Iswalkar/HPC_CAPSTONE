# Member 2 — Presentation Talking Points

The group has about 7 minutes of talk for all four members, so Member 2 has roughly **1.5–2 minutes**. All numbers are measured on a Colab **Tesla T4** (28 Nov 2026). The only blanks left are Member 1's CPU numbers.

## Slide: GPU acceleration and mixed precision (≈ 90 seconds)

1. **What I did (15 s).** "I trained exactly the same ResNet-18 as Member 1, with the same data, optimiser and seed, on an NVIDIA Tesla T4 GPU in Google Colab. I compared full FP32 with FP16 Automatic Mixed Precision, two 10-epoch runs each."

2. **CPU vs GPU (15 s).** "One epoch took ___ s on the best CPU configuration and 36.7 s on the GPU in FP32, a ___× speedup. These are different machines, so this compares platforms. The GPU wins because convolutions are millions of independent multiply-adds that it runs in parallel."

3. **What AMP adds (25 s).** "With AMP, convolutions run in FP16 on Tensor Cores, while weights and the loss stay in FP32, and a GradScaler stops small gradients from becoming zero. Epoch time fell from 36.7 s to 19.6 s, **1.87× faster**, GPU memory fell by 41 %, and the best test accuracy stayed within half a point (79.2 % vs 78.7 %)."

4. **One insight (20 s).** "The profiler shows *why* it is not the full 2×: after AMP the GPU is busy only about 77 % of each step. A quarter of the AMP kernel time is spent converting data layouts for the Tensor Cores, and the CPU input pipeline matters more: with Member 1's 0-worker data loader, AMP slowed by 38 % while FP32 did not change at all. Making one part faster moves the bottleneck — Amdahl's law."

5. **How I measured fairly (15 s).** "Warm-up before timing, `cuda.synchronize` and CUDA events around every epoch, TF32 off for a true FP32 baseline, runs interleaved and repeated, mean ± standard deviation reported."

## Best 3 graphs for the slide

1. `11_cpu_vs_gpu_epoch_time.png` — CPU vs GPU FP32 vs GPU AMP (appears once Member 1's number is added). Until then use `01_epoch_time_fp32_vs_amp.png`.
2. `13_profiler_kernel_breakdown.png` — FP32 91 ms vs AMP 39 ms of GPU work per step, and what it is made of.
3. `06_training_loss.png` or `07_test_accuracy.png` — AMP learns the same as FP32.

Backup (for questions): `03_peak_memory`, `09_gpu_utilisation_mean`, `10_throughput_vs_batch_size`, `12_dataloader_workers_effect`, `14_bf16_emulated`.

## Surprise result worth one sentence if time allows

"BF16 was 6.5× *slower* than FP32 on the T4, because the T4 has no BF16 Tensor Cores and PyTorch emulates it. Mixed precision only helps when the hardware supports that format."

## One-line summary for the team's conclusion slide

"On a Tesla T4, ResNet-18 trained ___× faster than the best CPU configuration in FP32 and ___× faster with FP16 mixed precision; AMP alone gave 1.87× over GPU FP32 and used 41 % less GPU memory, with test accuracy within 0.5 points."
