# Member 2 — Likely Viva Questions and Answers

Short answers to say out loud, with a line of detail if they ask more. Numbers are from the Tesla T4 run on 28 Nov 2026.

**Key numbers to remember:** FP32 36.7 s/epoch → AMP 19.6 s/epoch = **1.87×**; 1,363 → 2,557 images/s; memory 747 → 443 MB (−41 %); best test acc 79.2 % vs 78.7 %; GPU busy 98 % (FP32) vs 80 % (AMP); compute-only AMP speedup 2.09× at batch 128, 2.21× at 512; BF16 on T4 236.9 s/epoch.

## A. GPU basics

**Q1. Why is a GPU faster than a CPU for training ResNet-18?**
Training is dominated by convolutions: millions of independent multiply-add operations. A CPU has a few powerful cores; a GPU has thousands of simpler cores and very high memory bandwidth, so it runs these operations in parallel. It is throughput-oriented hardware, the CPU is latency-oriented.

**Q2. What is SIMT?**
Single Instruction, Multiple Threads. Threads are grouped into warps of 32 that execute the same instruction on different data. Convolutions map well onto this because every output pixel does the same calculation.

**Q3. Is your CPU vs GPU comparison fair?**
Same model, data, optimiser, batch size, epochs and seed, and identical starting weights. But the hardware, OS and data-loader settings differ (Apple M4 vs Colab NVIDIA GPU). So it compares two *platforms*, and I say that on the graph.

**Q4. What does `.to(device)` actually do?**
Copies the model's parameters, or a batch, from host (CPU) memory to GPU memory over PCIe. Everything in one operation must be on the same device.

**Q5. What are `pin_memory` and `non_blocking=True`?**
Pinned memory is page-locked host memory that the GPU can read by DMA. It makes the copy faster and lets it run asynchronously, overlapping with GPU computation.

## B. Mixed precision

**Q6. What is Automatic Mixed Precision?**
`torch.autocast` runs suitable operations (convolutions, matrix multiplications) in FP16, and keeps precision-sensitive ones (loss, softmax, reductions, weight updates) in FP32. You get FP16 speed where it is safe and FP32 accuracy where it matters.

**Q7. Why is FP16 faster?**
Two reasons. (1) **Tensor Cores**: special units that do small matrix multiply-accumulates in FP16 much faster than normal FP32 cores. (2) **Half the bytes**: each value is 2 bytes instead of 4, so less memory traffic and bandwidth.

**Q8. What are Tensor Cores?**
Hardware units on NVIDIA GPUs (since Volta; the T4 is Turing) that compute D = A × B + C on small matrix tiles in one instruction, with FP16 inputs and FP32 accumulation.

**Q9. Why do you need the GradScaler?**
FP16 can only represent numbers down to about 6 × 10⁻⁸. Many gradients are smaller and would become zero ("underflow"). The scaler multiplies the loss by a large factor S before `backward()`, so gradients are S times larger, then divides them by S before the optimiser step.

**Q10. What happens if the scale is too large?**
Gradients overflow to inf/NaN. `scaler.step()` detects this, skips that update, and `scaler.update()` halves the scale. If there is no overflow for a while (2000 steps) it doubles the scale. I log the scale each epoch.

**Q11. Are the weights stored in FP16?**
No. Master weights and SGD momentum stay FP32. Autocast casts them to FP16 on the fly for the forward and backward computations. Small weight updates are added in FP32 so they are not lost.

**Q12. Why did memory fall by 41 % and not 50 %?**
Measured 747 → 443 MB. Weights, gradients and SGD momentum stay FP32 under AMP, and the FP16 weight copies are extra. The saving comes from the activations saved for the backward pass, which are FP16.

**Q13. Why only 1.87× and not more?**
Only convolutions get Tensor Core speed. BatchNorm, ReLU, additions, the optimiser and data feeding don't, so they take a bigger share (Amdahl's law). The profiler shows GPU work fell from 91 to 39 ms per step, but a step still takes 50 ms, so the GPU is idle ~23 % of the time. Also 24 % of AMP kernel time is NCHW↔NHWC layout conversion for the Tensor Cores. Compute-only (no data loader) the speedup is 2.09×.

**Q14. Did AMP change accuracy?**
No meaningful change. Best test accuracy 79.20 % (FP32) vs 78.71 % (AMP); final training loss 0.292 vs 0.298; the loss curves overlap. The final-epoch test accuracy jumps around by several points (fixed learning rate 0.1, no schedule), so I compare the best epoch and the loss curve, not the last epoch.

**Q15. FP16 vs BF16?**
Both are 16-bit. FP16 has 5 exponent bits (small range, more precision) so it needs loss scaling. BF16 has 8 exponent bits, the same range as FP32, so no scaler is needed, but less precision. BF16 needs Ampere or newer GPUs (A100, L4). On our T4 PyTorch still *ran* BF16, but emulated: 236.9 s per epoch, 6.5× slower than FP32. Lesson: use the format your hardware has Tensor Cores for.

**Q16. What is TF32 and why did you disable it?**
TensorFloat-32: on Ampere and newer GPUs, PyTorch may run "FP32" convolutions on Tensor Cores with a 10-bit mantissa. That would make my FP32 baseline partly reduced-precision, so I turned it off for a true FP32 baseline. On a T4 there is no TF32.

## C. Measurement

**Q17. Why `torch.cuda.synchronize()` before timing?**
CUDA calls are asynchronous: Python continues while the GPU still works. Without synchronising, the timer would stop before the GPU finished and under-report the time.

**Q18. Why also CUDA events?**
They are timestamps recorded on the GPU itself. They are a cross-check: if host time and event time agree, the timing is correct.

**Q19. Why warm up?**
The first steps pay one-off costs: creating the CUDA context, cuDNN trying convolution algorithms (`cudnn.benchmark`), growing the memory pool. Timing them would unfairly slow the first epoch. I warm up on random data and then restore the original seed-42 weights, so the experiment is unchanged.

**Q20. Why exclude epoch 1 from the mean?**
It can still contain start-up costs such as DataLoader worker launch and cache filling. I still report it separately.

**Q21. Why not call `loss.item()` every step?**
`.item()` copies the value to the CPU, which forces the CPU to wait for the GPU — a hidden synchronisation every step. I accumulate on the GPU and read once per epoch.

**Q22. How did you repeat measurements?**
Each precision runs 10 epochs, twice, interleaved FP32/AMP/FP32/AMP. I report mean ± standard deviation of epochs 2–10 and keep every raw value in the CSV. The sweep uses 3 repeats per point.

**Q23. What does GPU utilisation from nvidia-smi mean?**
The percentage of time at least one kernel was running in each sample. 100 % does not mean all cores were busy. Low utilisation means the GPU was waiting, usually for data.

**Q24. Allocated vs reserved memory?**
Allocated = memory used by live tensors. Reserved = memory PyTorch's caching allocator holds from the driver for reuse (always ≥ allocated). nvidia-smi shows even more because it includes the CUDA context.

**Q25. What is `cudnn.benchmark`?**
cuDNN times several algorithms for each convolution shape on first use and keeps the fastest. It helps when input sizes are fixed, as here.

## D. Bottlenecks and design

**Q26. What was your bottleneck?**
FP32: the GPU compute itself (GPU busy ~98 %, kernel time 91 of 94 ms per step). AMP: the work that Tensor Cores don't speed up plus feeding the GPU. GPU utilisation fell to ~80 %, layout transposes take 24 % of kernel time, and with Member 1's 0-worker data loader AMP slowed from 19.6 to 27.1 s per epoch while FP32 did not change (36.6 s).

**Q27. How would you speed it up further?**
`channels_last` memory format to remove the 24 % layout-conversion time; GPU-side data loading (CIFAR-10 fits in GPU memory); larger batches with learning-rate scaling (sweep: up to 3,159 img/s at batch 512); `torch.compile` to fuse small element-wise kernels; multi-GPU data parallelism.

**Q28. Why does throughput rise with batch size?**
Bigger batches give each kernel more parallel work, so the GPU's cores are busier and fixed per-step overheads (kernel launches, optimiser) are shared over more images. It levels off once the GPU is saturated or memory runs out.

**Q29. Why not just use a larger batch in the main experiment?**
Batch size changes the training dynamics and accuracy, and the team fixed 128 so CPU and GPU are comparable. I changed it only in the separate throughput sweep.

**Q30. How does this connect to Part B (matrix multiplication)?**
Convolutions are computed as matrix multiplications (implicit GEMM) inside cuDNN. Member 4's tiled CUDA kernel uses shared memory to reuse data; cuDNN and Tensor Cores use the same tiling idea, much more optimised.

**Q31. Why ResNet-18 and the adaptations?**
A well-known residual CNN of manageable size (11.2 M parameters). For 32 × 32 images the first layer is 3 × 3 stride 1 and the max-pool is removed, so the image is not shrunk too early; the last layer outputs 10 classes.

**Q32. What is a residual connection?**
A shortcut that adds a block's input to its output (y = F(x) + x). Gradients flow through the shortcut, which makes deeper networks easier to train.

**Q33. Why was 0 DataLoader workers fine for FP32 but bad for AMP?**
CUDA calls are asynchronous, so while the GPU computes one batch the CPU prepares the next. Preparing 50,000 images took ~12 s per epoch. FP32 GPU work (~36 s) hides it completely; AMP GPU work (~15 s of kernels) cannot, so AMP waited for data (GPU utilisation 53 %).

**Q34. Why did the first FP32 epoch use 3.2 GB but later epochs only 0.75 GB?**
`cudnn.benchmark` tries several convolution algorithms the first time it sees a new input shape (e.g. the last batch of 80 images, the test batches), and some need large temporary workspaces. After that it reuses the fastest choice. I report steady-state memory (epochs 2–10) and keep the first-epoch peak separately.

**Q35. What do the AMP kernel names tell you?**
`sm75_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_..._tensor16x8x8`: sm75 = Turing (T4), xmma/tensor16x8x8 = Tensor Core MMA instructions, f16 inputs with f32 accumulation, implicit GEMM = convolution computed as a matrix multiply. FP32 used `volta_sgemm` and Winograd kernels on regular CUDA cores.

**Q36. Did the GradScaler ever have to act?**
The scale started at 65,536 and doubled to 131,072 in epoch 6 (after 2,000 overflow-free steps). None of the sampled steps showed a scale drop, so overflows were rare or absent.

## E. Honest limitations to mention

- One GPU type tested (T4); Colab GPUs are shared and can vary (recorded per run).
- CPU vs GPU numbers pending Member 1; different machines.
- Different hardware for CPU vs GPU.
- 10-epoch budget: accuracy is a check that AMP does not hurt learning, not a final model.
- nvidia-smi utilisation is coarse; the profiler gives kernel-level detail.
