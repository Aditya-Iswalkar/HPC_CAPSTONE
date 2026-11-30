# ResNet-18 GPU Acceleration and Mixed Precision (Member 2)

## Environment Setup and Hardware Specifications

## 1. Project Information

**Project title:** Performance Optimisation of ResNet-18 Training on CIFAR-10 and Parallel Matrix Multiplication Using CPU Multithreading and GPU Acceleration.

**Assigned module:** ResNet-18 GPU acceleration and mixed precision (Member 2 — Himanshu).

**Objective:** Measure how much faster ResNet-18 trains on an NVIDIA GPU than on the CPU, and how much more is gained by Automatic Mixed Precision (FP16) compared with full FP32 on the same GPU, without losing accuracy.

## 2. Execution Platform

| Item | Details |
|---|---|
| Platform | Google Colab (cloud, shared resources) |
| Runtime type | T4 GPU |
| Run date | 28 November 2026 |
| Notebook | `notebooks/Himanshu_ResNet18_GPU_Colab.ipynb` |

## 3. Hardware Specifications

Recorded automatically by the code in `results/environment.json` and `results/nvidia_smi.txt`.

| Specification | Details |
|---|---|
| GPU model | NVIDIA Tesla T4 |
| Architecture | Turing |
| GPU memory (VRAM) | 15,360 MiB total (14.56 GB usable to PyTorch) |
| Compute capability | 7.5 |
| Streaming multiprocessors | 40 |
| Tensor Cores | Yes, FP16 (and INT8). No native BF16 or TF32 support. |
| Board power limit | 70 W |
| BF16 reported by `torch.cuda.is_bf16_supported()` | True, but **emulated** (no BF16 Tensor Cores on compute capability 7.5) |
| Host CPU | x86_64, 2 logical CPUs |
| Host RAM | 12.67 GB |

## 4. Software Stack

| Component | Version |
|---|---|
| Operating system | Linux 6.6.159 x86_64 (glibc 2.39) |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| NumPy | 2.4.6 |
| CUDA runtime (PyTorch build) | 13.0 |
| cuDNN | 9.28.0 (reported as 92800) |
| NVIDIA driver | 580.82.07 (driver CUDA version 13.0) |

> Colab's PyTorch is pre-installed with CUDA support. It was **not** reinstalled, to avoid a mismatch with the driver.

## 5. Hardware and Framework Verification

`code/test_gpu.py` checks:

- CUDA is available and the GPU is visible.
- The model runs on the GPU and outputs `[128, 10]`.
- Under `torch.autocast(float16)` the network output is FP16 (Tensor Core path active).
- The GradScaler initialises.
- Whether BF16 is supported (optional experiment).

Result on the T4: all checks passed; output shape `[128, 10]`; AMP output dtype `float16`; largest difference between FP32 and FP16 logits 0.0026; initial GradScaler scale 65,536.

## 6. Differences from Member 1's Environment

| Item | Member 1 (CPU) | Member 2 (GPU) |
|---|---|---|
| Hardware | Apple M4, 10 CPU cores, 16 GB unified memory | Colab NVIDIA Tesla T4 (16 GB) + 2 vCPU host |
| Device | `cpu` | `cuda` |
| Varied parameter | CPU thread count | Numerical precision (FP32 vs AMP FP16) |
| DataLoader workers | 0 | 2 + pinned memory (deviation, see methodology §5) |

These are different machines, so CPU vs GPU numbers compare *platforms*, not just processors. This is stated wherever they are compared.

## 7. Project Directory

```text
Himanshu_RESNET_GPU/
├── code/            model, dataset, config (mirroring Member 1) + train, benchmark, sweep, profiler, plots
├── documentation/   environment_setup, experiment_methodology, implementation_notes, observations
├── notebooks/       Colab notebook that runs everything
├── results/         CSVs, training logs, nvidia-smi samples, environment.json
├── graphs/          PNG graphs generated from the CSVs
├── profiling/       PyTorch Profiler tables and traces
└── viva/            talking points and likely questions
```
