# Himanshu_RESNET_GPU — Member 2: ResNet-18 GPU Acceleration and Mixed Precision

Part A of the HPC Capstone. Trains the **same adapted ResNet-18 on CIFAR-10 as Member 1** (`member_1_resnet_cpu`), on an NVIDIA GPU, and compares:

- **GPU FP32** vs **GPU FP16 Automatic Mixed Precision (AMP)** (BF16 optional), and
- **GPU** vs **Member 1's CPU** results.

Model, preprocessing, optimiser, batch size (128), epochs (10) and seed (42) are identical to Member 1. Only the device and the numerical precision change.

## Quick start (Google Colab)

1. Open `notebooks/Himanshu_ResNet18_GPU_Colab.ipynb` in Colab (File → Upload notebook).
2. `Runtime → Change runtime type → T4 GPU`.
3. Run all cells. When asked, upload `Himanshu_RESNET_GPU.zip` (or clone the repo with a token).
4. At the end, download `Himanshu_RESNET_GPU_results.zip`.

About 40–60 minutes on a T4, plus the CIFAR-10 download (took ~29 min on 28 Nov).

## Running the scripts directly (any CUDA machine)

```bash
cd Himanshu_RESNET_GPU/code
python test_config.py && python test_dataset.py && python test_model.py && python test_gpu.py
python benchmark.py --trials 2          # main experiment: FP32 vs AMP FP16
python throughput_sweep.py              # compute-only, batch 64-512
python profile_run.py                   # PyTorch Profiler evidence
python plot_results.py --cpu-epoch-time <Member 1 best epoch time>   # graphs + summary
```

Single run: `python train.py --precision AMP_FP16` (choices: `FP32`, `AMP_FP16`, `AMP_BF16`).

CIFAR-10 downloads to `../../common/data` (shared with Member 1, git-ignored).

## Folder structure

```text
Himanshu_RESNET_GPU/
├── README.md
├── code/
│   ├── config.py            shared settings (same as Member 1) + GPU settings
│   ├── dataset.py           same CIFAR-10 pipeline as Member 1 (+ pin_memory)
│   ├── model.py             identical to Member 1
│   ├── test_config.py / test_dataset.py / test_model.py / test_gpu.py
│   ├── utils.py             seed, environment capture, logging, CSV, nvidia-smi monitor
│   ├── train.py             one training run with all measurements
│   ├── benchmark.py         FP32 vs AMP experiment + comparison table
│   ├── throughput_sweep.py  batch-size sweep (compute-only)
│   ├── profile_run.py       PyTorch Profiler
│   ├── plot_results.py      graphs + results_summary.md from the CSVs
│   └── requirements_gpu.txt
├── documentation/
│   ├── environment_setup.md
│   ├── experiment_methodology.md
│   ├── implementation_notes.md
│   └── observations.md
├── notebooks/Himanshu_ResNet18_GPU_Colab.ipynb
├── results/      epoch_metrics.csv, run_summary.csv, comparison_main.csv, logs, gpu_monitor
├── graphs/       PNG graphs
├── profiling/    profiler tables and traces
└── viva/         presentation talking points and likely questions
```

## What is measured

| Metric | Where |
|---|---|
| Epoch time (host timer + CUDA events), total time, throughput | `results/epoch_metrics.csv` |
| Training loss / accuracy, test loss / accuracy per epoch | `results/epoch_metrics.csv` |
| Peak GPU memory (allocated and reserved) | `results/epoch_metrics.csv` |
| GPU utilisation, power, clocks (nvidia-smi, 1 s) | `results/gpu_monitor/` |
| Speedup, time and memory reduction, accuracy difference | `results/comparison_main.csv` |
| Kernel-level evidence | `profiling/` |
| Hardware / software inventory | `results/environment.json`, `results/nvidia_smi.txt` |

## Fair-comparison rules followed

- Same model, data, preprocessing, optimiser, batch size, epochs and seed as Member 1; identical starting weights.
- GPU warm-up before timing; weights reset afterwards.
- `torch.cuda.synchronize()` around every timed region, cross-checked with CUDA events.
- TF32 disabled so the FP32 baseline is true FP32.
- FP32 and AMP runs interleaved; every raw epoch value kept; mean ± std reported.
- Accuracy reported next to speed.
- Deviation: 2 DataLoader workers + pinned memory on GPU (Member 1: 0 workers). Measured separately in the optional `workers0` experiment.

## Results (Tesla T4, Google Colab, 28 Nov 2026)

| Mode | Epoch time (s) | Throughput (img/s) | Speedup | Peak GPU memory (MB) | Best test acc (%) |
|---|---:|---:|---:|---:|---:|
| GPU FP32 | 36.68 ± 0.25 | 1,363 | 1.00× | 747 | 79.20 |
| GPU AMP FP16 | 19.57 ± 0.51 | 2,557 | **1.87×** | 443 | 78.71 |

Mean of epochs 2–10 over 2 trials each. Full analysis: `documentation/observations.md`; auto-generated table: `results/results_summary.md`; 13 graphs in `graphs/`.

Extra findings: compute-only AMP speedup 2.09× (batch 128) to 2.21× (batch 512); with 0 DataLoader workers AMP slows by 38 % while FP32 is unchanged; BF16 is emulated on the T4 and 6.5× slower than FP32.

**CPU vs GPU:** pending Member 1's CPU results. Add them with `python plot_results.py --cpu-epoch-time <seconds> --cpu-label "Apple M4, <n> threads"`.
