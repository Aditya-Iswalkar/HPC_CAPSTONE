# ResNet-18 CPU Multithreading

## Environment Setup and Hardware Specifications

## 1. Project Information

**Project title:** Performance Optimisation of ResNet-18 Training on CIFAR-10 and Parallel Matrix Multiplication Using CPU Multithreading and GPU Acceleration.

**Assigned module:** ResNet-18 CPU Multithreading.

**Objective:** Evaluate the effect of CPU thread configurations on ResNet-18 training performance using the CIFAR-10 dataset.

## 2. Hardware Specifications

| Specification | Details |
|---|---|
| Manufacturer | Apple |
| Processor | Apple M4 |
| CPU architecture | ARM64 |
| Total CPU cores | 10 |
| Performance cores | 4 |
| Efficiency cores | 6 |
| Physical CPU count reported | 10 |
| Logical CPU count reported | 10 |
| Unified memory | 16 GB |

## 3. Operating System

| Specification | Details |
|---|---|
| Operating system | macOS |
| Version | 26.5.1 | 

## 4. Python Environment

| Component | Version / Details |
|---|---|
| Python | 3.13.5 |
| Python distribution | Anaconda-packaged Python |
| Python compiler | Clang 14.0.6 |
| Virtual environment | Python venv |
| Package manager | pip 26.3 |
| Environment directory | `.venv` |

## 5. Installed Libraries and Versions

The following versions were verified using Python's `importlib.metadata`:

| Library | Installed version | Purpose |
|---|---:|---|
| PyTorch | 2.15.0 | Deep learning framework and CPU training |
| torchvision | 0.29.2 | CIFAR-10 dataset and computer vision utilities |
| NumPy | 2.5.5 | Numerical operations |
| pandas | 3.1.1 | Experiment results and tabular data |
| Matplotlib | 3.11.2 | Graphs and visualisation |
| scikit-learn | 1.9.1 | Data splitting and evaluation utilities |
| tqdm | 4.70.1 | Training progress display |
| Jupyter | 1.1.1 | Interactive development |
| JupyterLab | 4.6.6 | Interactive development environment |
| Notebook | 7.6.5 | Jupyter Notebook interface |
| pip | 26.3 | Python package management |


## 6. Hardware and Framework Verification

The following capabilities were checked:

- PyTorch import and installation.
- CPU availability.
- CUDA availability.
- Apple Metal Performance Shaders (MPS) availability.
- CPU thread count.

CUDA was unavailable on this Apple Silicon system. MPS was available.

Although MPS is supported, this assigned module deliberately uses CPU execution. The Apple GPU will not be used for Member 1's experiments.

## 7. Project Directory

Project root:

```text
/Users/adityaiswalkar/HPC_CAPSTONE
```

Member 1 directory:

```text
member_1_resnet_cpu/
├── code/
├── documentation/
├── graphs/
├── profiling/
└── results/
    └── training_logs/
```

## 8. Planned CPU Thread Configurations

The following configurations are planned for the CPU multithreading experiments:

| Experiment | Requested PyTorch CPU threads |
|---|---:|
| 1 | 1 |
| 2 | 2 |
| 3 | 4 |
| 4 | 6 |
| 5 | 8 |
| 6 | 10 |
| 7 | 12 |
| 8 | 16 |

Configurations above 10 are intentional. They will help investigate thread oversubscription and scheduling overhead.

The optimal configuration will be determined from measured results rather than assumed in advance.

## 9. Information Still to Be Recorded

- Exact training and validation split details.
- Final model architecture and implementation.
- PyTorch CPU backend and thread configuration details.
- Training experiment results.
- CPU utilisation and memory measurements, where available.

