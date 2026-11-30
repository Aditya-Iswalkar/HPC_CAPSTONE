
# ResNet-18 GPU experiment configuration (Member 2 - Himanshu)
#
# Every shared setting below is kept IDENTICAL to
# member_1_resnet_cpu/code/config.py so that the CPU and GPU results
# can be compared fairly. Only the GPU-specific settings are new.

# Dataset settings (shared with Member 1)
DATA_DIR = "../../common/data"
BATCH_SIZE = 128
NUM_CLASSES = 10

# Data-loading settings
# Member 1 uses NUM_WORKERS = 0 on the CPU. On the GPU a single-process
# loader can starve the GPU, so the main GPU runs use 2 workers (Colab
# gives 2 vCPUs) and pinned memory. This is a documented deviation;
# an optional experiment re-runs with NUM_WORKERS = 0 to show its effect.
NUM_WORKERS = 2
PIN_MEMORY = True

# Model settings (shared with Member 1)
MODEL_NAME = "ResNet18"
DEVICE = "cuda"

# Precision modes studied in this module
#   FP32      : full single precision (TF32 disabled for a true FP32 baseline)
#   AMP_FP16  : torch.autocast(float16) + GradScaler
#   AMP_BF16  : optional, only on GPUs that support bfloat16 (Ampere or newer)
PRECISIONS = ["FP32", "AMP_FP16"]
OPTIONAL_PRECISIONS = ["AMP_BF16"]
ALLOW_TF32 = False

# Training settings (shared with Member 1)
EPOCHS = 10
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005

# Reproducibility (shared with Member 1)
RANDOM_SEED = 42

# GPU benchmarking settings
WARMUP_STEPS = 20            # synthetic warm-up steps before timing starts
NUM_TRIALS = 1               # full 10-epoch runs per precision (raise to 2-3 if time allows)
CUDNN_BENCHMARK = True       # let cuDNN pick the fastest convolution algorithms
GPU_SAMPLE_INTERVAL_MS = 1000  # nvidia-smi sampling interval for utilisation

# Throughput sweep (compute-only, synthetic GPU-resident data)
SWEEP_BATCH_SIZES = [64, 128, 256, 512]
SWEEP_STEPS = 50
SWEEP_REPEATS = 3

# Output folders (relative to the code/ folder)
RESULTS_DIR = "../results"
LOG_DIR = "../results/training_logs"
GPU_MONITOR_DIR = "../results/gpu_monitor"
GRAPHS_DIR = "../graphs"
PROFILING_DIR = "../profiling"

# Experiment status
CONFIGURATION_STATUS = "MIRRORS MEMBER 1 PROPOSED CONFIG - PENDING TEAM CONFIRMATION"
