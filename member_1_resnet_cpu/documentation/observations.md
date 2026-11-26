# Member 1 — ResNet-18 CPU Multithreading
## Experiment Observations and Results

## 1. Purpose

This document records observations and performance results from ResNet-18 training experiments on the CIFAR-10 dataset using different CPU thread configurations.

The experiments are conducted on an Apple M4 MacBook Air with 16 GB unified memory.

The objective is to understand how CPU multithreading affects training performance.

## 2. Experiment Status

| Activity | Status |
|---|---|
| Environment setup | Completed |
| Hardware verification | Completed |
| Library installation | Completed |
| Experiment methodology | Documented |
| Model implementation | Pending |
| Baseline training | Pending |
| Multithreading experiments | Pending |
| Performance analysis | Pending |

## 3. Experiment Results

The following table will be populated after each experiment.

| Threads | Total training time (s) | Average epoch time (s) | Throughput (images/s) | Training loss | Training accuracy (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | | | | | |
| 2 | | | | | |
| 4 | | | | | |
| 6 | | | | | |
| 8 | | | | | |
| 10 | | | | | |
| 12 | | | | | |
| 16 | | | | | |

## 4. Speedup and Parallel Efficiency

The single-thread experiment will be used as the baseline.

Speedup = Single-thread training time / Multi-thread training time

Parallel efficiency = (Speedup / Number of threads) × 100

| Threads | Speedup | Parallel efficiency (%) |
|---:|---:|---:|
| 1 | 1.00 | 100.00 |
| 2 | | |
| 4 | | |
| 6 | | |
| 8 | | |
| 10 | | |
| 12 | | |
| 16 | | |

## 5. Individual Experiment Notes

### Experiment 1 — One CPU thread

**Objective:** Establish the single-thread baseline.

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 2 — Two CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 3 — Four CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 4 — Six CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 5 — Eight CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 6 — Ten CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 7 — Twelve CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

### Experiment 8 — Sixteen CPU threads

- Configured threads:
- Training duration:
- Average epoch time:
- Throughput:
- Training loss:
- Training accuracy:
- Observations:

## 6. Performance Analysis

The following comparisons will be performed after all experiments:

1. Training time against CPU thread count.
2. Throughput against CPU thread count.
3. Speedup against CPU thread count.
4. Parallel efficiency against CPU thread count.
5. Training accuracy and loss across configurations.

The analysis will identify the thread configuration that provides the best measured performance.

## 7. General Observations

To be completed after experiments.

Points to investigate:

- Whether additional threads improve training performance.
- Whether performance improvements diminish at higher thread counts.
- Whether oversubscription affects performance.
- Whether CPU utilisation and memory consumption change.
- Whether training accuracy remains comparable across experiments.

## 8. Challenges and Limitations

To be completed during implementation and experimentation.

Potential areas to investigate:

- CPU scheduling overhead.
- Memory bandwidth limitations.
- Thread contention.
- Runtime variability.
- Thermal and power management effects.
- Differences between performance and efficiency CPU cores.

These are investigation points, not confirmed observations.

## 9. Final Findings

To be completed after all experiments and performance analysis.

The final findings will summarise:

- Best-performing thread configuration.
- Measured speedup.
- Parallel efficiency.
- Performance limitations.
- Key learnings from CPU multithreading.

