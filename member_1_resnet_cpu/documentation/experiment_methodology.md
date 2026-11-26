# Member 1 — ResNet-18 CPU Multithreading
## Experiment Methodology

## 1. Experiment Objective

The objective of this experiment is to evaluate the performance of ResNet-18 training on the CIFAR-10 dataset using CPU multithreading.

The experiment will investigate how changing the number of CPU threads affects:

- Total training time.
- Average epoch execution time.
- Training throughput.
- Training loss.
- Training accuracy.
- Parallel speedup and efficiency.

The experiments will be conducted on an Apple M4 processor using PyTorch CPU execution.

## 2. Dataset

**Dataset:** CIFAR-10

CIFAR-10 is a standard image classification dataset containing 60,000 colour images distributed across 10 classes.

| Dataset property | Details |
|---|---|
| Total images | 60,000 |
| Training images | 50,000 |
| Test images | 10,000 |
| Image dimensions | 32 × 32 pixels |
| Colour channels | 3 (RGB) |
| Number of classes | 10 |

The dataset will be obtained using the torchvision CIFAR-10 dataset utility.

The training dataset will be used for model training. A validation subset will be separated from the training data if validation-based model assessment is used.

The test dataset will be reserved for final evaluation.

## 3. Model Architecture

**Model:** Adapted ResNet-18

ResNet-18 is a convolutional neural network based on residual learning.

The standard ResNet-18 architecture will be adapted for CIFAR-10, which contains smaller 32 × 32 images and 10 output classes.

Planned modifications:

1. Change the first convolutional layer to use a 3 × 3 kernel with stride 1.
2. Remove the initial max-pooling layer.
3. Change the final fully connected layer to output 10 classes.

These modifications make the architecture more suitable for CIFAR-10 image dimensions.

## 4. Training Configuration

| Parameter | Planned value |
|---|---|
| Dataset | CIFAR-10 |
| Model | Adapted ResNet-18 |
| Execution device | CPU |
| Numerical precision | FP32 |
| Batch size | 128 |
| Initial number of epochs | 10 |
| Optimizer | Stochastic Gradient Descent (SGD) |
| Loss function | Cross-Entropy Loss |
| Random seed | 42 |
| Image dimensions | 32 × 32 × 3 |

All thread configurations will use the same model architecture, dataset, preprocessing, optimizer, batch size, number of epochs and random seed.

Any later changes to these settings will be documented separately.

## 5. CPU Thread Configurations

The Apple M4 system reports 10 CPU cores: 4 performance cores and 6 efficiency cores.

The following PyTorch CPU thread configurations are planned:

| Experiment | Number of threads |
|---|---:|
| 1 | 1 |
| 2 | 2 |
| 3 | 4 |
| 4 | 6 |
| 5 | 8 |
| 6 | 10 |
| 7 | 12 |
| 8 | 16 |

PyTorch CPU threading will be controlled using:

```python
torch.set_num_threads(number_of_threads)
```

The thread count will be configured before model training and relevant tensor operations begin.

Configurations above the reported CPU core count are intentional. They will help investigate whether oversubscription introduces scheduling overhead or reduces performance.

The best-performing configuration will be identified from measured results.

## 6. Benchmarking Methodology

The following procedure will be used for each thread configuration:

1. Set the required PyTorch CPU thread count.
2. Set the random seed.
3. Initialise the adapted ResNet-18 model.
4. Prepare the CIFAR-10 training data.
5. Run the training process for the planned number of epochs.
6. Record the training time for each epoch.
7. Record training loss and accuracy.
8. Calculate throughput.
9. Save experiment results for comparison.

Where practical, repeated runs will be performed to assess timing consistency.

The timing methodology will distinguish training time from dataset download, initial setup and final evaluation.

The same timing boundaries will be applied across configurations.

## 7. Performance Metrics

### 7.1 Training Time

The total time taken to complete the training process.

### 7.2 Average Epoch Time

Average execution time per training epoch.

Average epoch time = Total training time / Number of epochs.

### 7.3 Training Throughput

The number of training images processed per second.

Throughput = Total training images processed / Total training time.

### 7.4 Speedup

Speedup compares the single-thread execution time with the execution time using multiple threads.

Speedup = T1 / Tn

Where:

- T1 = execution time using one thread.
- Tn = execution time using n threads.

### 7.5 Parallel Efficiency

Parallel efficiency measures speedup relative to the number of threads used.

Efficiency = (Speedup / n) × 100

Where n represents the number of configured CPU threads.

### 7.6 Training Loss and Accuracy

Training loss and accuracy will be monitored to understand model learning behaviour and ensure that performance comparisons are not based on execution time alone.

## 8. Result Recording

The following information will be retained for every experiment:

- Experiment identifier.
- Configured CPU thread count.
- Number of training epochs.
- Training time per epoch.
- Total training time.
- Average epoch time.
- Training throughput.
- Training loss.
- Training accuracy.
- Validation accuracy, if validation is used.
- Relevant system and software configuration.

Results will be stored in CSV format for further analysis.

Graphs will be generated to compare thread count against training time, throughput, speedup and efficiency.

## 9. Expected Analysis

The experiments will investigate:

- Whether increasing CPU threads reduces training time.
- Whether performance improves consistently as thread count increases.
- At what point performance gains begin to diminish.
- Whether configurations above 10 threads introduce performance overhead.
- Which thread configuration provides the best measured performance.

No assumption will be made that increasing thread count always improves performance.

## 10. Experimental Limitations

The experiments are conducted on one Apple M4 system with a unified-memory architecture.

Results may differ on systems with different processor architectures, CPU core configurations, memory bandwidth and operating systems.

PyTorch and its underlying CPU libraries may also influence thread scheduling and execution performance.

The findings will therefore be interpreted in the context of the tested hardware and software environment.

## 11. Experiment Status

At the time of preparing this methodology, the environment setup is complete.

The ResNet-18 implementation and CPU performance experiments are pending.

All planned configurations and results will be updated as the experiments are executed.
