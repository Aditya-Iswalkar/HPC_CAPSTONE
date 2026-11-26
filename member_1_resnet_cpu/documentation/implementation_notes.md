# Member 1 — ResNet-18 CPU Multithreading
## Implementation Notes

## 1. Implementation Overview

This module implements and benchmarks ResNet-18 training on the CIFAR-10 image classification dataset.

The implementation uses PyTorch and torchvision, with CPU execution on an Apple M4 processor.

The primary objective is to study how different CPU thread configurations influence deep learning training performance.

The implementation will be developed in Python.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Neural network implementation and training |
| torchvision | CIFAR-10 dataset and image transformations |
| NumPy | Numerical operations |
| pandas | Experiment result management |
| Matplotlib | Performance visualisation |
| tqdm | Training progress monitoring |

## 3. ResNet-18 Architecture

ResNet-18 is a convolutional neural network that uses residual connections.

A residual block allows information to bypass certain convolutional layers through a shortcut connection.

This helps train deeper neural networks by improving gradient propagation.

The standard ResNet-18 architecture is designed around ImageNet-sized images. CIFAR-10 images are much smaller, at 32 × 32 pixels.

Therefore, the following architecture modifications are planned:

1. Replace the first convolutional layer with a 3 × 3 convolution using stride 1.
2. Remove the initial max-pooling layer.
3. Replace the final fully connected classification layer with an output layer containing 10 classes.

The remaining ResNet-18 residual stages will be retained.

## 4. Dataset Preparation

The CIFAR-10 dataset will be loaded through torchvision.

The implementation will include:

- Dataset download and loading.
- Conversion of images into tensors.
- Training data transformations.
- Normalisation.
- Training and validation data separation, if validation is used.
- DataLoader creation for batch processing.

The test dataset will remain separate from model training and will be used for final evaluation.

The same preprocessing configuration will be maintained across all CPU thread experiments.

## 5. CPU Execution

The model will explicitly use the CPU.

The implementation will use:

```python
device = torch.device("cpu")
```

The model and input tensors will be moved to the selected device.

Apple MPS and CUDA will not be used for this module.

## 6. CPU Multithreading

PyTorch supports CPU parallelism through its underlying CPU execution libraries.

The number of intra-operation CPU threads will be controlled using:

```python
torch.set_num_threads(number_of_threads)
```

This setting controls the number of threads used for parallel CPU operations within PyTorch.

The thread configuration will be applied before model training and relevant tensor operations.

The planned configurations are:

```python
thread_counts = [1, 2, 4, 6, 8, 10, 12, 16]
```

Each configuration will be evaluated independently.

The implementation will record the configured thread count alongside the experiment results.

## 7. Training Pipeline

The training process will follow these stages:

1. Load the CIFAR-10 dataset.
2. Apply image transformations and normalisation.
3. Create training and validation loaders as applicable.
4. Initialise the adapted ResNet-18 model.
5. Configure the loss function.
6. Configure the SGD optimiser.
7. Set the CPU thread count.
8. Execute the training loop.
9. Calculate training loss and accuracy.
10. Record epoch execution time.
11. Save training logs and experiment results.

The initial training configuration uses a batch size of 128 and 10 epochs.

## 8. Loss Function and Optimiser

### Cross-Entropy Loss

Cross-Entropy Loss will be used for the 10-class image classification task.

It measures the difference between the model's predicted class probabilities and the actual class labels.

### Stochastic Gradient Descent

The model will use the Stochastic Gradient Descent (SGD) optimiser.

The optimiser updates model parameters based on the calculated gradients.

The learning rate, momentum and weight decay settings will be explicitly recorded in the implementation so that experiments remain reproducible.

## 9. Timing and Performance Measurement

Training time will be measured using Python's high-resolution performance timer.

Example:

```python
import time

start_time = time.perf_counter()

# Training operations

end_time = time.perf_counter()

elapsed_time = end_time - start_time
```

The measurement will exclude dataset downloading and unrelated setup operations.

Epoch-level timing will also be recorded.

Throughput will be calculated using the number of training images processed divided by training execution time.

## 10. Result Storage

The implementation will retain:

- Thread count.
- Epoch number.
- Training loss.
- Training accuracy.
- Epoch duration.
- Total training duration.
- Training throughput.

Results will be stored in CSV format.

Training logs will be retained separately to support debugging and analysis.

Graphs will be generated using Matplotlib.

## 11. Proposed Code Organisation

```text
member_1_resnet_cpu/
│
├── code/
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   ├── benchmark.py
│   └── utils.py
│
├── documentation/
│   ├── environment_setup.md
│   ├── experiment_methodology.md
│   ├── implementation_notes.md
│   └── observations.md
│
├── results/
│   ├── training_logs/
│   └── experiment_results.csv
│
├── graphs/
│
└── profiling/
```

The files will be created progressively as the implementation is developed.

## 12. Reproducibility Considerations

The implementation will use a fixed random seed for repeatability.

The following settings will remain consistent across the thread experiments:

- Dataset.
- Model architecture.
- Data preprocessing.
- Optimiser configuration.
- Batch size.
- Number of epochs.
- Random seed.
- Timing methodology.

Only the CPU thread configuration will change during the primary comparison.

The actual runtime configuration and any deviations will be documented.

## 13. Implementation Status

The environment setup and experiment methodology documentation have been prepared.

The model, dataset pipeline, training loop, benchmarking and result logging are yet to be implemented.

No performance results are claimed at this stage.

## CIFAR-10 Dataset Implementation

Implemented the dataset loading pipeline using PyTorch and torchvision.

The implementation:
- Downloads CIFAR-10 training and test datasets.
- Converts images into PyTorch tensors.
- Applies channel-wise normalisation.
- Creates training and test DataLoaders.
- Uses a batch size of 128.
- Uses zero additional data-loading workers initially.
- Sets a fixed random seed for reproducible training-data shuffling.

### Initial Dataset Verification

The dataset loader was tested successfully.

- Training samples: 50,000
- Test samples: 10,000
- Batch image shape: [128, 3, 32, 32]
- Batch label shape: [128]
- Image data type: float32

The output confirms that the dataset is loading in the expected format.

## ResNet-18 Model Implementation

Implemented the ResNet-18 architecture using torchvision and
adapted it for the CIFAR-10 classification task.

The following architectural changes were made:

- Replaced the initial 7x7 convolution with a 3x3 convolution.
- Changed the initial convolution stride from 2 to 1.
- Removed the initial max-pooling operation.
- Replaced the final fully connected layer to produce 10 class outputs.
- Used random initialisation instead of pretrained ImageNet weights.

### Model Verification

The model was tested using a sample batch of 128 images.

- Input shape: [128, 3, 32, 32]
- Output shape: [128, 10]
- Total parameters: 11,173,962

The test completed successfully, confirming that the
adapted architecture accepts CIFAR-10 images and produces
10 output scores per image.

## Experiment Configuration Implementation

Created a central configuration file to manage the parameters
used in the ResNet-18 CPU experiments.

The configuration currently includes:

- Model: ResNet-18
- Device: CPU
- Precision: FP32
- Batch size: 128
- Epochs: 10
- Proposed optimiser: SGD
- Proposed learning rate: 0.1
- Proposed momentum: 0.9
- Proposed weight decay: 0.0005
- Random seed: 42
- CPU thread configurations: 1, 2, 4, 6, 8, 10, 12 and 16

The configuration file was tested successfully.

Note: The training hyperparameters are provisional and
will be finalised after coordination with the GPU experiment member.
