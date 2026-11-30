
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Same preprocessing, normalisation and seeded shuffle as
# member_1_resnet_cpu/code/dataset.py. The only additions are the GPU
# data-loading options (num_workers, pin_memory, persistent_workers),
# which change HOW batches reach the GPU, not WHAT the batches contain.

def get_cifar10_loaders(
    data_dir="../../common/data",
    batch_size=128,
    num_workers=0,
    pin_memory=False
):
    """
    Download and prepare CIFAR-10 dataset.

    Returns:
        train_loader: DataLoader for training images
        test_loader: DataLoader for test images
    """

    # Standard CIFAR-10 channel-wise mean and standard deviation
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    # Transformations applied to training images
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Transformations applied to test images
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Download training dataset
    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    # Download test dataset
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    # Reproducible training shuffle
    generator = torch.Generator()
    generator.manual_seed(42)

    # Keep worker processes alive between epochs (avoids re-spawn cost)
    persistent = num_workers > 0

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        pin_memory=pin_memory,
        persistent_workers=persistent
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent
    )

    return train_loader, test_loader
