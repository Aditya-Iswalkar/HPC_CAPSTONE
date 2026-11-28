import config
from dataset import get_cifar10_loaders

train_loader, test_loader = get_cifar10_loaders(
    data_dir=config.DATA_DIR,
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS,
    pin_memory=config.PIN_MEMORY,
)

print("Training images:", len(train_loader.dataset))
print("Test images:", len(test_loader.dataset))

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("Image data type:", images.dtype)
print("Pinned memory:", images.is_pinned())
