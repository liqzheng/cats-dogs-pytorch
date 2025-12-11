# src/utils.py
import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_transforms(image_size: int = 128):
    """
    Create data augmentation (training) and evaluation transforms.

    Args:
        image_size (int): Target image size after resizing.

    Returns:
        train_transform: Transformations applied to training images 
                         (with data augmentation).
        eval_transform: Transformations applied to validation/test images
                        (without augmentation).
    """

    # Transformations used during training:
    # - Resize: resize image to (image_size, image_size)
    # - RandomHorizontalFlip: randomly flip the image horizontally
    # - RandomRotation: rotate the image by up to ±10 degrees
    # - ToTensor: convert PIL image to torch.Tensor (C,H,W), normalized to [0,1]
    # - Normalize: standardize each channel with mean/std
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),      # data augmentation
        transforms.RandomRotation(10),          # data augmentation
        transforms.ToTensor(),                  # convert to Tensor
        transforms.Normalize((0.5, 0.5, 0.5),    # channel-wise normalization
                             (0.5, 0.5, 0.5)),
    ])

    # Transformations used for validation and testing:
    # No random augmentation here — only deterministic preprocessing.
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5)),
    ])

    return train_transform, eval_transform


def get_data_loaders(
    data_root: str = "data/training_set",
    batch_size: int = 32,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    image_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for training, validation, and testing.
    The folder structure must follow ImageFolder format:

        data/training_set/
            cats/
            dogs/

    Args:
        data_root (str): Path to the ImageFolder dataset.
        batch_size (int): Number of samples per batch.
        val_ratio (float): Proportion of data used for validation.
        test_ratio (float): Proportion of data used for testing.
        image_size (int): Resize images to this size.
        num_workers (int): Number of subprocesses for data loading.

    Returns:
        (train_loader, val_loader, test_loader)
    """

    train_tf, eval_tf = get_transforms(image_size)

    # Load the full dataset using training transforms by default.
    full_dataset = datasets.ImageFolder(root=data_root, transform=train_tf)

    # Compute split sizes
    n_total = len(full_dataset)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val - n_test

    # Ensure reproducible dataset splits
    generator = torch.Generator().manual_seed(42)

    # Split dataset into train/val/test subsets
    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [n_train, n_val, n_test],
        generator=generator
    )

    # Validation and test sets should *not* use augmentation,
    # so we override their transforms with eval_transform.
    val_ds.dataset.transform = eval_tf
    test_ds.dataset.transform = eval_tf

    # Build DataLoaders for each split
    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=num_workers
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=num_workers
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size,
        shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader
