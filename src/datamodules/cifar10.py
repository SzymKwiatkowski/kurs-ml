"""Get cifar 10 data loaders"""

import torch
import torchvision


def get_train_cifar10():
    """
    :return: returns train cifar dataloaders
    """
    convert_to_tensor = torchvision.transforms.ToTensor()
    train_cifar10_ = torchvision.datasets.CIFAR10(
        "CIFAR10", download=True, train=True, transform=convert_to_tensor
    )
    test_cifar10 = torchvision.datasets.CIFAR10(
        "CIFAR10", train=False, transform=convert_to_tensor
    )
    train_cifar10, val_cifar10 = torch.utils.data.random_split(
        train_cifar10_, [0.9, 0.1], torch.Generator().manual_seed(42)
    )
    train_loader = torch.utils.data.DataLoader(
        train_cifar10, batch_size=512, num_workers=2
    )
    val_loader = torch.utils.data.DataLoader(val_cifar10, batch_size=512, num_workers=2)
    test_loader = torch.utils.data.DataLoader(
        test_cifar10, batch_size=512, num_workers=2
    )

    return train_loader, val_loader, test_loader, train_cifar10_.classes
