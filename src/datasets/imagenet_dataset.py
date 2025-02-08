"""Module implementing class dataset"""

from numpy import dtype
import torch
from torch.utils.data import Dataset
import PIL.Image
import torchvision.transforms as transforms
from common import ImageData as ImgD
from torchvision.transforms import v2


# Remove when implementing dataset
# pylint: disable=W0511
class ImagenetDataset(Dataset):
    """Class implementing dataset for learning."""

    def __init__(self, images: list[ImgD], n_classes: int, transformation=None):
        super().__init__()
        self.images = images
        self.n_classes = n_classes
        base = transforms.Compose(
            [
                v2.RandomResizedCrop(size=(224, 224), antialias=True),
                v2.RandomHorizontalFlip(p=0.5),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transformations = base if transformation is None else transformation
        self.base_transform = transforms.Compose(
            [
                transforms.PILToTensor(),
            ]
        )

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_data = self.images[i]
        image = PIL.Image.open(image_data.path).convert("RGB")
        image = self.base_transform(image)
        image = self.transformations(image)

        return image, image_data.label

    def __len__(self) -> int:
        return len(self.images)
