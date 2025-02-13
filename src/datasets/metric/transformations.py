"""Transformations definition"""
import albumentations.pytorch
import timm


class Transformations:
    """Transformations class definition"""

    @staticmethod
    def basic_transformation():
        """
        :return: returns basic transformations
        """
        return albumentations.Compose([
            albumentations.CenterCrop(512, 512),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])
