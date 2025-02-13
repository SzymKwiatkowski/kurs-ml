"""Augmentations definition module"""
import albumentations
import timm


class Augmentations:
    """Defined augmentation holding class"""

    @staticmethod
    def basic_augmentation():
        """
        Basic augmentations definition
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.Rotate(limit=10, p=1.0),
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), p=1.0),
            albumentations.CenterCrop(512, 512),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])

    @staticmethod
    def flip_augmentation():
        """
        Augmentations with flip
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.Rotate(limit=10, p=1.0),
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), p=1.0),
            albumentations.CenterCrop(512, 512),
            albumentations.VerticalFlip(),
            albumentations.HorizontalFlip(p=0.5),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])

    @staticmethod
    def minimal_augmentation():
        """
        Minimal effective augmentations
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.Rotate(limit=10, p=0.85),
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), p=1.0),
            albumentations.RandomScale(),
            albumentations.CenterCrop(512, 512),
            albumentations.GaussianBlur(),
            albumentations.PixelDropout(),
            albumentations.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.2),
            albumentations.FancyPCA(alpha=0.1, p=0.5),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])

    @staticmethod
    def the_best_augmentation():
        """
        Thought to be the best augmentation
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), p=1.0),
            albumentations.Rotate(limit=10, p=0.85),
            albumentations.PixelDropout(),
            albumentations.FancyPCA(alpha=0.1, p=0.5),
            albumentations.CenterCrop(512, 512),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])

    @staticmethod
    def complicated_augmentations():
        """
        Most complicated and convoluted augmentations
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.Rotate(limit=15, p=1.0),
            # albumentations.RandomScale(),
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), p=1.0),
            albumentations.CenterCrop(512, 512),
            albumentations.VerticalFlip(),
            albumentations.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.8),
            # albumentations.FancyPCA(alpha=0.1, always_apply=False, p=0.5),
            albumentations.HorizontalFlip(p=0.5),
            albumentations.GaussianBlur(),
            # albumentations.GaussNoise(),
            albumentations.augmentations.dropout.grid_dropout.GridDropout(),
            albumentations.RandomGridShuffle(),
            albumentations.PixelDropout(),
            albumentations.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])

    @staticmethod
    def complicated_augmentations_with_greyscale():
        """
        Variant of complicated augmentation with greyscale
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.Rotate(limit=10, p=1.0),
            albumentations.RandomScale(),
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), p=1.0),
            albumentations.CenterCrop(512, 512),
            albumentations.VerticalFlip(),
            albumentations.ColorJitter(),
            albumentations.GaussNoise(p=1.0),
            albumentations.FancyPCA(alpha=0.1, p=0.5),
            albumentations.HorizontalFlip(),
            albumentations.ChannelDropout(),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])

    @staticmethod
    def complicated_augmentations_with_greyscale_extra():
        """
        Complicated augmentations with greyscale and extra components
        :return: composed augmentations
        """
        return albumentations.Compose([
            albumentations.RandomResizedCrop((512, 512), scale=(0.8, 1.0)),
            albumentations.Rotate(limit=20, p=0.5),
            albumentations.CenterCrop(512, 512),
            albumentations.RandomScale(scale_limit=0.2, p=0.5),
            albumentations.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=0, p=0.5),
            albumentations.HorizontalFlip(p=0.7),
            albumentations.VerticalFlip(p=0.7),
            albumentations.ToGray(p=0.2),
            albumentations.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.8),
            albumentations.Perspective(scale=(0.05, 0.1), p=0.5),
            albumentations.ChannelDropout(),
            albumentations.FancyPCA(),
            albumentations.GaussNoise(),
            albumentations.GaussianBlur(),
            albumentations.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            albumentations.Normalize(timm.data.IMAGENET_DEFAULT_MEAN, timm.data.IMAGENET_DEFAULT_STD),
            albumentations.pytorch.transforms.ToTensorV2()
        ])
