"""Init data split"""
from sklearn.model_selection import train_test_split
from common.common_types import ImageData as ImgD


def basic_split_segmentation(images, train_size=0.6):
    train_images, valtest_images = train_test_split(images, train_size=train_size)
    val_images, test_images = train_test_split(valtest_images, train_size=0.5)
    return train_images, val_images, test_images
