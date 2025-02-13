"""Init data split"""
from sklearn.model_selection import train_test_split


def basic_split_segmentation(images, train_size=0.6) -> tuple[list, list, list]:
    """
    :param images: images data to split
    :param train_size: specified train size
    :return: tuple of train, test and validation images
    """
    train_images, valtest_images = train_test_split(images, train_size=train_size)
    val_images, test_images = train_test_split(valtest_images, train_size=0.5)
    return train_images, val_images, test_images
