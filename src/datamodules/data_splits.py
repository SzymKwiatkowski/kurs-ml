"""Init data split"""
from sklearn.model_selection import train_test_split
from common.common_types import ImageData as ImgD


def basic_split(images: list[ImgD], train_size: float):
    """
    :param images: images data to split
    :param train_size: train size for split.
    :return: dataframe containing train, val, and test data.
    """

    train, val_test = train_test_split(images, train_size=train_size, random_state=42)
    val, test = train_test_split(val_test, test_size=0.3, random_state=42)
    return train, val, test
