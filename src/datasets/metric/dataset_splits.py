"""Dataset splits definition module"""
from sklearn.model_selection import train_test_split


class DatasetSplits:
    """Dataset splits definitions"""

    @staticmethod
    def basic_split(dirs, train_size):
        """
        Defined basic split
        :param dirs: directories list
        :param train_size: train size in ratio (0, 1.0)
        :return: train and test splits
        """
        return train_test_split(dirs, train_size=train_size, random_state=42)
