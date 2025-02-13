"""Datamodule implemention for learning dataset"""
import os
from pathlib import Path
import glob
import json

from lightning import pytorch as pl
from torch.utils.data import DataLoader

from datasets import ImagenetDataset
from common import ImageData as ImgD
from datamodules.data_splits import basic_split


# pylint: disable=R0902
class ImagenetDatamodule(pl.LightningDataModule):
    """Class implementation for datamodule for learning dataset"""

    def __init__(
            self,
            data_path: Path,
            batch_size: int = 32,
            num_workers: int = 4,
            train_size: float = 0.8):
        super().__init__()

        self._data_path = data_path
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._train_size = train_size
        self.ann = self.parse_annotations()
        self.images = self.get_images_paths()

        self.train_images, self.val_images, self.test_images = basic_split(self.images, self._train_size)
        self.n_classes = len(self.ann.values())

        self.train_dataset = ImagenetDataset(self.train_images, self.n_classes)
        self.val_dataset = ImagenetDataset(self.val_images, self.n_classes)
        self.test_dataset = ImagenetDataset(self.test_images, self.n_classes)

        self.save_hyperparameters(ignore=['data_path', 'number_of_workers'])

    def get_images_paths(self) -> list[ImgD]:
        """
        :return: list of images data
        """
        directories = [x[0] for x in os.walk(self._data_path)]
        return [ImgD(label=int(os.path.basename(directory)), path=filepath)
                for directory in directories
                for filepath in glob.glob(str(directory) + "/*.jpg")]

    def parse_annotations(self) -> dict[int, str]:
        """
        :return: returns annotations read from json file in data directory
        """
        with json.load(open(self._data_path / "imagenet_class_index.json", 'r', encoding='UTF-8')) as annotation_file:
            annotations_raw = annotation_file
            result = {int(key): value for key, value in annotations_raw.items()}
        return result

    def train_dataloader(self):
        """
        :rtype: return train data loader
        """
        return DataLoader(
            self.train_dataset, batch_size=self._batch_size, num_workers=self._num_workers
        )

    def val_dataloader(self):
        """
        :return: return val data loader
        """
        return DataLoader(
            self.val_dataset, batch_size=self._batch_size, num_workers=self._num_workers
        )

    def test_dataloader(self):
        """
        :rtype: return test data loader
        """
        return DataLoader(
            self.test_dataset, batch_size=self._batch_size, num_workers=self._num_workers
        )
