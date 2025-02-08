from pathlib import Path
from typing import Optional
import pandas as pd
from lightning import pytorch as pl
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

from datasets.wheat import WheatDataset


class WheatDatamodule(pl.LightningDataModule):
    def __init__(
            self,
            data_path: Path,
            batch_size: int = 16,
            num_workers: int = 4):
        super().__init__()

        self._data_path = data_path
        self._batch_size = batch_size
        self._num_workers = num_workers

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: Optional[str] = None):
        if self.train_dataset is not None:
            return

        train_df = pd.read_csv(self._data_path / "train.csv")
        image_ids = train_df['image_id'].unique()
        valid_ids = image_ids[-665:]
        train_ids = image_ids[:-665]
        # Split data from datasets
        valid_df = train_df[train_df['image_id'].isin(valid_ids)]
        train_df = train_df[train_df['image_id'].isin(train_ids)]

        train_dir = self._data_path / "train"
        test_dir = self._data_path / "test"

        self.train_dataset = WheatDataset(
            train_df,
            train_dir,
            self.get_train_transform(),
        )

        self.val_dataset = WheatDataset(
            valid_df,
            train_dir,
            self.get_valid_transform(),
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self._batch_size, num_workers=self._num_workers, collate_fn=self.collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self._batch_size, num_workers=self._num_workers, collate_fn=self.collate_fn,
        )

    # Albumentations
    @staticmethod
    def get_train_transform():
        return A.Compose([
            A.Flip(0.5),
            ToTensorV2(p=1.0)
        ], bbox_params={'format': 'pascal_voc', 'label_fields': ['labels']})

    @staticmethod
    def get_valid_transform():
        return A.Compose([
            ToTensorV2(p=1.0)
        ], bbox_params={'format': 'pascal_voc', 'label_fields': ['labels']})

    def collate_fn(batch):
        return tuple(zip(*batch))
