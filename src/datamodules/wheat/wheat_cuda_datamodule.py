"""Wheat cuda supported model data module"""
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from lightning import pytorch as pl
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from sklearn.model_selection import StratifiedKFold

from datasets.wheat.wheat_data import WheatData


# pylint: disable=R0902, R0801
class WheatCudaDatamodule(pl.LightningDataModule):
    """Wheat cuda supported model data module class definition"""

    def __init__(
            self,
            data_path: Path,
            batch_size: int = 16,
            num_workers: int = 4,
            img_size: int = 256):
        super().__init__()

        self.data_path = data_path
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._img_size = img_size

        self.train_img_dir = None
        self.test_img_dir = None

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

        self.setup()

    def setup(self, stage: Optional[str] = None):
        if self.train_dataset is not None:
            return

        train_df = pd.read_csv(self.data_path / "train.csv")
        train_dir = self.data_path / "train"
        test_dir = self.data_path / "test"
        self.train_img_dir = train_dir
        self.test_img_dir = test_dir
        fold_number = 0

        bbox = np.stack(train_df['bbox'].apply(lambda x: np.fromstring(x[1:-1], sep=',')))
        for i, col in enumerate(['x', 'y', 'w', 'h']):
            train_df[col] = bbox[:, i]
        train_df.drop(columns=['bbox'], inplace=True)

        skf = StratifiedKFold(n_splits=5, shuffle=True)

        df_folds = train_df[['image_id']].copy()
        df_folds['bbox_count'] = 1
        df_folds = df_folds.groupby('image_id').count()  # num bbox for each img_id
        df_folds['source'] = train_df[['image_id', 'source']].groupby('image_id').min()[
            'source']  # get source from each img_id
        df_folds.loc[:, 'stratify_group'] = np.char.add(
            df_folds['source'].values.astype(str),
            df_folds['bbox_count'].apply(lambda x: f'_{x // 15}').values.astype(str)
        )
        df_folds.loc[:, 'fold'] = 0

        for fold_num, (_, val_idx) in enumerate(skf.split(X=df_folds.index, y=df_folds['stratify_group'])):
            df_folds.loc[df_folds.iloc[val_idx].index, 'fold'] = fold_num

        self.train_dataset = WheatData(
            img_ids=df_folds[df_folds['fold'] != fold_number].index.values,
            train_path=train_dir,
            df=train_df,
            transform=WheatCudaDatamodule.train_transforms(self._img_size),
            test=False,
            image_size=self._img_size)

        self.val_dataset = WheatData(
            img_ids=df_folds[df_folds['fold'] == fold_number].index.values,
            train_path=train_dir,
            df=train_df,
            transform=WheatCudaDatamodule.valid_transforms(self._img_size),
            test=True,
            image_size=self._img_size)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self._batch_size, num_workers=self._num_workers, collate_fn=self.collate_fn,
            drop_last=True, sampler=RandomSampler(self.train_dataset), pin_memory=False
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self._batch_size, num_workers=self._num_workers, collate_fn=self.collate_fn,
            shuffle=False, pin_memory=False, sampler=SequentialSampler(self.val_dataset)
        )

    # Albumentations
    @staticmethod
    def train_transforms(img_size: int = 256):
        """
        :param img_size: specified image output size
        :return: create train transformation for defined image output size
        """
        return A.Compose([
            A.RandomSizedCrop(min_max_height=(800, 800), size=(1024, 1024), p=0.5),
            A.OneOf([
                A.HueSaturationValue(hue_shift_limit=0.2, sat_shift_limit=0.2,
                                     val_shift_limit=0.2, p=0.9),
                A.RandomBrightnessContrast(brightness_limit=0.2,
                                           contrast_limit=0.2, p=0.9),
            ], p=0.9),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Resize(height=img_size, width=img_size, p=1),
            ToTensorV2(p=1.0)],
            p=1.0,
            bbox_params=A.BboxParams(
                format='pascal_voc',
                label_fields=['labels']
            )
        )

    @staticmethod
    def valid_transforms(img_size: int):
        """
        :param img_size: specified image output size
        :return: create train transformation for defined image output size
        """
        return A.Compose(
            [
                A.Resize(height=img_size, width=img_size, p=1.0),
                ToTensorV2(p=1.0),
            ],
            p=1.0,
            bbox_params=A.BboxParams(
                format='pascal_voc',
                label_fields=['labels']
            )
        )

    @staticmethod
    def collate_fn(batch):
        """
        Collate function for data loader
        :param batch: batch used during training
        :return: collated data
        """
        return tuple(zip(*batch))
