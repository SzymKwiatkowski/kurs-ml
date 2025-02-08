"""Encoder program implementation"""

import pickle
from pathlib import Path
import argparse
import yaml
import os

import lightning.pytorch as pl

from program_base import Program
from custom_logging import ProgramLogger
import encoder as enc
from datamodules.metric import MetricLearningDataModule
from encoder.deps import EmbeddingModel
from common import get_training_logger


class EncoderProgram(Program):
    """Encoder program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("Prepare program")
        self.settings: enc.EncoderSettings = self.bind_settings(enc.EncoderSettings)
        print("Prepare program")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        self.basic_logger = ProgramLogger.get_logger()

        logger = get_training_logger(
            self.settings.logger,
            self._base_settings.tracking_uri,
            self._name,
            self.settings.neptune_token,
            self.settings.neptune_project,
        )

        pl.seed_everything(42, workers=True)
        patience = 25

        datamodule = MetricLearningDataModule(
            data_path=self.settings.data_path,
            number_of_places_per_batch=12,
            number_of_images_per_place=2,
            number_of_batches_per_epoch=100,
            augment=True,
            validation_batch_size=16,
            number_of_workers=4,
            train_size=0.8,
            augmentation_selection="minimal_augmentation",  # Name of augmentation function from Augmentations class
            transformations_selection="basic_transformation",
        )
        model = EmbeddingModel(
            embedding_size=2048,
            lr=7e-4,
            lr_patience=15,
            lr_factor=0.4,
            model="resnet18_model",
            miner="multi_similarity",
            loss_function="circle_loss",
            distance="cosine",
            distance_p=2,
            distance_power=1,
            distance_normalize_embedding=True,
            distance_is_inverted=False,
        )
        model.hparams.update(datamodule.hparams)

        model_summary_callback = pl.callbacks.ModelSummary(max_depth=-1)
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            filename="{epoch}-{val_precision_at_1:.5f}",
            mode="max",
            monitor="val_precision_at_1",
            verbose=True,
            save_last=True,
        )
        early_stop_callback = pl.callbacks.EarlyStopping(
            monitor="val_precision_at_1", mode="max", patience=patience
        )
        lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval="epoch")

        trainer = pl.Trainer(
            logger=logger,
            devices=1,
            callbacks=[
                model_summary_callback,
                checkpoint_callback,
                early_stop_callback,
                lr_monitor,
            ],
            accelerator="cuda",
            max_epochs=self.settings.max_epochs,
        )

        trainer.fit(model=model, datamodule=datamodule)
        predictions = trainer.predict(
            model=model,
            ckpt_path=checkpoint_callback.best_model_path,
            datamodule=datamodule,
        )

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
