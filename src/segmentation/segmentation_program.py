"""Segmentation program implementation"""

import os
import lightning.pytorch as pl
from pathlib import Path

from common import get_training_logger
from program_base.program import Program
import segmentation as seg
from custom_logging import ProgramLogger
from datamodules.segmentation import SegmentationDataModule
from segmentation.deps import SegmentationModel


class SegmentationProgram(Program):
    """Segmentation program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: seg.SegmentationSettings = self.bind_settings(
            seg.SegmentationSettings
        )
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

        datamodule = SegmentationDataModule(
            data_path=self.settings.data_root_dir,
            images_path=Path("Training_Images"),
            masks_path=Path("Ground_Truth"),
            batch_size=self.settings.batch_size,
            num_workers=self.settings.num_workers,
            train_size=self.settings.train_size,
            shape=(320, 320),
        )

        model = SegmentationModel(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            out_channels=1,
            min_lr=5e-5,
            factor=0.935,
            patience=10,
            lr=5e-4,
            model="unet",
        )

        model.hparams.update(datamodule.hparams)

        model_summary_callback = pl.callbacks.ModelSummary(max_depth=-1)
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            filename="{epoch}-{val_loss:.5f}",
            mode="min",
            monitor="val_loss",
            verbose=True,
            save_last=True,
        )
        early_stop_callback = pl.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=patience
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
            precision=self.settings.precision,
            max_epochs=self.settings.max_epochs,
            log_every_n_steps=2,
        )

        trainer.fit(model=model, datamodule=datamodule)
        trainer.test(model=model, datamodule=datamodule)

        print(f"Best model saved in: {checkpoint_callback.best_model_path}")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
