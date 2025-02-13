"""Classification Program implementation"""
import os
import lightning.pytorch as pl

from common import get_training_logger
from program_base import Program
from classification.classification_settings import ClassificationSettings as Cs
from classification.deps import ClassificationModel
from datamodules import ImagenetDatamodule, get_train_cifar10
from custom_logging import ProgramLogger


# pylint: disable=R0801
class ClassificationProgram(Program):
    """Classification program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: Cs = self.bind_settings(Cs)
        print("Prepare program")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        self.basic_logger = ProgramLogger.get_logger()

    # pylint: disable=R0914
    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")

        logger = get_training_logger(
            self.settings.logger,
            self._base_settings.tracking_uri,
            self._name,
            self.settings.neptune_token,
            self.settings.neptune_project,
        )

        pl.seed_everything(42, workers=True)
        patience = 25
        datamodule = None

        if self.settings.dataset_name == "cifar":
            train_loader, val_loader, test_loader, classes = get_train_cifar10()
            n_classes = len(classes)
        else:
            datamodule = ImagenetDatamodule(
                data_path=self.settings.data_path,
                batch_size=self.settings.batch_size,
                num_workers=4,
                train_size=0.8,
            )
            train_loader = datamodule.train_dataloader()
            val_loader = datamodule.val_dataloader()
            test_loader = datamodule.test_dataloader()
            n_classes = datamodule.n_classes

        model = ClassificationModel(
            lr=2.0e-2,
            lr_patience=10,
            lr_factor=0.5,
            n_classes=n_classes,
            model_selection=self.settings.model_name,
        )

        # pylint: disable=R0801
        if datamodule is not None:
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
            accelerator="cuda",  # change to 'cpu' if needed
            max_epochs=self.settings.epochs,
        )

        trainer.fit(
            model=model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )

        results = trainer.test(
            model=model,
            ckpt_path=checkpoint_callback.best_model_path,
            dataloaders=test_loader,
        )

        print(results)
