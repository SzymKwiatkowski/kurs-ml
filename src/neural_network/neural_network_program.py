"""Neural Network program implementation"""
import torch
from torch import nn
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import MLFlowLogger
import mlflow

from program_base.program import Program
from neural_network.deps.models.model_assembler import get_model
from neural_network.deps.pytorch_train_test import train, test
from neural_network.deps.models.neural_network_model import LitModel
from neural_network.neural_network_settings import NeuralNetworkSettings
from datamodules import get_train_cifar10


class NeuralNetworkProgram(Program):
    """Neural Network program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: NeuralNetworkSettings = self.bind_settings(NeuralNetworkSettings)

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        train_loader, val_loader, test_loader, classes = get_train_cifar10()

        image_size = 3 * 32 * 32
        model = get_model(image_size, len(classes))
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-1)
        loss_function = nn.CrossEntropyLoss()
        device = torch.device("cuda")

        with mlflow.start_run():
            mlflow.pytorch.autolog()
            if self.settings.run_select == "lightning":
                lit_model = LitModel(model, loss_function, len(classes))
                mlf_logger = MLFlowLogger(experiment_name=self._name,
                                          tracking_uri=self._base_settings.tracking_uri)
                trainer = Trainer(logger=mlf_logger, accelerator='cuda')
                trainer.fit(lit_model, train_dataloaders=train_loader, val_dataloaders=val_loader)
                _ = trainer.test(lit_model, dataloaders=test_loader)
            else:
                train(train_loader, val_loader, optimizer, loss_function, model, device)
                test(test_loader, device, model)
