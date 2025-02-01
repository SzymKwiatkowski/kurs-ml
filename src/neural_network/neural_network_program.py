"""Neural Network program implementation"""
import mlflow
import torch
import torchvision
from torch import nn
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import MLFlowLogger

from program_base.program import Program
from neural_network.deps.models.model_assembler import get_model
from neural_network.deps.pytorch_train_test import train, test
from neural_network.deps.models.neural_network_model import LitModel
import neural_network as nnet


class NeuralNetworkProgram(Program):
    """Neural Network program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: nnet.NeuralNetworkSettings = self.bind_settings(nnet.NeuralNetworkSettings)

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        train_loader, val_loader, test_loader, classes = NeuralNetworkProgram.get_data_loaders()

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

    @staticmethod
    def get_data_loaders():
        convert_to_tensor = torchvision.transforms.ToTensor()
        train_cifar10_ = torchvision.datasets.CIFAR10('CIFAR10', download=True, train=True, transform=convert_to_tensor)
        test_cifar10 = torchvision.datasets.CIFAR10('CIFAR10', train=False, transform=convert_to_tensor)
        train_cifar10, val_cifar10 = torch.utils.data.random_split(train_cifar10_, [0.9, 0.1],
                                                                   torch.Generator().manual_seed(42))
        train_loader = torch.utils.data.DataLoader(train_cifar10_, batch_size=512, num_workers=2)
        val_loader = torch.utils.data.DataLoader(val_cifar10, batch_size=512, num_workers=2)
        test_loader = torch.utils.data.DataLoader(test_cifar10, batch_size=512, num_workers=2)

        return train_loader, val_loader, test_loader, train_cifar10_.classes
