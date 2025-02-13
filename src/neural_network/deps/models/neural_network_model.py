"""Lightning neural network model implementation"""
import lightning.pytorch as pl
import torch
import torchmetrics


# pylint: disable=W0221
class LitModel(pl.LightningModule):
    """Lightning module wrapping machine learning actions"""

    def __init__(self, model, loss_function, out_features):
        super().__init__()

        self.network = model
        self.loss_function = loss_function
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=out_features)

    def validation_step(self, batch, _):
        inputs, target = batch
        outputs = self(inputs)
        loss = self.loss_function(outputs, target)
        self.accuracy(outputs, target)
        self.log("val_loss", loss)
        self.log('val_acc', self.accuracy, prog_bar=True)

    def forward(self, x):
        return self.network(x)

    def training_step(self, batch, _):
        inputs, labels = batch
        outputs = self(inputs)

        loss = self.loss_function(outputs, labels)

        self.accuracy(outputs, labels)
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', self.accuracy, prog_bar=True)

        return loss

    def test_step(self, batch, _):
        inputs, target = batch
        outputs = self(inputs)
        loss = self.loss_function(outputs, target)
        self.accuracy(outputs, target)
        self.log("test_loss", loss)
        self.log("test_loss", self.accuracy)

    def configure_optimizers(self):
        # Tym razem użyjmy optimizera Adam - uczenie powinno być szybsze
        return torch.optim.Adam(self.parameters(), lr=1e-3)
