"""Detection program implementation"""
import mlflow
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from program_base import Program
from datamodules.wheat import WheatDatamodule
import detection.detection_settings as dets


class DetectionProgram(Program):
    """Detection program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: dets.DetectionSettings = self.bind_settings(
            dets.DetectionSettings
        )
        print("Prepare program")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")

        datamodule = WheatDatamodule(
            self.settings.data_path,
            self.settings.batch_size,
            4
        )

        train_dataloader = datamodule.train_dataloader()

        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        num_classes = 2  # 1 class (wheat) + background

        # get number of input features for the classifier
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=0.00001)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

        loss_hist = Averager()
        num_epochs = 10
        itr = 1

        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        for epoch in range(num_epochs):
            loss_hist.reset()

            for images, targets, image_ids in train_dataloader:

                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                loss_dict = model(images, targets)

                losses = sum(loss for loss in loss_dict.values())
                loss_value = losses.item()

                mlflow.log_metric('loss', loss_value)

                loss_hist.send(loss_value)

                optimizer.zero_grad()
                losses.backward()
                optimizer.step()

                if itr % 50 == 0:
                    print(f"Iteration #{itr} loss: {loss_value}")

                itr += 1

            # update the learning rate
            if lr_scheduler is not None:
                lr_scheduler.step()

            print(f"Epoch #{epoch} loss: {loss_hist.value}")


class Averager:
    def __init__(self):
        self.current_total = 0.0
        self.iterations = 0.0

    def send(self, value):
        self.current_total += value
        self.iterations += 1

    @property
    def value(self):
        if self.iterations == 0:
            return 0
        else:
            return 1.0 * self.current_total / self.iterations

    def reset(self):
        self.current_total = 0.0
        self.iterations = 0.0
