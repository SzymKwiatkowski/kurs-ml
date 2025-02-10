"""Detection program implementation"""
import mlflow
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import time
from tqdm import tqdm

from custom_logging import ProgramLogger
from detection.deps import Fitter
from detection.deps.wheat_model import WheatModel
from program_base import Program
from datamodules.wheat import WheatDatamodule, WheatCudaDatamodule
import detection.detection_settings as dets


class DetectionProgram(Program):
    """Detection program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: dets.DetectionSettings = self.bind_settings(
            dets.DetectionSettings
        )
        self.logger = ProgramLogger.get_logger()
        print("Prepare program")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
        img_size = 256
        datamodule = WheatDatamodule(
            self.settings.data_path,
            self.settings.batch_size,
            4,
            img_size=img_size
        )

        train_dataloader = datamodule.train_dataloader()

        effdet = False

        if effdet:
            model = WheatModel.get_train_efficientdet()
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            model.to(device)
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=1e-4)
            lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

            fitter = Fitter(model=model, device=device, scheduler=lr_scheduler, optimizer=optimizer, log=self.logger,
                            img_size=img_size)
            datamodule = WheatCudaDatamodule(data_path=self.settings.data_path, batch_size=self.settings.batch_size,
                                             num_workers=4, img_size=img_size)

            fitter.fit(datamodule.train_dataloader(), datamodule.val_dataloader())
            return
        else:
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
            num_classes = 2  # 1 class (wheat) + background

            # get number of input features for the classifier
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            device = torch.device('cpu')

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=0.00001)
        optimizer = torch.optim.AdamW(params, lr=1e-4)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

        loss_hist = Averager()
        itr = 1

        # device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        # device = torch.device('cpu')
        model.to(device)

        for epoch in range(self.settings.epochs):
            loss_hist.reset()
            self.logger.info(f"Starting epoch: {epoch}")

            for images, targets, image_ids in tqdm(train_dataloader):
                if effdet:
                    target_res = {}
                    images = torch.stack(images)
                    images = images.to(device).float()
                    batch_size = images.shape[0]

                    boxes = [target['boxes'].to(device).float() for target in targets]
                    labels = [target['labels'].to(device).float() for target in targets]
                    img_scale = torch.tensor([target['img_scale'] for target in targets]).to(device).float()
                    img_size = torch.tensor([(img_size, img_size) for target in targets]).to(device).float()

                    target_res['bbox'] = boxes
                    target_res['cls'] = labels
                    target_res['img_scale'] = img_scale
                    target_res['img_size'] = img_size
                    outputs = model(images, target_res)
                    loss_value = outputs['loss']
                else:
                    images = list(image.to(device) for image in images)
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)

                    loss_value = sum(loss for loss in loss_dict.values())
                    # loss_value = loss_dict["loss"]
                    # detections = loss_dict["detections"]
                    # # Back to xyxy format.
                    # detections[:, :, [1, 0, 3, 2]] = detections[:, :, [0, 1, 2, 3]]

                mlflow.log_metric('loss', loss_value, step=itr, timestamp=int(time.time()))

                loss_hist.send(loss_value)

                optimizer.zero_grad()
                loss_value.backward()
                optimizer.step()

                if itr % 50 == 0:
                    self.logger.info(f"Current loss: {loss_value}, for epoch: {epoch}")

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
