import pytorch_lightning as pl
from effdet import create_model
from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain
from effdet.efficientdet import HeadNet
import torch


class WheatModel(pl.LightningModule):

    def __init__(self, df, fold, train_image_folder):
        super().__init__()
        self.df = df
        self.train_df = self.df.loc[lambda df: df["fold"] != fold]
        self.valid_df = self.df.loc[lambda df: df["fold"] == fold]
        self.image_dir = train_image_folder
        self.model = self.get_train_efficientdet()
        self.num_workers = 4
        self.batch_size = 8

    def forward(self, image, target):
        return self.model(image, target)

    @staticmethod
    def get_train_efficientdet():
        config = get_efficientdet_config('tf_efficientdet_d5')
        # net = EfficientDet(config, pretrained_backbone=True)
        # checkpoint = torch.load(
        #     '../input/efficientdet-model/eff_det_models/tf_efficientdet_d5-ef44aea8.pth')  # d3-d7 ('efficientdet_model' folder)
        # net.load_state_dict(checkpoint)
        net = create_model('tf_efficientdet_d5', bench_task='train', num_classes=2, bench_labeler=True, pretrained=True)
        # config.num_classes = 1
        # config.image_size = 256
        # net.class_net = HeadNet(config, num_outputs=config.num_classes, norm_kwargs=dict(eps=.001, momentum=.01))
        # return DetBenchTrain(net, config)
        return net
