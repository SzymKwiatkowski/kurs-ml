"""Wheat dataset module definition"""
from pathlib import Path
import numpy as np

from torch.utils.data import Dataset
from PIL import Image
import torch


# pylint: disable=R0913, R0917
class WheatDataset(Dataset):
    """Wheat dataset class definition"""

    def __init__(self, df=None, mode="train", image_dir="", img_size: int = 256, transforms=None):
        super().__init__()
        if df is not None:
            self.df = df.copy()
            self.image_ids = df['image_id'].unique()
        else:
            # Test case
            self.df = None
            self.image_ids = [p.stem for p in Path(image_dir).glob("*.jpg")]
        self.image_dir = image_dir
        self.transforms = transforms
        self.mode = mode
        self.img_size = img_size

    def __getitem__(self, index: int):

        image_id = self.image_ids[index]
        # Could be one or many rows.

        image = Image.open(f'{self.image_dir}/{image_id}.jpg').convert("RGB")
        # Convert to Numpy array
        image = np.array(image)
        image = image / 255.0
        image = image.astype(np.float32)

        if self.mode != "test":

            records = self.df[self.df['image_id'] == image_id]

            area = records["area"].values
            area = torch.as_tensor(area, dtype=torch.float64)

            boxes = torch.as_tensor(records[["x", "y", "x_max", "y_max"]].values, dtype=torch.float64)

            # there is only one class, so always 1.
            labels = np.ones((records.shape[0],), dtype=np.int64)

            # suppose all instances are not crowd.
            iscrowd = torch.zeros((records.shape[0],), dtype=torch.int64)

            target = {}
            target['boxes'] = boxes
            target['labels'] = torch.from_numpy(labels)
            # target['masks'] = None
            target['image_id'] = torch.tensor([index])
            target['area'] = area
            target['iscrowd'] = iscrowd
            # These are needed as well by the efficientdet model.
            target['img_size'] = torch.tensor([(self.img_size, self.img_size)])
            target['img_scale'] = torch.tensor([1.])

        else:

            # test dataset must have some values so that transforms work.
            target = {'cls': torch.as_tensor([[0]], dtype=torch.float64),
                      'bbox': torch.as_tensor([[0, 0, 0, 0]], dtype=torch.float64),
                      'img_size': torch.tensor([(self.img_size, self.img_size)]),
                      'img_scale': torch.tensor([1.])}

        if self.mode != "test":
            if self.transforms:
                sample = {
                    'image': image,
                    'bboxes': target['boxes'],
                    'labels': labels
                }
                if len(boxes) > 0:
                    # Apply some augmentation on the fly.
                    sample = self.transforms(**sample)
                    image = sample['image']
                    boxes = sample['bboxes']
                    # Need yxyx format for EfficientDet.
                    # boxxxxes = zip(*boxes)
                    mapped = tuple(map(torch.tensor, zip(*boxes)))
                    if len(mapped) > 0:
                        target['boxes'] = torch.stack(mapped).permute(1, 0)

        else:
            sample = {
                'image': image,
                'bbox': target['bbox'],
                'cls': target['cls']
            }
            image = self.transforms(**sample)['image']

        return image, target, image_id

    def __len__(self) -> int:
        return len(self.image_ids)
