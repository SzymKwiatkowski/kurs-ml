"""Fitter for model module"""
import os
from glob import glob
import time
from tqdm import tqdm

import torch
import mlflow


# pylint: disable=R0913, R0917, R0902, R0914
class Fitter:
    """Fitter for model class definition"""

    def __init__(self, model, device, scheduler, optimizer, log, img_size=256, epochs=10):
        self.model = model
        self.device = device
        self.image_size = img_size
        self.epochs = epochs
        self.log = log
        self.base_dir = os.path.join(os.getcwd(), "..", "models")

        self.epoch = 0
        self.best_summary_loss = 10 ** 5

        self.optimizer = optimizer
        self.scheduler = scheduler

        self.log.info(f"Begin training with {self.device}")

    def fit(self, train_loader, valid_loader):
        """
        Train model in train val loop
        :param train_loader: train data loader
        :param valid_loader: val data loader
        """
        for _ in range(self.epochs):
            summary_loss = self.train_epoch(train_loader)
            self.log.info(f'[TRAINING] Epoch {self.epoch}, Loss : {summary_loss.avg}')
            self.log_mlflow('train_loss', summary_loss)
            self.save(f'{self.base_dir}/last-checkpoint.bin')

            summary_loss = self.validation(valid_loader)
            self.log.info(f'[VALIDATION] Epoch {self.epoch}, Loss : {summary_loss.avg}')
            self.log_mlflow('val_loss', summary_loss)

            if self.best_summary_loss > summary_loss.avg:
                self.best_summary_loss = summary_loss.avg
                self.model.eval()
                self.save(f'{self.base_dir}/best-checkpoint-{str(self.epoch).zfill(2)}epoch.bin')
                for path in sorted(glob(f'{self.base_dir}/best-checkpoint-*epoch.bin'))[:-3]:
                    os.remove(path)

            self.epoch += 1

    def validation(self, valid_loader, img_size_=256):
        """
        Validation step
        :param valid_loader: validation dataset loader
        :param img_size_: image size
        :return: validation loss
        """
        device = torch.device("cpu")
        self.model.eval()
        self.model.to(device)
        summary_loss = AverageMeter()
        for images, targets, _ in tqdm(valid_loader):
            with torch.no_grad():
                pred_res = {}
                images = torch.stack(images)
                batch_size = images.shape[0]
                images = images.to(device).float()

                boxes = [target['boxes'].to(device).float() for target in targets]
                labels = [target['labels'].to(device).float() for target in targets]
                img_scale = torch.tensor([target['img_scale'].to(device) for target in targets])
                img_size = torch.tensor([(img_size_, img_size_) for target in targets]).to(device).float()

                pred_res['bbox'] = boxes
                pred_res['cls'] = labels
                pred_res['img_scale'] = img_scale
                pred_res['img_size'] = img_size

                outputs = self.model(images, pred_res)
                loss = outputs['loss']
                summary_loss.update(loss.detach().item(), batch_size)

        return summary_loss

    def train_epoch(self, train_loader, img_size_=256):
        """
        :param train_loader: validation dataset data loader
        :param img_size_: image size
        :return: train loss
        """
        self.model.train()
        self.model.to(self.device)
        summary_loss = AverageMeter()
        for images, targets, _ in tqdm(train_loader):
            target_res = {}
            images = torch.stack(images)
            images = images.to(self.device).float()
            batch_size = images.shape[0]

            boxes = [target['boxes'].to(self.device).float() for target in targets]
            labels = [target['labels'].to(self.device).float() for target in targets]
            img_scale = torch.tensor([target['img_scale'] for target in targets]).to(self.device).float()
            img_size = torch.tensor([(img_size_, img_size_) for target in targets]).to(self.device).float()

            target_res['bbox'] = boxes
            target_res['cls'] = labels
            target_res['img_scale'] = img_scale
            target_res['img_size'] = img_size

            self.optimizer.zero_grad()

            outputs = self.model(images, target_res)
            loss = outputs['loss']

            loss.backward()

            summary_loss.update(loss.detach().item(), batch_size)

            self.optimizer.step()

        return summary_loss

    def save(self, path):
        """
        Save model on request
        :param path:
        """
        self.model.eval()
        torch.save({
            'model_state_dict': self.model.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_summary_loss': self.best_summary_loss,
            'epoch': self.epoch,
        }, path)

    def log_mlflow(self, name, value):
        """
        Wrapped logging for mlflow
        :param name: name of the variable to log
        :param value: value for variable to log
        """
        mlflow.log_metric(name, value, step=self.epoch, timestamp=int(time.time()))


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.reset()

    def reset(self):
        """
        resets current state for meter
        """
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        """
        Updates values
        :param val: value to update
        :param n: multiplier
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
