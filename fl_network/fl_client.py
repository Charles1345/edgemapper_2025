import os
import random
import time
from typing import Tuple

import h5py
from loguru import logger
import numpy as np
import omegaconf
import torch
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from peernet.networks import ZMQ_Pair  # type: ignore

from dataset.dataset import TransformedDataset
from dataset.transforms import Resize, RandomHorizontalFlip, RandomChannelSwap, ToTensor
from guidedepth.losses import Depth_Loss
from guidedepth.metrics import AverageMeter, Result
from guidedepth.model.GuideDepth import GuideDepth

DATA_BASE = "/home/Richardy/edgemapper-2025/data"


class FLClient:
    def __init__(self, device_name: str):
        self.net_config = omegaconf.OmegaConf.load("net_config.yaml")
        self.network = ZMQ_Pair(device_name=device_name, **self.net_config)

        self.CHECKPOINTS_PTH = './checkpoints'
        self.RESULTS_PTH = './results'
        if not os.path.isdir(self.CHECKPOINTS_PTH):
            os.mkdir(self.CHECKPOINTS_PTH)

        if not os.path.isdir(self.RESULTS_PTH):
            os.mkdir(self.RESULTS_PTH)

        self.global_epoch = 0
        self.local_epoch = 0
        self.LOCAL_EPOCHS = 20
        self.BATCH_SIZE = 32

        self.model = GuideDepth(False)
        self.device = torch.device(
            'cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters())
        self.lr_scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 15, gamma=0.1)
        self.loss_func = Depth_Loss(0.1, 1, 1, 10.0)
        self.val_losses = []

        # Get the dataset for this client
        try:
            self.index = list(self.net_config.devices.keys()
                              ).index(device_name)
        except IndexError:
            logger.error(f"Device name {device_name} not found in net_config.yaml")
            self.index = 0

        logger.info(f"Client index for {device_name} is {self.index}")

    def _load_from_h5(self, h5_path) -> Tuple[np.ndarray, np.ndarray]:
        with h5py.File(h5_path, 'r') as h5_file:
            X_data = np.array(h5_file['X'])
            y_data = np.array(h5_file['y'])

        logger.info(f"Dataset loaded from {h5_path}")
        logger.debug(f"Loaded X_data of shape {X_data.shape} and y_data of shape {y_data.shape}")
        return X_data, y_data

    def _load_random_dataset_from_h5(self):
        """
        Randomly select a room from the path.
        """
        base_path = os.path.join(DATA_BASE, "h5s", f"{self.index}")
        rooms = os.listdir(base_path)
        room = random.choice(rooms)

        train_path = os.path.join(base_path, f"{room}", "train.h5")
        val_path = os.path.join(base_path, f"{room}", "val.h5")

        train_X, train_y = self._load_from_h5(train_path)
        val_X, val_y = self._load_from_h5(val_path)

        train_transform = transforms.Compose([
            Resize((480, 640)),
            RandomHorizontalFlip(),
            RandomChannelSwap(0.5),
            ToTensor(test=False, maxDepth=10.0)
        ])

        val_transform = transforms.Compose([
            Resize((480, 640)),
            ToTensor(test=True, maxDepth=10.0)
        ])

        train_dataset = TransformedDataset(
            train_X, train_y, 'train', train_transform)
        val_dataset = TransformedDataset(val_X, val_y, 'val', val_transform)

        self.train_loader = DataLoader(
            train_dataset, batch_size=self.BATCH_SIZE, shuffle=False, drop_last=True)
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.BATCH_SIZE, shuffle=False, drop_last=True)
        logger.info("Created dataloaders")

    def _download_model(self):
        # Pytorch load state dict for the model
        self.global_epoch, server_gradients = self.network.recv("server")
        self.model.load_state_dict(server_gradients)
        logger.info("Succesfully received model from server")
        # logger.debug(f"Successfully received model {server_gradients['up_3.SE_block.fc.0.weight']} from server.")

    def _train_epoch(self):
        # 1. getting the right data
        # 2. training on that split of data
        logger.info("Training model")

        torch.cuda.empty_cache()

        self.model.train()
        accumulated_loss = 0.0
        for batch_idx, batch in enumerate(self.train_loader):
            image, gt = self._unpack_and_move(batch)
            self.optimizer.zero_grad()

            prediction = self.model(image)

            loss_value = self.loss_func(prediction, gt)
            loss_value.backward()
            self.optimizer.step()

            accumulated_loss += loss_value.item()

        # Report
        current_time = time.strftime('%H:%M', time.localtime())
        average_loss = accumulated_loss / (len(self.train_loader.dataset) + 1)
        logger.info(
            f"{current_time} - Average Training Loss: {average_loss:3.4f}")

    def _val_epoch(self):
        torch.cuda.empty_cache()
        self.model.eval()
        accumulated_loss = 0.0
        average_meter = AverageMeter()

        # self.val_losses = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                t0 = time.time()
                image, gt = self._unpack_and_move(batch)
                data_time = time.time() - t0

                t0 = time.time()
                inv_prediction = self.model(image)
                prediction = self._inverse_depth_norm(inv_prediction)
                gpu_time = time.time() - t0

                loss_value = self.loss_func(
                    inv_prediction, self._depth_norm(gt))
                accumulated_loss += loss_value.item()

                result = Result()
                result.evaluate(prediction.data, gt.data)
                average_meter.update(
                    result, gpu_time, data_time, image.size(0))

        # Report
        avg = average_meter.average()
        current_time = time.strftime('%H:%M', time.localtime())
        average_loss = accumulated_loss / (len(self.val_loader.dataset) + 1)
        self.val_losses.append(average_loss)
        logger.info(
            f"{current_time} - Average Validation Loss: {average_loss:3.4f}")

        logger.info('\n*\n'
                    'RMSE={average.rmse:.3f}\n'
                    'MAE={average.mae:.3f}\n'
                    'Delta1={average.delta1:.3f}\n'
                    'Delta2={average.delta2:.3f}\n'
                    'Delta3={average.delta3:.3f}\n'
                    'REL={average.absrel:.3f}\n'
                    'Lg10={average.lg10:.3f}\n'
                    't_GPU={time:.3f}\n'.format(
                        average=avg, time=avg.gpu_time))

    def _upload_gradients(self):
        # Send model weights to server
        gradients = torch.load(os.path.join(
            self.RESULTS_PTH, f"gradients_{self.global_epoch}.pth"), map_location='cpu')
        self.network.send("server", gradients)
        logger.info("Successfully sent gradients to server.")
        # logger.debug("Successfully sent gradients {gradients} to server")

    def _save_checkpoint(self):
        # Save checkpoint for training
        checkpoint_dir = os.path.join(self.CHECKPOINTS_PTH,
                                      f"checkpoint_{self.local_epoch}.pth")
        torch.save({
            'epoch': self.global_epoch,
            'val_losses': self.val_losses,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'lr_scheduler': self.lr_scheduler.state_dict(),
        }, checkpoint_dir)
        current_time = time.strftime('%H:%M', time.localtime())
        logger.info(f"{current_time} - Checkpoint saved")

    def _save_model(self):
        # Save model weights to .pth for sending to server
        best_checkpoint_pth = os.path.join(self.CHECKPOINTS_PTH,
                                           f"checkpoint_{self.LOCAL_EPOCHS - 1}.pth")
        best_model_pth = os.path.join(self.RESULTS_PTH,
                                      f"gradients_{self.global_epoch}.pth")

        checkpoint = torch.load(best_checkpoint_pth)
        torch.save(checkpoint['model'], best_model_pth)
        logger.info('Model saved.')

    def _inverse_depth_norm(self, depth):
        zero_mask = depth == 0.0
        depth = 10.0 / depth
        depth = torch.clamp(depth, 10.0 / 100, 10.0)
        depth[zero_mask] = 0.0
        return depth

    def _depth_norm(self, depth):
        zero_mask = depth == 0.0
        depth = torch.clamp(depth, 10.0 / 100, 10.0)
        depth = 10.0 / depth
        depth[zero_mask] = 0.0
        return depth

    def _unpack_and_move(self, data):
        if isinstance(data, (tuple, list)):
            image = data[0].to(self.device, non_blocking=True)
            gt = data[1].to(self.device, non_blocking=True)
            return image, gt
        if isinstance(data, dict):
            keys = data.keys()
            image = data['image'].to(self.device, non_blocking=True)
            gt = data['depth'].to(self.device, non_blocking=True)
            return image, gt

    def run(self):
        while (True):
            logger.info(f"Starting global epoch {self.global_epoch}")
            self._download_model()
            for self.local_epoch in range(self.LOCAL_EPOCHS):
                logger.info(f"Starting local epoch {self.local_epoch}")
                self._load_random_dataset_from_h5()
                self._train_epoch()
                self._val_epoch()
                self._save_checkpoint()
                logger.info(f"Finished local epoch {self.local_epoch}")
            logger.info(f"Finished global epoch {self.global_epoch} \n\n")
            self._save_model()
            self._upload_gradients()
