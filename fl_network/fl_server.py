import copy
import os
import sys

import omegaconf
from loguru import logger
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Code_of_LiteGfm import LiteGfm
from peernet.networks import ZMQ_Pair  # type: ignore


class FLServer:
    def __init__(self):
        self.net_config = omegaconf.OmegaConf.load("net_config.yaml")
        self.network = ZMQ_Pair(device_name="server", **self.net_config)

        self.global_epoch = 0
        self.NUM_GLOBAL_EPOCHS = 10

        self.model = LiteGfm(in_chans=3, model='litegfm', height=240, width=320)
        # Optionally, load pretrained weights if available:
        # self.model.load_state_dict(torch.load('path/to/litegfm_pretrained.pth'))

        self.gradients = []

    def _upload_model(self):
        # Need to send gradients to each client device
        logger.info("Uploading model")
        for device in self.net_config.devices:
            if device == "server":
                continue

            gradients = self.model.state_dict()
            gradients_copy = copy.deepcopy(gradients)
            self.network.send(device, [self.global_epoch, gradients_copy])
            logger.info(f"Successfully sent model to {device}")
        # logger.debug(f"Successfully sent model: {
        #              gradients_copy} to all devices.")

    def _download_gradients(self):
        self.gradients = []

        for device in self.net_config.devices:
            if device == "server":
                continue
            
            logger.info(f"Waiting on gradients from {device}")
            device_gradients = self.network.recv(device)
            self.gradients.append(device_gradients)
            logger.info(f"Successfully received gradients from {device}.")
            # logger.debug(f"Succesfully received gradients {device_gradients} from {device}")
        logger.info("Successfully received all gradients from clients")

    def _aggregate_gradients(self):
        logger.info("Aggregating gradients")
        w_glob = None
        for idx, w_local in enumerate(self.gradients):
            if idx == 0:
                w_glob = copy.deepcopy(w_local)
            else:
                for k in w_glob.keys():
                    w_glob[k] = torch.add(w_glob[k], w_local[k])

        for k in w_glob.keys():
            w_glob[k] = torch.div(w_glob[k], len(self.gradients))

        self.model.load_state_dict(w_glob)
        logger.info("Aggregated gradients")

    def run(self):
        for self.global_epoch in range(self.NUM_GLOBAL_EPOCHS):
            logger.info(f"Starting iteration {self.global_epoch}")
            self._upload_model()
            self._download_gradients()
            self._aggregate_gradients()
            logger.info(f"Finished iteration {self.global_epoch} \n\n")
