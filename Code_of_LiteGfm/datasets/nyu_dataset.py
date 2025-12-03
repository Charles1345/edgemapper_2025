from __future__ import absolute_import, division, print_function
import os
import numpy as np
from PIL import Image
import torch
from .mono_dataset import MonoDataset

class NYUv2Dataset(MonoDataset):
    """NYUv2 Dataset Loader for LiteGFM, resizes images to 320x240"""
    def __init__(self, data_path, filenames, height=240, width=320, frame_idxs=[0], num_scales=4, is_train=True, img_ext='.png'):
        super(NYUv2Dataset, self).__init__(
            data_path, filenames, height, width, frame_idxs, num_scales, is_train, img_ext)

    def get_color(self, folder, frame_index, side, do_flip):
        # NYUv2 does not have stereo, so 'side' is ignored
        img_path = os.path.join(self.data_path, folder)
        if os.path.isdir(img_path):
            # folder is a directory, images are named by frame_index
            img_file = os.path.join(img_path, f"{frame_index}{self.img_ext}")
        else:
            # folder is a file path
            img_file = img_path
        color = self.loader(img_file)
        if do_flip:
            color = color.transpose(Image.FLIP_LEFT_RIGHT)
        return color

    def check_depth(self):
        return True

    def get_depth(self, folder, frame_index, side, do_flip):
        # NYUv2 depth maps are assumed to be stored as 16-bit PNGs in a 'depth' subfolder
        depth_path = os.path.join(self.data_path, folder, 'depth', f"{frame_index}.png")
        if not os.path.exists(depth_path):
            raise FileNotFoundError(f"Depth file not found: {depth_path}")
        depth_gt = np.array(Image.open(depth_path)).astype(np.float32) / 1000.0  # convert to meters
        if do_flip:
            depth_gt = np.fliplr(depth_gt)
        return depth_gt
