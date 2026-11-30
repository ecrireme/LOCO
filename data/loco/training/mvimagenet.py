import json
import os
import random
from collections import OrderedDict
from copy import deepcopy

import cv2
import kornia.geometry as KG
import numpy as np
import torch
import yaml
from panopticapi.utils import rgb2id
from PIL import Image
from pycocotools import mask as mask_utils
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate
from torchvision.transforms import functional as TF

from utils.graphics import (
    bbox_with_aspect_containing,
    bboxes_from_masks,
    crop_and_resize,
    expand_image_mask,
    resized_content_bbox,
)

from .training import ComprehensiveDataset


class MVImageNetDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        with open(cfg.data.MVImageNet.txt, "r") as f:
            data = f.readlines()
        data = [i.strip() for i in data if i.strip() != ""]

        self.image_dir = os.path.join(root, "image")
        self.mask_dir = os.path.join(root, "mask")
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # object_dir = self.data[idx].replace("MVDir/", self.image_dir)
        object_dir = os.path.join(self.image_dir, self.data[index], "images")
        frames = os.listdir(object_dir)
        frames = [i for i in frames if not i.endswith(".png")]

        if len(frames) < 8:
            print(f"Object {self.data[index]} has only {len(frames)} frames.")
        # frames = [i for i in frames if ".png" in i]

        # Sampling frames
        min_interval = len(frames) // 8
        start_frame_index = np.random.randint(low=0, high=len(frames) - min_interval)
        end_frame_index = start_frame_index + np.random.randint(
            min_interval, len(frames) - start_frame_index
        )
        end_frame_index = min(end_frame_index, len(frames) - 1)

        # Get image path
        ref_name = frames[start_frame_index]
        tar_name = frames[end_frame_index]

        ref_mask_path = os.path.join(self.mask_dir, self.data[index], ref_name + ".png")
        tar_mask_path = os.path.join(self.mask_dir, self.data[index], tar_name + ".png")
        ref_image_path = os.path.join(object_dir, ref_name)
        tar_image_path = os.path.join(object_dir, tar_name)

        # Read Image and Mask
        foreground = Image.open(ref_image_path).convert("RGB")
        foreground_mask = Image.open(ref_mask_path).convert("L")

        background = Image.open(tar_image_path).convert("RGB")
        background_mask = Image.open(tar_mask_path).convert("L")

        return self.preprocess(foreground, foreground_mask, background, background_mask)

