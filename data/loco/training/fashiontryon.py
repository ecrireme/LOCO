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


class FashionTryonDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.data = os.listdir(self.root)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        while True:
            cloth_dir = os.path.join(self.root, self.data[index])
            ref_image_path = os.path.join(cloth_dir, "target.jpg")

            foreground = Image.open(ref_image_path).convert("RGB")
            foreground_mask = Image.open(os.path.join(cloth_dir, "mask.jpg")).convert("L")

            target_dirs = [i for i in os.listdir(cloth_dir) if ".jpg" not in i]
            target_dir_name = np.random.choice(target_dirs)

            target_image_path = os.path.join(cloth_dir, target_dir_name + ".jpg")
            target_mask_path = os.path.join(cloth_dir, target_dir_name, "segment.png")

            background = Image.open(target_image_path).convert("RGB")
            background_mask = np.asarray(Image.open(target_mask_path).convert("L"))
            background_mask = background_mask == 7
            kernel = np.ones((3, 3), dtype=np.uint8)
            background_mask = cv2.erode(background_mask.astype(np.uint8), kernel, iterations=3)

            numel = background_mask.shape[0] * background_mask.shape[1]
            if background_mask.sum() / numel < 0.05:
                index = random.randint(0, len(self.data) - 1)
                continue

            background_mask = Image.fromarray(background_mask.astype("uint8") * 255)

            return self.preprocess(foreground, foreground_mask, background, background_mask)
