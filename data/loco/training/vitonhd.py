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


class VitonHDDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.data = os.listdir(self.root)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        ref_image_path = os.path.join(self.root, self.data[index])
        tar_image_path = ref_image_path.replace("/cloth/", "/image/")
        ref_mask_path = ref_image_path.replace("/cloth/", "/cloth-mask/")
        tar_mask_path = ref_image_path.replace("/cloth/", "/image-parse-v3/").replace(
            ".jpg", ".png"
        )

        # Read Image and Mask
        foreground = Image.open(ref_image_path).convert("RGB")
        foreground_mask = Image.open(ref_mask_path).convert("L")

        background = Image.open(tar_image_path).convert("RGB")
        background_mask = Image.open(tar_mask_path).convert("P")

        background_mask = np.array(background_mask)
        background_mask = background_mask == 5
        background_mask = Image.fromarray(background_mask.astype(np.uint8) * 255)

        return self.preprocess(foreground, foreground_mask, background, background_mask)
