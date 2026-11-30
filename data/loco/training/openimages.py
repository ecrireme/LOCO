import json
import os
import random
from collections import OrderedDict
from copy import deepcopy

import cv2
import kornia.geometry as KG
import numpy as np
import pandas as pd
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


class OpenImagesDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.data_root = root
        self.image_dir = os.path.join(root, "data")
        self.mask_dir = os.path.join(root, "labels", "masks")

        self.data = pd.read_csv(os.path.join(root, "labels", "segmentations.csv"))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        data = self.data.iloc[index]
        image_path = os.path.join(self.image_dir, data.ImageID + ".jpg")
        ref_mask_path = os.path.join(self.mask_dir, data.MaskPath[0].upper(), data.MaskPath)

        foreground = Image.open(image_path).convert("RGB")
        foreground_mask = Image.open(ref_mask_path).convert("L")
        foreground_mask = foreground_mask.resize(foreground.size, resample=Image.NEAREST)

        background = foreground
        background_mask = foreground_mask

        return self.preprocess(foreground, foreground_mask, background, background_mask)
