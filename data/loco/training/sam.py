import json
import os
import random
from collections import OrderedDict
from copy import deepcopy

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


class SAMDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.data = []
        for sub in os.listdir(root):
            p = os.path.join(root, sub)
            data = os.listdir(p)
            self.data.extend([os.path.join(p, i) for i in data if ".json" in i])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        json_path = self.data[index]
        image_path = json_path.replace(".json", ".jpg")

        with open(json_path, "r") as json_file:
            data = json.load(json_file)
        annotation = data["annotations"]

        valid_ids = []
        for i in range(len(annotation)):
            area = annotation[i]["area"]
            if area > 100 * 100 * 5:
                valid_ids.append(i)

        chosen_id = np.random.choice(valid_ids)
        mask = mask_utils.decode(annotation[chosen_id]["segmentation"])
        mask = Image.fromarray(mask.astype(np.uint8) * 255)
        # ======================

        foreground = Image.open(image_path).convert("RGB")
        foreground_mask = mask

        background = foreground
        background_mask = foreground_mask
        return self.preprocess(foreground, foreground_mask, background, background_mask)
