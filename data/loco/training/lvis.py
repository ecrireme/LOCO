import json
import os
import random
from collections import OrderedDict
from copy import deepcopy

import kornia.geometry as KG
import numpy as np
import torch
import yaml
from lvis import LVIS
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


class LVISDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.image_dir = os.path.join(root, "train2017")
        self.json_path = os.path.join(root, "lvis_v1_train.json")

        lvis_api = LVIS(self.json_path)
        img_ids = sorted(lvis_api.imgs.keys())
        imgs = lvis_api.load_imgs(img_ids)
        anns = [lvis_api.img_ann_map[img_id] for img_id in img_ids]
        self.data = imgs
        self.annos = anns
        self.lvis_api = lvis_api

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        while True:
            image_name = self.data[index]["coco_url"].split("/")[-1]
            image_path = os.path.join(self.image_dir, image_name)

            foreground = Image.open(image_path).convert("RGB")

            try:
                anno = self.annos[index]
                obj_ids = []
                for i in range(len(anno)):
                    obj = anno[i]
                    area = obj["area"]
                    if area > 3600:
                        obj_ids.append(i)
                assert len(anno) > 0
                obj_id = np.random.choice(obj_ids)
                anno = anno[obj_id]
                ref_mask = self.lvis_api.ann_to_mask(anno)
                foreground_mask = Image.fromarray(ref_mask.astype("uint8") * 255)
            except Exception as e:
                index = np.random.randint(0, len(self.data))
                continue

            background = foreground
            background_mask = foreground_mask

            return self.preprocess(foreground, foreground_mask, background, background_mask)
