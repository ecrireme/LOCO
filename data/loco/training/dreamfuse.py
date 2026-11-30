import io
import json
import os
from copy import deepcopy

import kornia.geometry as KG
import lmdb
import numpy as np
import torch
import yaml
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


class DreamFuseDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.txn = None

        with open(os.path.join(root, "DreamFuse80K.json")) as fr:
            self.metas = json.load(fr)

        self.objects = list(self.metas.keys())

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, index):
        obj = self.objects[index]

        foreground_image_path = self.metas[obj]["img_info"]["000"]
        foreground_mask_path = self.metas[obj]["img_mask_info"]["000"]

        background_image_path = self.metas[obj]["img_info"]["001"]
        background_mask_path = self.metas[obj]["img_mask_info"]["002"]

        target_image_path = self.metas[obj]["img_info"]["002"]

        foreground = self.open_image(foreground_image_path).convert("RGB")
        foreground_mask = self.open_image(foreground_mask_path).convert("L")

        background = self.open_image(background_image_path).convert("RGB")
        background_mask = self.open_image(background_mask_path).convert("L")

        target = self.open_image(target_image_path).convert("RGB")

        return self.preprocess(foreground, foreground_mask, background, background_mask, target)

    def init_txn(self, path):
        env = lmdb.open(
            path,
            max_readers=4,
            readonly=True,
            lock=False,
            map_size=50 * 1024**3,
            readahead=True,
            meminit=False,
        )
        return env.begin(write=False)

    def open_image(self, path):
        if self.txn is None:
            self.txn = self.init_txn(self.root)
        data_bytes = self.txn.get(path.encode())
        image = self.parse_image_bytes(data_bytes)
        return image

    def parse_image_bytes(self, image_bytes):
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
            image = image.convert("RGBA")
            white = Image.new(mode="RGB", size=image.size, color=(255, 255, 255))
            white.paste(image, mask=image.split()[3])
            image = white
        else:
            image = image.convert("RGB")
        return image
