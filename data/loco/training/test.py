import os

import lightning
import numpy as np
import torch
import yaml
from PIL import Image

from utils.graphics import bboxes_to_mask

from .training import ComprehensiveDataset


class TestDataset(ComprehensiveDataset):
    def __init__(
        self, cfg, root=None, image_size=(768, 768), background_bbox_hole=False, ndata=None
    ):
        super().__init__(
            cfg,
            root,
            image_size=image_size,
            background_bbox_hole=background_bbox_hole,
            is_train=False,
        )

        with open(cfg.data.test_config.path, "r") as f:
            self.config = yaml.safe_load(f)

        self.root = self.config["base_directory"]

        self.test_bg_expand_scale = cfg.app.test_bg_expand_scale
        self.test_full_bg_expand_scale = cfg.app.test_full_bg_expand_scale
        if self.test_bg_expand_scale is None:
            self.num_scale = 1
        else:
            self.num_scale = max(1, len(self.test_bg_expand_scale))
        if self.test_full_bg_expand_scale is not None:
            self.num_scale *= max(1, len(self.test_full_bg_expand_scale))

        self.ndata = (ndata or len(self.config["data"])) * self.num_scale

    def __len__(self):
        return self.ndata

    def __getitem__(self, index):
        # lightning.seed_everything(0, verbose=False)

        data_index = index // self.num_scale
        scale_index = index % self.num_scale

        data_index = min(data_index, len(self.config["data"]) - 1)
        data = self.config["data"][data_index]
        if self.test_bg_expand_scale is None or len(self.test_bg_expand_scale) <= 0:
            if self.test_full_bg_expand_scale is None or self.test_full_bg_expand_scale <= 0:
                full_bg_expand_scale = None
            else:
                full_bg_expand_scale = self.test_full_bg_expand_scale[scale_index]
            bg_expand_scale = None
        else:
            if self.test_bg_expand_scale is None or len(self.test_bg_expand_scale) <= 0:
                bg_expand_scale = self.test_bg_expand_scale[scale_index]
                full_bg_expand_scale = None
            else:
                bg_expand_scale = self.test_bg_expand_scale[
                    scale_index // len(self.test_full_bg_expand_scale)
                ]
                full_bg_expand_scale = self.test_full_bg_expand_scale[
                    scale_index % len(self.test_full_bg_expand_scale)
                ]

        foreground = Image.open(os.path.join(self.root, data["foreground"])).convert("RGB")
        foreground_mask = Image.open(os.path.join(self.root, data["foreground_mask"])).convert("L")

        background = Image.open(os.path.join(self.root, data["background"])).convert("RGB")
        # bbox txt is "x0 y0 x1 y1" optionally followed by trailing token(s) like "1.png"
        with open(os.path.join(self.root, data["bbox"]["file"]), "r") as f:
            parts = f.readlines()[0].split()
        if len(parts) < 4:
            raise ValueError(f"Invalid bbox file: {os.path.join(self.root, data['bbox']['file'])}")
        bbox = [int(b) for b in parts[:4]]
        bbox = torch.tensor(bbox).long()
        background_mask = bboxes_to_mask(
            bbox.unsqueeze(0), background.size[::-1], is_normalized=False
        )[0]
        background_mask = Image.fromarray((background_mask.numpy() * 255).astype(np.uint8)).convert(
            "L"
        )

        if "target" in data:
            target = Image.open(os.path.join(self.root, data["target"])).convert("RGB")
        else:
            target = None

        item = self.preprocess(
            foreground,
            foreground_mask,
            background,
            background_mask,
            target,
            bg_expand_min_scale=bg_expand_scale,
            bg_expand_max_scale=bg_expand_scale,
            full_bg_expand_min_scale=full_bg_expand_scale,
            full_bg_expand_max_scale=full_bg_expand_scale,
        )
        item["dataset_index"] = index
        return item
