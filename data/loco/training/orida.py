import os
import random
from collections import OrderedDict
from copy import deepcopy

import kornia.geometry as KG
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


class ORIDaDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)

        self.data = dict()  # cat: {bg, target, target_mask, f_target, f_target_mask}
        for cat in os.listdir(root):
            cf_dir = os.path.join(root, cat, "factual_counterfactual")
            self.data[cat] = {"bg": [], "target": [], "target_mask": [], "f_target": [], "f_target_mask": []}
            for scene in os.listdir(cf_dir):
                images = sorted(os.listdir(os.path.join(cf_dir, scene, "images")))
                bg_path = os.path.join(cf_dir, scene, "images", images[0])
                self.data[cat]["bg"].append([bg_path])
                target_paths = []
                target_mask_paths = []
                for target_name in images[1:]:
                    target_path = os.path.join(cf_dir, scene, "images", target_name)
                    target_mask_path = os.path.join(
                        cf_dir,
                        scene,
                        "annotations",
                        "masks",
                        target_name.replace(".jpg", "_mask.jpg"),
                    )
                    target_paths.append(target_path)
                    target_mask_paths.append(target_mask_path)
                self.data[cat]["target"].append(target_paths)
                self.data[cat]["target_mask"].append(target_mask_paths)

            f_dir = os.path.join(root, cat, "factual_only")
            images = sorted(os.listdir(os.path.join(f_dir, "images")))
            f_targets = []
            f_target_masks = []
            for ref_name in images:
                f_target = os.path.join(f_dir, "images", ref_name)
                f_target_mask = os.path.join(
                    f_dir,
                    "annotations",
                    "masks",
                    ref_name.replace(".jpg", "_mask.jpg"),
                )
                f_targets.append(f_target)
                f_target_masks.append(f_target_mask)
            self.data[cat]["f_target"] = f_targets
            self.data[cat]["f_target_mask"] = f_target_masks

        self.ndata = 0
        for cat in self.data:
            cat_data = self.data[cat]
            self.ndata += len(cat_data["bg"]) + len(cat_data["f_target"])

    def __len__(self):
        return self.ndata

    def __getitem__(self, index):
        cat = random.sample(os.listdir(self.root), 1)[0]
        cat_data = self.data[cat]

        scene_idx = random.randint(0, len(cat_data["bg"]) + len(cat_data["f_target"]) - 1)

        if scene_idx < len(cat_data["bg"]):
            bg = cat_data["bg"][scene_idx][0]
            target_idx = random.randint(0, len(cat_data["target"][scene_idx]) - 1)
            target = cat_data["target"][scene_idx][target_idx]
            target_mask = cat_data["target_mask"][scene_idx][target_idx]

            foreground = Image.open(target).convert("RGB")
            foreground_mask = Image.open(target_mask).convert("L")

            background = Image.open(bg).convert("RGB")
            background_mask = foreground_mask
            target = foreground

            self.background_bbox_hole = False

        else:
            target_idx = random.randint(0, len(cat_data["f_target"]) - 1)
            target = cat_data["f_target"][target_idx]
            target_mask = cat_data["f_target_mask"][target_idx]

            foreground = Image.open(target).convert("RGB")
            foreground_mask = Image.open(target_mask).convert("L")

            background = foreground
            background_mask = foreground_mask
            target = None

            self.background_bbox_hole = True

        return self.preprocess(foreground, foreground_mask, background, background_mask, target)
