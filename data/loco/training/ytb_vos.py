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


class YoutubeVOSDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.image_root = os.path.join(root, "JPEGImages")
        self.anno_root = os.path.join(root, "Annotations")
        self.meta_file = os.path.join(root, "meta.json")

        video_dirs = []
        with open(self.meta_file) as f:
            records = json.load(f)
            records = records["videos"]
            for video_id in records:
                video_dirs.append(video_id)

        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        video_id = list(self.records.keys())[index]
        objects_id = np.random.choice(list(self.records[video_id]["objects"].keys()))
        frames = self.records[video_id]["objects"][objects_id]["frames"]

        # Sampling frames
        min_interval = len(frames) // 10
        start_frame_index = np.random.randint(low=0, high=len(frames) - min_interval)
        end_frame_index = start_frame_index + np.random.randint(
            min_interval, len(frames) - start_frame_index
        )
        end_frame_index = min(end_frame_index, len(frames) - 1)

        # Get image path
        ref_image_name = frames[start_frame_index]
        tar_image_name = frames[end_frame_index]
        ref_image_path = os.path.join(self.image_root, video_id, ref_image_name) + ".jpg"
        tar_image_path = os.path.join(self.image_root, video_id, tar_image_name) + ".jpg"
        ref_mask_path = ref_image_path.replace("JPEGImages", "Annotations").replace(".jpg", ".png")
        tar_mask_path = tar_image_path.replace("JPEGImages", "Annotations").replace(".jpg", ".png")

        foreground = Image.open(ref_image_path).convert("RGB")
        foreground_mask = Image.open(ref_mask_path).convert("L")
        background = Image.open(tar_image_path).convert("RGB")
        background_mask = Image.open(tar_mask_path).convert("L")

        return self.preprocess(foreground, foreground_mask, background, background_mask)
