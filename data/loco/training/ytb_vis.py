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


class YoutubeVISDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.image_dir = os.path.join(root, "JPEGImages")
        self.json_path = os.path.join(root, "instances.json")

        # Load annotation file
        with open(self.json_path, "r") as f:
            self.anno = json.load(f)

        # Build video_id -> frames map
        self.video_id_to_frames = {
            video["id"]: video["file_names"] for video in self.anno["videos"]
        }

        # Index annotations by video
        self.video_to_anns = {}
        for ann in self.anno["annotations"]:
            vid = ann["video_id"]
            if vid not in self.video_to_anns:
                self.video_to_anns[vid] = []
            self.video_to_anns[vid].append(ann)

        # Flatten video-object list
        self.data = []
        for vid, anns in self.video_to_anns.items():
            for ann in anns:
                self.data.append({"video_id": vid, "ann": ann})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        while True:
            item = self.data[index]
            video_id = item["video_id"]
            ann = item["ann"]
            frames = ann["segmentations"]

            frame_names = self.video_id_to_frames[video_id]
            num_frames = len(frames)

            # Frame sampling
            min_interval = num_frames // 10
            start_idx = np.random.randint(0, num_frames - min_interval)
            end_idx = start_idx + np.random.randint(min_interval, num_frames - start_idx)
            end_idx = min(end_idx, num_frames - 1)

            ref_frame = frame_names[start_idx]
            tar_frame = frame_names[end_idx]

            # Paths
            ref_image_path = os.path.join(self.image_dir, ref_frame)
            tar_image_path = os.path.join(self.image_dir, tar_frame)

            # Load images
            foreground = Image.open(ref_image_path).convert("RGB")
            background = Image.open(tar_image_path).convert("RGB")

            # Load masks
            try:
                ref_mask = self.decode_mask(frames[start_idx])
                tar_mask = self.decode_mask(frames[end_idx])

            except Exception as e:
                index = random.randint(0, len(self.data) - 1)
                continue

            foreground_mask = Image.fromarray(ref_mask.astype("uint8") * 255)
            background_mask = Image.fromarray(tar_mask.astype("uint8") * 255)

            return self.preprocess(foreground, foreground_mask, background, background_mask)

    def decode_mask(self, segmentation):
        # Uncompressed RLE -> convert counts to compressed string
        segmentation = mask_utils.frPyObjects(
            [segmentation], segmentation["size"][0], segmentation["size"][1]
        )
        segmentation = mask_utils.merge(segmentation)
        mask = mask_utils.decode(segmentation)
        return mask
