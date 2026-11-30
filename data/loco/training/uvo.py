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


class UVODataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        json_path = os.path.join(
            root, "VideoSparseSet", "UVO_sparse_train_video_with_interpolation.json"
        )
        with open(json_path, "r") as fcc_file:
            data = json.load(fcc_file)

        image_json_path = os.path.join(
            root, "VideoSparseSet", "UVO_sparse_train_video_with_interpolation_reorg.json"
        )
        with open(image_json_path, "r") as image_file:
            video_dict = json.load(image_file)

        self.image_root = os.path.join(root, "uvo_videos_sparse_frames")
        self.data = data["annotations"]
        self.video_dict = video_dict

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        while True:
            ins_anno = self.data[index]
            video_id = str(ins_anno["video_id"])
            video_names = self.video_dict[video_id]
            masks = ins_anno["segmentations"]
            frames = video_names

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
            ref_image_path = os.path.join(self.image_root, ref_image_name)
            tar_image_path = os.path.join(self.image_root, tar_image_name)

            # Read Image and Mask
            try:
                foreground = Image.open(ref_image_path).convert("RGB")
                foreground_mask = mask_utils.decode(masks[start_frame_index])

                background = Image.open(tar_image_path).convert("RGB")
                background_mask = mask_utils.decode(masks[end_frame_index])

                foreground_mask = (foreground_mask > 0).astype(np.uint8)
                background_mask = (background_mask > 0).astype(np.uint8)

                foreground_mask = Image.fromarray(foreground_mask * 255)
                background_mask = Image.fromarray(background_mask * 255)
            except Exception as e:
                index = np.random.randint(0, len(self.data))
                continue

            return self.preprocess(foreground, foreground_mask, background, background_mask)
