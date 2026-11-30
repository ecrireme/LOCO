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


class VIPSegDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)
        self.image_root = os.path.join(root, "images")
        self.anno_root = os.path.join(root, "panomasksRGB")

        video_dirs = []
        video_dirs = os.listdir(self.image_root)
        self.data = video_dirs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        while True:
            video_name = self.data[index]
            video_path = os.path.join(self.image_root, video_name)
            frames = os.listdir(video_path)

            # Sampling frames
            min_interval = len(frames) // 100
            start_frame_index = np.random.randint(low=0, high=len(frames) - min_interval)
            end_frame_index = start_frame_index + np.random.randint(
                min_interval, len(frames) - start_frame_index
            )
            end_frame_index = min(end_frame_index, len(frames) - 1)

            # Get image path
            ref_image_name = frames[start_frame_index]
            tar_image_name = frames[end_frame_index]
            ref_image_path = os.path.join(self.image_root, video_name, ref_image_name)
            tar_image_path = os.path.join(self.image_root, video_name, tar_image_name)

            ref_mask_path = ref_image_path.replace("images", "panomasksRGB").replace(".jpg", ".png")
            tar_mask_path = tar_image_path.replace("images", "panomasksRGB").replace(".jpg", ".png")

            # Read Image and Mask
            foreground = Image.open(ref_image_path).convert("RGB")
            background = Image.open(tar_image_path).convert("RGB")

            try:
                foreground_mask = np.array(Image.open(ref_mask_path).convert("RGB"))
                foreground_mask = rgb2id(foreground_mask)

                background_mask = np.array(Image.open(tar_mask_path).convert("RGB"))
                background_mask = rgb2id(background_mask)

                ref_ids = np.unique(foreground_mask)
                tar_ids = np.unique(background_mask)

                common_ids = list(np.intersect1d(ref_ids, tar_ids))
                common_ids = [i for i in common_ids if i != 0]

                chosen_id = np.random.choice(common_ids)
                foreground_mask = foreground_mask == chosen_id
                background_mask = background_mask == chosen_id

                len_mask = len(self.check_connect(foreground_mask.astype(np.uint8)))
                assert len_mask == 1
            except Exception as e:
                index = np.random.randint(0, len(self.data))
                continue

            foreground_mask = Image.fromarray(foreground_mask.astype(np.uint8) * 255)
            background_mask = Image.fromarray(background_mask.astype(np.uint8) * 255)

            return self.preprocess(foreground, foreground_mask, background, background_mask)

    def check_connect(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt_area = [cv2.contourArea(cnt) for cnt in contours]
        return cnt_area
