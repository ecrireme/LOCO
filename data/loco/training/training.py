import os
from abc import abstractmethod
from copy import deepcopy
from random import random

import kornia.geometry as KG
import numpy as np
import torch
import yaml
from kornia.morphology import erosion
from PIL import Image, ImageOps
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


class ComprehensiveDataset(Dataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False, is_train=True):
        self.cfg = cfg
        self.root = root
        self.image_size = (
            image_size.cpu().tolist()[::-1] if isinstance(image_size, torch.Tensor) else image_size
        )  # H, W
        self.background_bbox_hole = background_bbox_hole
        self.is_train = is_train
        self.bbox_jitter_ratio = cfg.app.bbox_jitter_ratio
        self.bg_expand_min_scale = cfg.app.bg_expand_min_scale
        self.bg_expand_max_scale = cfg.app.bg_expand_max_scale
        self.full_bg_expand_min_scale = cfg.app.full_bg_expand_min_scale
        self.full_bg_expand_max_scale = cfg.app.full_bg_expand_max_scale

        self.bg_color = cfg.app.bg_color
        self.bg_hole_color = 0
        self.bg_color_dependent_padding = False

        self.erosion_kernel_size_max = cfg.app.erosion_kernel_size_max

        self.color_jitter = getattr(cfg.app, "color_jitter", None)

    @abstractmethod
    def __len__(self):
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index):
        raise NotImplementedError

    def sample_color_jitter(self):
        """Draw one jitter parameter set to be shared by background and target."""
        cj = self.color_jitter
        if cj is None or cj.prob <= 0:
            return None
        if getattr(cj, "train_only", True) and not self.is_train:
            return None
        if np.random.rand() >= cj.prob:
            return None
        return dict(
            brightness=np.random.uniform(max(0.0, 1 - cj.brightness), 1 + cj.brightness),
            contrast=np.random.uniform(max(0.0, 1 - cj.contrast), 1 + cj.contrast),
            saturation=np.random.uniform(max(0.0, 1 - cj.saturation), 1 + cj.saturation),
            hue=np.random.uniform(-cj.hue, cj.hue),
            order=np.random.permutation(4).tolist(),
        )

    def apply_color_jitter(self, image, params):
        if params is None:
            return image
        for i in params["order"]:
            if i == 0:
                image = TF.adjust_brightness(image, params["brightness"])
            elif i == 1:
                image = TF.adjust_contrast(image, params["contrast"])
            elif i == 2:
                image = TF.adjust_saturation(image, params["saturation"])
            else:
                image = TF.adjust_hue(image, params["hue"])
        return image

    def preprocess(
        self,
        foreground,
        foreground_mask,
        background,
        background_mask,
        target=None,
        bg_expand_min_scale=None,
        bg_expand_max_scale=None,
        full_bg_expand_min_scale=None,
        full_bg_expand_max_scale=None,
    ):
        is_white_bg = self.bg_color_dependent_padding and (self.bg_color == 255)

        bg_expand_min_scale = bg_expand_min_scale or self.bg_expand_min_scale
        bg_expand_max_scale = bg_expand_max_scale or self.bg_expand_max_scale
        full_bg_expand_min_scale = full_bg_expand_min_scale or self.full_bg_expand_min_scale
        full_bg_expand_max_scale = full_bg_expand_max_scale or self.full_bg_expand_max_scale

        # ==============================
        # OBJECT
        # ==============================
        foreground = torch.from_numpy(np.asarray(foreground))
        foreground_mask = torch.from_numpy(np.asarray(foreground_mask) / 255.0)

        # random erosion
        kernel_size = np.random.randint(1, self.erosion_kernel_size_max)
        kernel = torch.ones((kernel_size, kernel_size))
        foreground_mask = erosion(foreground_mask[None, None], kernel)[0, 0]

        # mask apply
        foreground = foreground * foreground_mask[..., None] + torch.full_like(
            foreground, self.bg_color
        ) * (1 - foreground_mask[..., None])

        # crop foreground based on mask bbox
        f_bbox = bboxes_from_masks(foreground_mask[None] > 0.5)[0]
        foreground = foreground[f_bbox[1] : f_bbox[3], f_bbox[0] : f_bbox[2]]
        foreground_mask = foreground_mask[f_bbox[1] : f_bbox[3], f_bbox[0] : f_bbox[2]]

        ratio = np.random.uniform(1.0, 1.2)
        foreground, foreground_mask = expand_image_mask(
            foreground,
            foreground_mask,
            ratio=ratio,
            pad_value_image=self.bg_color,
            pad_value_mask=0,
        )

        # pad to square
        f_width, f_height = foreground.shape[1], foreground.shape[0]
        longside = max(f_width, f_height)
        l = (longside - f_width) // 2
        t = (longside - f_height) // 2
        r = longside - f_width - l
        b = longside - f_height - t

        foreground = TF.pad(foreground.permute(2, 0, 1), (l, t, r, b), fill=self.bg_color)
        foreground_mask = TF.pad(foreground_mask, (l, t, r, b))

        # resize
        foreground = TF.resize(foreground, self.image_size)
        foreground_mask = TF.resize(foreground_mask.unsqueeze(0), self.image_size)[0]

        # scale values
        foreground = foreground / 127.5 - 1.0
        foreground_mask = foreground_mask * 2.0 - 1.0

        # ==============================
        # BACKGROUND & TARGET
        # ==============================
        if target is None:
            target = background.copy()
        elif target.size != background.size:
            target = target.resize(background.size)

        # Same jitter for background and target, none for the reference object (already
        # converted to a tensor above), so the pair teaches "recolor the object to the scene".
        cj_params = self.sample_color_jitter()
        background = self.apply_color_jitter(background, cj_params)
        target = self.apply_color_jitter(target, cj_params)

        if is_white_bg:
            background = ImageOps.invert(background)
            target = ImageOps.invert(target)

        background_mask = torch.from_numpy(np.asarray(background_mask) / 255.0)

        bbox = bboxes_from_masks(background_mask[None] > 0.5)[0]
        # enlarge bbox a bit
        bbox_w = bbox[2] - bbox[0]
        bbox_h = bbox[3] - bbox[1]
        jitter = np.random.rand() * self.bbox_jitter_ratio
        jitter_x = np.random.randint(0, int(bbox_w * jitter) + 1)
        jitter_y = np.random.randint(0, int(bbox_h * jitter) + 1)
        bbox[0] = max(0, bbox[0] - jitter_x)
        bbox[1] = max(0, bbox[1] - jitter_y)
        bbox[2] = min(background.size[0] - 1, bbox[2] + jitter_x)
        bbox[3] = min(background.size[1] - 1, bbox[3] + jitter_y)

        # jitter bbox
        b_bbox = bbox_with_aspect_containing(
            bbox[None],
            torch.tensor(background.size),
            1,
            s_min=bg_expand_min_scale,
            s_max=bg_expand_max_scale,
            margin=self.cfg.app.bg_margin,
        )[0].long()

        b_b_bbox = bbox_with_aspect_containing(
            b_bbox[None],
            torch.tensor(background.size),
            1,
            s_min=full_bg_expand_min_scale,
            s_max=full_bg_expand_max_scale,
            margin=self.cfg.app.bg_margin,
        )[0].long()

        b_bbox[0].clip_(min=0)
        b_bbox[1].clip_(min=0)
        b_bbox[2].clip_(max=background.size[0] - 1)
        b_bbox[3].clip_(max=background.size[1] - 1)

        b_b_bbox[0].clip_(min=0)
        b_b_bbox[1].clip_(min=0)
        b_b_bbox[2].clip_(max=background.size[0] - 1)
        b_b_bbox[3].clip_(max=background.size[1] - 1)

        full_bg = background.crop(b_b_bbox.tolist())
        full_target = target.crop(b_b_bbox.tolist())

        bbox_in_full_bg = bbox.clone()
        bbox_in_full_bg[0] -= b_b_bbox[0]
        bbox_in_full_bg[1] -= b_b_bbox[1]
        bbox_in_full_bg[2] -= b_b_bbox[0]
        bbox_in_full_bg[3] -= b_b_bbox[1]

        b_bbox_in_full_bg = b_bbox.clone()
        b_bbox_in_full_bg[0] -= b_b_bbox[0]
        b_bbox_in_full_bg[1] -= b_b_bbox[1]
        b_bbox_in_full_bg[2] -= b_b_bbox[0]
        b_bbox_in_full_bg[3] -= b_b_bbox[1]

        crop_bg = background.crop(b_bbox.tolist())
        crop_target = target.crop(b_bbox.tolist())
        
        bbox_in_crop_bg = bbox.clone()
        bbox_in_crop_bg[0] -= b_bbox[0]
        bbox_in_crop_bg[1] -= b_bbox[1]
        bbox_in_crop_bg[2] -= b_bbox[0]
        bbox_in_crop_bg[3] -= b_bbox[1]

        full_bg_original = full_bg.copy()
        full_target_original = full_target.copy()

        # bbox_in_full_bg_original = bbox_in_full_bg.clone()
        b_bbox_in_full_bg_original = b_bbox_in_full_bg.clone()
        # bbox_in_crop_bg_original = bbox_in_crop_bg.clone()

        out_h, out_w = self.image_size  # (H_out, W_out)

        # [full bg] resize and pad
        orig_w, orig_h = full_bg.size
        scale_h = out_h / orig_h
        scale_w = out_w / orig_w
        if scale_h < scale_w:
            scale = scale_h
            Hc = out_h
            Wc = int(orig_w * scale + 0.5)
            remain = (out_w - Wc)
            todo = (remain // 2, 0, remain - remain // 2, 0)
        else:
            scale = scale_w
            Hc = int(orig_h * scale + 0.5)
            Wc = out_w
            remain = out_h - Hc
            todo = (0, remain // 2, 0, remain - remain // 2)

        full_bg = full_bg.resize((Wc, Hc), Image.LANCZOS)
        full_bg = torch.from_numpy(np.asarray(full_bg)) / 255.0
        full_target = full_target.resize((Wc, Hc), Image.LANCZOS)
        full_target = torch.from_numpy(np.asarray(full_target)) / 255.0

        bbox_in_full_bg = (bbox_in_full_bg * scale).long()
        b_bbox_in_full_bg = (b_bbox_in_full_bg * scale).long()

        full_bg_crop_mask = torch.full_like(full_bg[..., 0], 0.5)
        full_bg_crop_mask[
            b_bbox_in_full_bg[1] : b_bbox_in_full_bg[3], b_bbox_in_full_bg[0] : b_bbox_in_full_bg[2]
        ] = 1
        full_bg_ref_mask = torch.full_like(full_bg_crop_mask, 0.5)
        full_bg_ref_mask[
            bbox_in_full_bg[1] : bbox_in_full_bg[3], bbox_in_full_bg[0] : bbox_in_full_bg[2]
        ] = 1

        full_bg_content_bbox = np.array([todo[0], todo[1], todo[0] + Wc, todo[1] + Hc]).astype(np.long)

        full_bg = TF.pad(full_bg.permute(2, 0, 1), todo, fill=0)
        full_target = TF.pad(full_target.permute(2, 0, 1), todo, fill=0)
        full_bg_crop_mask = TF.pad(full_bg_crop_mask.unsqueeze(0), todo, fill=0)[0]
        full_bg_ref_mask = TF.pad(full_bg_ref_mask.unsqueeze(0), todo, fill=0)[0]

        full_bg = full_bg * 2 - 1.0
        full_target = full_target * 2 - 1.0
        full_bg_crop_mask = full_bg_crop_mask * 2.0 - 1.0
        full_bg_ref_mask = full_bg_ref_mask * 2.0 - 1.0

        # [crop bg] resize and pad
        orig_w, orig_h = crop_bg.size
        scale_h = out_h / orig_h
        scale_w = out_w / orig_w
        if scale_h < scale_w:
            scale = scale_h
            Hc = out_h
            Wc = int(orig_w * scale + 0.5)
            remain = (out_w - Wc)
            todo = (remain // 2, 0, remain - remain // 2, 0)
        else:
            scale = scale_w
            Hc = int(orig_h * scale + 0.5)
            Wc = out_w
            remain = out_h - Hc
            todo = (0, remain // 2, 0, remain - remain // 2)
        
        crop_bg = crop_bg.resize((Wc, Hc), Image.LANCZOS)
        crop_bg = torch.from_numpy(np.asarray(crop_bg)) / 255.0
        crop_target = crop_target.resize((Wc, Hc), Image.LANCZOS)
        crop_target = torch.from_numpy(np.asarray(crop_target)) / 255.0

        bbox_in_crop_bg = (bbox_in_crop_bg * scale).long()

        crop_bg_ref_mask = torch.full_like(crop_bg[..., 0], 0.5)
        crop_bg_ref_mask[
            bbox_in_crop_bg[1] : bbox_in_crop_bg[3], bbox_in_crop_bg[0] : bbox_in_crop_bg[2]
        ] = 1

        crop_bg_content_bbox = np.array([todo[0], todo[1], todo[0] + Wc, todo[1] + Hc]).astype(np.long)

        crop_bg = TF.pad(crop_bg.permute(2, 0, 1), todo, fill=0)
        crop_target = TF.pad(crop_target.permute(2, 0, 1), todo, fill=0)
        crop_bg_ref_mask = TF.pad(crop_bg_ref_mask.unsqueeze(0), todo, fill=0)[0]

        crop_bg = crop_bg * 2 - 1.0
        crop_target = crop_target * 2 - 1.0
        crop_bg_ref_mask = crop_bg_ref_mask * 2.0 - 1.0

        # finalize
        if self.background_bbox_hole:
            full_bg[:, full_bg_ref_mask > 0.5] = self.bg_hole_color
            crop_bg[:, crop_bg_ref_mask > 0.5] = self.bg_hole_color

        full_bg = full_bg.numpy()
        full_target = full_target.numpy()
        full_bg_crop_mask = full_bg_crop_mask.numpy()
        full_bg_ref_mask = full_bg_ref_mask.numpy()

        crop_bg = crop_bg.numpy()
        crop_target = crop_target.numpy()
        crop_bg_ref_mask = crop_bg_ref_mask.numpy()

        if is_white_bg:
            full_bg = -full_bg
            full_target = -full_target
            crop_bg = -crop_bg
            crop_target = -crop_target
            background = ImageOps.invert(background)
            target = ImageOps.invert(target)

        item = dict(
            # ref
            ref=foreground,
            ref_mask=foreground_mask,
            # crop bg & target
            crop_bg=crop_bg,
            crop_bg_ref_mask=crop_bg_ref_mask,  # -1 pad 0 background 1 obj
            crop_bg_content_bbox=crop_bg_content_bbox,  # background & obj
            crop_target=crop_target,
            # full bg & target
            full_bg=full_bg,
            full_bg_crop_mask=full_bg_crop_mask,  # -1 pad 0 full crop_bg 1 crop region
            full_bg_ref_mask=full_bg_ref_mask,  # -1 pad 0 full crop_bg 1 ref region
            full_bg_content_bbox=full_bg_content_bbox,  # background & obj
            full_target=full_target,
            # for collage
            full_bg_original=np.asarray(full_bg_original),
            full_bg_original_crop_bbox=b_bbox_in_full_bg_original,
            full_target_original=np.asarray(full_target_original),
            background=np.asarray(background),  # original crop_bg
            background_full_bbox=b_b_bbox.numpy(),
            target=np.asarray(target),
            # misc
            clean_bg=not self.background_bbox_hole,
        )
        if self.is_train:
            del item["full_bg_original"]
            del item["full_bg_original_crop_bbox"]
            del item["full_target_original"]
            del item["background"]
            del item["background_full_bbox"]
            del item["target"]

        return item


def custom_collate_fn(batch):
    out = {}
    keys = batch[0].keys()
    for k in keys:
        # varying size tensors / arrays
        if k in [
            "full_bg_original",
            "full_bg_original_crop_bbox",
            "full_target_original",
            "background",
            "background_full_bbox",
            "target",
        ]:
            out[k] = [sample[k] for sample in batch]
        else:
            out[k] = default_collate([sample[k] for sample in batch])
    return out


class DatasetWrapper(Dataset):
    def __init__(self, dataset, dataset_length=None):
        self.dataset = dataset
        self.dataset_length = dataset_length if dataset_length is not None else len(dataset)

    def __len__(self):
        return self.dataset_length

    def __getitem__(self, index):
        while True:
            index = np.random.randint(0, len(self.dataset) - 1)
            try:
                return self.dataset[index]
            except Exception as e:
                continue
