import os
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


class AnyInsertionDataset(ComprehensiveDataset):
    def __init__(self, cfg, root, image_size=(768, 768), background_bbox_hole=False):
        super().__init__(cfg, root, image_size, background_bbox_hole)

        self.foreground_mask_paths = sorted(os.listdir(os.path.join(self.root, "ref_mask")))

        # manually found invalid data
        self.invalid_ids = [
            "object/ref_mask/14316.png",
            "object/ref_mask/3104.png",
            "object/ref_mask/21854.png",
            "object/ref_mask/3344.png",
            "object/ref_mask/2746.png",
        ]
        if not self.cfg.data.AnyInsertion.use_empty_bg_mask:
            self.invalid_ids.extend(
                [
                    # bg mask empty
                    "object/ref_mask/3069.png",
                    "accessory/ref_mask/15658.png",
                    "accessory/ref_mask/15874.png",
                    "accessory/ref_mask/15909.png",
                    "accessory/ref_mask/16067.png",
                    "accessory/ref_mask/16229.png",
                    "accessory/ref_mask/16246.png",
                    "accessory/ref_mask/16284.png",
                    "accessory/ref_mask/16319.png",
                    "accessory/ref_mask/16357.png",
                    "accessory/ref_mask/16364.png",
                    "accessory/ref_mask/16397.png",
                    "accessory/ref_mask/16599.png",
                    "accessory/ref_mask/16608.png",
                    "accessory/ref_mask/16659.png",
                    "accessory/ref_mask/16718.png",
                    "accessory/ref_mask/16779.png",
                    "accessory/ref_mask/16867.png",
                    "accessory/ref_mask/16924.png",
                    "accessory/ref_mask/16977.png",
                    "accessory/ref_mask/16983.png",
                    "accessory/ref_mask/17029.png",
                    "accessory/ref_mask/17147.png",
                    "accessory/ref_mask/17363.png",
                    "accessory/ref_mask/17466.png",
                    "accessory/ref_mask/17543.png",
                    "accessory/ref_mask/17566.png",
                    "accessory/ref_mask/17663.png",
                    "accessory/ref_mask/17906.png",
                    "accessory/ref_mask/17915.png",
                    "accessory/ref_mask/17917.png",
                    "accessory/ref_mask/17950.png",
                    "accessory/ref_mask/18029.png",
                    "accessory/ref_mask/18036.png",
                    "accessory/ref_mask/18086.png",
                    "accessory/ref_mask/18220.png",
                    "accessory/ref_mask/18235.png",
                    "accessory/ref_mask/18332.png",
                    "accessory/ref_mask/18484.png",
                    "accessory/ref_mask/18595.png",
                    "accessory/ref_mask/18630.png",
                    "accessory/ref_mask/18634.png",
                    "accessory/ref_mask/18662.png",
                    "accessory/ref_mask/18865.png",
                    "accessory/ref_mask/18892.png",
                    "accessory/ref_mask/18895.png",
                    "accessory/ref_mask/18918.png",
                    "accessory/ref_mask/18936.png",
                    "accessory/ref_mask/18996.png",
                    "accessory/ref_mask/19096.png",
                    "accessory/ref_mask/19158.png",
                    "accessory/ref_mask/19246.png",
                    "accessory/ref_mask/19250.png",
                    "accessory/ref_mask/19254.png",
                    "accessory/ref_mask/19298.png",
                    "accessory/ref_mask/19334.png",
                    "accessory/ref_mask/19725.png",
                    "accessory/ref_mask/19735.png",
                    "accessory/ref_mask/19934.png",
                    "accessory/ref_mask/19994.png",
                    "accessory/ref_mask/20106.png",
                    "accessory/ref_mask/20116.png",
                    "accessory/ref_mask/20207.png",
                    "accessory/ref_mask/20342.png",
                    "accessory/ref_mask/20413.png",
                    "accessory/ref_mask/20546.png",
                    "accessory/ref_mask/20691.png",
                    "accessory/ref_mask/20935.png",
                    "accessory/ref_mask/20937.png",
                    "accessory/ref_mask/21074.png",
                    "accessory/ref_mask/21106.png",
                    "accessory/ref_mask/21157.png",
                    "accessory/ref_mask/21175.png",
                    "accessory/ref_mask/21181.png",
                    "accessory/ref_mask/21207.png",
                    "accessory/ref_mask/21243.png",
                    "accessory/ref_mask/21302.png",
                    "accessory/ref_mask/21310.png",
                    "accessory/ref_mask/21328.png",
                    "accessory/ref_mask/21420.png",
                    "accessory/ref_mask/21439.png",
                    "accessory/ref_mask/21446.png",
                    "accessory/ref_mask/21560.png",
                    "accessory/ref_mask/21608.png",
                    "accessory/ref_mask/21614.png",
                    "accessory/ref_mask/21641.png",
                    "accessory/ref_mask/21697.png",
                    "accessory/ref_mask/21853.png",
                    "accessory/ref_mask/21900.png",
                    "accessory/ref_mask/21931.png",
                    "accessory/ref_mask/21992.png",
                    "accessory/ref_mask/22030.png",
                    "accessory/ref_mask/22087.png",
                    "accessory/ref_mask/22303.png",
                    "accessory/ref_mask/22360.png",
                    "accessory/ref_mask/22689.png",
                    "accessory/ref_mask/22715.png",
                    "accessory/ref_mask/22798.png",
                    "accessory/ref_mask/22814.png",
                    "accessory/ref_mask/23016.png",
                    "accessory/ref_mask/23286.png",
                    "accessory/ref_mask/23381.png",
                    "accessory/ref_mask/23437.png",
                    "accessory/ref_mask/23528.png",
                    "accessory/ref_mask/23696.png",
                    "accessory/ref_mask/23728.png",
                    "accessory/ref_mask/23748.png",
                    "accessory/ref_mask/23941.png",
                    "accessory/ref_mask/23956.png",
                    "accessory/ref_mask/23995.png",
                    "accessory/ref_mask/24004.png",
                    "accessory/ref_mask/24013.png",
                    "accessory/ref_mask/24072.png",
                    "accessory/ref_mask/24109.png",
                    "accessory/ref_mask/24239.png",
                    "accessory/ref_mask/24278.png",
                    "accessory/ref_mask/24337.png",
                    "accessory/ref_mask/24503.png",
                    "accessory/ref_mask/24627.png",
                    "accessory/ref_mask/24670.png",
                    "accessory/ref_mask/24679.png",
                    "accessory/ref_mask/24698.png",
                    "accessory/ref_mask/24716.png",
                    "accessory/ref_mask/24986.png",
                    "accessory/ref_mask/25150.png",
                    "accessory/ref_mask/25154.png",
                    "accessory/ref_mask/25275.png",
                    "accessory/ref_mask/25321.png",
                    "accessory/ref_mask/25547.png",
                    "accessory/ref_mask/25573.png",
                    "accessory/ref_mask/25622.png",
                    "accessory/ref_mask/25636.png",
                    "accessory/ref_mask/25653.png",
                    "accessory/ref_mask/25750.png",
                    "accessory/ref_mask/25809.png",
                    "accessory/ref_mask/25933.png",
                    "accessory/ref_mask/25991.png",
                    "accessory/ref_mask/26062.png",
                    "accessory/ref_mask/26174.png",
                    "accessory/ref_mask/26330.png",
                    "accessory/ref_mask/26354.png",
                    "accessory/ref_mask/26437.png",
                    "accessory/ref_mask/26441.png",
                    "accessory/ref_mask/26482.png",
                    "accessory/ref_mask/26489.png",
                    "accessory/ref_mask/26616.png",
                    "accessory/ref_mask/26619.png",
                    "accessory/ref_mask/26651.png",
                    "accessory/ref_mask/26791.png",
                    "accessory/ref_mask/26838.png",
                    "accessory/ref_mask/26869.png",
                    "accessory/ref_mask/26874.png",
                    "accessory/ref_mask/26896.png",
                    "accessory/ref_mask/26984.png",
                    "accessory/ref_mask/27124.png",
                    "accessory/ref_mask/27152.png",
                ]
            )

        valid = []
        for p in self.foreground_mask_paths:
            is_valid = True
            for invalid_id in self.invalid_ids:
                if os.path.join(self.root, "ref_mask", p).endswith(invalid_id):
                    is_valid = False
                    break
            if is_valid:
                valid.append(p)
        self.foreground_mask_paths = valid

    def __len__(self):
        return len(self.foreground_mask_paths)

    def __getitem__(self, index):
        while True:
            try:
                return self.get(index)
            except Exception as e:
                print(f"Exception occurred for index {index}, trying another one. Exception: {e}")
                index = np.random.randint(0, len(self.foreground_mask_paths))

    def get(self, index):
        foreground_mask_path = os.path.join(
            self.root, "ref_mask", self.foreground_mask_paths[index]
        )
        foreground_image_path = foreground_mask_path.replace("ref_mask", "ref_image")

        foreground = Image.open(foreground_image_path).convert("RGB")
        foreground_mask = Image.open(foreground_mask_path).convert("L")

        background_mask_path = foreground_mask_path.replace("ref_mask", "tar_mask")
        background_image_path = foreground_mask_path.replace("ref_mask", "tar_image")

        background = Image.open(background_image_path).convert("RGB")
        background_mask = Image.open(background_mask_path).convert("L")

        if self.cfg.data.AnyInsertion.use_empty_bg_mask:
            bgm = np.array(background_mask)
            if bgm.sum() == 0:
                background_mask = Image.fromarray(np.ones_like(bgm) * 255)
        return self.preprocess(foreground, foreground_mask, background, background_mask)
