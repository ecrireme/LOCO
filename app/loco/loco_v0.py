import math
import os

import kornia
import numpy as np
import torch
import torch.nn.functional as F
from kornia import geometry as KG
from kornia.morphology import erosion
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import ConcatDataset

from app import AppClass
from data import DefaultDataLoader
from data.zarr.training.training import RAWDataset
from utils.function import tqdm_safe
from utils.graphics import (
    bbox_with_aspect_containing,
    bboxes_from_masks,
    bboxes_to_mask,
    crop_and_resize,
    disney_reflection,
    get_camera_rays_general,
    jitter_boxes_within,
    resized_content_bbox,
    soft_falloff_distance,
)
from utils.image import hsv_to_rgb


def _gather_with_argsort(data, argsort_lst, dim=2):
    num_missing_dims = data.dim() - argsort_lst.dim()
    for _ in range(num_missing_dims):
        argsort_lst = argsort_lst.unsqueeze(-1)
    argsort_lst = argsort_lst.expand_as(data)
    return torch.gather(data, dim=dim, index=argsort_lst.expand_as(data))


def _gather_nested_list_with_argsort(nested_list, argsort_lst):
    B, C, T = argsort_lst.shape
    output = []
    for b in range(B):
        out_b = []
        for c in range(C):
            original_seq = nested_list[b][c]
            indices = argsort_lst[b, c]
            sorted_seq = [original_seq[i] for i in indices.tolist()]
            out_b.append(sorted_seq)
        output.append(out_b)
    return output


class LOCO_V0(AppClass):
    verbose: bool = True

    # Index patterns for repeat-4 expansion
    _REPEAT4_IDX = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    _REPEAT4_ODD_IDX = [1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3]
    _INTERLEAVE4_IDX = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self.model = None
        self.dataset = None
        self.num_images = None
        self.height, self.width = None, None

        self.preview = cfg.app.preview

        self.bg_color = getattr(cfg.app, "bg_color", 255)
        if hasattr(cfg.app, "bg_color_loco") and cfg.app.bg_color_loco is not None:
            self.bg_color = cfg.app.bg_color_loco

        # training
        self.batch_size = cfg.app.batch_size
        self.epochs = cfg.app.epochs
        self.bbox_jitter_ratio = cfg.app.bbox_jitter_ratio
        self.erosion_kernel_size_max = cfg.app.erosion_kernel_size_max

        self.bg_expand_min_scale = cfg.app.bg_expand_min_scale
        self.bg_expand_max_scale = cfg.app.bg_expand_max_scale
        self.bg_margin = cfg.app.bg_margin

        self.insertion_bbox_jitter = cfg.app.insertion_bbox_jitter

        # re-lighting
        self.relight_batch = cfg.app.relight_batch
        self.subview_batch = cfg.app.subview_batch

        self.dimm_range = cfg.app.dimm_range
        self.intensity_range = cfg.app.intensity_range
        self.max_num_colors = cfg.app.max_num_colors
        self.light_intensity_quantile_range = cfg.app.light_intensity_quantile_range

        self.max_lights = cfg.app.max_lights

        self.lightview_sort_prob = cfg.app.lightview_sort_prob

        self.light_mask_size = cfg.app.light_mask_size
        self.light_canvas_size = cfg.app.light_canvas_size
        self.soft_mask = self.cfg.app.soft_mask
        self.shadow_masks = []
        self.light_block = self.cfg.app.light_block

        self.light_objcenter_pos_buff = cfg.app.light_objcenter_pos_buff

        self.hint_area_thresh = cfg.app.hint_area_thresh
        self.overlap_area_thresh = cfg.app.overlap_area_thresh
        self.adjust_area_thresh = cfg.app.adjust_area_thresh

        # 0: large, 1: mixed, 2: small
        self.lighting_mode_prob = np.asarray(self.cfg.app.lighting_mode_prob)
        self.lighting_mode_prob = self.lighting_mode_prob / self.lighting_mode_prob.sum()

        self.dist_atten = cfg.app.dist_atten

    def _memlog(self, tag):
        """[MEMDIAG] per-phase GPU memory probe. Prints alloc + peak-since-last-call.

        No-op unless the MEMDIAG env var is set, so it is safe to leave in place.
        """
        if not os.environ.get("MEMDIAG") or not torch.cuda.is_available():
            return
        a = torch.cuda.memory_allocated() / 1e9
        r = torch.cuda.memory_reserved() / 1e9
        p = torch.cuda.max_memory_allocated() / 1e9
        print(f"[MEM] {tag:46s} alloc={a:6.2f}G peak={p:6.2f}G reserved={r:6.2f}G", flush=True)
        torch.cuda.reset_peak_memory_stats()

    def get_colors(self, device, lighting_mode=0):
        h = torch.rand(self.max_num_colors, device=device)
        # Mixture: mostly realistic saturation, occasionally vivid
        # Non-large lighting modes use higher vivid probability
        if lighting_mode != 0:
            vivid_prob = getattr(
                self.cfg.app, "vivid_color_prob_small", self.cfg.app.vivid_color_prob
            )
        else:
            vivid_prob = self.cfg.app.vivid_color_prob
        vivid_mask = torch.rand_like(h) < vivid_prob
        s_normal = torch.empty_like(h).uniform_(0.0, self.cfg.app.max_saturation)
        s_vivid = torch.empty_like(h).uniform_(*self.cfg.app.vivid_saturation_range)
        s = torch.where(vivid_mask, s_vivid, s_normal).clamp(0.0, 1.0)
        v = torch.ones_like(s)
        colors = hsv_to_rgb(torch.stack([h, s, v], dim=-1))
        return torch.concat([colors, torch.ones((1, 3), device=device)], dim=0)

    def _load_raw_datasets(self, names):
        datasets = []
        for name in names:
            path = os.path.join(self.cfg.data.root, name)
            if os.path.exists(path):
                datasets.extend(
                    [RAWDataset(self.cfg, scenes_path=path)] * self.cfg.app.prob_adjust_dict[name]
                )
        return datasets

    def load_dataset(self) -> None:
        dataset = self._load_raw_datasets(list(self.cfg.app.prob_adjust_dict.keys()))
        self.dataset = ConcatDataset(dataset)

        self.num_images = None
        self.height, self.width = 512, 512
        self._image_height, self._image_width = 1024, 1024

        self.shadow_masks = self.generate_shadow_templates(self.light_mask_size)
        self.shadow_rotator = kornia.augmentation.RandomRotation(
            degrees=(0, 360), same_on_batch=False
        )

        self.image_size = torch.tensor([self.width, self.height])
        self._image_size = torch.tensor([self._image_width, self._image_height])

    def load_model(self) -> None:
        print("Not necessary to load model for this app.")

    def save_model(self, path=None):
        print("Not necessary to save model for this app.")

    @staticmethod
    def _check_nan_inf(data, name, epoch, batch):
        for k, v in data.items():
            if not isinstance(v, torch.Tensor):
                continue
            if torch.isnan(v).any():
                print(f"NaN found in {k} of {name}. epoch_{epoch} batch_{batch}")
            if torch.isinf(v).any():
                print(f"Inf found in {k} of {name}. epoch_{epoch} batch_{batch}")

    @staticmethod
    def _save_tensor_as_image(tensor, path, is_depth=False):
        img = tensor.cpu().numpy()
        if img.ndim == 3:
            img = img.transpose(1, 2, 0)
        if is_depth:
            img = 1.0 / (img + 1e-6)
            img = (img - img.min()) / (img.max() - img.min())
        img = (img.clip(0.0, 1.0) * 255).astype(np.uint8)
        Image.fromarray(img).save(path)

    def _save_debug_previews(
        self,
        epoch,
        i,
        scenes,
        objects,
        datas,
        references,
        lights,
        masks,
        training_pairs,
        ndata,
        nsamples,
        relighted,
        proj_mask,
        light_mask,
        relighted_total,
    ):
        preview_dir = self.get_preview_data_dir()

        for k in references.keys():
            if not isinstance(references[k], torch.Tensor) or references[k].shape[-1] != self.width:
                continue
            for j in range(len(references[k])):
                path = os.path.join(
                    preview_dir, "reference", k, f"epoch_{epoch}", f"batch_{i}", f"data_{j}"
                )
                os.makedirs(path, exist_ok=True)
                for l in range(len(references[k][j])):
                    self._save_tensor_as_image(
                        references[k][j][l], os.path.join(path, f"{l}.png"), is_depth=(k == "depth")
                    )

        for k in masks.keys():
            if not isinstance(masks[k], torch.Tensor) or masks[k].shape[-1] != self.width:
                continue
            for j in range(len(masks[k])):
                path = os.path.join(
                    preview_dir, "mask", k, f"epoch_{epoch}", f"batch_{i}", f"data_{j}"
                )
                os.makedirs(path, exist_ok=True)
                for l in range(len(masks[k][j])):
                    self._save_tensor_as_image(masks[k][j][l], os.path.join(path, f"{l}.png"))

        for k in lights.keys():
            if not isinstance(lights[k], torch.Tensor) or lights[k].shape[-1] != self.width:
                continue
            for j in range(len(lights[k])):
                path = os.path.join(
                    preview_dir, "light", k, f"epoch_{epoch}", f"batch_{i}", f"data_{j}"
                )
                os.makedirs(path, exist_ok=True)
                for l in range(len(lights[k][j])):
                    for m in range(len(lights[k][j][l])):
                        self._save_tensor_as_image(
                            lights[k][j][l][m],
                            os.path.join(path, f"{l}_{m}.png"),
                            is_depth=(k == "depth"),
                        )

        for j in range(len(objects)):
            path = os.path.join(preview_dir, "objects", f"epoch_{epoch}", f"batch_{i}", f"data_{j}")
            os.makedirs(path, exist_ok=True)
            scene_name = scenes[j]
            if hasattr(scene_name, "item") and not isinstance(scene_name, str):
                scene_name = scene_name.item()
            object_id = objects[j]
            if hasattr(object_id, "item"):
                object_id = object_id.item()
            with open(os.path.join(path, "objects.txt"), "w") as f:
                f.write(f"{scene_name} {object_id}\n")

        idx01_per_data = None
        if "idx01" in references:
            _arr = references["idx01"]
            if isinstance(_arr, torch.Tensor):
                _arr = _arr.cpu().numpy()
            idx01_per_data = _arr  # shape (ndata, 2)

        for j in range(ndata):
            path = os.path.join(
                preview_dir, "processed", f"epoch_{epoch}", f"batch_{i}", f"data_{j}"
            )
            os.makedirs(path, exist_ok=True)
            view0 = int(idx01_per_data[j][0]) if idx01_per_data is not None else None
            per_view_path = (
                os.path.join(preview_dir, "processed_per_view", f"view_{view0}")
                if view0 is not None
                else None
            )
            if per_view_path is not None:
                os.makedirs(per_view_path, exist_ok=True)
            for l in range(nsamples):
                imgs = []
                for k in [
                    "bg",
                    "bbox",
                    "object",
                    "object_mask",
                    "result",
                    "full_bg",
                    "full_result",
                    "full_bg_crop",
                    "full_bg_ref_mask",
                ]:
                    if k != "bbox":
                        img = training_pairs[k][j][l].cpu().numpy()
                        if img.ndim == 3:
                            img = img.transpose(1, 2, 0)
                            if img.shape[2] == 1:
                                img = np.concatenate([img] * 3, axis=2)
                        else:
                            img = np.stack([img] * 3, axis=-1)
                        img = (img.clip(0.0, 1.0) * 255).astype(np.uint8)
                        imgs.append(img)
                    else:
                        img = imgs[0].copy()
                        bbox = training_pairs[k][j][l].cpu().numpy()
                        import cv2

                        img = cv2.rectangle(
                            img,
                            (int(bbox[0] * self.width), int(bbox[1] * self.height)),
                            (int(bbox[2] * self.width), int(bbox[3] * self.height)),
                            (255, 0, 0),
                            2,
                        )
                        imgs[0] = img
                img = np.concatenate(imgs, axis=1)
                Image.fromarray(img).save(os.path.join(path, f"{l}.png"))
                if per_view_path is not None:
                    Image.fromarray(img).save(
                        os.path.join(per_view_path, f"batch_{i}_data_{j}_sample_{l}.png")
                    )

        for j in range(ndata):
            path = os.path.join(
                preview_dir, "relighted", f"epoch_{epoch}", f"batch_{i}", f"data_{j}"
            )
            os.makedirs(path, exist_ok=True)
            n_rel = len(relighted[j])
            n_per_view = max(1, n_rel // 2)
            for l in range(n_rel):
                self._save_tensor_as_image(
                    relighted[j][l], os.path.join(path, f"{l}_relighted.png")
                )
                if idx01_per_data is not None:
                    view_idx = int(idx01_per_data[j][0 if l < n_per_view else 1])
                    pv_dir = os.path.join(preview_dir, "relighted_per_view", f"view_{view_idx}")
                    os.makedirs(pv_dir, exist_ok=True)
                    self._save_tensor_as_image(
                        relighted[j][l],
                        os.path.join(pv_dir, f"batch_{i}_data_{j}_l{l}.png"),
                    )

        for j in range(ndata):
            for l in range(len(proj_mask[j])):
                for m in range(len(proj_mask[j][l])):
                    path = os.path.join(
                        preview_dir,
                        "relighted_mask",
                        f"epoch_{epoch}",
                        f"batch_{i}",
                        f"data_{j}",
                        f"ref_{l}",
                    )
                    os.makedirs(path, exist_ok=True)
                    img = (
                        torch.cat((proj_mask[j][l][m], relighted_total[j][l][m]), dim=2)
                        .cpu()
                        .squeeze()
                        .numpy()
                    )
                    if img.ndim == 3:
                        img = img.transpose(1, 2, 0)
                    img = (img.clip(0.0, 1.0) * 255).astype(np.uint8)
                    Image.fromarray(img).save(os.path.join(path, f"{m}_relighted.png"))

        for j in range(ndata):
            for l in range(len(light_mask[j])):
                for m in range(len(light_mask[j][l])):
                    path = os.path.join(
                        preview_dir,
                        "light_mask",
                        f"epoch_{epoch}",
                        f"batch_{i}",
                        f"data_{j}",
                        f"ref_{l}",
                    )
                    os.makedirs(path, exist_ok=True)
                    self._save_tensor_as_image(
                        light_mask[j][l][m].squeeze(), os.path.join(path, f"{m}_light.png")
                    )

    @torch.enable_grad()
    def run(self):
        """Relight a few batches of processed scenes and write the augmented training pairs as images."""
        dataloader = DefaultDataLoader(
            self.cfg,
            dataset=self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            persistent_workers=True,
        )
        num_batches = int(self.preview.num_batches)
        pbar = tqdm_safe(
            dataloader,
            desc="Augmentation preview",
            colour="green",
            force_pbar=True if self.cfg.system.show_pbar else False,
        )
        n_done = 0
        for i, (scenes, objects, datas) in enumerate(pbar):
            if i >= num_batches:
                break
            training_pairs, relighted, proj_mask, light_mask, relighted_total = self.preprocess(
                datas, self.device, scenes=scenes
            )
            references, lights, masks = datas

            self._check_nan_inf(references, "references", 0, i)
            self._check_nan_inf(lights, "lights", 0, i)
            self._check_nan_inf(masks, "masks", 0, i)
            self._check_nan_inf(training_pairs, "training pairs", 0, i)

            ndata = training_pairs["bg"].shape[0]
            nsamples = training_pairs["bg"].shape[1]
            self._save_debug_previews(
                0,
                i,
                scenes,
                objects,
                datas,
                references,
                lights,
                masks,
                training_pairs,
                ndata,
                nsamples,
                relighted,
                proj_mask,
                light_mask,
                relighted_total,
            )
            n_done += 1
        print(f"Wrote {n_done} preview batches to {self.get_preview_data_dir(make_dir=False)}")

    @torch.no_grad()
    def shading(self, refer_data, light_data, object_mask, device):
        r_rays_o, r_rays_d = refer_data["rays_o"], refer_data["rays_d"]

        _, l_rays_d = get_camera_rays_general(
            self.height,
            self.width,
            light_data["focal"][..., 0],
            light_data["focal"][..., 1],
            w2c=light_data["w2c"],
            device=device,
        )

        l_shape = light_data["w2c"].shape
        l_shape = (l_shape[0], l_shape[1] // 2, l_shape[2])

        n_batch = len(r_rays_o)
        n_light = l_shape[2]
        f_batch = n_batch * 4
        hw = self.height * self.width

        r_rays_o = r_rays_o.view(f_batch, 1, hw, 3)
        r_rays_d = r_rays_d.view(f_batch, 1, hw, 3)

        l_rays_d = l_rays_d.view(l_shape[0], l_shape[1] * 2, l_shape[2], hw, 3)
        l_rays_d_norm = torch.norm(l_rays_d, dim=-1)

        l_w2c = light_data["w2c"].view(f_batch, n_light, 4, 4)
        l_c2w = torch.inverse(l_w2c)

        focal = light_data["focal"].view(f_batch, n_light, 2)
        l_K = torch.zeros_like(l_w2c[..., :3, :3])
        l_K[..., :2, :2] = torch.diag_embed(focal)
        l_K[..., :2, 2] = self.image_size / 2.0
        l_K[..., 2, 2] = 1

        r_world = r_rays_o + r_rays_d * refer_data["depth"].view(f_batch, 1, hw, 1)

        r2l_cam = (
            torch.einsum("...hc,...jc->...hj", r_world, l_w2c[..., :3, :3])
            + l_w2c[..., None, :3, 3]
        )
        r2l_proj = torch.einsum("...hc,...jc->...hj", r2l_cam, l_K)
        z = r2l_proj[..., 2]

        r2l_proj = r2l_proj[..., :2] / (z.unsqueeze(-1) + 1e-6)
        mask = (z > 0) & (r2l_proj >= 0).all(dim=-1) & (r2l_proj < self.image_size).all(dim=-1)

        win = l_c2w[..., None, :3, 3] - r_world
        distance = win.norm(dim=-1, keepdim=True)
        win /= distance + 1e-6
        r_d = distance.squeeze(-1)

        with torch.amp.autocast("cuda", torch.float16):
            l_d = F.grid_sample(
                light_data["depth"].view(-1, 1, self.height, self.width)
                * l_rays_d_norm.view(-1, 1, self.height, self.width),
                ((r2l_proj / (self.image_size - 1)) * 2 - 1).view(-1, self.height, self.width, 2),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).view(f_batch, n_light, hw)

        mask = (
            self.cfg.app.visibility_mask_thresh
            - (r_d - l_d).clip(0.0, self.cfg.app.visibility_mask_thresh)
        ) * mask.float()

        vis_kernel_size = getattr(self.cfg.app, "visibility_mask_kernel_size", 0)
        if vis_kernel_size > 0:
            kernel = torch.ones(vis_kernel_size, vis_kernel_size, device=mask.device)
            mask_4d = mask.view(f_batch * n_light, 1, self.height, self.width)
            mask_4d = kornia.morphology.opening(mask_4d, kernel)
            # mask_4d = kornia.morphology.closing(mask_4d, kernel)
            mask = mask_4d.view(f_batch, n_light, hw)

        wout = -F.normalize(r_rays_d, dim=-1)
        normal = refer_data["normal"].view(f_batch, 1, 3, hw).mT
        ndotwin = (win * normal).sum(dim=-1)  # (f_batch, n_light, hw)

        ndotwout = (wout * normal).sum(dim=-1)  # (f_batch, n_light, hw)
        bbox_mask = (
            bboxes_to_mask(
                bboxes_from_masks((object_mask > 0.5).view(-1, self.height, self.width)),
                (self.height, self.width),
                is_normalized=False,
            )
            .view(n_batch, 2, 1, hw)
            .expand(-1, -1, 2, -1)
            .reshape(f_batch, 1, hw)
        )
        # bbox_mask = mask > 0.5
        bbox_count = bbox_mask.float().sum(dim=-1).clamp(min=1)  # (f_batch, 1)
        neg_in_bbox = ((ndotwout < 0) & bbox_mask).float().sum(dim=-1)  # (f_batch, n_light)
        invalid_normal_ratio = neg_in_bbox / bbox_count  # (f_batch, n_light)
        invalid_normal = (invalid_normal_ratio > self.cfg.app.invalid_normal_ratio_thresh).view(
            n_batch, 2, 2, -1
        )
        invalid_normal = (
            (invalid_normal[:, :, 0] | invalid_normal[:, :, 1])
            .view(n_batch, 2, 1, -1)
            .expand(-1, -1, 2, -1)
            .flatten(0, 2)
        )

        neg_count = ((mask * ndotwin) < 0).sum(dim=-1)
        invalid_normal_ratio = neg_count / hw
        invalid_normal2 = (invalid_normal_ratio > self.cfg.app.invalid_normal_ratio_thresh2).view(
            n_batch, 2, 2, -1
        )
        invalid_normal2 = (
            (invalid_normal2[:, :, 0] | invalid_normal2[:, :, 1])
            .view(n_batch, 2, 1, -1)
            .expand(-1, -1, 2, -1)
            .flatten(0, 2)
        )
        invalid_normal = invalid_normal | invalid_normal2

        reflectance = disney_reflection(
            refer_data["albedo"].view(f_batch, 1, 3, hw).mT,
            refer_data["roughness"].view(f_batch, 1, 1, hw).mT,
            None,
            normal,  # == refer_data["normal"].view(f_batch,1,3,hw).mT (computed above)
            win,
            wout,  # == -F.normalize(r_rays_d, dim=-1) (computed above)
            use_metallic=False,
        )

        r2l_proj /= self.image_size - 1

        recon = refer_data["reconstruct"].view(f_batch, 1, 3, hw).mT
        linear_img = refer_data["linear_image"].view(f_batch, 1, 3, hw).mT

        recon_norm = torch.norm(recon.clamp(0.0, 1.0), dim=-1)
        denom_mask = recon_norm < 1e-3
        nan_all = denom_mask.all(dim=-1)
        recon_norm.masked_fill_(denom_mask, float("nan"))
        recon_norm[nan_all] = 1e-3

        linear_img_norm = torch.norm(linear_img, dim=-1)
        linear_img_norm.masked_fill_(denom_mask, float("nan"))
        linear_img_norm[nan_all] = 1e-3

        recon = (
            recon
            / recon_norm.nanmedian(dim=-1).values[..., None, None]
            * linear_img_norm.nanmedian(dim=-1).values[..., None, None]
        )

        refer_data["reconstruct"] = recon.mT.view(n_batch, 4, 3, self.height, self.width)

        denom_mask = recon < 1e-3
        ratio = reflectance / recon
        ratio.masked_fill_(denom_mask.expand_as(ratio), 0.0)
        reflectance = (linear_img * ratio * mask.unsqueeze(-1)).mT

        r2l_proj = r2l_proj.mT

        distance = distance.view(n_batch, 4, n_light, self.height, self.width)
        reflectance = reflectance.view(n_batch, 4, n_light, 3, self.height, self.width)
        r2l_proj = r2l_proj.view(n_batch, 4, n_light, 2, self.height, self.width)

        # Zero out reflectance for views with too many invalid normals in object bbox
        inv = invalid_normal.view(n_batch, 4, -1)  # (n_batch, 4, n_light)
        if inv.shape[-1] != n_light:
            inv = inv.expand(-1, -1, n_light)
        reflectance[inv] = 0.0
        # refer_data["albedo"][invalid_normal.view(n_batch, 4)] = 0.0

        return reflectance, r2l_proj.float(), distance

    def _find_dist_atten_scale(self, distance, refl_intensity, object_mask, gamma, device):
        """Find variance-maximizing distance attenuation scale from one lightview.

        Args:
            distance: (n_batch, n_refer, H, W)
            refl_intensity: (n_batch, n_refer, H, W)
            object_mask: (n_batch, n_refer, H, W)
            gamma: scalar or (n_batch, n_refer, 1, 1)
        Returns:
            best_scale: (n_batch,)
        """
        n_batch = distance.shape[0]
        valid = (object_mask > 0.5) & (distance > 0) & (refl_intensity > 1e-4)

        max_samples = 50000
        d_flat = distance.flatten(1)
        ri_flat = refl_intensity.flatten(1)
        v_flat = valid.flatten(1)

        d_sampled = torch.full((n_batch, max_samples), float("nan"), device=device)
        ri_sampled = torch.full((n_batch, max_samples), 0.0, device=device)
        g_sampled = torch.full((n_batch, max_samples), 2.0, device=device)

        if isinstance(gamma, torch.Tensor):
            g_flat = gamma.expand_as(distance).flatten(1)
        else:
            g_flat = None

        for b in range(n_batch):
            valid_idx = v_flat[b].nonzero(as_tuple=True)[0]
            n = valid_idx.shape[0]
            if n == 0:
                continue
            if n > max_samples:
                perm = torch.randperm(n, device=device)[:max_samples]
                valid_idx = valid_idx[perm]
                n = max_samples
            d_sampled[b, :n] = d_flat[b, valid_idx]
            ri_sampled[b, :n] = ri_flat[b, valid_idx]
            if g_flat is not None:
                g_sampled[b, :n] = g_flat[b, valid_idx]

        s_valid = ~d_sampled.isnan()
        s_float = s_valid.float()
        n_valid = s_float.sum(dim=-1, keepdim=True).clamp(min=1)
        d_sampled = d_sampled.nan_to_num(0.0)

        n_cands = 20
        quantiles = torch.linspace(0.05, 0.95, n_cands, device=device)
        d_for_q = d_sampled.masked_fill(~s_valid, float("nan"))
        candidates = d_for_q.nanquantile(quantiles, dim=-1).T
        candidates = candidates.nan_to_num(1.0)

        best_var = torch.full((n_batch,), -1.0, device=device)
        best_mean = torch.full((n_batch,), -1.0, device=device)
        best_scale = candidates[:, n_cands // 2]

        for ci in range(n_cands):
            s = candidates[:, ci].unsqueeze(-1)
            atten = 1.0 / (1.0 + (d_sampled / (s + 1e-6)).pow(g_sampled))
            val = (ri_sampled * atten).clamp(0, 1) * s_float
            mean_val = val.sum(dim=-1, keepdim=True) / n_valid
            var_val = ((val - mean_val * s_float).pow(2) * s_float).sum(dim=-1) / n_valid.squeeze(
                -1
            )
            mean_sq = mean_val.squeeze(-1).pow(2).clamp(min=1e-8)
            cv2 = var_val / mean_sq
            mean_brightness = mean_val.squeeze(-1)

            margin = best_var * 0.05
            better = (cv2 > best_var + margin) | (
                (cv2 >= best_var - margin) & (mean_brightness > best_mean)
            )
            best_var = torch.where(better, cv2, best_var)
            best_mean = torch.where(better, mean_brightness, best_mean)
            best_scale = torch.where(better, candidates[:, ci], best_scale)

        return best_scale

    def _resolve_range(self, cfg_range, ds_type):
        """Resolve a per-dataset or flat range config.
        cfg_range is either a list (flat) or a dict with dataset keys + 'default'.
        """
        if hasattr(cfg_range, "keys"):
            key = ds_type if ds_type in cfg_range else "default"
            return list(cfg_range[key])
        return list(cfg_range)

    @torch.no_grad()
    def preprocess(self, datas, device, scenes=None):
        n_batch = next(v.shape[0] for v in datas[0].values() if isinstance(v, torch.Tensor))
        chunk_size = getattr(self.cfg.app, "preprocess_chunk_size", 0)

        if chunk_size <= 0 or n_batch <= chunk_size:
            return self._preprocess_single(datas, device, scenes=scenes)

        # Process in chunks to save GPU memory.
        # Each chunk's output is offloaded to CPU immediately so the GPU never holds
        # more than a single chunk's worth at a time (otherwise the per-chunk outputs
        # accumulate on GPU as O(n_batch) and dominate memory before subsampling).
        all_tp, all_rel, all_pm, all_lm, all_rt = [], [], [], [], []

        def _to_cpu(x):
            return x.cpu() if isinstance(x, torch.Tensor) else x

        for start in range(0, n_batch, chunk_size):
            end = min(start + chunk_size, n_batch)
            chunk_datas = [
                {k: v[start:end] if isinstance(v, torch.Tensor) else v for k, v in d.items()}
                for d in datas
            ]
            chunk_scenes = scenes[start:end] if scenes is not None else None
            _scn = chunk_scenes[0] if chunk_scenes else "?"
            self._memlog(f"preprocess chunk {start}/{n_batch} scene={_scn} START")
            result = self._preprocess_single(chunk_datas, device, scenes=chunk_scenes)
            self._memlog(f"preprocess chunk {start}/{n_batch} scene={_scn} DONE")
            if self.verbose:
                tp, rel, pm, lm, rt = result
                all_tp.append({k: _to_cpu(v) for k, v in tp.items()})
                all_rel.append(rel.cpu())
                all_pm.append(pm.cpu())
                all_lm.append(lm.cpu())
                all_rt.append(rt.cpu())
            else:
                all_tp.append({k: _to_cpu(v) for k, v in result.items()})

        # Concatenation happens on CPU; the caller is responsible for moving the
        # (sub-sampled) result back to the GPU. Skipped full_* fields come back as
        # None (see _need_full) — keep them None rather than trying to cat.
        merged_tp = {
            k: (
                None
                if any(tp[k] is None for tp in all_tp)
                else torch.cat([tp[k] for tp in all_tp], dim=0)
            )
            for k in all_tp[0]
        }
        if self.verbose:
            return (
                merged_tp,
                torch.cat(all_rel, dim=0),
                torch.cat(all_pm, dim=0),
                torch.cat(all_lm, dim=0),
                torch.cat(all_rt, dim=0),
            )
        return merged_tp

    @torch.no_grad()
    def _preprocess_single(self, datas, device, scenes=None):
        # Do NOT mutate the caller's list in place. This method reassigns datas[i]
        # (e.g. the .to(device) copy) and crops datas[0]["image"] 1024->512 in place,
        # so a second preprocess() on the same batch would mis-view the already-cropped
        # image (crash: expanded size 4 vs 16). The chunk path already passes fresh
        # copies; the direct (chunk_size>=batch) path did not — copy the list here so
        # both paths leave the caller's datas untouched and preprocess() stays idempotent.
        datas = list(datas)
        _n_batch_init = next(v.shape[0] for v in datas[0].values() if isinstance(v, torch.Tensor))
        if hasattr(self.cfg.app, "bg_color_loco_prob") and self.cfg.app.bg_color_loco_prob > 0:
            self._bg_colors = np.where(
                np.random.rand(_n_batch_init) >= self.cfg.app.bg_color_loco_prob, 255, 0
            )
        else:
            self._bg_colors = np.full(_n_batch_init, self.bg_color)

        if hasattr(self.dist_atten, "gamma_range2") and self.dist_atten.gamma_range2 is not None:
            if not hasattr(self, "old_gamma"):
                self.old_gamma = self.dist_atten.gamma_range
            self.dist_atten.gamma_range = (
                self.dist_atten.gamma_range2 if np.random.rand() < 0.5 else self.old_gamma
            )

        _n_batch = next(v.shape[0] for v in datas[0].values() if isinstance(v, torch.Tensor))

        # Resolve per-dataset dimm_range / intensity_range
        if scenes is not None:
            self._ds_types = [s.split("_")[0] if isinstance(s, str) else "default" for s in scenes]
        else:
            self._ds_types = ["default"] * _n_batch

        self._dimm_ranges = [
            self._resolve_range(self.cfg.app.dimm_range, ds) for ds in self._ds_types
        ]
        self._inten_ranges = [
            self._resolve_range(self.cfg.app.intensity_range, ds) for ds in self._ds_types
        ]
        self._intensity_indices = np.array(
            [np.random.randint(0, len(r)) for r in self._inten_ranges]
        )

        self.image_size = self.image_size.to(device)
        self._image_size = self._image_size.to(device)

        # Diagnostic NaN/Inf scan: each .any() is a full scan of the (large, CPU)
        # input tensors — pure overhead in normal training, so gate behind debug.
        if getattr(self.cfg.system, "debug", False):
            for i in range(len(datas)):
                for k, v in datas[i].items():
                    if isinstance(v, torch.Tensor):
                        if v.isnan().any():
                            print(f"NaN found in {k} of datas[{i}] before to(device).")
                        if v.isinf().any():
                            print(f"Inf found in {k} of datas[{i}] before to(device).")

        for i in range(len(datas)):
            datas[i] = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in datas[i].items()
            }

        # Ensure finite values
        for key in [0, 1]:
            m = torch.isinf(datas[key]["depth"])
            datas[key]["depth"][m] = 0.0
            datas[key]["depth"] = (
                datas[key]["depth"] * (~m)
                + datas[key]["depth"].flatten(-2, -1).max(dim=-1).values[..., None, None] * m
            )
        del m
        for i in range(len(datas)):
            for k, v in datas[i].items():
                if isinstance(v, torch.Tensor):
                    datas[i][k] = v.nan_to_num()

        full_image = datas[0]["image"].clone()
        datas[0]["image"] = KG.transform.resize(
            datas[0]["image"].flatten(0, 1), (self.width, self.height)
        ).view(datas[0]["image"].shape[0], -1, 3, self.height, self.width)

        datas[0]["rays_o"], datas[0]["rays_d"] = get_camera_rays_general(
            self.height,
            self.width,
            datas[0]["focal"][..., 0],
            datas[0]["focal"][..., 1],
            w2c=datas[0]["w2c"],
            device=device,
        )
        datas[0]["linear_image"] = datas[0]["image"].pow(2.2)

        n_batch = datas[0]["image"].shape[0]
        lighting_modes = np.random.choice(3, size=n_batch, p=self.lighting_mode_prob)

        _light_shape = datas[1]["depth"].shape
        n_refer = datas[2]["object_mask"].shape[1]
        relighted = torch.zeros((*_light_shape[:3], 3, *_light_shape[3:]), device=device)
        has_accepted_light = torch.zeros(n_batch, n_refer, device=device, dtype=torch.bool)
        if self.verbose:
            proj_mask = torch.zeros_like(relighted)
            light_mask = torch.zeros_like(relighted)

        # Per-batch intensity bounds for relighting (per-dataset aware)
        _inten_lo = torch.tensor(
            [self._inten_ranges[b][ii][0] for b, ii in enumerate(self._intensity_indices.tolist())],
            device=device,
        )
        _inten_hi = torch.tensor(
            [self._inten_ranges[b][ii][1] for b, ii in enumerate(self._intensity_indices.tolist())],
            device=device,
        )

        self._memlog(
            f"  _preproc n_batch={n_batch} n_refer={n_refer} "
            f"n_lightviews={_light_shape[2]} _light_shape={tuple(_light_shape)}"
        )
        for mode in np.unique(lighting_modes):
            idx = np.where(lighting_modes == mode)[0]
            group_datas = [
                {k: v[idx] if isinstance(v, torch.Tensor) else v for k, v in d.items()}
                for d in datas
            ]
            group_inten = (_inten_lo[idx], _inten_hi[idx])
            if self.verbose:
                r, pm, lm, hal = self.relighting(
                    group_datas, device, lighting_mode=int(mode), intensity_bounds=group_inten
                )
                relighted[idx] = r
                proj_mask[idx] = pm
                light_mask[idx] = lm
            else:
                r, hal = self.relighting(
                    group_datas, device, lighting_mode=int(mode), intensity_bounds=group_inten
                )
                relighted[idx] = r
            has_accepted_light[idx] = hal

        self._memlog("  _preproc after relighting() loop")
        if self.verbose:
            relighted_total = relighted.clone().clamp(0.0, 1.0)
            relighted_total = relighted_total ** (1 / 2.2)

        # Same dimm for all lights
        relighted = relighted.sum(dim=2)

        # The full-background stream (full_bg / full_result / full_bg_crop / ...) is only
        # consumed by the model when cfg.app.use_full_bg is set (and by verbose preview
        # dumps). When neither is on, all full_* work below is dead — skip it.
        _need_full = getattr(self.cfg.app, "use_full_bg", True) or self.verbose

        mask = datas[2]["object_mask"] > 0.5
        shape = mask.shape[:2]

        inv_ar = datas[0]["original_size"].view(len(datas[0]["original_size"]), -1, 2, 2)[:, :, 0]
        inv_ar = inv_ar[..., 1] / inv_ar[..., 0]
        inv_ar = torch.ones_like(inv_ar)

        mask = bboxes_from_masks(mask.flatten(0, 1))

        # use full image if mask is empty
        mask[(mask == 0).all(dim=-1), 2:] = self.image_size - 1
        mask = bbox_with_aspect_containing(
            mask.view(*shape[:2], -1).flatten(0, 1),
            self.image_size,
            inv_ar.flatten(0, 1),
            s_min=self.bg_expand_min_scale,
            s_max=self.bg_expand_max_scale,
            margin=self.bg_margin,
        )

        eps = 1e-6
        if _need_full:
            full_bg_crop_mask = bboxes_to_mask(
                mask.clip(0, self.image_size[0] - 1), self.image_size, is_normalized=False
            ).float()

            full_bg_mask = bbox_with_aspect_containing(
                mask.view(*shape[:2], -1).flatten(0, 1),
                self.image_size,
                inv_ar.flatten(0, 1),
                s_min=self.cfg.app.full_bg_expand_min_scale,
                s_max=self.cfg.app.full_bg_expand_max_scale,
                margin=self.cfg.app.bg_margin,
            )

            full_bg_content_bbox, _ = resized_content_bbox(
                full_bg_mask, self.image_size, self.image_size
            )
            full_bg_content_bbox[..., :2] = (full_bg_content_bbox[..., :2] - eps).ceil()
            full_bg_content_bbox[..., 2:] = (full_bg_content_bbox[..., 2:] + eps).floor()

            full_bg_mask = KG.bbox.bbox_generator(
                full_bg_mask[:, 0],
                full_bg_mask[:, 1],
                full_bg_mask[:, 2] - full_bg_mask[:, 0],
                full_bg_mask[:, 3] - full_bg_mask[:, 1],
            )
            # crop mask
            full_bg_mask = (
                full_bg_mask.view(*shape[:2], 1, 4, 2).expand(-1, -1, 2, -1, -1).flatten(0, 2)
            )
            full_bg_ref_mask = KG.transform.crop_and_resize(
                datas[2]["object_mask"]
                .view(-1, 1, self.height, self.width)
                .expand(-1, 2, -1, -1)
                .reshape(-1, 1, self.height, self.width),
                full_bg_mask,
                (self.height, self.width),
            ).view(shape[0], -1, self.height, self.width)

        content_bbox, _ = resized_content_bbox(mask, self.image_size, self.image_size)
        content_bbox[..., :2] = (content_bbox[..., :2] - eps).ceil()
        content_bbox[..., 2:] = (content_bbox[..., 2:] + eps).floor()

        mask = KG.bbox.bbox_generator(
            mask[:, 0], mask[:, 1], mask[:, 2] - mask[:, 0], mask[:, 3] - mask[:, 1]
        )

        del inv_ar

        datas[2]["object_mask"] = KG.transform.crop_and_resize(
            datas[2]["object_mask"].view(-1, 1, self.height, self.width),
            mask,
            (self.height, self.width),
        ).view(shape[0], shape[1], self.height, self.width)

        # crop refer
        mask = mask.view(*shape[:2], 1, 4, 2).expand(-1, -1, 2, -1, -1).flatten(0, 2)
        l_mask = mask / self.image_size * self._image_size

        if _need_full:
            full_bg = KG.transform.crop_and_resize(
                full_image.view(-1, 3, self._image_height, self._image_width),
                full_bg_mask / self.image_size * self._image_size,
                (self.height, self.width),
            ).view(shape[0], -1, 3, self.height, self.width)

            full_relighted = KG.transform.crop_and_resize(
                relighted.view(-1, 3, self.height, self.width),
                full_bg_mask,
                (self.height, self.width),
            ).view(shape[0], -1, 3, self.height, self.width)

            full_bg_crop = (
                KG.transform.crop_and_resize(
                    full_bg_crop_mask.view(-1, 1, self.height, self.width)
                    .expand(-1, 2, -1, -1)
                    .reshape(-1, 1, self.height, self.width)
                    * 0.5
                    + 0.5,
                    full_bg_mask,
                    (self.height, self.width),
                ).view(shape[0], -1, self.height, self.width)
                * 2.0
                - 1.0
            )

        datas[0]["image"] = full_image.clone()
        datas[0]["relighted"] = relighted
        del datas[0]["rays_d"]
        del datas[0]["rays_o"]
        del datas[0]["linear_image"]

        for k, v in datas[0].items():
            if v.shape[-2:] == (self.height, self.width):
                shape = v.shape
                v = v.view(-1, *shape[2:])
                single_channel = len(v.shape) == 3
                if single_channel:
                    v = v.unsqueeze(1)
                v = KG.transform.crop_and_resize(v, mask, (self.height, self.width))
                datas[0][k] = v.view(shape)
            elif v.shape[-2:] == (self._image_height, self._image_width):
                shape = v.shape
                v = v.view(-1, *shape[2:])
                single_channel = len(v.shape) == 3
                if single_channel:
                    v = v.unsqueeze(1)
                v = KG.transform.crop_and_resize(v, l_mask, (self.height, self.width))
                datas[0][k] = v.view(*shape[:-2], self.height, self.width)

        _dimm_power = self.cfg.app.dimm_power
        _dimm_lo = torch.tensor(
            [self._dimm_ranges[b][ii][0] for b, ii in enumerate(self._intensity_indices.tolist())],
            device=device,
        )  # (n_batch,)
        _dimm_hi = torch.tensor(
            [self._dimm_ranges[b][ii][1] for b, ii in enumerate(self._intensity_indices.tolist())],
            device=device,
        )  # (n_batch,)
        _n_refer = datas[0]["relighted"].shape[1] // 2
        dimm = torch.rand(len(self._intensity_indices), _n_refer, device=device)
        _lo_pow = _dimm_lo[:, None] ** (1 / _dimm_power)
        _hi_pow = _dimm_hi[:, None] ** (1 / _dimm_power)
        dimm = (
            (dimm * (_hi_pow - _lo_pow) + _lo_pow)
            .pow(_dimm_power)
            .clamp(min=_dimm_lo[:, None], max=_dimm_hi[:, None])
        )
        dimm = dimm.unsqueeze(2).expand(-1, -1, 2).flatten(1, 2)[..., None, None, None]

        # Sample scale per (batch, pair): (B, 2) where pair0=(0,1), pair1=(2,3)
        n_batch = datas[0]["relighted"].shape[0]
        pre_scale = datas[0]["relighted"] + datas[0]["image"].pow(2.2) * dimm

        # The burn-check exists only to back off an upscale; when scale_range caps at
        # 1.0 (no upscale possible) the whole block is a no-op — skip it.
        _do_scale = self.cfg.app.scale_range[1] > 1.0
        scale_per_pair = None
        if _do_scale:
            scale = (
                torch.empty((n_batch, 2), device=device)
                .uniform_(self.cfg.app.scale_range[0], self.cfg.app.scale_range[1])
                .clamp(min=1.0)
            )
            # Per-refer-pair burn check: pairs (0,1) and (2,3) share same scale decision
            scale_4 = scale.unsqueeze(2).expand(-1, -1, 2).flatten(1)[..., None, None, None]
            burn_pixels = ((pre_scale * scale_4).amax(dim=2) > 1.0).float()  # (B, 4, H, W)
            burn_ratio = torch.stack(
                [
                    burn_pixels[:, 0:2].flatten(1).mean(dim=1),
                    burn_pixels[:, 2:4].flatten(1).mean(dim=1),
                ],
                dim=1,
            )  # (B, 2)
            scale_per_pair = (
                torch.where(
                    burn_ratio > self.cfg.app.scale_burn_thresh,
                    torch.ones_like(scale),
                    scale,
                )
                .unsqueeze(2)
                .expand(-1, -1, 2)
                .flatten(1)[..., None, None, None]
            )  # (B, 4, 1, 1, 1)
            datas[0]["relighted"] = (pre_scale * scale_per_pair) ** (1 / 2.2)
        else:
            datas[0]["relighted"] = pre_scale ** (1 / 2.2)

        if _need_full:
            full_relighted = full_relighted + full_bg.pow(2.2) * dimm
            if scale_per_pair is not None:
                full_relighted = full_relighted * scale_per_pair
            full_relighted = full_relighted ** (1 / 2.2)

        # Fallback: replace zero relighted images with dimmed original
        # Use relighting's is_safe flag instead of intensity threshold
        is_zero_curr = ~has_accepted_light  # (B, n_refer)
        if is_zero_curr.any():
            n_refer = is_zero_curr.shape[1]
            # Per-pair base factor + per-channel jitter for subtle tone shift
            base = torch.empty((n_batch, n_refer), device=device).uniform_(
                *self.cfg.app.fallback_dimm_range
            )
            jitter = torch.empty((n_batch, n_refer, 3), device=device).uniform_(
                -self.cfg.app.fallback_tone_jitter, self.cfg.app.fallback_tone_jitter
            )
            # (B, n_refer, 3) → clamp to keep valid range
            rgb_factor = (base.unsqueeze(-1) + jitter).clamp(min=0.05, max=1.0)
            # Expand to (B, 4, 3, 1, 1): pair (0,1) and (2,3) share same factor
            rgb_factor = rgb_factor.unsqueeze(2).expand(-1, -1, 2, -1).flatten(1, 2)  # (B, 4, 3)
            rgb_factor = rgb_factor[:, :, :, None, None]  # (B, 4, 3, 1, 1)
            is_zero_4 = is_zero_curr.unsqueeze(2).expand(-1, -1, 2).flatten(1)  # (B, 4)
            fallback = datas[0]["image"] * rgb_factor
            datas[0]["relighted"][is_zero_4] = fallback[is_zero_4]
            if _need_full:
                full_fallback = full_bg * rgb_factor
                full_relighted[is_zero_4] = full_fallback[is_zero_4]

        if _need_full:
            full_concat = torch.cat([full_bg, full_relighted], dim=1)
            full_bgs = full_concat[:, 1::2]
            full_results = full_concat[:, 0::2]

        concat = torch.concat([datas[0]["image"], datas[0]["relighted"]], dim=1)
        bgs = concat[:, 1::2]
        results = concat[:, 0::2]

        _n_refer = datas[2]["object_mask"].shape[1]
        _kernel_sizes = np.random.randint(1, self.erosion_kernel_size_max, size=n_batch)

        masks = datas[2]["object_mask"].flatten(0, 1).unsqueeze(1)
        for ks in np.unique(_kernel_sizes):
            _bidx = np.where(_kernel_sizes == ks)[0]
            _flat_idx = np.concatenate([np.arange(b * _n_refer, (b + 1) * _n_refer) for b in _bidx])
            kernel = torch.ones((ks, ks), device=device)
            masks[_flat_idx] = erosion(masks[_flat_idx], kernel)
        masks = (
            masks.view(*datas[2]["object_mask"].shape)
            .unsqueeze(1)
            .expand(-1, 2, -1, -1, -1)
            .flatten(1, 2)
        )

        R4 = self._REPEAT4_IDX
        R4O = self._REPEAT4_ODD_IDX
        I4 = self._INTERLEAVE4_IDX

        objects = results[:, R4].flatten(0, 1)
        objects_masks = masks[:, R4].flatten(0, 1).unsqueeze(-3)

        content_bbox = (
            content_bbox.view(len(datas[0]["image"]), 1, -1, 4)
            .expand(-1, 2, -1, -1)
            .reshape(len(masks), -1, 4)[:, R4]
            .flatten(0, 1)
        )
        if _need_full:
            full_bg_content_bbox = (
                full_bg_content_bbox.view(len(datas[0]["image"]), 1, -1, 4)
                .expand(-1, 2, -1, -1)
                .reshape(len(masks), -1, 4)[:, R4]
                .flatten(0, 1)
            )

        bboxes = bboxes_from_masks(masks.flatten(0, 1)).view(len(masks), -1, 4)[:, R4].flatten(0, 1)

        # jittering
        objects, objects_masks = (
            crop_and_resize(
                torch.concat([objects, objects_masks], dim=1),
                bboxes,
                self.bbox_jitter_ratio,
            )
            .view(len(masks), -1, 4, self.height, self.width)[:, I4]
            .split([3, 1], dim=2)
        )

        obj = objects.clone()
        obj[(objects_masks < 0.5).expand_as(objects)] = torch.nan
        median_val = obj.flatten(2).nanquantile(0.75, dim=-1).clamp(min=1e-6)

        scale = torch.clamp(self.cfg.app.object_intensity_min / median_val, min=1.0)[
            :, :, None, None, None
        ]

        _bg_c = torch.tensor(self._bg_colors / 255.0, dtype=objects.dtype, device=device)[
            :, None, None, None, None
        ]
        objects = objects * scale * objects_masks + _bg_c * (1 - objects_masks)

        bboxes = (
            jitter_boxes_within(
                bboxes,
                content_bbox,
                self.insertion_bbox_jitter.trans_frac,
                self.insertion_bbox_jitter.scale_delta,
            )
            .view(len(masks), -1, 4)
            .float()
        )
        # normalize
        bboxes[..., [0, 2]] /= self.width
        bboxes[..., [1, 3]] /= self.height

        n = bgs.shape[1] // 2
        _sep_mask = torch.rand(n_batch, device=device) < self.cfg.app.bg_intensity.sep_prob
        # Always sample per-channel factors (B, n, 3, 1, 1)
        intensity_factors = (
            torch.empty((n_batch, n, 3, 1, 1), device=device)
            .uniform_(*self.cfg.app.bg_intensity.range)
            .pow(self.cfg.app.bg_intensity.power)
        )
        # For non-sep items: collapse to single channel (copy channel 0)
        _nonsep_factors = intensity_factors[:, :, 0:1].expand_as(intensity_factors)
        intensity_factors = torch.where(
            _sep_mask[:, None, None, None, None], intensity_factors, _nonsep_factors
        )
        # sep: apply same factors to both pairs; non-sep: first pair only (second pair gets 1.0)
        _full_factors = torch.cat([intensity_factors, intensity_factors], dim=1)
        _partial_factors = torch.cat([intensity_factors, torch.ones_like(intensity_factors)], dim=1)
        _final_factors = torch.where(
            _sep_mask[:, None, None, None, None], _full_factors, _partial_factors
        )
        bgs *= _final_factors
        results *= _final_factors

        bgs = bgs.clamp(0.0, 1.0)
        results = results.clamp(0.0, 1.0)

        objects = objects.clamp(0.0, 1.0)
        objects_masks = objects_masks.clamp(0.0, 1.0)
        training_pairs = {
            "bg": bgs[:, R4],
            "object": objects,
            "object_mask": objects_masks,
            "bbox": bboxes,
            "result": results[:, R4],
            "content_bbox": content_bbox.view(len(masks), -1, 4),
        }

        if _need_full:
            full_bgs *= _final_factors
            full_results *= _final_factors
            full_bgs = full_bgs.clamp(0.0, 1.0)
            full_results = full_results.clamp(0.0, 1.0)
            full_bg_ref_mask = bboxes_to_mask(
                bboxes_from_masks(full_bg_ref_mask.flatten(0, 1)),
                self.image_size,
                is_normalized=False,
            ).view(len(bgs), -1, self.height, self.width)
            training_pairs.update(
                {
                    "full_bg": full_bgs[:, R4],
                    "full_result": full_results[:, R4],
                    "full_bg_content_bbox": full_bg_content_bbox.view(len(masks), -1, 4),
                    "full_bg_crop": full_bg_crop[:, R4O],
                    "full_bg_ref_mask": full_bg_ref_mask[:, R4O],
                }
            )
        else:
            # keep keys present (None) so downstream .get()/key access stays predictable
            training_pairs.update(
                {
                    "full_bg": None,
                    "full_result": None,
                    "full_bg_content_bbox": None,
                    "full_bg_crop": None,
                    "full_bg_ref_mask": None,
                }
            )

        if self.verbose:
            return training_pairs, datas[0]["relighted"], proj_mask, light_mask, relighted_total
        else:
            return training_pairs

    def generate_shadow_templates(self, size: int) -> list[torch.Tensor]:
        masks = []
        canvas = torch.zeros((self.light_canvas_size, self.light_canvas_size), dtype=torch.bool)

        start_x = self.light_canvas_size // 2 - size // 2
        start_y = self.light_canvas_size // 2 - size // 2
        end_x = start_x + size
        end_y = start_y + size

        # Square shape
        square_mask = canvas.clone()
        square_mask[start_y:end_y, start_x:end_x] = True
        masks.append(square_mask)

        # Circle shape
        circle_mask = canvas.clone()
        y = torch.arange(size).view(-1, 1)
        x = torch.arange(size).view(1, -1)
        center = (size - 1) / 2
        radius = size / 2
        circle_mask[start_y:end_y, start_x:end_x] = (x - center) ** 2 + (
            y - center
        ) ** 2 <= radius**2
        masks.append(circle_mask)

        # Triangle shape (isosceles, apex at the top edge, base along the bottom edge of the box)
        triangle_mask = canvas.clone()
        half_width = (y + 0.5) / size * center  # allowed |x - center| at row y
        triangle_mask[start_y:end_y, start_x:end_x] = (x - center).abs() <= half_width
        masks.append(triangle_mask)

        masks = torch.stack(masks, dim=0).float()
        return masks

    @torch.no_grad()
    def generate_light_shadow_masks(
        self,
        N: int,
        n_lightviews: int,
        poses: torch.Tensor,
        is_obj_lighted: torch.Tensor,
        is_first_lightview: bool,
        lighting_mode: int,
        device: torch.device,
    ):
        self.shadow_masks = self.shadow_masks.to(device)

        canvas_center = self.light_canvas_size // 2
        half_size = self.light_mask_size // 2

        if lighting_mode != 0:
            num_max_masks = max(1, int(self.max_lights / (n_lightviews)))
            num_masks = np.random.randint(1, num_max_masks + 1)
        else:
            num_masks = 1
        if os.environ.get("MEMDIAG"):
            print(
                f"[MASK] gen_light_shadow_masks N={N} n_lightviews={n_lightviews} "
                f"mode={lighting_mode} num_max_masks={num_max_masks if lighting_mode != 0 else 1} "
                f"num_masks={num_masks} subview_batch={self.subview_batch}",
                flush=True,
            )

        for idx in torch.arange(num_masks).split(self.subview_batch):
            len_idx = len(idx)
            num_templates = self.shadow_masks.shape[0]
            sampled_idx = torch.randint(0, num_templates, (N, len_idx), device=device)

            if (lighting_mode == 0) or (lighting_mode == 1 and idx[0] == 0 and is_first_lightview):
                is_large = True
                start = torch.empty((N * len_idx, 2), device=device).uniform_(
                    getattr(self.cfg.app, "large_light_size_min_frac", 1.0), 1.0
                ) * (canvas_center - half_size)

            else:
                is_large = False
                small_light_bias = getattr(self.cfg.app, "small_light_bias", 1.0)
                max_start = canvas_center - half_size
                # power > 1 biases toward 0 → larger lights
                start = (
                    (
                        torch.empty((N * len_idx, 1), device=device)
                        .uniform_(0, 1)
                        .pow(small_light_bias)
                        * max_start
                    )
                    .long()
                    .clamp(0, max_start - 1)
                    .float()
                    .expand(-1, 2)
                )

            end = self.light_canvas_size - start
            bboxes = KG.bbox.bbox_generator(
                start[:, 0], start[:, 1], end[:, 0] - start[:, 0], end[:, 1] - start[:, 1]
            )

            curr_masks = self.shadow_masks[sampled_idx].flatten(0, 1).unsqueeze(1)

            cy = (self.light_mask_size - 1) / 2
            cx = cy

            yy, xx = torch.meshgrid(
                torch.arange(self.light_mask_size, device=device),
                torch.arange(self.light_mask_size, device=device),
                indexing="ij",
            )

            r = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            # Radial fade ends at the farthest lit pixel of each template (circle: its edge,
            # square / triangle: their corners), so the beam dims gradually towards its boundary.
            template = (
                curr_masks[
                    :,
                    0,
                    canvas_center - half_size : canvas_center + half_size,
                    canvas_center - half_size : canvas_center + half_size,
                ]
                > 0
            )
            r_end = (r[None] * template).amax(dim=(-2, -1)).clamp_min(1.0).view(len(curr_masks), 1, 1)

            start_ratio = torch.empty(len(curr_masks), device=device).uniform_(
                *self.soft_mask.start_ratio_range
            )
            power = torch.empty(len(curr_masks), device=device).uniform_(
                *self.soft_mask.power_range
            )

            r0 = start_ratio.view(len(curr_masks), 1, 1) * r_end
            p = power.view(len(curr_masks), 1, 1)
            r = r[None]

            denom = (r_end - r0).clamp_min(1e-12)

            falloff = (1.0 - ((r - r0) / denom).clamp(0.0, 1.0)) ** p
            curr_masks[
                :,
                :,
                canvas_center - half_size : canvas_center + half_size,
                canvas_center - half_size : canvas_center + half_size,
            ] *= torch.where(r > r0, falloff, torch.ones_like(falloff))[:, None]

            curr_masks = KG.transform.crop_and_resize(curr_masks, bboxes, (self.height, self.width))

            curr_masks = self.shadow_rotator(curr_masks)

            if lighting_mode == 0:
                blocks = self.apply_light_blocking(torch.ones_like(curr_masks))
            else:
                blocks = torch.ones_like(curr_masks)

            bboxes = bboxes_from_masks(curr_masks.squeeze(1) > 0)

            rnd = torch.rand((len(bboxes), 2), device=device)
            size = bboxes[:, [2, 3]] - bboxes[:, [0, 1]]
            poses = poses.clip(-1000, 1000) * (self.image_size - 1)
            dx_obj = (rnd - 0.5) * size * self.light_objcenter_pos_buff + poses.unsqueeze(
                -2
            ).expand(-1, -1, -1, len_idx, -1).flatten(0, 3)
            dx = rnd * (self.image_size - bboxes[:, [2, 3]] + bboxes[:, [0, 1]]) - bboxes[:, [0, 1]]

            ignore_objcentered = (
                is_obj_lighted[..., None, None]
                | (torch.rand_like(dx[..., 0]) < self.cfg.app.light_objcenter_ignore_prob).view(
                    *poses.shape[:-1], -1
                )
                | (
                    (
                        (dx_obj >= self.image_size - bboxes[:, [2, 3]])
                        | (dx_obj <= -bboxes[:, [0, 1]])
                    )
                    .any(dim=-1)
                    .view(*poses.shape[:-1], -1)
                )
            )
            ignore_objcentered = ignore_objcentered.flatten(-2, -1)
            use_objcentered = ((~ignore_objcentered).float().cumsum(dim=-1) == 1).view(
                dx.shape[:-1]
            )
            ignore_objcentered = ~use_objcentered

            dx = dx * ignore_objcentered[:, None] + dx_obj * use_objcentered[:, None]

            curr_masks = KG.transform.translate(curr_masks, dx, align_corners=True).squeeze(1)
            blocks = (
                KG.transform.translate(blocks, dx, align_corners=True).squeeze(1)
                if is_large
                else torch.ones_like(curr_masks)
            )

            yield (
                curr_masks.view(-1, len_idx, self.height, self.width),
                blocks.view(-1, len_idx, self.height, self.width),
                use_objcentered.view(*poses.shape[:-1], -1).any(dim=(-2, -1)),
            )

    def relighting(self, datas, device, lighting_mode=None, intensity_bounds=None):
        n_lightviews = datas[1]["depth"].shape[2]
        if lighting_mode is None:
            lighting_mode = np.random.choice(3, p=self.lighting_mode_prob)
        self._memlog(
            f"    relighting() ENTER mode={lighting_mode} n_batch={datas[1]['depth'].shape[0]} "
            f"n_lightviews={n_lightviews} depth_shape={tuple(datas[1]['depth'].shape)}"
        )

        relighted_lst = torch.zeros(
            (*datas[1]["depth"].shape[:3], 3, *datas[1]["depth"].shape[3:]), device=device
        )
        r2l_proj_lst = torch.zeros(
            (*datas[1]["depth"].shape[:3], 2, *datas[1]["depth"].shape[3:]), device=device
        )
        distance_lst = torch.zeros(datas[1]["depth"].shape, device=device)

        for idx in torch.arange(n_lightviews, device=device).split(self.relight_batch):
            relighted_lst[:, :, idx], r2l_proj_lst[:, :, idx], distance_lst[:, :, idx] = (
                self.shading(
                    datas[0],
                    {k: v[:, :, idx] for k, v in datas[1].items() if isinstance(v, torch.Tensor)},
                    datas[2]["object_mask"],
                    device,
                )
            )
        self._memlog("    relighting() after shading() loop")

        mask_lst = datas[2]["object_mask"] > 0.5
        mask_lst = bboxes_from_masks(mask_lst.flatten(0, 1)).view(*mask_lst.shape[:2], -1)
        center_lst = (mask_lst[:, :, [0, 1]] + mask_lst[:, :, [2, 3]]) // 2

        # argsort over lightviews is only consumed when we actually sort (prob-gated);
        # decide first and skip the per-(i,j) argsort entirely otherwise. pos_lst is
        # always needed (fed to generate_light_shadow_masks), so its loop stays.
        _will_sort = np.random.rand() < self.lightview_sort_prob
        pos_lst = torch.zeros((*center_lst.shape[:2], 2, n_lightviews, 2), device=device)
        if _will_sort:
            argsort_lst = torch.zeros(
                (*center_lst.shape[:2], 2, n_lightviews), device=device, dtype=torch.long
            )

        for i in range(center_lst.shape[0]):
            for j in range(center_lst.shape[1]):
                r2l_proj = r2l_proj_lst[i, j * 2].permute(2, 3, 0, 1)
                center = center_lst[i, j]

                pos = r2l_proj[center[1], center[0]]
                pos_lst[i, j] = pos[None]
                if _will_sort:
                    center_dist = (pos - 0.5).abs().sum(dim=-1)
                    argsort_lst[i, j] = torch.argsort(center_dist)[None]

        pos_lst = pos_lst.flatten(1, 2)

        if _will_sort:
            argsort_lst = argsort_lst.flatten(1, 2)
            datas[1] = {
                k: _gather_with_argsort(v, argsort_lst)
                if isinstance(v, torch.Tensor)
                else _gather_nested_list_with_argsort(v, argsort_lst)
                for k, v in datas[1].items()
            }
            pos_lst = _gather_with_argsort(pos_lst, argsort_lst)
            relighted_lst = _gather_with_argsort(relighted_lst, argsort_lst)
            r2l_proj_lst = _gather_with_argsort(r2l_proj_lst, argsort_lst)
            distance_lst = _gather_with_argsort(distance_lst, argsort_lst)
            del argsort_lst

        del center_lst

        if self.verbose:
            proj_mask_lst = torch.zeros_like(relighted_lst)
            light_mask_lst = torch.zeros_like(relighted_lst)

        shape = (datas[1]["depth"].shape[0], datas[1]["depth"].shape[1] // 2)
        overlap_mask = torch.zeros(
            (*shape, self.height, self.width), device=device, dtype=torch.bool
        )
        is_obj_lighted = torch.zeros(shape, device=device, dtype=torch.bool)
        num_lights = torch.zeros(shape, device=device)

        # Rejection diagnostics (verbose only): track how many candidates failed each filter
        if self.verbose:
            _diag = {
                k: torch.zeros(shape, device=device)
                for k in [
                    "total",
                    "zero_shading",
                    "hint",
                    "hint_max",
                    "size",
                    "obj",
                    "overlap",
                    "num_lights",
                    "accepted",
                ]
            }
            _diag_n_refer = datas[2]["object_mask"].shape[1]

        # Distance attenuation setup
        use_dist_atten = np.random.rand() < self.dist_atten.prob[lighting_mode]
        n_refer = datas[2]["object_mask"].shape[1]
        dist_atten_scale = torch.full((shape[0], n_refer), float("nan"), device=device)
        if use_dist_atten:
            _n = datas[1]["depth"].shape[0]
            if self.dist_atten.gamma_range is not None:
                dist_atten_gamma = (
                    torch.empty((_n, 2, 1), device=device)
                    .uniform_(*self.dist_atten.gamma_range)
                    .expand(-1, -1, 2)
                    .flatten(1, 2)[..., None, None]
                )  # (n_batch, 4, 1, 1)
            else:
                dist_atten_gamma = 2

        if lighting_mode == 0:
            relight_batch = 1
        else:
            relight_batch = 1  # self.relight_batch

        # Loop-invariant: obj_mask and the erosion kernel/threshold depend only on
        # constants, not on the lightview/mask indices — build them once instead of
        # rebuilding every idx / i / j iteration.
        obj_mask = bboxes_to_mask(
            mask_lst.flatten(0, 1), (self.width, self.height), is_normalized=False
        ).view(*mask_lst.shape[:2], self.height, self.width)
        mask_min_thresh = self.cfg.app.mask_min_thresh
        _erosion_iters = self.cfg.app.mask_erosion_iters
        _erosion_kernel = torch.ones(
            (self.cfg.app.mask_erosion_kernel_size, self.cfg.app.mask_erosion_kernel_size),
            device=device,
        )

        for idx in torch.arange(n_lightviews, device=device).split(relight_batch):
            relighted = relighted_lst[:, :, idx].clone()
            r2l_proj = (r2l_proj_lst[:, :, idx].flatten(0, 2).permute(0, 2, 3, 1) * 2 - 1).clamp(
                -2.0, 2.0
            )
            shape = (relighted.shape[0], relighted.shape[1] // 2, relighted.shape[2])

            # init
            relighted_lst[:, :, idx] = 0.0
            for light_shadow_masks, blocks, is_objcenter in self.generate_light_shadow_masks(
                N=math.prod(shape),
                n_lightviews=n_lightviews,
                poses=pos_lst[:, 0::2, idx],
                is_obj_lighted=is_obj_lighted,
                is_first_lightview=idx[0] == 0,
                lighting_mode=lighting_mode,
                device=device,
            ):
                n_masks = light_shadow_masks.shape[1]
                light_shadow_masks = (
                    light_shadow_masks.view(
                        shape[0], shape[1], 1, shape[2], n_masks, self.height, self.width
                    )
                    .expand(-1, -1, 2, -1, -1, -1, -1)
                    .flatten(0, 3)
                )
                blocks = (
                    blocks.view(shape[0], shape[1], 1, shape[2], n_masks, self.height, self.width)
                    .expand(-1, -1, 2, -1, -1, -1, -1)
                    .flatten(0, 3)
                )
                proj_mask = F.grid_sample(light_shadow_masks, r2l_proj).view(
                    shape[0], shape[1], 2, shape[2], -1, self.height, self.width
                )
                proj_mask_blocks = F.grid_sample(blocks, r2l_proj).view(
                    shape[0], shape[1], 2, shape[2], -1, self.height, self.width
                )
                light_shadow_masks = light_shadow_masks.view_as(proj_mask)
                blocks = blocks.view_as(proj_mask_blocks)

                color_index = torch.randint(
                    0,
                    self.max_num_colors,
                    (
                        proj_mask.shape[0],
                        proj_mask.shape[1],
                        proj_mask.shape[3],
                        proj_mask.shape[4],
                    ),
                    device=device,
                )
                colors = F.normalize(self.get_colors(device, lighting_mode)[color_index], dim=-1)
                intensities = torch.ones_like(colors[..., 0])
                lights = (colors * intensities[..., None])[..., None, None]

                for i in range(proj_mask.shape[3]):
                    result_mask = torch.zeros(
                        (shape[0], shape[1], 2, 3, self.height, self.width),
                        device=device,
                    )
                    if self.verbose:
                        light_mask = torch.zeros_like(result_mask)
                    for j in range(proj_mask.shape[4]):
                        light = lights[:, :, i, j]
                        curr_relit = (
                            relighted[:, 0::2, i] * light * proj_mask[:, :, 0, i, j].unsqueeze(-3)
                        )
                        inpainted_relit = (
                            relighted[:, 1::2, i] * light * proj_mask[:, :, 1, i, j].unsqueeze(-3)
                        )

                        curr_relit_intensity = curr_relit.amax(dim=2, keepdim=True)
                        inpainted_relit_intensity = inpainted_relit.amax(dim=2, keepdim=True)
                        q_inten = torch.maximum(
                            inpainted_relit_intensity.masked_fill(
                                (inpainted_relit_intensity == 0), float("nan")
                            )
                            .flatten(-3, -1)
                            .nanquantile(
                                np.random.uniform(*self.light_intensity_quantile_range), dim=-1
                            ),
                            (
                                curr_relit_intensity.masked_fill(
                                    (curr_relit_intensity == 0), float("nan")
                                )
                                .flatten(-3, -1)
                                .nanquantile(
                                    np.random.uniform(*self.light_intensity_quantile_range), dim=-1
                                )
                            ),
                        )
                        q_inten = q_inten.nan_to_num(1e-3)[..., None, None, None].clamp(min=1e-3)

                        if intensity_bounds is not None:
                            _ib_lo = intensity_bounds[0][:, None, None, None, None]
                            _ib_hi = intensity_bounds[1][:, None, None, None, None]
                        else:
                            _ib_lo = self.intensity_range[self.intensity_index][0]
                            _ib_hi = self.intensity_range[self.intensity_index][1]
                        inten_range = [_ib_lo / q_inten, _ib_hi / q_inten]
                        intensity = (
                            torch.rand_like(light[:, :, :1]) * (inten_range[1] - inten_range[0])
                            + inten_range[0]
                        )
                        light = light * intensity
                        curr_relit = curr_relit * intensity
                        inpainted_relit = inpainted_relit * intensity

                        curr_masks = (curr_relit > mask_min_thresh).any(dim=2)
                        inpainted_curr_masks = (inpainted_relit > mask_min_thresh).any(dim=2)

                        _cm = curr_masks.float().flatten(0, 1).unsqueeze(1)
                        for _ in range(_erosion_iters):
                            _cm = erosion(_cm, _erosion_kernel)
                        curr_masks = _cm.squeeze(1).unflatten(0, curr_masks.shape[:2]) > 0.5

                        _icm = inpainted_curr_masks.float().flatten(0, 1).unsqueeze(1)
                        for _ in range(_erosion_iters):
                            _icm = erosion(_icm, _erosion_kernel)
                        inpainted_curr_masks = (
                            _icm.squeeze(1).unflatten(0, inpainted_curr_masks.shape[:2]) > 0.5
                        )

                        # exclude no hint lights
                        is_safe = (inpainted_curr_masks * obj_mask).sum(dim=(-2, -1)) / (
                            (curr_masks * obj_mask).sum(dim=(-2, -1)) + 1e-6
                        ) > self.hint_area_thresh
                        if self.verbose:
                            _diag["total"] += 1
                            _diag["zero_shading"] += (
                                (curr_relit.amax(dim=(2, 3, 4)) == 0)
                                & (inpainted_relit.amax(dim=(2, 3, 4)) == 0)
                            ).float()
                            _diag["hint"] += (~is_safe).float()  # first filter: track directly
                            _ck = is_safe.clone()

                        # exclude strangely overly large hints
                        is_safe &= (inpainted_curr_masks).sum(dim=(-2, -1)) / (
                            (curr_masks).sum(dim=(-2, -1)) + 1e-6
                        ) < self.cfg.app.hint_area_max_thresh
                        if self.verbose:
                            _diag["hint_max"] += (_ck & ~is_safe).float()
                            _ck = is_safe.clone()

                        min_area = (
                            getattr(self.cfg.app, "min_light_area_small", 0.001)
                            if lighting_mode != 0
                            else self.cfg.app.min_light_area
                        )
                        is_safe &= (
                            torch.minimum(
                                curr_masks.sum(dim=(-2, -1)), inpainted_curr_masks.sum(dim=(-2, -1))
                            )
                            / (curr_masks.shape[-1] * curr_masks.shape[-2])
                            > min_area
                        )
                        if self.verbose:
                            _diag["size"] += (_ck & ~is_safe).float()
                            _ck = is_safe.clone()

                        is_obj_affective_light = (
                            (
                                (curr_relit.amax(dim=2) * datas[2]["object_mask"])
                                > self.cfg.app.obj_affective_light_intensity_thresh
                            ).sum(dim=(-2, -1))
                            / (datas[2]["object_mask"].sum(dim=(-2, -1)) + 1e-6)
                        ) > self.cfg.app.obj_affective_light_area_thresh
                        # (is_safe unchanged here — obj_affective only computed, not applied yet)

                        # Allow non-object lights with some probability
                        # (light must illuminate some part of the image)
                        if not (np.random.rand() < self.cfg.app.non_obj_light_prob):
                            if lighting_mode == 0:
                                _safe = is_obj_affective_light & ~is_obj_lighted
                                _all_safe = _safe.all(dim=1)
                                _safe[_all_safe] = False
                                _safe[_all_safe, 0] = True
                                is_safe &= _safe
                            else:
                                is_safe &= is_obj_affective_light | is_obj_lighted
                        if self.verbose:
                            _diag["obj"] += (_ck & ~is_safe).float()
                            _ck = is_safe.clone()

                        # Find dist_atten scale per (batch, refer) from first obj_affective light
                        if use_dist_atten and is_obj_affective_light.any():
                            needs_scale = (
                                dist_atten_scale.isnan() & is_obj_affective_light
                            )  # (n_batch, n_refer)
                            if needs_scale.any():
                                _dist = distance_lst[:, 0::2, idx[i]]  # (n_batch, n_refer, H, W)
                                _ri = curr_relit.amax(dim=2)
                                _obj = datas[2]["object_mask"]
                                _gamma = (
                                    dist_atten_gamma[:, 0::2]
                                    if isinstance(dist_atten_gamma, torch.Tensor)
                                    else dist_atten_gamma
                                )
                                _nb, _nr = _dist.shape[:2]
                                _dist_r = _dist.reshape(_nb * _nr, 1, *_dist.shape[2:])
                                _ri_r = _ri.reshape(_nb * _nr, 1, *_ri.shape[2:])
                                _obj_r = _obj.reshape(_nb * _nr, 1, *_obj.shape[2:])
                                _gamma_r = (
                                    _gamma.reshape(_nb * _nr, 1, 1, 1)
                                    if isinstance(_gamma, torch.Tensor)
                                    else _gamma
                                )
                                new_scale = self._find_dist_atten_scale(
                                    _dist_r, _ri_r, _obj_r, _gamma_r, device
                                ).view(_nb, _nr)
                                dist_atten_scale = torch.where(
                                    needs_scale, new_scale, dist_atten_scale
                                )

                        # Apply distance attenuation for is_safe checks
                        if use_dist_atten:
                            # NaN entries → large scale (no attenuation)
                            _scale = dist_atten_scale.nan_to_num(1e6)[:, :, None, None] + 1e-6
                            _dist = distance_lst[:, 0::2, idx[i]]
                            _gamma = (
                                dist_atten_gamma[:, 0::2]
                                if isinstance(dist_atten_gamma, torch.Tensor)
                                else dist_atten_gamma
                            )
                            _atten = (
                                (1.0 / (1.0 + (_dist / _scale).pow(_gamma))).clip(0, 1).unsqueeze(2)
                            )
                            curr_relit = curr_relit * _atten
                            inpainted_relit = inpainted_relit * _atten
                            # Recompute masks with attenuated values
                            curr_masks = (curr_relit > mask_min_thresh).any(dim=2)
                            _cm = curr_masks.float().flatten(0, 1).unsqueeze(1)
                            if lighting_mode == 0:
                                for _ in range(_erosion_iters):
                                    _cm = erosion(_cm, _erosion_kernel)
                            curr_masks = _cm.squeeze(1).unflatten(0, curr_masks.shape[:2]) > 0.5

                            inpainted_curr_masks = (inpainted_relit > mask_min_thresh).any(dim=2)
                            _icm = inpainted_curr_masks.float().flatten(0, 1).unsqueeze(1)
                            if lighting_mode == 0:
                                for _ in range(_erosion_iters):
                                    _icm = erosion(_icm, _erosion_kernel)
                            inpainted_curr_masks = (
                                _icm.squeeze(1).unflatten(0, inpainted_curr_masks.shape[:2]) > 0.5
                            )

                        # pass only if overlap area is small enough
                        is_safe &= (overlap_mask & inpainted_curr_masks).sum(dim=(-2, -1)) / (
                            torch.minimum(
                                inpainted_curr_masks.sum(dim=(-2, -1)),
                                overlap_mask.sum(dim=(-2, -1)),
                            )
                            + 1e-6
                        ) < self.overlap_area_thresh
                        # pass anyway with some probability
                        is_safe |= (
                            torch.rand(is_safe.shape, device=device) < self.adjust_area_thresh
                        )
                        if self.verbose:
                            _diag["overlap"] += (_ck & ~is_safe).float()
                            _ck = is_safe.clone()

                        if lighting_mode == 0:
                            is_safe &= num_lights < self.cfg.app.num_visible_lights
                        if self.verbose:
                            _diag["num_lights"] += (_ck & ~is_safe).float()
                            _diag["accepted"] += is_safe.float()

                        is_obj_lighted[:] |= is_obj_affective_light & is_safe

                        num_lights += is_safe.float()

                        overlap_mask |= inpainted_curr_masks & is_safe[..., None, None]
                        is_safe = is_safe[:, :, None, None, None, None] * light[:, :, None]

                        result_mask += (
                            proj_mask[:, :, :, i, j, None]
                            * is_safe
                            * proj_mask_blocks[:, :, :, i, j, None]
                        )
                        if self.verbose:
                            light_mask += (
                                light_shadow_masks[:, :, :, i, j, None]
                                * is_safe
                                * blocks[:, :, :, i, j, None]
                            )

                    # Apply dist_atten to result_mask for final output
                    if use_dist_atten:
                        # Expand per-refer scale to all 4 channels: (n_batch, n_refer) → (n_batch, 4)
                        _scale_4 = (
                            (dist_atten_scale.nan_to_num(1e6) + 1e-6)[:, :, None]
                            .expand(-1, -1, 2)
                            .flatten(1)
                        )  # (n_batch, 4)
                        _scale_4 = _scale_4[:, :, None, None]  # (n_batch, 4, 1, 1)
                        _dist_all = distance_lst[:, :, idx[i]]  # (n_batch, 4, H, W)
                        _gamma_all = (
                            dist_atten_gamma
                            if isinstance(dist_atten_gamma, torch.Tensor)
                            else dist_atten_gamma
                        )
                        _atten_all = (1.0 / (1.0 + (_dist_all / _scale_4).pow(_gamma_all))).clip(
                            0, 1
                        )
                        _atten_rm = _atten_all.view(
                            shape[0], shape[1], 2, self.height, self.width
                        ).unsqueeze(3)
                        result_mask = result_mask * _atten_rm

                    relighted_lst[:, :, idx[i]] += relighted[:, :, i] * result_mask.flatten(1, 2)
                    if self.verbose:
                        proj_mask_lst[:, :, idx[i]] += result_mask.flatten(1, 2)
                        light_mask_lst[:, :, idx[i]] += light_mask.flatten(1, 2)

        # Apply per-lightview intensity normalization
        if np.random.rand() < self.cfg.app.intensity_normalization_prob:
            obj_mask_hw = datas[2]["object_mask"] > 0.5  # (n_batch, n_refer, H, W)
            obj_mask_4 = (
                obj_mask_hw.unsqueeze(2).expand(-1, -1, 2, -1, -1).flatten(1, 2)
            )  # (n_batch, 4, H, W)
            q_quantile = np.random.uniform(*self.light_intensity_quantile_range)
            for lv in range(relighted_lst.shape[2]):
                lv_vals = relighted_lst[:, :, lv]  # (n_batch, 4, 3, H, W)
                lv_intensity = lv_vals.amax(dim=2)  # (n_batch, 4, H, W)
                # q_inten from curr channels (0,2 = with object), apply same to inpainted (1,3)
                obj_masked = lv_intensity.masked_fill(
                    ~obj_mask_4 | (lv_intensity == 0), float("nan")
                )
                q_inten = obj_masked.flatten(-2, -1).nanquantile(q_quantile, dim=-1)  # (n_batch, 4)
                # Fallback: use any lit pixel if object area has no light
                needs_fallback = q_inten.isnan()
                if needs_fallback.any():
                    all_masked = lv_intensity.masked_fill(lv_intensity == 0, float("nan"))
                    q_all = all_masked.flatten(-2, -1).nanquantile(q_quantile, dim=-1)
                    q_inten = torch.where(needs_fallback, q_all, q_inten)
                q_inten = q_inten.nan_to_num(0.0)
                # Use curr (0,2) q_inten for both curr and inpainted in each pair
                q_inten[:, 1] = q_inten[:, 0]
                q_inten[:, 3] = q_inten[:, 2]
                # Skip lightviews with no contribution at all
                has_light = q_inten > 1e-6
                if not has_light.any():
                    continue
                q_inten = q_inten.clamp(min=1e-3)
                if intensity_bounds is not None:
                    _ib_lo2 = intensity_bounds[0][:, None]
                    _ib_hi2 = intensity_bounds[1][:, None]
                else:
                    _ib_lo2 = self.intensity_range[self.intensity_index][0]
                    _ib_hi2 = self.intensity_range[self.intensity_index][1]
                inten_range_lo = _ib_lo2 / q_inten
                inten_range_hi = _ib_hi2 / q_inten
                # Same random value per pair
                rand_pair = torch.rand(q_inten.shape[0], 2, device=q_inten.device)
                rand_4 = rand_pair[:, [0, 0, 1, 1]]
                intensity = rand_4 * (inten_range_hi - inten_range_lo) + inten_range_lo
                # Zero out intensity for lightviews with no contribution
                intensity = torch.where(has_light, intensity, torch.zeros_like(intensity))
                # Cap intensity: exclude originally-bright pixels to avoid mistaking white objects for burn-in
                lv_max_vals = lv_vals.amax(dim=2)  # (n_batch, 4, H, W)
                lit = lv_max_vals > 0
                cap_mask = lit
                # # Original brightness expanded to 4 channels
                # orig_bright = (
                #     datas[0]["image"][:, 0::2].amax(dim=2)  # (n_batch, n_refer, H, W)
                #     .unsqueeze(2).expand(-1, -1, 2, -1, -1).flatten(1, 2)  # (n_batch, shape[1], H, W)
                #     > self.cfg.app.intensity_cap_orig_bright_thresh
                # )
                # cap_mask = lit & ~orig_bright
                q95 = (
                    lv_max_vals.masked_fill(~cap_mask, float("nan"))
                    .flatten(-2, -1)
                    .nanquantile(self.cfg.app.intensity_cap_quantile, dim=-1)
                )  # (n_batch, 4)
                q95 = q95.nan_to_num(1.0).clamp(min=1e-6)
                max_intensity = 1.0 / q95
                intensity = torch.minimum(intensity, max_intensity).clamp(min=1.0)
                relighted_lst[:, :, lv] = lv_vals * intensity[:, :, None, None, None]

        relighted_lst = relighted_lst.clamp(0.0, 1.0)

        if self.verbose:
            # Report rejection reasons for samples where relighting is zero
            total_relit = relighted_lst.amax(dim=(1, 2, 3, 4, 5))  # (n_batch,)
            failed = (total_relit < 1e-4).nonzero(as_tuple=True)[0]
            if len(failed) > 0:
                # hint: failed hint_area_thresh (light doesn't hit object in hint view)
                # hint_max: passed hint but hint area too large relative to curr
                # size: lit area too small in image
                # obj: light doesn't illuminate the object (obj_affective check)
                # overlap: too much overlap with already-lit area
                # num_lights: already reached num_visible_lights limit (mode 0 only)
                labels = [
                    "zero_shading",
                    "hint",
                    "hint_max",
                    "size",
                    "obj",
                    "overlap",
                    "num_lights",
                ]
                for b in failed.tolist():
                    # total / n_refer = actual number of lightview×mask candidates
                    total_raw = _diag["total"][b].sum().item()
                    lv_candidates = int(total_raw / _diag_n_refer)
                    acc = _diag["accepted"][b].sum().item()
                    reasons = {k: _diag[k][b].sum().item() for k in labels}
                    top = sorted(reasons.items(), key=lambda x: -x[1])
                    reason_str = ", ".join(f"{k}={int(v)}" for k, v in top if v > 0)
                    print(
                        f"[relighting] batch={b} mode={lighting_mode} "
                        f"lv_candidates={lv_candidates} (total_evals={int(total_raw)}) "
                        f"accepted={int(acc)} "
                        f"| rejections: {reason_str or 'none'}"
                    )
            return relighted_lst, proj_mask_lst, light_mask_lst, (num_lights > 0)
        else:
            return relighted_lst, (num_lights > 0)

    def apply_light_blocking(self, curr_masks):
        device = curr_masks.device

        stripe_width = torch.empty_like(curr_masks[..., 0, 0, 0]).uniform_(
            *self.light_block.stripe_range
        )
        valid = (stripe_width > 0) & (torch.rand_like(stripe_width) < self.light_block.prob)
        y, x = torch.meshgrid(
            torch.arange(self.height, device=device),
            torch.arange(self.width, device=device),
            indexing="ij",
        )

        theta = torch.rand((len(stripe_width), 1, 1), device=device) * torch.pi
        x_rot = x[None] * torch.cos(theta) + y[None] * torch.sin(theta)

        curr_masks[valid] *= ((x_rot[valid] // stripe_width[valid][..., None, None]) % 2 == 0)[
            :, None
        ]
        return curr_masks
