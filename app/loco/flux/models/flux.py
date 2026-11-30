import os
import time
from copy import deepcopy
from types import MethodType

import kornia
import lightning
import numpy as np
import torch
import torchvision
import transformers
import wandb
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    # FluxTransformer2DModel,
)
from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps
from einops import rearrange, repeat
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from utils.function import tqdm_safe
from utils.graphics import bboxes_from_masks, bboxes_to_mask

from .transformer import FluxTransformer2DModel

# from .modules.layers import JointAttnProcessor2_0_Log


def contain_invalid_grad(model: torch.nn.Module) -> bool:
    for p in model.parameters():
        if p.grad is None:
            continue
        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
            return True
    return False


def get_mask_affine(box1, box2):
    if box1 is None or box2 is None:
        affine_coeffs = np.array([1, 0, 0, 0, 1, 0])
        return torch.tensor(affine_coeffs)
    left1, top1, right1, bottom1 = box1.split(1, dim=-1)
    left2, top2, right2, bottom2 = box2.split(1, dim=-1)
    left1, top1, right1, bottom1 = (
        left1.squeeze(-1),
        top1.squeeze(-1),
        right1.squeeze(-1),
        bottom1.squeeze(-1),
    )
    left2, top2, right2, bottom2 = (
        left2.squeeze(-1),
        top2.squeeze(-1),
        right2.squeeze(-1),
        bottom2.squeeze(-1),
    )

    w1, h1 = right1 - left1, bottom1 - top1
    w2, h2 = right2 - left2, bottom2 - top2

    scale_x = w1 / w2
    scale_y = h1 / h2

    tx = left1 - left2 * scale_x
    ty = top1 - top2 * scale_y

    affine_coeffs = torch.zeros((len(box1), 6), device=box1.device)
    affine_coeffs[:, 0] = scale_x
    affine_coeffs[:, 2] = tx
    affine_coeffs[:, 4] = scale_y
    affine_coeffs[:, 5] = ty

    return affine_coeffs


def _prepare_image_ids(batch, height, width, offset_h=0, offset_w=0, resolution=1):
    image_ids = torch.zeros(batch, height, width, 3)
    image_ids[..., 1] = (
        image_ids[..., 1] + torch.linspace(0, height * resolution - 1, height)[None, :, None]
    ) + offset_h * resolution
    image_ids[..., 2] = (
        image_ids[..., 2] + torch.linspace(0, width * resolution - 1, width)[None, None, :]
    ) + offset_w * resolution
    # image_ids[..., 1] = image_ids[..., 1] + torch.arange(height)[None, :, None] + offset_h
    # image_ids[..., 2] = image_ids[..., 2] + torch.arange(width)[None, None, :] + offset_w
    image_ids = image_ids.flatten(1, 2)
    return image_ids


def warp_affine_tensor(
    input_tensor: torch.Tensor,
    mask_affines: torch.Tensor,
    output_size: tuple[int, int],
    scale_factor: float = 1 / 16,
    align_corners_grid: bool = False,
    align_corners_sample: bool = True,
    flatten_output: bool = True,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
):
    input_tensor = input_tensor.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)
    B, C, H_in, W_in = input_tensor.shape
    H_out, W_out = output_size

    # ---- prepare theta in shape (B, 2, 3) ----
    theta = mask_affines.to(dtype=torch.float32)
    theta_2x3 = theta.view(-1, 2, 3).clone()

    # ---- scale translation in pixel units ----
    # theta_2x3[..., 0, 2] is tx, theta_2x3[..., 1, 2] is ty (in pixel units of the *reference* frame)
    theta_2x3[:, [0, 1], 2] *= scale_factor

    # ---- convert pixel translations to normalized translations expected by affine_grid ----
    # affine_grid expects theta operating in normalized coordinates [-1, 1].
    # If tx,ty are in pixels (target pixel space), convert:
    if align_corners_grid:
        # pixel -> normalized factor uses (W_out-1), (H_out-1)
        tx_norm = 2.0 * theta_2x3[:, 0, 2] / max(W_out - 1, 1)
        ty_norm = 2.0 * theta_2x3[:, 1, 2] / max(H_out - 1, 1)
    else:
        # align_corners=False uses W_out, H_out scale (common practical approximation)
        tx_norm = 2.0 * theta_2x3[:, 0, 2] / W_out
        ty_norm = 2.0 * theta_2x3[:, 1, 2] / H_out

    theta_norm = theta_2x3.clone()
    theta_norm[:, 0, 2] = tx_norm + theta_2x3[:, 0, 0] - 1
    theta_norm[:, 1, 2] = ty_norm + theta_2x3[:, 1, 1] - 1

    # ---- warp ----
    grid = F.affine_grid(theta_norm, size=(B, C, H_out, W_out), align_corners=align_corners_grid)
    warped = F.grid_sample(
        input_tensor, grid, align_corners=align_corners_sample, mode=mode, padding_mode=padding_mode
    )

    warped = warped.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
    if flatten_output:
        # (B, C, H, W) -> (B, H*W, C)
        warped = warped.reshape(B, H_out * W_out, C)

    return warped


def _pack_latents(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

    return latents


def _unpack_latents(latents, height, width, vae_downsample_factor):
    batch_size, num_patches, channels = latents.shape

    # VAE applies 8x compression on images but we must also account for packing which requires
    # latent height and width to be divisible by 2.
    height = 2 * (int(height) // (vae_downsample_factor * 2))
    width = 2 * (int(width) // (vae_downsample_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)

    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

    return latents


class FluxModel(LightningModule):
    def __init__(self, cfg):
        super().__init__()

        # COMMON
        self.cfg = cfg
        self._dtype = torch.bfloat16 if self.cfg.app.use_bfloat16 else torch.float32
        self.model_id = "black-forest-labs/FLUX.1-dev"
        self.max_sequence_length = cfg.app.max_sequence_length
        self.mix_attention_double = cfg.app.mix_attention_double
        self.mix_attention_single = cfg.app.mix_attention_single
        self.image_tags = cfg.app.image_tags  # ctar, ftar, ref, cbg, fbg
        self.use_full_bg = cfg.app.use_full_bg

        self.prompt_embeds, self.pooled_prompt_embeds, self.text_ids = self.get_text_embeddings()

        # local_rank = int(os.environ.get("LOCAL_RANK", 0))
        # import torch.distributed as dist
        # is_dist = dist.is_available() and dist.is_initialized()

        # if is_dist and local_rank != 0:
        #     dist.barrier()

        self.vae = (
            AutoencoderKL.from_pretrained(self.model_id, subfolder="vae", torch_dtype=self._dtype)
            .train(False)
            .requires_grad_(False)
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)

        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            self.model_id, subfolder="scheduler"
        )
        self.test_scheduler = deepcopy(self.scheduler)

        self.model = (
            FluxTransformer2DModel.from_pretrained(self.model_id, subfolder="transformer")
            .train(True)
            .requires_grad_(False)
        )

        # if is_dist and local_rank == 0:
        #     dist.barrier()
        self.model.set_tag_embeddings(num_image_tag_embeddings=len(self.image_tags))
        modeuls_to_save = ["image_tag_embeddings"]

        self.model.cfg = self.cfg
        if self.cfg.app.mode == "cond_mask_concat":
            self.model.set_cond_mask_concat_embeddings()
            modeuls_to_save.append("x_embedder2")
        elif self.cfg.app.mode == "cond_mask_concat_split":
            self.model.set_cond_mask_concat_split_embeddings()
            modeuls_to_save.extend(["x_embedder2", "x_embedder3"])
        elif self.cfg.app.mode == "hidden_cond_mask_concat":
            self.model.set_hidden_cond_mask_concat_embeddings()
            modeuls_to_save.append("x_embedder")
        elif self.cfg.app.mode == "hidden_cond_mask_concat_split":
            self.model.set_hidden_cond_mask_concat_split_embeddings()
            modeuls_to_save.extend(["x_embedder", "x_embedder2"])

        if getattr(self.cfg.app, "norm_tuning", False):
            modeuls_to_save.extend(["norm_out", "norm1", "norm2", "norm", "norm_q", "norm_k"])

        self.model.enable_gradient_checkpointing()

        if getattr(self.cfg.app.lora, "enabled", True):
            lora_config = LoraConfig(
                r=self.cfg.app.lora.rank,
                lora_alpha=self.cfg.app.lora.rank,
                lora_dropout=self.cfg.app.lora.dropout,
                bias=self.cfg.app.lora.bias,
                init_lora_weights="gaussian",
                target_modules=self.cfg.app.lora.target_modules,
                modules_to_save=modeuls_to_save,
            )
            self.model = get_peft_model(self.model, lora_config)
        else:
            # Full fine-tuning: unfreeze all transformer parameters
            self.model.requires_grad_(True)
        self.model = self.model.to(dtype=self._dtype)

        self.num_channels_latents = self.model.config.in_channels // 4

        # TRAINING
        self.train_batch_size = cfg.app.train_batch_size
        self._loco_data_preprocessor = None
        self.relight_loss_scale = cfg.app.relight_loss_scale
        self.original_loss_scale = cfg.app.original_loss_scale

        # EVALUATION
        self.val_batch_size = cfg.app.val_batch_size
        self.collage_smoothing = cfg.app.collage_smoothing
        self.guidance_scale = cfg.app.guidance_scale

        self.num_steps = cfg.app.num_steps

        self.logger_freq = cfg.app.logger_freq
        self.log_every_t = cfg.app.log_every_t

        # self.save_attn_maps = cfg.app.save_attn_maps
        # self.attn_map_cfg = cfg.app.attn_map
        # if self.save_attn_maps:
        #     self.attn_maps = {}

        #     def hook_fn(index):
        #         def hook(module, input, output):
        #             if module.processor.attn_map is not None:
        #                 self.attn_maps[index] = module.processor.attn_map.detach().cpu()
        #                 del module.processor.attn_map

        #         return hook

        #     for i, blk in enumerate(self.model.transformer_blocks):
        #         blk.attn.processor = JointAttnProcessor2_0_Log()
        #         blk.attn.register_forward_hook(hook_fn(2 * i))
        #         if hasattr(blk, "attn2") and blk.attn2 is not None:
        #             blk.attn2.processor = JointAttnProcessor2_0_Log()
        #             blk.attn2.register_forward_hook(hook_fn(2 * i + 1))

        self.batch_example_prob = np.array(cfg.app.batch_example_prob, dtype=np.float32)

        # self._skip_step = False

    @property
    def strict_loading(self):
        return False

    def on_save_checkpoint(self, checkpoint):
        # Only save trainable parameters to reduce checkpoint size and RAM usage
        full_state_dict = checkpoint["state_dict"]
        trainable_keys = {n for n, p in self.named_parameters() if p.requires_grad}
        checkpoint["state_dict"] = {k: v for k, v in full_state_dict.items() if k in trainable_keys}

    def on_before_optimizer_step(self, optimizer):
        if contain_invalid_grad(self.model):
            # self._skip_step = True
            print("Invalid grad detected. Skipping optimizer step.")
            optimizer.zero_grad(set_to_none=True)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        # if self._skip_step:
        #     self._skip_step = False
        #     return
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        # for n, p in self.model.named_parameters():
        #     if p.requires_grad:
        #         print(f"Trainable parameter: {n}, shape={p.shape}")

        if self.cfg.app.optimizer.name == "adam_w":
            optimizer = torch.optim.AdamW(params=params, **self.cfg.app.optimizer.adam_w)
        else:
            raise ValueError(f"Unknown optimizer: {self.cfg.app.optimizer.name}")

        return optimizer

    def get_text_embeddings(self):
        @rank_zero_only
        def save_prompt_embeds(cache_path):
            tokenizer_one = transformers.CLIPTokenizer.from_pretrained(
                self.model_id, subfolder="tokenizer"
            )
            tokenizer_two = transformers.T5TokenizerFast.from_pretrained(
                self.model_id, subfolder="tokenizer_2"
            )
            text_encoder_one = (
                transformers.CLIPTextModel.from_pretrained(
                    self.model_id, subfolder="text_encoder", dtype=self._dtype
                )
                .train(False)
                .requires_grad_(False)
                .to("cuda:0")
            )
            text_encoder_two = (
                transformers.T5EncoderModel.from_pretrained(
                    self.model_id, subfolder="text_encoder_2", dtype=self._dtype
                )
                .train(False)
                .requires_grad_(False)
                .to("cuda:0")
            )

            prompt = ""
            with torch.no_grad():
                prompt = [prompt]

                text_inputs = tokenizer_one(
                    prompt,
                    padding="max_length",
                    max_length=77,
                    truncation=True,
                    return_overflowing_tokens=False,
                    return_length=False,
                    return_tensors="pt",
                )
                text_input_ids = text_inputs.input_ids
                pooled_prompt_embeds = text_encoder_one(
                    text_input_ids.to("cuda:0"), output_hidden_states=False
                )

                # Use pooled output of CLIPTextModel
                pooled_prompt_embeds = pooled_prompt_embeds.pooler_output
                pooled_prompt_embeds = pooled_prompt_embeds.to(
                    dtype=text_encoder_one.dtype, device="cuda:0"
                )

                text_inputs = tokenizer_two(
                    prompt,
                    padding="max_length",
                    max_length=self.cfg.app.max_sequence_length,
                    truncation=True,
                    return_length=False,
                    return_overflowing_tokens=False,
                    return_tensors="pt",
                )
                text_input_ids = text_inputs.input_ids
                prompt_embeds = text_encoder_two(text_input_ids.to("cuda:0"))[0]

                text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(
                    device="cuda:0", dtype=text_encoder_two.dtype
                )

            torch.save(
                (prompt_embeds.cpu(), pooled_prompt_embeds.cpu(), text_ids.cpu()), cache_path
            )

        cache_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "prompt_cache.pt")

        if not os.path.exists(cache_path):
            save_prompt_embeds(cache_path)

        while not os.path.exists(cache_path):
            time.sleep(5)
        return torch.load(cache_path, map_location=self.device)

    @torch.no_grad()
    def vae_encode(self, x):
        x = self.vae.encode(x).latent_dist.sample()
        x = (x - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return x

    @torch.no_grad()
    def vae_decode(self, x):
        x = x / self.vae.config.scaling_factor + self.vae.config.shift_factor
        x = self.vae.decode(x, return_dict=False)[0]
        return x

    @torch.no_grad()
    def get_input(self, batch, ref_dropout=0.0, crop_bg_dropout=0.0, full_bg_dropout=0.0):
        # loco dataset
        if not isinstance(batch, dict):
            processed = self._loco_data_preprocessor(batch[2], device=self.device, scenes=batch[0])
            B, N, _, H, W = processed["result"].shape

            # Sub-sample to train_batch_size *before* uploading to the GPU.
            # preprocess() returns CPU tensors holding the full (B*N) candidate set;
            # we select train_batch_size of them on the CPU and move only that subset to
            # the GPU, so the GPU footprint stays O(train_batch_size) instead of O(B*N).
            # After this, the (B, N) layout becomes (train_batch_size, 1); the building
            # code below is shape-generic and the trailing flatten(0, 1) restores the
            # original flat (train_batch_size, ...) layout.
            p = np.concatenate([self.batch_example_prob] * B)
            p = p / np.sum(p)
            idx = torch.as_tensor(
                np.random.choice(B * N, self.train_batch_size, replace=False, p=p),
                dtype=torch.long,
            )
            for k, v in list(processed.items()):
                if isinstance(v, torch.Tensor):
                    processed[k] = (
                        v.flatten(0, 1)
                        .index_select(0, idx.to(v.device))
                        .unsqueeze(1)
                        .to(self.device)
                    )
            B, N = self.train_batch_size, 1

            batch = {
                "ref": None,
                "ref_mask": None,
                "crop_bg": None,
                "crop_bg_ref_mask": None,
                "crop_bg_content_bbox": None,
                "crop_target": None,
                "full_bg": None,
                "full_bg_crop_mask": None,
                "full_bg_ref_mask": None,
                "full_bg_content_bbox": None,
                "full_target": None,
                "clean_bg": None,
                "relighted": True,
            }

            # ref
            batch["ref"] = processed["object"] * 2.0 - 1.0
            batch["ref_mask"] = processed["object_mask"].squeeze(2) * 2.0 - 1.0

            # crop bg & target
            batch["crop_bg"] = processed["bg"] * 2.0 - 1.0
            mask = bboxes_to_mask(processed["bbox"].flatten(0, 1), (H, W)).float()
            content_mask = bboxes_to_mask(
                processed["content_bbox"].view(-1, 4), (H, W), is_normalized=False
            )
            mask = torch.where(content_mask, mask, torch.full_like(mask, -1)).view(
                batch["crop_bg"].shape[0], batch["crop_bg"].shape[1], H, W
            )
            batch["crop_bg_ref_mask"] = mask
            batch["crop_bg_content_bbox"] = processed["content_bbox"]
            batch["crop_target"] = processed["result"] * 2.0 - 1.0

            # full_bg & target
            # LOCO_V0.preprocess skips the whole full_* stream when cfg.app.use_full_bg is
            # off (nothing downstream consumes it), leaving these keys None -- so only
            # build the full branch when the preprocessor actually produced it.
            if processed["full_bg"] is not None:
                batch["full_bg"] = processed["full_bg"] * 2.0 - 1.0
                full_content_mask = bboxes_to_mask(
                    processed["full_bg_content_bbox"].view(-1, 4), (H, W), is_normalized=False
                )
                full_bg_crop_mask = processed["full_bg_crop"].flatten(0, 1)
                full_bg_crop_mask = torch.where(
                    full_content_mask, full_bg_crop_mask, torch.full_like(full_bg_crop_mask, -1)
                ).view(batch["crop_bg"].shape[0], batch["crop_bg"].shape[1], H, W)

                full_bg_ref_mask = (
                    processed["full_bg_ref_mask"].flatten(0, 1).to(dtype=full_bg_crop_mask.dtype)
                )
                full_bg_ref_mask = torch.where(
                    full_content_mask, full_bg_ref_mask, torch.full_like(full_bg_ref_mask, -1)
                ).view(batch["crop_bg"].shape[0], batch["crop_bg"].shape[1], H, W)

                batch["full_bg_crop_mask"] = full_bg_crop_mask
                batch["full_bg_ref_mask"] = full_bg_ref_mask
                batch["full_bg_content_bbox"] = processed["full_bg_content_bbox"]
                batch["full_target"] = processed["full_result"] * 2.0 - 1.0

            # clean bg
            batch["clean_bg"] = torch.ones((B, N), dtype=torch.bool, device=mask.device)

            # augment bg with hole
            if self.cfg.app.tr_bbox_hole:
                m = (mask > 0.5).unsqueeze(2).float()
                batch["crop_bg"] = (
                    batch["crop_bg"] * (1 - m) + torch.full_like(batch["crop_bg"], 0) * m
                )
                if batch["full_bg"] is not None:
                    m = (batch["full_bg_ref_mask"] > 0.5).unsqueeze(2).float()
                    batch["full_bg"] = (
                        batch["full_bg"] * (1 - m) + torch.full_like(batch["full_bg"], 0) * m
                    )

            # (train_batch_size, 1, ...) -> (train_batch_size, ...)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.flatten(0, 1)

            del processed
        else:
            batch["relighted"] = False

        return self.get_input_base(
            batch,
            ref_dropout=ref_dropout,
            crop_bg_dropout=crop_bg_dropout,
            full_bg_dropout=full_bg_dropout,
        )

    def get_input_base(self, batch, ref_dropout=0.0, crop_bg_dropout=0.0, full_bg_dropout=0.0):
        """prepare input"""
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self._dtype)

        ref = batch["ref"]
        ref_mask = batch["ref_mask"]
        crop_bg = batch["crop_bg"]
        crop_bg_ref_mask = batch["crop_bg_ref_mask"]
        crop_bg_content_bbox = batch["crop_bg_content_bbox"]
        crop_target = batch["crop_target"]
        full_bg = batch["full_bg"]
        full_bg_crop_mask = batch["full_bg_crop_mask"]
        full_bg_ref_mask = batch["full_bg_ref_mask"]
        full_target = batch["full_target"]
        clean_bg = batch["clean_bg"][:, None]

        bs, c, h, w = crop_bg.shape
        device = ref.device

        # dropout
        if crop_bg_dropout > 0:
            crop_bg[torch.rand(crop_bg.shape[0], device=crop_bg.device) < crop_bg_dropout] = -1.0

        if full_bg_dropout > 0.0 and full_bg is not None:
            m = torch.rand(full_bg.shape[0], device=full_bg.device) < full_bg_dropout
            full_bg[m] = torch.where((full_bg_crop_mask < 0.9), full_bg, -1.0)[m]

        if ref_dropout > 0.0:
            ref[torch.rand(ref.shape[0]) < ref_dropout] = 0.0

        crop_noise = torch.randn(
            bs,
            16,
            int(h) // self.vae_scale_factor,
            int(w) // self.vae_scale_factor,
            device=device,
            dtype=self._dtype,
        )
        full_noise = torch.randn_like(crop_noise)

        # full_bg / full_target are None when the preprocessor skipped the full_* stream;
        # encode only the streams that exist, keeping the original order so the VAE
        # sampling RNG assignment is unchanged when all five are present.
        streams = [ref, crop_bg, full_bg, crop_target, full_target]
        kept = [i for i, v in enumerate(streams) if v is not None]
        iamges = torch.stack([streams[i] for i in kept], axis=1).flatten(0, 1)
        iamges = self.vae_encode(iamges)
        encoded = rearrange(iamges, "(b n) c h w -> b n c h w", b=len(ref)).unbind(dim=1)
        for i, v in zip(kept, encoded):
            streams[i] = v
        ref, crop_bg, full_bg, crop_target, full_target = streams

        # compute id
        affine_H, affine_W = crop_target.shape[2] // 2, crop_target.shape[3] // 2
        noisy_full_latent_ids = (
            _prepare_image_ids(bs, affine_H, affine_W, resolution=self.cfg.app.id_resolution)
            .to(device=device)
            .float()
        )

        if self.use_full_bg:
            cond_latent_image_ids = [None, None, None]  # ref, crop_bg, full_bg
            condition_image_latents = [ref, crop_bg, full_bg]
        else:
            cond_latent_image_ids = [None, None]  # ref, crop_bg
            condition_image_latents = [ref, crop_bg]

        noisy_crop_latent_ids = noisy_full_latent_ids + affine_H
        cond_latent_image_ids[0] = noisy_crop_latent_ids + affine_H
        cond_latent_image_ids[1] = noisy_crop_latent_ids
        if self.use_full_bg:
            cond_latent_image_ids[2] = noisy_full_latent_ids

        if self.cfg.app.mode in [
            "cond_mask_concat",
            "cond_mask_concat_split",
            "hidden_cond_mask_concat",
            "hidden_cond_mask_concat_split",
        ]:
            if self.use_full_bg:
                full_bg_crop_mask = F.interpolate(
                    full_bg_crop_mask[:, None],
                    size=(h // self.vae_scale_factor, w // self.vae_scale_factor),
                    mode="bilinear",
                )
            crop_bg_ref_mask = F.interpolate(
                crop_bg_ref_mask[:, None],
                size=(h // self.vae_scale_factor, w // self.vae_scale_factor),
                mode="bilinear",
            )
            ref_mask = F.interpolate(
                ref_mask[:, None],
                size=(h // self.vae_scale_factor, w // self.vae_scale_factor),
                mode="bilinear",
            )
            condition_image_latents[0] = torch.concat([condition_image_latents[0], ref_mask], dim=1)
            condition_image_latents[1] = torch.concat(
                [condition_image_latents[1], crop_bg_ref_mask], dim=1
            )
            if self.use_full_bg:
                if getattr(self.cfg.app, "use_full_bg_ref_mask", False):
                    full_bg_ref_mask = F.interpolate(
                        full_bg_ref_mask[:, None],
                        size=(h // self.vae_scale_factor, w // self.vae_scale_factor),
                        mode="bilinear",
                    )
                    condition_image_latents[2] = torch.concat(
                        [condition_image_latents[2], full_bg_ref_mask], dim=1
                    )
                else:
                    condition_image_latents[2] = torch.concat(
                        [condition_image_latents[2], full_bg_crop_mask], dim=1
                    )

        cond_latent_image_ids = torch.stack(cond_latent_image_ids, dim=1)
        condition_image_latents = torch.stack(condition_image_latents, dim=1)

        if self.cfg.app.mode in ["hidden_cond_mask_concat", "hidden_cond_mask_concat_split"]:
            cond_image_latents = condition_image_latents
        else:
            condition_image_latents = condition_image_latents.flatten(0, 1)
            cond_image_latents = _pack_latents(
                condition_image_latents, *condition_image_latents.shape
            ).unflatten(0, (bs, -1))

        cond_input = {
            "image_latents": cond_image_latents,
            "image_ids": cond_latent_image_ids,
        }
        if self.pooled_prompt_embeds.device != device:
            self.prompt_embeds = self.prompt_embeds.to(device)
            self.pooled_prompt_embeds = self.pooled_prompt_embeds.to(device)
            self.text_ids = self.text_ids.to(device)

        batch["ref"] = ref
        batch["crop_bg"] = crop_bg
        batch["full_bg"] = full_bg
        batch["crop_target"] = crop_target
        batch["full_target"] = full_target
        batch["crop_noise"] = crop_noise
        batch["full_noise"] = full_noise
        batch["clean_bg"] = clean_bg
        batch["noisy_crop_latent_ids"] = noisy_crop_latent_ids
        batch["noisy_full_latent_ids"] = noisy_full_latent_ids
        batch["cond_input"] = cond_input
        return batch

    def training_step(self, batch, batch_idx):
        batch = self.get_input(batch)
        batch_size = len(batch["ref"])
        h, w = batch["ref_mask"].shape[1:]
        device = batch["ref"].device

        timesteps = self.scheduler.timesteps[
            torch.randint(0, self.scheduler.timesteps.numel(), (batch_size,))
        ].to(device)

        # ref = batch["ref"]
        # crop_bg = batch["crop_bg"]
        # full_bg = batch["full_bg"]
        crop_target = batch["crop_target"]
        full_target = batch["full_target"]
        crop_noise = batch["crop_noise"]
        full_noise = batch["full_noise"]
        cond_input = batch["cond_input"]
        noisy_crop_latent_ids = batch["noisy_crop_latent_ids"]
        noisy_full_latent_ids = batch["noisy_full_latent_ids"]

        denoise_crop_gt = crop_noise - crop_target
        noisy_crop_latent = self.scheduler.scale_noise(crop_target, timesteps, crop_noise)

        if self.use_full_bg:
            denoise_full_gt = full_noise - full_target
            noisy_full_latent = self.scheduler.scale_noise(full_target, timesteps, full_noise)
        else:
            denoise_full_gt = None
            noisy_full_latent = None

        if self.cfg.app.mode in ["hidden_cond_mask_concat", "hidden_cond_mask_concat_split"]:
            cond_image_latents = cond_input["image_latents"]

            cond_image_latents_ref = cond_image_latents[:, 0]
            cond_image_latents_crop = cond_image_latents[:, 1]
            if self.use_full_bg:
                cond_image_latents_full = cond_image_latents[:, 2]

            if self.cfg.app.mode == "hidden_cond_mask_concat_split":
                # split: ref stream uses only (obj, obj_mask) via x_embedder2
                pass
            else:
                # original: ref stream prepends zeros to match channel dim
                cond_image_latents_ref = torch.concat(
                    [torch.zeros_like(noisy_crop_latent), cond_image_latents_ref], dim=1
                )
            cond_image_latents_crop = torch.concat(
                [noisy_crop_latent, cond_image_latents_crop], dim=1
            )
            if self.use_full_bg:
                cond_image_latents_full = torch.concat(
                    [noisy_full_latent, cond_image_latents_full], dim=1
                )

            noisy_crop_latent = _pack_latents(
                cond_image_latents_crop, *cond_image_latents_crop.shape
            )
            if self.use_full_bg:
                noisy_full_latent = _pack_latents(
                    cond_image_latents_full, *cond_image_latents_full.shape
                )
            cond_input["image_latents"] = _pack_latents(
                cond_image_latents_ref, *cond_image_latents_ref.shape
            )

        else:
            noisy_crop_latent = _pack_latents(noisy_crop_latent, *noisy_crop_latent.shape)
            if self.use_full_bg:
                noisy_full_latent = _pack_latents(noisy_full_latent, *noisy_full_latent.shape)
        joint_attention_kwargs = None

        txt_ids = self.text_ids.unsqueeze(0).expand(batch_size, -1, -1)
        # noisy_crop_latent_ids = noisy_crop_latent_ids.flatten(0, 1)
        # noisy_full_latent_ids = noisy_full_latent_ids.flatten(0, 1)

        # flatten batch & condition dim
        if self.cfg.app.mode in ["hidden_cond_mask_concat", "hidden_cond_mask_concat_split"]:
            cond_input["image_ids"] = cond_input["image_ids"][:, 0]
        else:
            cond_input["image_latents"] = cond_input["image_latents"].flatten(0, 1)
            cond_input["image_ids"] = cond_input["image_ids"].flatten(0, 1)

        denoise_crop_output, denoise_full_output = self.model(
            hidden_states_cbg=noisy_crop_latent,
            hidden_states_fbg=noisy_full_latent if self.use_full_bg else None,
            cond_input=cond_input,
            timestep=timesteps.to(dtype=self.dtype) / 1000,
            guidance=torch.full(
                [batch_size], fill_value=self.guidance_scale, device=device, dtype=self._dtype
            ),
            pooled_projections=self.pooled_prompt_embeds,
            encoder_hidden_states=self.prompt_embeds,
            txt_ids=txt_ids,
            img_ids_cbg=noisy_crop_latent_ids,
            img_ids_fbg=noisy_full_latent_ids if self.use_full_bg else None,
            image_tags=self.image_tags,
            mix_attention_double=self.mix_attention_double,
            mix_attention_single=self.mix_attention_single,
            joint_attention_kwargs=joint_attention_kwargs,
            return_dict=False,
        )

        denoise_crop_output = _unpack_latents(
            denoise_crop_output, height=h, width=w, vae_downsample_factor=self.vae_scale_factor
        )
        crop_loss = torch.nn.functional.mse_loss(
            denoise_crop_output, denoise_crop_gt, reduction="mean"
        )
        loss = crop_loss
        if self.use_full_bg:
            denoise_full_output = _unpack_latents(
                denoise_full_output, height=h, width=w, vae_downsample_factor=self.vae_scale_factor
            )
            full_loss = torch.nn.functional.mse_loss(
                denoise_full_output, denoise_full_gt, reduction="mean"
            )
            loss = loss + full_loss
        # loss = loss / config.gradient_accumulation_steps

        if batch["relighted"]:
            # re-light data
            loss = loss * self.relight_loss_scale
        else:
            loss = loss * self.original_loss_scale

        with torch.no_grad():
            m = timesteps <= 200
            _low_step_crop_loss = (denoise_crop_output - denoise_crop_gt).pow(2).mean([2, 3])
            _low_step_crop_loss = _low_step_crop_loss[m].sum() / max(1, m.sum())
            if self.use_full_bg:
                _low_step_full_loss = (denoise_full_output - denoise_full_gt).pow(2).mean([2, 3])
                _low_step_full_loss = _low_step_full_loss[m].sum() / max(1, m.sum())

        loss_dict = {
            "loss": loss.detach().item(),
            "crop_loss": crop_loss.detach().item(),
            "low_step_crop_loss": _low_step_crop_loss.item(),
            "lr": self.trainer.optimizers[0].param_groups[0]["lr"],
            "step": self.global_step,
        }
        if self.use_full_bg:
            loss_dict.update(
                {
                    "full_loss": full_loss.detach().item(),
                    "low_step_full_loss": _low_step_full_loss.item(),
                }
            )

        self.log_dict(loss_dict, prog_bar=True, logger=False, on_step=True, on_epoch=True)
        if batch_idx % self.log_every_t == 0:
            if isinstance(self.logger, TensorBoardLogger):
                for k, v in loss_dict.items():
                    self.logger.experiment.add_scalar(k, v, global_step=self.global_step)
            elif isinstance(self.logger, WandbLogger):
                self.logger.experiment.log(
                    {k: v for k, v in loss_dict.items()}, step=self.global_step
                )

        return loss

    def test_step(self, batch, batch_idx):
        self.custom_test_step(batch, batch_idx, split="test")

    def validation_step(self, batch, batch_idx):
        self.custom_test_step(batch, batch_idx, split="val")

    def on_test_epoch_end(self):
        self.custom_test_epoch_end(split="test")

    def on_validation_epoch_end(self):
        self.custom_test_epoch_end(split="val")

    @torch.no_grad()
    def denoise(self, batch):
        batch_size = len(batch["crop_noise"])
        h, w = batch["ref_mask"].shape[1:]
        device = batch["crop_noise"].device

        crop_noise = batch["crop_noise"]
        full_noise = batch["full_noise"]
        cond_input = batch["cond_input"]
        noisy_crop_latent_ids = batch["noisy_crop_latent_ids"]
        noisy_full_latent_ids = batch["noisy_full_latent_ids"]

        if self.cfg.app.mode in ["hidden_cond_mask_concat", "hidden_cond_mask_concat_split"]:
            cond_image_latents = cond_input["image_latents"]

            cond_image_latents_ref = cond_image_latents[:, 0]
            cond_image_latents_crop = cond_image_latents[:, 1]
            if self.use_full_bg:
                cond_image_latents_full = cond_image_latents[:, 2]

        txt_ids = self.text_ids.unsqueeze(0).expand(batch_size, -1, -1)
        # noisy_crop_latent_ids = noisy_crop_latent_ids.flatten(0, 1)
        # noisy_full_latent_ids = noisy_full_latent_ids.flatten(0, 1)

        # flatten batch & condition dim
        if self.cfg.app.mode in ["hidden_cond_mask_concat", "hidden_cond_mask_concat_split"]:
            cond_input["image_ids"] = cond_input["image_ids"][:, 0]
        else:
            cond_input["image_latents"] = cond_input["image_latents"].flatten(0, 1)
            cond_input["image_ids"] = cond_input["image_ids"].flatten(0, 1)

        crop_latents = _pack_latents(crop_noise, *crop_noise.shape)
        full_latents = _pack_latents(full_noise, *full_noise.shape)

        # Setup timesteps
        sigmas = np.linspace(1.0, 1 / self.num_steps, self.num_steps)
        image_seq_len = crop_latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.test_scheduler.base_image_seq_len,
            self.test_scheduler.max_image_seq_len,
            self.test_scheduler.base_shift,
            self.test_scheduler.max_shift,
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.test_scheduler, self.num_steps, self.device, sigmas=sigmas, mu=mu
        )
        timesteps = timesteps.to(device=device)

        # Denoising loop
        self.model.eval()
        with torch.autocast(enabled=True, device_type="cuda", dtype=self._dtype):
            _iter = enumerate(timesteps)
            if False:
                _iter = tqdm_safe(
                    _iter,
                    desc="Denoising",
                    total=len(timesteps),
                    colour="green",
                    force_pbar=True if self.cfg.system.show_pbar else False,
                    leave=False,
                )
            for i, t in _iter:
                timestep = t.expand(crop_latents.shape[0]).to(crop_latents.dtype)

                if self.cfg.app.mode in [
                    "hidden_cond_mask_concat",
                    "hidden_cond_mask_concat_split",
                ]:
                    _crop_latents = _unpack_latents(
                        crop_latents, height=h, width=w, vae_downsample_factor=self.vae_scale_factor
                    )
                    if self.use_full_bg:
                        _full_latents = _unpack_latents(
                            full_latents,
                            height=h,
                            width=w,
                            vae_downsample_factor=self.vae_scale_factor,
                        )
                    else:
                        _full_latents = None

                    if self.cfg.app.mode == "hidden_cond_mask_concat_split":
                        _cond_image_latents_ref = cond_image_latents_ref
                    else:
                        _cond_image_latents_ref = torch.concat(
                            [torch.zeros_like(_crop_latents), cond_image_latents_ref], dim=1
                        )
                    _cond_image_latents_crop = torch.concat(
                        [_crop_latents, cond_image_latents_crop], dim=1
                    )
                    if self.use_full_bg:
                        _cond_image_latents_full = torch.concat(
                            [_full_latents, cond_image_latents_full], dim=1
                        )

                    _crop_latents = _pack_latents(
                        _cond_image_latents_crop, *_cond_image_latents_crop.shape
                    )
                    if self.use_full_bg:
                        _full_latents = _pack_latents(
                            _cond_image_latents_full, *_cond_image_latents_full.shape
                        )
                    _cond_input = {}
                    _cond_input["image_latents"] = _pack_latents(
                        _cond_image_latents_ref, *_cond_image_latents_ref.shape
                    )
                    _cond_input["image_ids"] = cond_input["image_ids"]

                else:
                    _crop_latents = crop_latents
                    _full_latents = full_latents
                    _cond_input = cond_input

                crop_pred, full_pred = self.model(
                    hidden_states_cbg=_crop_latents,
                    hidden_states_fbg=_full_latents if self.use_full_bg else None,
                    cond_input=_cond_input,
                    timestep=timestep / 1000,
                    guidance=torch.full(
                        [batch_size],
                        fill_value=self.guidance_scale,
                        device=device,
                        dtype=self._dtype,
                    ),
                    pooled_projections=self.pooled_prompt_embeds,
                    encoder_hidden_states=self.prompt_embeds,
                    txt_ids=txt_ids,
                    img_ids_cbg=noisy_crop_latent_ids,
                    img_ids_fbg=noisy_full_latent_ids if self.use_full_bg else None,
                    image_tags=self.image_tags,
                    mix_attention_double=self.mix_attention_double,
                    mix_attention_single=self.mix_attention_single,
                    joint_attention_kwargs=None,
                    return_dict=False,
                )

                # Compute previous noisy sample
                if self.use_full_bg:
                    pred = torch.cat([crop_pred, full_pred], dim=0)
                    latents = torch.cat([crop_latents, full_latents], dim=0)
                    latents = self.test_scheduler.step(pred, t, latents, return_dict=False)[0]
                    crop_latents, full_latents = torch.chunk(latents, 2, dim=0)
                else:
                    pred = crop_pred
                    latents = crop_latents
                    crop_latents = self.test_scheduler.step(pred, t, latents, return_dict=False)[0]

        self.model.train()
        # Decode latents
        crop_latents = _unpack_latents(
            crop_latents, height=h, width=w, vae_downsample_factor=self.vae_scale_factor
        )
        if self.use_full_bg:
            full_latents = _unpack_latents(
                full_latents, height=h, width=w, vae_downsample_factor=self.vae_scale_factor
            )
        else:
            full_latents = None
        return crop_latents, full_latents

    @torch.no_grad()
    def log_images(self, batch, N=4):
        batch = self.get_input(batch, ref_dropout=0.0, crop_bg_dropout=0.0, full_bg_dropout=0.0)

        N = min(N, batch["ref"].shape[0])
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v[:N]
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, torch.Tensor):
                        batch[k][kk] = vv[:N]

        ref = batch["ref"]
        ref_mask = batch["ref_mask"]

        crop_bg = batch["crop_bg"]
        crop_bg_ref_mask = batch["crop_bg_ref_mask"]
        crop_target = batch["crop_target"]

        full_bg = batch["full_bg"]
        full_bg_crop_mask = batch["full_bg_crop_mask"]
        full_bg_ref_mask = batch["full_bg_ref_mask"]
        full_target = batch["full_target"]

        log = {}

        log["ref"] = self.vae_decode(ref).float() * 0.5 + 0.5
        log["ref_mask"] = ref_mask * 0.5 + 0.5

        log["crop_bg"] = self.vae_decode(crop_bg).float() * 0.5 + 0.5
        log["crop_ref_mask"] = crop_bg_ref_mask * 0.5 + 0.5
        log["crop_target"] = self.vae_decode(crop_target).float() * 0.5 + 0.5

        # None when the preprocessor produced no full_* stream (use_full_bg off);
        # log zero placeholders so the preview grid keeps a consistent set of panels.
        if full_bg is not None:
            log["full_bg"] = self.vae_decode(full_bg).float() * 0.5 + 0.5
            log["full_crop_mask"] = full_bg_crop_mask * 0.5 + 0.5
            log["full_ref_mask"] = full_bg_ref_mask * 0.5 + 0.5
            log["full_target"] = self.vae_decode(full_target).float() * 0.5 + 0.5
        else:
            log["full_bg"] = torch.zeros_like(log["crop_bg"])
            log["full_crop_mask"] = torch.zeros_like(log["crop_ref_mask"])
            log["full_ref_mask"] = torch.zeros_like(log["crop_ref_mask"])
            log["full_target"] = torch.zeros_like(log["crop_target"])

        log["crop_pred"], log["full_pred"] = self.denoise(batch)
        log["crop_pred"] = self.vae_decode(log["crop_pred"]).float() * 0.5 + 0.5
        if self.use_full_bg:
            log["full_pred"] = self.vae_decode(log["full_pred"]).float() * 0.5 + 0.5
        else:
            log["full_pred"] = torch.zeros_like(log["crop_pred"])

        # if self.save_attn_maps:
        #     log["prediction"], attn = self.denoise(batch)
        #     log["prediction"] = self.vae_decode(log["prediction"]).float() * 0.5 + 0.5

        #     attn_control, attn_conditioning = attn

        #     def to_colormap(attn, num_colors=256):
        #         device = attn.device
        #         x = attn[:, None, :, :]

        #         import matplotlib.cm as cm

        #         cmap = cm.get_cmap(self.attn_map_cfg.colormap, num_colors)
        #         lut = torch.tensor(cmap.colors, device=device)  # (num_colors, 3)

        #         x = (x.clamp(0.0, 1.0) * (num_colors - 1)).to(torch.long)
        #         x = rearrange(lut[x.squeeze(1)], "n h w c -> n c h w")
        #         return x

        #     def match_size(x, target):
        #         return F.interpolate(x, size=target.shape[2:], mode="nearest")

        #     def log_attn(x, key):
        #         x_min0_max1 = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-6)
        #         x_max1 = x / x.max().clamp_min(1e-6)

        #         log[f"{key}-attn-min0-max1"] = match_size(
        #             to_colormap(x_min0_max1).float() * 2.0 - 1.0, target=log[key]
        #         )
        #         log[f"{key}-attn-max1"] = match_size(
        #             to_colormap(x_max1).float() * 2.0 - 1.0, target=log[key]
        #         )

        #     log_attn(attn_control, "control")
        #     log_attn(attn_conditioning, "conditioning")

        for k, v in log.items():
            if isinstance(v, torch.Tensor):
                v = torch.clamp(v, 0.0, 1.0)
                log[k] = v.cpu()

        return log

    def custom_test_epoch_end(self, split):
        if self.trainer.strategy is not None:
            self.trainer.strategy.barrier()

        if not self.trainer.is_global_zero:
            return

        root = os.path.join(self.cfg.log.dir, "image", split, "gs-{:06}".format(self.global_step))
        files = os.listdir(root)

        grids = {}
        for f in files:
            if not f.endswith(".png"):
                continue
            # only process grid images (grid-{key}_b-{index}.png)
            if not f.startswith("grid-"):
                continue
            k, b = f.split("_")
            b = b[len("b-") : -len(".png")]

            if k not in grids:
                grids[k] = []
            grids[k].append((Image.open(os.path.join(root, f)), int(b)))

        # sort grids[k] by batch index
        for k in grids:
            grids[k] = sorted(grids[k], key=lambda x: x[1])

        if isinstance(self.logger, TensorBoardLogger):
            for k, v in grids.items():
                for img, b in v:
                    img = np.asarray(img)
                    self.logger.experiment.add_image(
                        f"{split}/{k}/{b}",
                        np.asarray(img),
                        global_step=self.global_step,
                        dataformats="HWC" if img.ndim == 3 else "HW",
                    )
        elif isinstance(self.logger, WandbLogger):
            self.logger.experiment.log(
                {f"{split}/{k}": [wandb.Image(img) for img, b in v] for k, v in grids.items()},
                step=self.global_step,
            )

    def custom_test_step(self, batch, batch_idx, split):
        global_batch_idx = batch_idx * self.trainer.world_size + self.global_rank
        dataset_indices = batch.get("dataset_index", None)

        root = os.path.join(self.cfg.log.dir, "image", split, "gs-{:06}".format(self.global_step))
        dry_run = getattr(self.cfg.app, "dry_run", False)

        # check if already processed (check last item in batch)
        # only early-return when running on a single rank; in DDP all ranks must
        # execute the same forward passes, so skipping on one rank causes NCCL hangs.
        last = len(batch["ref"]) - 1
        bi_last = (
            int(dataset_indices[last])
            if dataset_indices is not None
            else global_batch_idx * self.val_batch_size + last
        )
        check_file = os.path.join(
            root, "outer-bg-original-with-crop-pred_b-{:06}.png".format(bi_last)
        )
        already_processed = os.path.exists(check_file)

        if already_processed and self.trainer.world_size == 1:
            return

        if dry_run:
            os.makedirs(root, exist_ok=True)
            N = min(self.val_batch_size, batch["ref"].shape[0])
            for i in range(N):
                bi = (
                    int(dataset_indices[i])
                    if dataset_indices is not None
                    else global_batch_idx * self.val_batch_size + i
                )
                path = os.path.join(root, "outer-bg-original-with-crop-pred_b-{:06}.png".format(bi))
                open(path, "w").close()
            return

        images = self.log_images(batch, N=self.val_batch_size)
        save_grid = getattr(
            self.cfg.app,
            "save_grid",
            True if getattr(self.cfg.app, "phase", None) != "test" else False,
        )
        save_individual = getattr(
            self.cfg.app,
            "save_individual",
            True if getattr(self.cfg.app, "phase", None) == "test" else False,
        )
        save_collage = getattr(
            self.cfg.app,
            "save_collage",
            True if getattr(self.cfg.app, "phase", None) == "test" else False,
        )

        # save images in grid for preview
        if save_grid:
            for k, v in images.items():
                k = k.replace("_", "-")
                if v.ndim == 3:
                    v = v[:, None, :, :].expand(-1, 3, -1, -1)

                grid = torchvision.utils.make_grid(v, nrow=4)
                grid = grid.permute(1, 2, 0).float().numpy()
                grid = (grid * 255).astype(np.uint8)
                filename = "grid-{}_b-{:06}.png".format(k, global_batch_idx)
                path = os.path.join(root, filename)
                os.makedirs(os.path.split(path)[0], exist_ok=True)
                Image.fromarray(grid).save(path)

        # save individual images
        if save_individual:
            for k, v in images.items():
                k = k.replace("_", "-")
                for i in range(len(v)):
                    img = v[i]
                    if img.ndim == 3:
                        img = img.permute(1, 2, 0)
                    img = img.float().numpy()
                    img = (img * 255).astype(np.uint8)

                    bi = (
                        int(dataset_indices[i])
                        if dataset_indices is not None
                        else global_batch_idx * self.val_batch_size + i
                    )
                    filename = "{}_b-{:06}.png".format(k, bi)
                    path = os.path.join(root, filename)
                    os.makedirs(os.path.split(path)[0], exist_ok=True)
                    Image.fromarray(img).save(path)

        crop_pred = images["crop_pred"]
        full_pred = images["full_pred"]

        crop_bg_content_bbox = batch["crop_bg_content_bbox"]
        full_bg_content_bbox = batch["full_bg_content_bbox"]

        full_bg_original = batch["full_bg_original"]  # original size of full bg
        full_bg_original_crop_bbox = batch["full_bg_original_crop_bbox"]
        background = batch["background"]  # original bg
        background_full_bbox = batch["background_full_bbox"]

        # save collaged images
        if not save_collage:
            return
        for i in range(len(crop_pred)):
            bi = (
                int(dataset_indices[i])
                if dataset_indices is not None
                else global_batch_idx * self.val_batch_size + i
            )
            # full bg original
            fbo = full_bg_original[i]

            # background
            obo = background[i]

            # crop bg in full bg original
            fbo_c_bbox = full_bg_original_crop_bbox[i]

            c_pred = crop_pred[i].clone()
            c_pred_content_bbox = crop_bg_content_bbox[i].long()
            c_pred = c_pred[
                :,
                c_pred_content_bbox[1] : c_pred_content_bbox[3],
                c_pred_content_bbox[0] : c_pred_content_bbox[2],
            ]

            # Trim edge pixels to remove VAE decoder / padding boundary artifacts
            edge_trim = 1
            ch, cw = c_pred.shape[1], c_pred.shape[2]
            if ch > 2 * edge_trim and cw > 2 * edge_trim:
                c_pred = c_pred[:, edge_trim:-edge_trim, edge_trim:-edge_trim]
                # Adjust paste bbox inward proportionally
                scale_x = (fbo_c_bbox[2] - fbo_c_bbox[0]) / cw
                scale_y = (fbo_c_bbox[3] - fbo_c_bbox[1]) / ch
                trim_x = int((edge_trim * scale_x).round())
                trim_y = int((edge_trim * scale_y).round())
                fbo_c_bbox = [
                    fbo_c_bbox[0] + trim_x,
                    fbo_c_bbox[1] + trim_y,
                    fbo_c_bbox[2] - trim_x,
                    fbo_c_bbox[3] - trim_y,
                ]

            c_pred = Image.fromarray(
                (c_pred.float().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
            )
            c_pred = c_pred.resize(
                (fbo_c_bbox[2] - fbo_c_bbox[0], fbo_c_bbox[3] - fbo_c_bbox[1]), Image.LANCZOS
            )
            c_pred = torch.from_numpy(np.asarray(c_pred))

            fbo_c_pred = fbo.copy()
            fbo_c_pred[fbo_c_bbox[1] : fbo_c_bbox[3], fbo_c_bbox[0] : fbo_c_bbox[2]] = c_pred

            fbo_c_mask = np.zeros_like(fbo_c_pred[..., 0])
            fbo_c_mask[fbo_c_bbox[1] : fbo_c_bbox[3], fbo_c_bbox[0] : fbo_c_bbox[2]] = 1
            fbo_c_mask = torch.from_numpy(fbo_c_mask).float().to(self.device)
            erosion_cfg = getattr(self.collage_smoothing, "erosion", None)
            erosion_ks = erosion_cfg.kernel_size if erosion_cfg is not None else 1
            if erosion_ks > 1:
                fbo_c_mask = kornia.morphology.erosion(
                    fbo_c_mask[None, None],
                    kernel=torch.ones((erosion_ks, erosion_ks), device=self.device),
                )[0, 0]
            fbo_c_mask = kornia.morphology.dilation(
                fbo_c_mask[None, None],
                kernel=torch.ones(
                    (
                        self.collage_smoothing.dilation.kernel_size,
                        self.collage_smoothing.dilation.kernel_size,
                    ),
                    device=self.device,
                ),
            )[0, 0]
            fbo_c_mask = TF.gaussian_blur(
                fbo_c_mask[None],
                kernel_size=self.collage_smoothing.gaussian.kernel_size,
                sigma=self.collage_smoothing.gaussian.sigma,
            )[0]
            fbo_c_mask = fbo_c_mask.cpu().numpy()[..., None]

            fbo_c_pred = fbo_c_pred * fbo_c_mask + fbo * (1 - fbo_c_mask)
            fbo_c_pred = fbo_c_pred.astype(np.uint8).clip(0, 255)
            filename = "full-bg-original-with-crop-pred_b-{:06}.png".format(bi)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(fbo_c_pred).save(path)

            # crop bg in outer bg original
            obo_fo_bbox = background_full_bbox[i]

            # fbo_c_pred = (
            #     TF.resize(
            #         torch.from_numpy(fbo_c_pred).float().permute(2, 0, 1),
            #         (obo_fo_bbox[3] - obo_fo_bbox[1], obo_fo_bbox[2] - obo_fo_bbox[0]),
            #     )
            #     .permute(1, 2, 0)
            #     .numpy()
            #     .astype(np.uint8)
            #     .clip(0, 255)
            # )

            obo_c_pred = obo.copy()
            obo_c_pred[obo_fo_bbox[1] : obo_fo_bbox[3], obo_fo_bbox[0] : obo_fo_bbox[2]] = (
                fbo_c_pred
            )

            obo_c_mask = np.zeros_like(obo_c_pred[..., 0])
            obo_c_mask[obo_fo_bbox[1] : obo_fo_bbox[3], obo_fo_bbox[0] : obo_fo_bbox[2]] = 1
            obo_c_mask = torch.from_numpy(obo_c_mask).float().to(self.device)
            if erosion_ks > 1:
                obo_c_mask = kornia.morphology.erosion(
                    obo_c_mask[None, None],
                    kernel=torch.ones((erosion_ks, erosion_ks), device=self.device),
                )[0, 0]
            obo_c_mask = kornia.morphology.dilation(
                obo_c_mask[None, None],
                kernel=torch.ones(
                    (
                        self.collage_smoothing.dilation.kernel_size,
                        self.collage_smoothing.dilation.kernel_size,
                    ),
                    device=self.device,
                ),
            )[0, 0]
            obo_c_mask = TF.gaussian_blur(
                obo_c_mask[None],
                kernel_size=self.collage_smoothing.gaussian.kernel_size,
                sigma=self.collage_smoothing.gaussian.sigma,
            )[0]
            obo_c_mask = obo_c_mask.cpu().numpy()[..., None]
            obo_c_pred = obo_c_pred * obo_c_mask + obo * (1 - obo_c_mask)
            obo_c_pred = obo_c_pred.astype(np.uint8).clip(0, 255)

            filename = "outer-bg-original-with-crop-pred_b-{:06}.png".format(bi)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(obo_c_pred).save(path)

            # full bg in outer bg original
            if self.use_full_bg:
                f_pred = full_pred[i]
                f_pred_content_bbox = full_bg_content_bbox[i].long()
                f_pred = f_pred[
                    :,
                    f_pred_content_bbox[1] : f_pred_content_bbox[3],
                    f_pred_content_bbox[0] : f_pred_content_bbox[2],
                ]

                # Trim edge pixels
                fh, fw = f_pred.shape[1], f_pred.shape[2]
                obo_fo_bbox_adj = [obo_fo_bbox[0], obo_fo_bbox[1], obo_fo_bbox[2], obo_fo_bbox[3]]
                if fh > 2 * edge_trim and fw > 2 * edge_trim:
                    f_pred = f_pred[:, edge_trim:-edge_trim, edge_trim:-edge_trim]
                    f_scale_x = (obo_fo_bbox[2] - obo_fo_bbox[0]) / fw
                    f_scale_y = (obo_fo_bbox[3] - obo_fo_bbox[1]) / fh
                    f_trim_x = int((edge_trim * f_scale_x).round())
                    f_trim_y = int((edge_trim * f_scale_y).round())
                    obo_fo_bbox_adj = [
                        obo_fo_bbox[0] + f_trim_x,
                        obo_fo_bbox[1] + f_trim_y,
                        obo_fo_bbox[2] - f_trim_x,
                        obo_fo_bbox[3] - f_trim_y,
                    ]

                f_pred = Image.fromarray(
                    (f_pred.float().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
                )
                f_pred = f_pred.resize(
                    (
                        obo_fo_bbox_adj[2] - obo_fo_bbox_adj[0],
                        obo_fo_bbox_adj[3] - obo_fo_bbox_adj[1],
                    ),
                    Image.LANCZOS,
                )
                f_pred = torch.from_numpy(np.asarray(f_pred))

                obo_f_pred = obo.copy()
                obo_f_pred[
                    obo_fo_bbox_adj[1] : obo_fo_bbox_adj[3], obo_fo_bbox_adj[0] : obo_fo_bbox_adj[2]
                ] = f_pred
                obo_f_pred = obo_f_pred * obo_c_mask + obo * (1 - obo_c_mask)
                obo_f_pred = obo_f_pred.astype(np.uint8).clip(0, 255)

                filename = "outer-bg-original-with-full-pred_b-{:06}.png".format(bi)
                path = os.path.join(root, filename)
                os.makedirs(os.path.split(path)[0], exist_ok=True)
                Image.fromarray(obo_f_pred).save(path)

    def on_train_batch_start(self, batch, batch_idx):
        """[RSSDIAG] Per-step host-RAM (CPU RSS) probe to catch the OOM culprit.

        The job is killed by the container's memory cgroup (dmesg: CONSTRAINT_MEMCG)
        once CPU RSS climbs into the ~90-130GB range, not by the host's 2.2TB. This
        logs RSS + the scene ids of the *current* batch each step and flushes to a
        file, so the last line written survives the SIGKILL and points at the sample
        that spiked memory. Set RSSDIAG=0 to disable.
        """
        if os.environ.get("RSSDIAG", "1") == "0":
            return
        try:
            import psutil
        except ImportError:
            return
        rss = psutil.Process().memory_info().rss / 1e9
        prev = getattr(self, "_rss_prev", None)
        delta = rss - prev if prev is not None else 0.0
        self._rss_prev = rss
        self._rss_peak = max(getattr(self, "_rss_peak", 0.0), rss)

        scenes = batch[0] if isinstance(batch, (list, tuple)) and len(batch) else None
        n = len(scenes) if hasattr(scenes, "__len__") else "?"

        # Emit on a notable jump (>0.5G) or every 100 steps to bound log volume.
        if abs(delta) >= 0.5 or batch_idx % 100 == 0:
            line = (
                f"[RSS] rank={self.global_rank} gstep={self.global_step} "
                f"batch={batch_idx} rss={rss:7.2f}G d={delta:+6.2f}G "
                f"peak={self._rss_peak:7.2f}G n={n} scenes={scenes}"
            )
            print(line, flush=True)
            try:
                os.makedirs(self.cfg.log.dir, exist_ok=True)
                with open(
                    os.path.join(self.cfg.log.dir, f"rss_rank{self.global_rank}.log"), "a"
                ) as f:
                    f.write(line + "\n")
            except Exception:
                pass

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if batch_idx % self.logger_freq != 0:
            return

        images = self.log_images(batch, N=self.val_batch_size)

        global_batch_idx = batch_idx * self.trainer.world_size + self.global_rank

        root = os.path.join(self.cfg.log.dir, "image", "train", "gs-{:06}".format(self.global_step))
        # save images in grid for preview
        for k, v in images.items():
            k = k.replace("_", "-")
            if v.ndim == 3:
                v = v[:, None, :, :].expand(-1, 3, -1, -1)

            grid = torchvision.utils.make_grid(v, nrow=4)
            grid = grid.permute(1, 2, 0).float().numpy()
            grid = (grid * 255).astype(np.uint8)
            filename = "grid-{}_b-{:06}.png".format(k, global_batch_idx)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)

        self.trainer.strategy.barrier()
        if not self.trainer.is_global_zero:
            return

        files = os.listdir(root)

        grids = {}
        for f in files:
            if not f.endswith(".png"):
                continue
            k, b = f.split("_")
            b = b[len("b-") : -len(".png")]

            if k not in grids:
                grids[k] = []
            grids[k].append((Image.open(os.path.join(root, f)), int(b)))

        # sort grids[k] by batch index
        for k in grids:
            grids[k] = sorted(grids[k], key=lambda x: x[1])

        if isinstance(self.logger, TensorBoardLogger):
            for k, v in grids.items():
                for img, b in v:
                    img = np.asarray(img)
                    self.logger.experiment.add_image(
                        f"train/{k}/{b}",
                        np.asarray(img),
                        global_step=self.global_step,
                        dataformats="HWC" if img.ndim == 3 else "HW",
                    )
        elif isinstance(self.logger, WandbLogger):
            self.logger.experiment.log(
                {f"train/{k}": [wandb.Image(img) for img, b in v] for k, v in grids.items()},
                step=self.global_step,
            )
