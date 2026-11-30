# Copyright 2024 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import (
    FluxTransformer2DLoadersMixin,
    FromOriginalModelMixin,
    PeftAdapterMixin,
)

# from diffusers import FluxPipeline
from diffusers.models.attention import AttentionModuleMixin, FeedForward
from diffusers.models.attention_processor import (
    Attention,
    AttentionProcessor,
    FluxAttnProcessor2_0,
    FluxAttnProcessor2_0_NPU,
    FusedFluxAttnProcessor2_0,
)
from diffusers.models.embeddings import (
    CombinedTimestepGuidanceTextProjEmbeddings,
    CombinedTimestepTextProjEmbeddings,
    FluxPosEmbed,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import (
    AdaLayerNormContinuous,
    AdaLayerNormZero,
    AdaLayerNormZeroSingle,
)

# from diffusers.models.transformers.transformer_flux import FluxAttention
from diffusers.models.transformers.transformer_flux import (
    FluxAttnProcessor,
    FluxIPAdapterAttnProcessor,
)
from diffusers.utils import (
    USE_PEFT_BACKEND,
    BaseOutput,
    is_torch_version,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
)
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import maybe_allow_in_graph

from .flux_processor import FluxAttnSharedProcessor2_0

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


@dataclass
class Transformer2DModelOutput(BaseOutput):
    """
    The output of [`Transformer2DModel`].

    Args:
        sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` or `(batch size, num_vector_embeds - 1, num_latent_pixels)` if [`Transformer2DModel`] is discrete):
            The hidden states output conditioned on the `encoder_hidden_states` input. If discrete, returns probability
            distributions for the unnoised latent pixels.
    """

    sample_cbg: "torch.Tensor"  # noqa: F821
    sample_fbg: "torch.Tensor"  # noqa: F821


class FluxAttention(torch.nn.Module, AttentionModuleMixin):
    _default_processor_cls = FluxAttnProcessor
    _available_processors = [
        FluxAttnProcessor,
        FluxIPAdapterAttnProcessor,
    ]

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        added_kv_proj_dim: Optional[int] = None,
        added_proj_bias: Optional[bool] = True,
        out_bias: bool = True,
        eps: float = 1e-5,
        out_dim: int = None,
        context_pre_only: Optional[bool] = None,
        pre_only: bool = False,
        elementwise_affine: bool = True,
        processor=None,
    ):
        super().__init__()

        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.query_dim = query_dim
        self.use_bias = bias
        self.dropout = dropout
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.context_pre_only = context_pre_only
        self.pre_only = pre_only
        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.added_kv_proj_dim = added_kv_proj_dim
        self.added_proj_bias = added_proj_bias

        self.norm_q = torch.nn.RMSNorm(dim_head, eps=eps, elementwise_affine=elementwise_affine)
        self.norm_k = torch.nn.RMSNorm(dim_head, eps=eps, elementwise_affine=elementwise_affine)
        self.to_q = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_v = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)

        if not self.pre_only:
            self.to_out = torch.nn.ModuleList([])
            self.to_out.append(torch.nn.Linear(self.inner_dim, self.out_dim, bias=out_bias))
            self.to_out.append(torch.nn.Dropout(dropout))

        if added_kv_proj_dim is not None:
            self.norm_added_q = torch.nn.RMSNorm(dim_head, eps=eps)
            self.norm_added_k = torch.nn.RMSNorm(dim_head, eps=eps)
            self.add_q_proj = torch.nn.Linear(
                added_kv_proj_dim, self.inner_dim, bias=added_proj_bias
            )
            self.add_k_proj = torch.nn.Linear(
                added_kv_proj_dim, self.inner_dim, bias=added_proj_bias
            )
            self.add_v_proj = torch.nn.Linear(
                added_kv_proj_dim, self.inner_dim, bias=added_proj_bias
            )
            self.to_add_out = torch.nn.Linear(self.inner_dim, query_dim, bias=out_bias)

        if processor is None:
            processor = self._default_processor_cls()
        self.set_processor(processor)

    def forward(
        self,
        hidden_states_cbg: torch.Tensor,
        hidden_states_fbg: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb_cbg: Optional[torch.Tensor] = None,
        image_rotary_emb_fbg: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_parameters = set(inspect.signature(self.processor.__call__).parameters.keys())
        quiet_attn_parameters = {"ip_adapter_masks", "ip_hidden_states"}
        unused_kwargs = [
            k
            for k, _ in kwargs.items()
            if k not in attn_parameters and k not in quiet_attn_parameters
        ]
        if len(unused_kwargs) > 0:
            logger.warning(
                f"joint_attention_kwargs {unused_kwargs} are not expected by {self.processor.__class__.__name__} and will be ignored."
            )
        kwargs = {k: w for k, w in kwargs.items() if k in attn_parameters}
        return self.processor(
            self,
            hidden_states_cbg,
            hidden_states_fbg,
            encoder_hidden_states,
            attention_mask,
            image_rotary_emb_cbg,
            image_rotary_emb_fbg,
            **kwargs,
        )


@maybe_allow_in_graph
class FluxSingleTransformerBlock(nn.Module):
    def __init__(
        self, dim: int, num_attention_heads: int, attention_head_dim: int, mlp_ratio: float = 4.0
    ):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)

        self.norm = AdaLayerNormZeroSingle(dim)
        self.proj_mlp = nn.Linear(dim, self.mlp_hidden_dim)
        self.act_mlp = nn.GELU(approximate="tanh")
        self.proj_out = nn.Linear(dim + self.mlp_hidden_dim, dim)

        processor = FluxAttnSharedProcessor2_0()

        self.attn = FluxAttention(
            query_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=True,
            processor=processor,
            eps=1e-6,
            pre_only=True,
        )

    def forward(
        self,
        hidden_states_cbg: torch.FloatTensor,
        hidden_states_fbg: torch.FloatTensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.FloatTensor,
        image_rotary_emb_cbg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        image_rotary_emb_fbg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mix_attention: bool = True,
        cond_temb=None,
        cond_image_rotary_emb=None,
        cond_latents=None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ):
        text_seq_len = encoder_hidden_states.shape[1]
        hidden_states_cbg = torch.cat([encoder_hidden_states, hidden_states_cbg], dim=1)

        residual_cbg = hidden_states_cbg
        norm_hidden_states_cbg, gate_cbg = self.norm(hidden_states_cbg, emb=temb)
        mlp_hidden_states_cbg = self.act_mlp(self.proj_mlp(norm_hidden_states_cbg))
        if hidden_states_fbg is not None:
            residual_fbg = hidden_states_fbg
            norm_hidden_states_fbg, gate_fbg = self.norm(hidden_states_fbg, emb=temb)
            mlp_hidden_states_fbg = self.act_mlp(self.proj_mlp(norm_hidden_states_fbg))
        else:
            norm_hidden_states_fbg = None

        residual_cond = cond_latents
        norm_cond_latents, cond_gate = self.norm(cond_latents, emb=cond_temb)
        mlp_cond_hidden_states = self.act_mlp(self.proj_mlp(norm_cond_latents))

        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states_cbg=norm_hidden_states_cbg,
            hidden_states_fbg=norm_hidden_states_fbg,
            image_rotary_emb_cbg=image_rotary_emb_cbg,
            image_rotary_emb_fbg=image_rotary_emb_fbg,
            mix_attention=mix_attention,
            cond_latents=norm_cond_latents,
            cond_image_rotary_emb=cond_image_rotary_emb,
            **joint_attention_kwargs,
        )

        attn_output_cbg, attn_output_fbg, cond_attn_output = attn_output

        hidden_states_cbg = torch.cat([attn_output_cbg, mlp_hidden_states_cbg], dim=2)
        gate_cbg = gate_cbg.unsqueeze(1)
        hidden_states_cbg = gate_cbg * self.proj_out(hidden_states_cbg)
        hidden_states_cbg = residual_cbg + hidden_states_cbg

        if hidden_states_fbg is not None:
            hidden_states_fbg = torch.cat([attn_output_fbg, mlp_hidden_states_fbg], dim=2)
            gate_fbg = gate_fbg.unsqueeze(1)
            hidden_states_fbg = gate_fbg * self.proj_out(hidden_states_fbg)
            hidden_states_fbg = residual_fbg + hidden_states_fbg

        cond_latents = torch.cat([cond_attn_output, mlp_cond_hidden_states], dim=2)
        cond_gate = cond_gate.unsqueeze(1)
        cond_latents = cond_gate * self.proj_out(cond_latents)
        cond_latents = residual_cond + cond_latents

        if hidden_states_cbg.dtype == torch.float16:
            hidden_states_cbg = hidden_states_cbg.clip(-65504, 65504)
        if hidden_states_fbg is not None and hidden_states_fbg.dtype == torch.float16:
            hidden_states_fbg = hidden_states_fbg.clip(-65504, 65504)

        encoder_hidden_states, hidden_states_cbg = (
            hidden_states_cbg[:, :text_seq_len],
            hidden_states_cbg[:, text_seq_len:],
        )
        return encoder_hidden_states, hidden_states_cbg, hidden_states_fbg, cond_latents


@maybe_allow_in_graph
class FluxTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
    ):
        super().__init__()

        self.norm1 = AdaLayerNormZero(dim)
        self.norm1_context = AdaLayerNormZero(dim)

        self.attn = FluxAttention(
            query_dim=dim,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            processor=FluxAttnSharedProcessor2_0(),
            eps=eps,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

    def forward(
        self,
        hidden_states_cbg: torch.Tensor,
        hidden_states_fbg: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb_cbg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        image_rotary_emb_fbg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mix_attention: bool = True,
        cond_temb=None,
        cond_image_rotary_emb=None,
        cond_latents=None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ):
        norm_hidden_states_cbg, gate_msa_cbg, shift_mlp_cbg, scale_mlp_cbg, gate_mlp_cbg = (
            self.norm1(hidden_states_cbg, emb=temb)
        )
        if hidden_states_fbg is not None:
            norm_hidden_states_fbg, gate_msa_fbg, shift_mlp_fbg, scale_mlp_fbg, gate_mlp_fbg = (
                self.norm1(hidden_states_fbg, emb=temb)
            )
        else:
            norm_hidden_states_fbg = None

        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
            self.norm1_context(encoder_hidden_states, emb=temb)
        )
        joint_attention_kwargs = joint_attention_kwargs or {}

        norm_cond_latents, cond_gate_msa, cond_shift_mlp, cond_scale_mlp, cond_gate_mlp = (
            self.norm1(cond_latents, emb=cond_temb)
        )

        # Attention.
        attention_outputs = self.attn(
            hidden_states_cbg=norm_hidden_states_cbg,
            hidden_states_fbg=norm_hidden_states_fbg,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb_cbg=image_rotary_emb_cbg,
            image_rotary_emb_fbg=image_rotary_emb_fbg,
            mix_attention=mix_attention,
            cond_latents=norm_cond_latents,
            cond_image_rotary_emb=cond_image_rotary_emb,
            **joint_attention_kwargs,
        )

        attn_output_cbg, attn_output_fbg, context_attn_output, cond_attn_output = attention_outputs

        # Process attention outputs for the `hidden_states`.
        attn_output_cbg = gate_msa_cbg.unsqueeze(1) * attn_output_cbg
        hidden_states_cbg = hidden_states_cbg + attn_output_cbg

        norm_hidden_states_cbg = self.norm2(hidden_states_cbg)
        norm_hidden_states_cbg = (
            norm_hidden_states_cbg * (1 + scale_mlp_cbg[:, None]) + shift_mlp_cbg[:, None]
        )

        ff_output_cbg = self.ff(norm_hidden_states_cbg)
        ff_output_cbg = gate_mlp_cbg.unsqueeze(1) * ff_output_cbg

        hidden_states_cbg = hidden_states_cbg + ff_output_cbg

        if hidden_states_fbg is not None:
            attn_output_fbg = gate_msa_fbg.unsqueeze(1) * attn_output_fbg
            hidden_states_fbg = hidden_states_fbg + attn_output_fbg

            norm_hidden_states_fbg = self.norm2(hidden_states_fbg)
            norm_hidden_states_fbg = (
                norm_hidden_states_fbg * (1 + scale_mlp_fbg[:, None]) + shift_mlp_fbg[:, None]
            )

            ff_output_fbg = self.ff(norm_hidden_states_fbg)
            ff_output_fbg = gate_mlp_fbg.unsqueeze(1) * ff_output_fbg

            hidden_states_fbg = hidden_states_fbg + ff_output_fbg

        cond_attn_output = cond_gate_msa.unsqueeze(1) * cond_attn_output
        cond_latents = cond_latents + cond_attn_output

        norm_cond_latents = self.norm2(cond_latents)
        norm_cond_latents = (
            norm_cond_latents * (1 + cond_scale_mlp[:, None]) + cond_shift_mlp[:, None]
        )

        cond_ff_output = self.ff(norm_cond_latents)
        cond_ff_output = cond_gate_mlp.unsqueeze(1) * cond_ff_output

        cond_latents = cond_latents + cond_ff_output

        # Process attention outputs for the `encoder_hidden_states`.
        context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output

        norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = (
            norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        )

        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states_cbg, hidden_states_fbg, cond_latents


class FluxTransformer2DModel(
    ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, FluxTransformer2DLoadersMixin
):
    _supports_gradient_checkpointing = True
    _no_split_modules = ["FluxTransformerBlock", "FluxSingleTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    _repeated_blocks = ["FluxTransformerBlock", "FluxSingleTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: Optional[int] = None,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        pooled_projection_dim: int = 768,
        guidance_embeds: bool = False,
        axes_dims_rope: Tuple[int] = (16, 56, 56),
    ):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pos_embed = FluxPosEmbed(theta=10000, axes_dim=axes_dims_rope)

        text_time_guidance_cls = (
            CombinedTimestepGuidanceTextProjEmbeddings
            if guidance_embeds
            else CombinedTimestepTextProjEmbeddings
        )
        self.time_text_embed = text_time_guidance_cls(
            embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim
        )

        self.context_embedder = nn.Linear(joint_attention_dim, self.inner_dim)
        self.x_embedder = nn.Linear(in_channels, self.inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_layers)
            ]
        )

        self.single_transformer_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = nn.Linear(
            self.inner_dim, patch_size * patch_size * self.out_channels, bias=True
        )

        self.gradient_checkpointing = False

    def set_tag_embeddings(self, num_image_tag_embeddings=0):
        if num_image_tag_embeddings > 0:
            self.config.num_image_tag_embeddings = num_image_tag_embeddings
            self.image_tag_embeddings = zero_module(
                nn.Embedding(self.config.num_image_tag_embeddings, self.inner_dim)
            )

    def set_cond_mask_concat_embeddings(self):
        # noise -> x embedder / bg + mask -> x_embedder2 / obj + seg mask -> x_embedder2
        x_embedder2 = nn.Linear(self.x_embedder.in_features + 4, self.x_embedder.out_features)
        x_embedder2.weight.data[:, : self.x_embedder.in_features] = self.x_embedder.weight.data
        x_embedder2.bias.data = self.x_embedder.bias.data
        self.x_embedder2 = x_embedder2

    def set_cond_mask_concat_split_embeddings(self):
        # bg + mask -> x_embedder2 / obj + obj_mask -> x_embedder3
        x_embedder2 = nn.Linear(self.x_embedder.in_features + 4, self.x_embedder.out_features)
        x_embedder2.weight.data[:, : self.x_embedder.in_features] = self.x_embedder.weight.data
        x_embedder2.bias.data = self.x_embedder.bias.data
        self.x_embedder2 = x_embedder2
        x_embedder3 = nn.Linear(self.x_embedder.in_features + 4, self.x_embedder.out_features)
        x_embedder3.weight.data = x_embedder2.weight.data.clone()
        x_embedder3.bias.data = x_embedder2.bias.data.clone()
        self.x_embedder3 = x_embedder3

    def set_hidden_cond_mask_concat_embeddings(self):
        # noise + bg + mask -> x_embeder / zero + object + object seg mask -> x_embedder
        x_embedder2 = nn.Linear(self.x_embedder.in_features + 68, self.x_embedder.out_features)
        x_embedder2.weight.data[:, : self.x_embedder.in_features] = self.x_embedder.weight.data
        x_embedder2.bias.data = self.x_embedder.bias.data
        self.x_embedder = x_embedder2

    def set_hidden_cond_mask_concat_split_embeddings(self):
        # noise + bg + mask -> x_embedder / object + object seg mask -> x_embedder2
        extra_channels = self.config.in_channels + 4  # 68 = (16 VAE + 1 mask) * 4 pack
        # x_embedder: for crop/full streams (noise + bg + mask)
        x_embedder_new = nn.Linear(self.x_embedder.in_features + extra_channels, self.x_embedder.out_features)
        x_embedder_new.weight.data[:, : self.x_embedder.in_features] = self.x_embedder.weight.data
        x_embedder_new.bias.data = self.x_embedder.bias.data
        self.x_embedder = x_embedder_new
        # x_embedder2: for ref stream (obj + obj_mask only, no zeros)
        x_embedder2 = nn.Linear(extra_channels, self.x_embedder.out_features)
        x_embedder2.weight.data = self.x_embedder.weight.data[:, -extra_channels:]
        x_embedder2.bias.data = self.x_embedder.bias.data.clone()
        self.x_embedder2 = x_embedder2

    def forward(
        self,
        hidden_states_cbg: torch.Tensor,
        hidden_states_fbg: torch.Tensor = None,
        encoder_hidden_states: torch.Tensor = None,
        cond_input: dict = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids_cbg: torch.Tensor = None,
        img_ids_fbg: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        image_tags=None,
        mix_attention_double=True,
        mix_attention_single=True,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:
        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if (
                joint_attention_kwargs is not None
                and joint_attention_kwargs.get("scale", None) is not None
            ):
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )
        batch_size = len(hidden_states_cbg)
        num_conds = len(cond_input["image_latents"]) // batch_size

        hidden_states_cbg = self.x_embedder(hidden_states_cbg)
        if hidden_states_fbg is not None:
            hidden_states_fbg = self.x_embedder(hidden_states_fbg)

        cond_image_latents = cond_input["image_latents"]
        cond_image_ids = cond_input["image_ids"]
        if self.cfg.app.mode == "cond_mask_concat_split":
            # ref(obj) -> x_embedder3, bg -> x_embedder2
            cond_image_latents_unflat = cond_image_latents.unflatten(0, (batch_size, num_conds))
            ref_latents = self.x_embedder3(cond_image_latents_unflat[:, :1])
            bg_latents = self.x_embedder2(cond_image_latents_unflat[:, 1:])
            cond_latents = torch.cat([ref_latents, bg_latents], dim=1).flatten(0, 1)
        elif self.cfg.app.mode in ["cond_mask_concat", "hidden_cond_mask_concat_split"]:
            cond_latents = self.x_embedder2(cond_image_latents)
        else:
            cond_latents = self.x_embedder(cond_image_latents)

        image_tag_embeddings = self.image_tag_embeddings(
            torch.Tensor(
                image_tags,
            ).to(device=hidden_states_cbg.device, dtype=torch.int64)
        )
        image_tag_embeddings = image_tag_embeddings.unsqueeze(1).repeat(1, batch_size, 1)
        hidden_states_cbg = hidden_states_cbg + image_tag_embeddings[0].unsqueeze(1)
        if hidden_states_fbg is not None:
            hidden_states_fbg = hidden_states_fbg + image_tag_embeddings[1].unsqueeze(1)
        cond_latents = cond_latents + image_tag_embeddings[2 : 2 + num_conds].permute(
            1, 0, 2
        ).flatten(0, 1).unsqueeze(1)

        timestep = timestep.to(hidden_states_cbg.dtype) * 1000
        guidance = guidance.to(hidden_states_cbg.dtype) * 1000

        temb = self.time_text_embed(timestep, guidance, pooled_projections)
        cond_time = 0
        cond_temb = self.time_text_embed(
            torch.full_like(timestep, cond_time), guidance, pooled_projections
        ).repeat_interleave(num_conds, dim=0)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        ids_cbg = torch.cat((txt_ids, img_ids_cbg), dim=1).flatten(0, 1)
        image_rotary_emb_cbg = self.pos_embed(ids_cbg)
        image_rotary_emb_cbg = (
            image_rotary_emb_cbg[0].unflatten(0, (batch_size, -1)),
            image_rotary_emb_cbg[1].unflatten(0, (batch_size, -1)),
        )
        if hidden_states_fbg is not None:
            ids_fbg = torch.cat((txt_ids, img_ids_fbg), dim=1).flatten(0, 1)
            image_rotary_emb_fbg = self.pos_embed(ids_fbg)
            image_rotary_emb_fbg = (
                image_rotary_emb_fbg[0].unflatten(0, (batch_size, -1)),
                image_rotary_emb_fbg[1].unflatten(0, (batch_size, -1)),
            )
        else:
            image_rotary_emb_fbg = None

        cond_rotary_emb = []
        for image_ids in cond_image_ids:
            cond_rotary_emb.append(self.pos_embed(image_ids))
        cond_rotary_emb = (
            torch.stack([_[0] for _ in cond_rotary_emb]),
            torch.stack([_[1] for _ in cond_rotary_emb]),
        )

        for index_block, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                block_output = self._gradient_checkpointing_func(
                    block,
                    hidden_states_cbg,
                    hidden_states_fbg,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb_cbg,
                    image_rotary_emb_fbg,
                    mix_attention_double,
                    cond_temb,
                    cond_rotary_emb,
                    cond_latents,
                    joint_attention_kwargs,
                )
            else:
                block_output = block(
                    hidden_states_cbg=hidden_states_cbg,
                    hidden_states_fbg=hidden_states_fbg,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb_cbg=image_rotary_emb_cbg,
                    image_rotary_emb_fbg=image_rotary_emb_fbg,
                    mix_attention=mix_attention_double,
                    cond_temb=cond_temb,
                    cond_image_rotary_emb=cond_rotary_emb,
                    cond_latents=cond_latents,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            encoder_hidden_states, hidden_states_cbg, hidden_states_fbg, cond_latents = block_output

        for index_block, block in enumerate(self.single_transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                block_output = self._gradient_checkpointing_func(
                    block,
                    hidden_states_cbg,
                    hidden_states_fbg,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb_cbg,
                    image_rotary_emb_fbg,
                    mix_attention_single,
                    cond_temb,
                    cond_rotary_emb,
                    cond_latents,
                    joint_attention_kwargs,
                )

            else:
                block_output = block(
                    hidden_states_cbg=hidden_states_cbg,
                    hidden_states_fbg=hidden_states_fbg,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb_cbg=image_rotary_emb_cbg,
                    image_rotary_emb_fbg=image_rotary_emb_fbg,
                    mix_attention=mix_attention_single,
                    cond_temb=cond_temb,
                    cond_image_rotary_emb=cond_rotary_emb,
                    cond_latents=cond_latents,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            encoder_hidden_states, hidden_states_cbg, hidden_states_fbg, cond_latents = block_output

        hidden_states_cbg = self.norm_out(hidden_states_cbg, temb)
        output_cbg = self.proj_out(hidden_states_cbg)
        if hidden_states_fbg is not None:
            hidden_states_fbg = self.norm_out(hidden_states_fbg, temb)
            output_fbg = self.proj_out(hidden_states_fbg)
        else:
            output_fbg = None

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output_cbg, output_fbg)

        return Transformer2DModelOutput(sample_cbg=output_cbg, sample_fbg=output_fbg)
