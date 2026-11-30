import inspect
import math
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from diffusers.image_processor import IPAdapterMaskProcessor
from diffusers.models.attention import Attention
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import (
    CombinedTimestepGuidanceTextProjEmbeddings,
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
    # apply_rotary_emb,
)
from diffusers.models.transformers.transformer_flux import FluxAttention, _get_qkv_projections
from diffusers.utils import deprecate, logging
from diffusers.utils.import_utils import is_torch_npu_available, is_xformers_available
from diffusers.utils.torch_utils import is_torch_version, maybe_allow_in_graph
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
    sequence_dim: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_real:
        cos, sin = freqs_cis  # [S, D]
        if cos.ndim == 2:
            cos = cos[None]
        if sin.ndim == 2:
            sin = sin[None]

        if sequence_dim == 2:
            cos = cos[None, :, :, :]
            sin = sin[None, :, :, :]
        elif sequence_dim == 1:
            cos = cos[:, :, None, :]
            sin = sin[:, :, None, :]
        else:
            raise ValueError(f"`sequence_dim={sequence_dim}` but should be 1 or 2.")

        cos, sin = cos.to(x.device), sin.to(x.device)

        if use_real_unbind_dim == -1:
            # Used for flux, cogvideox, hunyuan-dit
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)  # [B, H, S, D//2]
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            # Used for Stable Audio, OmniGen, CogView4 and Cosmos
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)  # [B, H, S, D//2]
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.")

        out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)

        return out
    else:
        # used for lumina
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)

        return x_out.type_as(x)


class FluxAttnSharedProcessor2_0:
    _attention_backend = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                f"{self.__class__.__name__} requires PyTorch 2.0. Please upgrade your pytorch version."
            )

    def __call__(
        self,
        attn: FluxAttention,
        hidden_states_cbg: torch.FloatTensor,
        hidden_states_fbg: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb_cbg: Optional[torch.Tensor] = None,
        image_rotary_emb_fbg: Optional[torch.Tensor] = None,
        mix_attention: bool = True,
        cond_latents=None,
        cond_image_rotary_emb=None,
    ) -> torch.FloatTensor:
        batch_size = len(hidden_states_cbg)

        query_cbg, key_cbg, value_cbg, encoder_query, encoder_key, encoder_value = (
            _get_qkv_projections(attn, hidden_states_cbg, encoder_hidden_states)
        )

        query_cbg = query_cbg.unflatten(-1, (attn.heads, -1))
        key_cbg = key_cbg.unflatten(-1, (attn.heads, -1))
        value_cbg = value_cbg.unflatten(-1, (attn.heads, -1))

        query_cbg = attn.norm_q(query_cbg)
        key_cbg = attn.norm_k(key_cbg)

        if hidden_states_fbg is not None:
            query_fbg, key_fbg, value_fbg, _, _, _ = _get_qkv_projections(
                attn, hidden_states_fbg, None
            )

            query_fbg = query_fbg.unflatten(-1, (attn.heads, -1))
            key_fbg = key_fbg.unflatten(-1, (attn.heads, -1))
            value_fbg = value_fbg.unflatten(-1, (attn.heads, -1))

            query_fbg = attn.norm_q(query_fbg)
            key_fbg = attn.norm_k(key_fbg)

        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query_cbg = torch.cat([encoder_query, query_cbg], dim=1)
            key_cbg = torch.cat([encoder_key, key_cbg], dim=1)
            value_cbg = torch.cat([encoder_value, value_cbg], dim=1)

        if image_rotary_emb_cbg is not None:
            query_cbg = apply_rotary_emb(query_cbg, image_rotary_emb_cbg, sequence_dim=1)
            key_cbg = apply_rotary_emb(key_cbg, image_rotary_emb_cbg, sequence_dim=1)

            if hidden_states_fbg is not None:
                fbg_dim = query_fbg.shape[1]
                query_fbg = apply_rotary_emb(
                    query_fbg,
                    (image_rotary_emb_fbg[0][:, -fbg_dim:], image_rotary_emb_fbg[1][:, -fbg_dim:]),
                    sequence_dim=1,
                )
                key_fbg = apply_rotary_emb(
                    key_fbg,
                    (image_rotary_emb_fbg[0][:, -fbg_dim:], image_rotary_emb_fbg[1][:, -fbg_dim:]),
                    sequence_dim=1,
                )

        if hidden_states_fbg is not None:
            query = torch.cat([query_cbg, query_fbg], dim=1)
            key = torch.cat([key_cbg, key_fbg], dim=1)
            value = torch.cat([value_cbg, value_fbg], dim=1)
        else:
            query = query_cbg
            key = key_cbg
            value = value_cbg

        # update condition
        num_conds = len(cond_latents) // batch_size
        cond_query, cond_key, cond_value, _, _, _ = _get_qkv_projections(attn, cond_latents, None)
        cond_query = cond_query.unflatten(-1, (attn.heads, -1))
        cond_key = cond_key.unflatten(-1, (attn.heads, -1))
        cond_value = cond_value.unflatten(-1, (attn.heads, -1))
        cond_query = attn.norm_q(cond_query)
        cond_key = attn.norm_k(cond_key)
        cond_query = apply_rotary_emb(cond_query, cond_image_rotary_emb, sequence_dim=1)
        cond_key = apply_rotary_emb(cond_key, cond_image_rotary_emb, sequence_dim=1)

        cond_query = cond_query.view(batch_size, num_conds, *cond_query.shape[1:])
        cond_key = cond_key.view(batch_size, num_conds, *cond_key.shape[1:])
        cond_value = cond_value.view(batch_size, num_conds, *cond_value.shape[1:])

        # cond_query = torch.cat(cond_query.chunk(num_conds, dim=1), dim=2).squeeze(1)
        # cond_key = torch.cat(cond_key.chunk(num_conds, dim=1), dim=2).squeeze(1)
        # cond_value = torch.cat(cond_value.chunk(num_conds, dim=1), dim=2).squeeze(1)
        cond_query = cond_query.flatten(1, 2)
        cond_key = cond_key.flatten(1, 2)
        cond_value = cond_value.flatten(1, 2)

        if mix_attention:
            key = torch.cat([key, cond_key], dim=1)
            value = torch.cat([value, cond_value], dim=1)
            query = torch.cat([query, cond_query], dim=1)

        hidden_states = dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, backend=self._attention_backend
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            enc_en = encoder_hidden_states.shape[1]
            cbg_en = enc_en + hidden_states_cbg.shape[1]
            if hidden_states_fbg is not None:
                fbg_en = cbg_en + hidden_states_fbg.shape[1]

                encoder_hidden_states, hidden_states_cbg, hidden_states_fbg, cond_latents = (
                    hidden_states[:, :enc_en],
                    hidden_states[:, enc_en:cbg_en],
                    hidden_states[:, cbg_en:fbg_en],
                    hidden_states[:, fbg_en:],
                )
            else:
                encoder_hidden_states, hidden_states_cbg, cond_latents = (
                    hidden_states[:, :enc_en],
                    hidden_states[:, enc_en:cbg_en],
                    hidden_states[:, cbg_en:],
                )

            # linear proj
            hidden_states_cbg = attn.to_out[0](hidden_states_cbg)
            # dropout
            hidden_states_cbg = attn.to_out[1](hidden_states_cbg)

            if hidden_states_fbg is not None:
                hidden_states_fbg = attn.to_out[0](hidden_states_fbg)
                hidden_states_fbg = attn.to_out[1](hidden_states_fbg)

            cond_latents = cond_latents.reshape(batch_size * num_conds, -1, cond_latents.shape[2])
            cond_latents = attn.to_out[0](cond_latents)
            cond_latents = attn.to_out[1](cond_latents)

            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            return hidden_states_cbg, hidden_states_fbg, encoder_hidden_states, cond_latents
        else:
            cbg_en = hidden_states_cbg.shape[1]
            if hidden_states_fbg is not None:
                fbg_en = cbg_en + hidden_states_fbg.shape[1]

                hidden_states_cbg, hidden_states_fbg, cond_latents = (
                    hidden_states[:, :cbg_en],
                    hidden_states[:, cbg_en:fbg_en],
                    hidden_states[:, fbg_en:],
                )
            else:
                hidden_states_cbg, cond_latents = (
                    hidden_states[:, :cbg_en],
                    hidden_states[:, cbg_en:],
                )
            cond_latents = cond_latents.reshape(batch_size * num_conds, -1, cond_latents.shape[2])

            return hidden_states_cbg, hidden_states_fbg, cond_latents
