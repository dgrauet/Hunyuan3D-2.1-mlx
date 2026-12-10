"""MLX modules of the HunyuanPaintPBR 2.5D UNet.

Port of ``hunyuanpaintpbr/unet/modules.py``: the same classes, functions and
statements, in the same order, so that the two files can be read side by
side. Differences are marked ``MLX:``. Tensors are channels-last where the
reference is channels-first, ``einops.rearrange`` calls are reshapes with
the pattern kept as a comment, and the diffusers classes are their MLX
ports (``unet_mlx.py``, ``blocks_mlx.py``).

Not ported: ``compute_voxel_grid_mask`` and
``compute_multi_resolution_mask`` (attention masks that the pipeline does
not use), and the ``ada_norm`` variants of the transformer block (the
checkpoint's blocks are ``layer_norm``).

The voxel indices are computed on fp16 values and the result depends on
it, in two ways that this port reproduces with numpy (IEEE half
arithmetic):

- ``position.sum`` over a cell accumulates in float32 and rounds the total
  to fp16 (torch does this for half tensors on CUDA and on CPU). MLX sums
  half arrays in half and is off by up to several units for a 4,096 pixel
  cell, so the sum is written out.
- ``position = position.half()`` returns the tensor itself when it is
  already fp16, which is what the pipeline passes. The masked assignment
  that follows then edits the caller's maps: the first (finest) resolution
  sees the background, and the coarser ones see zeros that count as valid
  pixels. See ``compute_discrete_voxel_indice``.
"""

import os
import re
import copy
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
from typing import Any, Callable, Dict, List, Optional, Union, Tuple, Literal

from .unet_mlx import UNet2DConditionModelMLX
from .blocks_mlx import Attention, BasicTransformerBlock
from .attn_processor_mlx import SelfAttnProcessor2_0, RefAttnProcessor2_0, PoseRoPEAttnProcessor2_0

from ..dino_mlx import DINOv2MLX, dino_processor


class Dino_v2MLX(nn.Module):

    """Wrapper for DINOv2 vision transformer (frozen weights).

    Provides feature extraction for reference images.

    Args:
        dino_v2_path: Path to the converted DINOv2 weights (.safetensors).
    """

    def __init__(self, dino_v2_path):
        super().__init__()
        self.dino_processor = dino_processor
        self.dino_v2 = DINOv2MLX()
        self.dino_v2.load_weights(list(mx.load(str(dino_v2_path)).items()))

        self.dino_v2.eval()

    def __call__(self, images):

        """Processes input images through DINOv2 ViT.

        Handles PIL image lists. Extracts patch embeddings and flattens
        spatial dimensions.

        Returns:
            mx.array: Feature vectors [B, N*(num_patches), feature_dim]
        """

        if isinstance(images, (mx.array, np.ndarray)):
            # MLX: the tensor branch of the reference (B, N, C, H, W, used
            # in training) is not ported.
            raise NotImplementedError("Dino_v2MLX takes PIL images")
        else:
            batch_size = 1
            dino_proceesed_images = self.dino_processor(images=images)
            dino_proceesed_images = mx.array(dino_proceesed_images)
        dino_param = self.dino_v2.pos_embed
        dino_proceesed_images = dino_proceesed_images.astype(dino_param.dtype)
        dino_hidden_states = self.dino_v2(dino_proceesed_images)
        dino_hidden_states = dino_hidden_states.astype(dino_param.dtype).reshape(
            batch_size, -1, dino_hidden_states.shape[-1]
        )

        return dino_hidden_states


def _chunked_feed_forward(ff: nn.Module, hidden_states: mx.array, chunk_dim: int, chunk_size: int):
    # "feed_forward_chunk_size" can be used to save memory

    """Memory-efficient feedforward execution via chunking.

    Divides input along specified dimension for sequential processing.

    Args:
        ff: Feedforward module to apply
        hidden_states: Input tensor
        chunk_dim: Dimension to split
        chunk_size: Size of each chunk

    Returns:
        mx.array: Reassembled output tensor
    """

    if hidden_states.shape[chunk_dim] % chunk_size != 0:
        raise ValueError(
            f"`hidden_states` dimension to be chunked: {hidden_states.shape[chunk_dim]}"
            f"has to be divisible by chunk size: {chunk_size}."
            "Make sure to set an appropriate `chunk_size` when calling `unet.enable_forward_chunking`."
        )

    num_chunks = hidden_states.shape[chunk_dim] // chunk_size
    ff_output = mx.concatenate(
        [ff(hid_slice) for hid_slice in mx.split(hidden_states, num_chunks, axis=chunk_dim)],
        axis=chunk_dim,
    )
    return ff_output


def compute_discrete_voxel_indice(position, grid_resolution=8, voxel_resolution=128):

    """Quantizes position maps to discrete voxel indices.

    Creates sparse 3D coordinate representations for efficient hashing.

    Args:
        position: Position maps [B, N, 3, H, W], a numpy array. An fp16
            array is edited in place, as the reference edits its tensor:
            the pixels of the background (a channel equal to 1) are set
            to 0.
        grid_resolution: Spatial downsampling factor
        voxel_resolution: Quantization resolution

    Returns:
        np.ndarray: Voxel indices [B, N, 3, grid_res, grid_res], int32
    """

    # torch's .half(): the same tensor when it is already fp16, a copy
    # otherwise.
    position = position.astype(np.float16, copy=False)
    B, N, _, H, W = position.shape
    assert H % grid_resolution == 0 and W % grid_resolution == 0

    valid_mask = (position != 1).all(axis=2, keepdims=True)
    valid_mask = np.broadcast_to(valid_mask, position.shape)
    position[valid_mask == False] = 0  # noqa: E712

    # "b n c (num_h grid_h) (num_w grid_w) -> b n num_h num_w c grid_h grid_w"
    grid_h, grid_w = H // grid_resolution, W // grid_resolution
    position = position.reshape(B, N, 3, grid_resolution, grid_h, grid_resolution, grid_w)
    position = position.transpose(0, 1, 3, 5, 2, 4, 6)
    valid_mask = valid_mask.reshape(B, N, 3, grid_resolution, grid_h, grid_resolution, grid_w)
    valid_mask = valid_mask.transpose(0, 1, 3, 5, 2, 4, 6)

    # torch sums half tensors in float32 and returns half.
    grid_position = position.sum(axis=(-2, -1), dtype=np.float32).astype(np.float16)
    count_masked = valid_mask.sum(axis=(-2, -1))

    # half / long is a half division in torch.
    grid_position = grid_position / np.clip(count_masked, 1, None).astype(np.float16)
    voxel_mask_thres = (H // grid_resolution) * (W // grid_resolution) // (4 * 4)
    grid_position[count_masked < voxel_mask_thres] = 0

    grid_position = grid_position.transpose(0, 1, 4, 2, 3).clip(0, 1)  # B N C H W
    voxel_indices = grid_position * np.float16(voxel_resolution - 1)
    voxel_indices = np.round(voxel_indices).astype(np.int32)
    return voxel_indices


def calc_multires_voxel_idxs(position_maps, grid_resolutions=[64, 32, 16, 8], voxel_resolutions=[512, 256, 128, 64]):

    """Generates multi-resolution voxel indices for position encoding.

    Creates pyramid of quantized position representations.

    Args:
        position_maps: Input position maps [B, N, 3, H, W], a numpy array
            (fp16 in the pipeline; see the module docstring).
        grid_resolutions: Spatial resolution levels
        voxel_resolutions: Quantization levels

    Returns:
        dict: Voxel indices keyed by flattened dimension size, with resolution metadata
    """

    voxel_indices = {}
    for grid_resolution, voxel_resolution in zip(grid_resolutions, voxel_resolutions):
        voxel_indice = compute_discrete_voxel_indice(position_maps, grid_resolution, voxel_resolution)
        # "b n c h w -> b (n h w) c"
        B, N, C, h, w = voxel_indice.shape
        voxel_indice = voxel_indice.transpose(0, 1, 3, 4, 2).reshape(B, N * h * w, C)
        voxel_indices[voxel_indice.shape[1]] = {
            "voxel_indices": mx.array(voxel_indice),
            "voxel_resolution": voxel_resolution,
        }
    return voxel_indices


def _state_dict(module):
    """Flat ``{name: array}`` parameters of a module, or of a list of modules (a ``ModuleList``)."""
    parameters = module.parameters() if isinstance(module, nn.Module) else [m.parameters() for m in module]
    return dict(tree_flatten(parameters))


def _load_state_dict(module, state_dict, strict=True):
    """MLX stand-in for ``module.load_state_dict(state_dict, strict)``."""
    own = _state_dict(module)
    if strict and own.keys() != state_dict.keys():
        raise ValueError(f"state dict mismatch: {sorted(own.keys() ^ state_dict.keys())}")
    weights = [(name, value) for name, value in state_dict.items() if name in own]
    if isinstance(module, nn.Module):
        module.load_weights(weights, strict=False)
    else:
        for i, layer in enumerate(module):
            prefix = f"{i}."
            layer.load_weights(
                [(name[len(prefix):], value) for name, value in weights if name.startswith(prefix)], strict=False
            )


def _zero_(layer):
    """MLX stand-in for ``for param in layer.parameters(): param.zero_()``."""
    layer.update(tree_map(mx.zeros_like, layer.parameters()))


class Basic2p5DTransformerBlock(nn.Module):


    """Enhanced transformer block for multiview 2.5D image generation.

    Extends standard transformer blocks with:
    - Material-specific attention (MDA)
    - Multiview attention (MA)
    - Reference attention (RA)
    - DINO feature integration

    Args:
        transformer: Base transformer block
        layer_name: Identifier for layer
        use_ma: Enable multiview attention
        use_ra: Enable reference attention
        use_mda: Enable material-aware attention
        use_dino: Enable DINO feature integration
        pbr_setting: List of PBR materials
    """

    def __init__(
        self,
        transformer: BasicTransformerBlock,
        layer_name,
        use_ma=True,
        use_ra=True,
        use_mda=True,
        use_dino=True,
        pbr_setting=None,
    ) -> None:

        """
        Initialization:
        1. Material-Dimension Attention (MDA):
           - Processes each PBR material with separate projection weights
           - Uses custom SelfAttnProcessor2_0 with material awareness

        2. Multiview Attention (MA):
           - Adds cross-view attention with PoseRoPE
           - Initialized as zero-initialized residual pathway

        3. Reference Attention (RA):
           - Conditions on reference view features
           - Uses RefAttnProcessor2_0 for material-specific conditioning

        4. DINO Attention:
           - Incorporates DINO-ViT features
           - Initialized as zero-initialized residual pathway
        """

        super().__init__()
        self.transformer = transformer
        self.layer_name = layer_name
        self.use_ma = use_ma
        self.use_ra = use_ra
        self.use_mda = use_mda
        self.use_dino = use_dino
        # MLX: a list set as a module attribute would be registered as
        # parameters, so it is stored on the instance directly.
        object.__setattr__(self, "pbr_setting", pbr_setting)

        if self.use_mda:
            self.attn1.set_processor(
                SelfAttnProcessor2_0(
                    query_dim=self.dim,
                    heads=self.num_attention_heads,
                    dim_head=self.attention_head_dim,
                    dropout=self.dropout,
                    bias=self.attention_bias,
                    cross_attention_dim=None,
                    upcast_attention=self.attn1.upcast_attention,
                    out_bias=True,
                    pbr_setting=self.pbr_setting,
                )
            )

        # multiview attn
        if self.use_ma:
            self.attn_multiview = Attention(
                query_dim=self.dim,
                heads=self.num_attention_heads,
                dim_head=self.attention_head_dim,
                dropout=self.dropout,
                bias=self.attention_bias,
                cross_attention_dim=None,
                upcast_attention=self.attn1.upcast_attention,
                out_bias=True,
                processor=PoseRoPEAttnProcessor2_0(),
            )

        # ref attn
        if self.use_ra:
            self.attn_refview = Attention(
                query_dim=self.dim,
                heads=self.num_attention_heads,
                dim_head=self.attention_head_dim,
                dropout=self.dropout,
                bias=self.attention_bias,
                cross_attention_dim=None,
                upcast_attention=self.attn1.upcast_attention,
                out_bias=True,
                processor=RefAttnProcessor2_0(
                    query_dim=self.dim,
                    heads=self.num_attention_heads,
                    dim_head=self.attention_head_dim,
                    dropout=self.dropout,
                    bias=self.attention_bias,
                    cross_attention_dim=None,
                    upcast_attention=self.attn1.upcast_attention,
                    out_bias=True,
                    pbr_setting=self.pbr_setting,
                ),
            )

        # dino attn
        if self.use_dino:
            self.attn_dino = Attention(
                query_dim=self.dim,
                heads=self.num_attention_heads,
                dim_head=self.attention_head_dim,
                dropout=self.dropout,
                bias=self.attention_bias,
                cross_attention_dim=self.cross_attention_dim,
                upcast_attention=self.attn2.upcast_attention,
                out_bias=True,
            )

        self._initialize_attn_weights()

    def _initialize_attn_weights(self):

        """Initializes specialized attention heads with base weights.

        Uses weight sharing strategy:
        - Copies base transformer weights to specialized heads
        - Initializes newly-added parameters to zero
        """

        if self.use_mda:
            for token in self.pbr_setting:
                if token == "albedo":
                    continue
                _load_state_dict(getattr(self.attn1.processor, f"to_q_{token}"), _state_dict(self.attn1.to_q))
                _load_state_dict(getattr(self.attn1.processor, f"to_k_{token}"), _state_dict(self.attn1.to_k))
                _load_state_dict(getattr(self.attn1.processor, f"to_v_{token}"), _state_dict(self.attn1.to_v))
                _load_state_dict(getattr(self.attn1.processor, f"to_out_{token}"), _state_dict(self.attn1.to_out))

        if self.use_ma:
            _load_state_dict(self.attn_multiview, _state_dict(self.attn1), strict=False)
            for layer in self.attn_multiview.to_out:
                _zero_(layer)

        if self.use_ra:
            _load_state_dict(self.attn_refview, _state_dict(self.attn1), strict=False)
            for token in self.pbr_setting:
                if token == "albedo":
                    continue
                _load_state_dict(
                    getattr(self.attn_refview.processor, f"to_v_{token}"), _state_dict(self.attn_refview.to_q)
                )
                _load_state_dict(
                    getattr(self.attn_refview.processor, f"to_out_{token}"), _state_dict(self.attn_refview.to_out)
                )
            for layer in self.attn_refview.to_out:
                _zero_(layer)
            for token in self.pbr_setting:
                if token == "albedo":
                    continue
                for layer in getattr(self.attn_refview.processor, f"to_out_{token}"):
                    _zero_(layer)

        if self.use_dino:
            _load_state_dict(self.attn_dino, _state_dict(self.attn2), strict=False)
            for layer in self.attn_dino.to_out:
                _zero_(layer)

        if self.use_dino:
            _load_state_dict(self.attn_dino, _state_dict(self.attn2), strict=False)
            for layer in self.attn_dino.to_out:
                _zero_(layer)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            # MLX: nn.Module looks an attribute up before it sets it, so
            # the wrapped block must not be looked up on itself.
            if name == "transformer":
                raise
            return getattr(self.transformer, name)

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: Optional[mx.array] = None,
        encoder_hidden_states: Optional[mx.array] = None,
        encoder_attention_mask: Optional[mx.array] = None,
        timestep: Optional[mx.array] = None,
        cross_attention_kwargs: Dict[str, Any] = None,
        class_labels: Optional[mx.array] = None,
        added_cond_kwargs: Optional[Dict[str, mx.array]] = None,
    ) -> mx.array:

        """Forward pass with multi-mechanism attention.

        Processing stages:
        1. Material-aware self-attention (MDA)
        2. Reference attention (RA)
        3. Multiview attention (MA) with position-aware attention
        4. Text conditioning (base attention)
        5. DINO feature conditioning (optional)
        6. Position-aware conditioning
        7. Feed-forward network

        Args:
            hidden_states: Input features [B * N_materials * N_views, Seq_len, Feat_dim]
            See base transformer for other parameters

        Returns:
            mx.array: Output features
        """
        # [Full multi-mechanism processing pipeline...]
        # Key processing stages:
        # 1. Material-aware self-attention (handles albedo/mr separation)
        # 2. Reference attention (conditioned on reference features)
        # 3. View-to-view attention with geometric constraints
        # 4. Text-to-image cross-attention
        # 5. DINO feature fusion (when enabled)
        # 6. Positional conditioning (RoPE-style)
        # 7. Feed-forward network with conditional normalization

        # Notice that normalization is always applied before the real computation in the following blocks.
        # 0. Self-Attention
        batch_size = hidden_states.shape[0]

        cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
        num_in_batch = cross_attention_kwargs.pop("num_in_batch", 1)
        mode = cross_attention_kwargs.pop("mode", None)
        mva_scale = cross_attention_kwargs.pop("mva_scale", 1.0)
        ref_scale = cross_attention_kwargs.pop("ref_scale", 1.0)
        condition_embed_dict = cross_attention_kwargs.pop("condition_embed_dict", None)
        dino_hidden_states = cross_attention_kwargs.pop("dino_hidden_states", None)
        position_voxel_indices = cross_attention_kwargs.pop("position_voxel_indices", None)
        N_pbr = len(self.pbr_setting) if self.pbr_setting is not None else 1

        if self.norm_type in ["layer_norm", "layer_norm_i2vgen"]:
            norm_hidden_states = self.norm1(hidden_states)
        else:
            # MLX: the ada_norm variants are not ported.
            raise ValueError("Incorrect norm used")

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        # MLX: the token count and width that einops infers.
        _, L, C = norm_hidden_states.shape

        # 1. Prepare GLIGEN inputs
        cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
        gligen_kwargs = cross_attention_kwargs.pop("gligen", None)

        if self.use_mda:
            # "(b n_pbr n) l c -> b n_pbr n l c"
            mda_norm_hidden_states = norm_hidden_states.reshape(-1, N_pbr, num_in_batch, L, C)
            attn_output = self.attn1(
                mda_norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                **cross_attention_kwargs,
            )
            # "b n_pbr n l c -> (b n_pbr n) l c"
            attn_output = attn_output.reshape(-1, L, C)
        else:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                **cross_attention_kwargs,
            )

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 1.2 Reference Attention
        if "w" in mode:
            # "(b n) l c -> b (n l) c"
            condition_embed_dict[self.layer_name] = norm_hidden_states.reshape(-1, num_in_batch * L, C)  # B, (N L), C

        if "r" in mode and self.use_ra:
            condition_embed = condition_embed_dict[self.layer_name]

            #! Only using albedo features for reference attention
            # "(b n_pbr n) l c -> b n_pbr (n l) c"
            ref_norm_hidden_states = norm_hidden_states.reshape(-1, N_pbr, num_in_batch * L, C)[:, 0, ...]

            attn_output = self.attn_refview(
                ref_norm_hidden_states,
                encoder_hidden_states=condition_embed,
                attention_mask=None,
                **cross_attention_kwargs,
            )  # b (n l) c
            # "b n_pbr (n l) c -> (b n_pbr n) l c"
            attn_output = attn_output.reshape(-1, L, C)

            ref_scale_timing = ref_scale
            if isinstance(ref_scale, mx.array):
                ref_scale_timing = mx.tile(mx.expand_dims(ref_scale, 1), (1, num_in_batch * N_pbr)).reshape(-1)
                for _ in range(attn_output.ndim - 1):
                    ref_scale_timing = mx.expand_dims(ref_scale_timing, -1)
            hidden_states = ref_scale_timing * attn_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

        # 1.3 Multiview Attention
        if num_in_batch > 1 and self.use_ma:
            # "(b n_pbr n) l c -> (b n_pbr) (n l) c"
            multivew_hidden_states = norm_hidden_states.reshape(-1, num_in_batch * L, C)
            position_indices = None
            if position_voxel_indices is not None:
                if multivew_hidden_states.shape[1] in position_voxel_indices:
                    position_indices = position_voxel_indices[multivew_hidden_states.shape[1]]

            attn_output = self.attn_multiview(
                multivew_hidden_states,
                encoder_hidden_states=multivew_hidden_states,
                position_indices=position_indices,
                n_pbrs=N_pbr,
                **cross_attention_kwargs,
            )

            # "(b n_pbr) (n l) c -> (b n_pbr n) l c"
            attn_output = attn_output.reshape(-1, L, C)

            hidden_states = mva_scale * attn_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

        # 1.2 GLIGEN Control
        if gligen_kwargs is not None:
            hidden_states = self.fuser(hidden_states, gligen_kwargs["objs"])

        # 3. Cross-Attention
        if self.attn2 is not None:
            if self.norm_type in ["ada_norm_zero", "layer_norm", "layer_norm_i2vgen"]:
                norm_hidden_states = self.norm2(hidden_states)
            else:
                # MLX: the ada_norm variants are not ported.
                raise ValueError("Incorrect norm")

            if self.pos_embed is not None and self.norm_type != "ada_norm_single":
                norm_hidden_states = self.pos_embed(norm_hidden_states)

            attn_output = self.attn2(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                **cross_attention_kwargs,
            )
            hidden_states = attn_output + hidden_states

            # dino attn
            if self.use_dino:
                dino_hidden_states = mx.tile(mx.expand_dims(dino_hidden_states, 1), (1, N_pbr * num_in_batch, 1, 1))
                # "b n l c -> (b n) l c"
                dino_hidden_states = dino_hidden_states.reshape(-1, *dino_hidden_states.shape[2:])
                attn_output = self.attn_dino(
                    norm_hidden_states,
                    encoder_hidden_states=dino_hidden_states,
                    attention_mask=None,
                    **cross_attention_kwargs,
                )

                hidden_states = attn_output + hidden_states

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)

        if self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            ff_output = _chunked_feed_forward(self.ff, norm_hidden_states, self._chunk_dim, self._chunk_size)
        else:
            ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        return hidden_states


class ImageProjModel(nn.Module):

    """Projects image embeddings into cross-attention space.

    Transforms CLIP embeddings into additional context tokens for conditioning.

    Args:
        cross_attention_dim: Dimension of attention space
        clip_embeddings_dim: Dimension of input CLIP embeddings
        clip_extra_context_tokens: Number of context tokens to generate
    """

    def __init__(self, cross_attention_dim=1024, clip_embeddings_dim=1024, clip_extra_context_tokens=4):
        super().__init__()

        self.generator = None
        self.cross_attention_dim = cross_attention_dim
        self.clip_extra_context_tokens = clip_extra_context_tokens
        self.proj = nn.Linear(clip_embeddings_dim, self.clip_extra_context_tokens * cross_attention_dim)
        self.norm = nn.LayerNorm(cross_attention_dim)

    def __call__(self, image_embeds):

        """Projects image embeddings to cross-attention context tokens.

        Args:
            image_embeds: Input embeddings [B, N, C] or [B, C]

        Returns:
            mx.array: Context tokens [B, N*clip_extra_context_tokens, cross_attention_dim]
        """

        embeds = image_embeds
        num_token = 1
        if embeds.ndim == 3:
            num_token = embeds.shape[1]
            # "b n c -> (b n) c"
            embeds = embeds.reshape(-1, embeds.shape[-1])

        clip_extra_context_tokens = self.proj(embeds).reshape(
            -1, self.clip_extra_context_tokens, self.cross_attention_dim
        )
        clip_extra_context_tokens = self.norm(clip_extra_context_tokens)

        # "(b nt) n c -> b (nt n) c"
        clip_extra_context_tokens = clip_extra_context_tokens.reshape(
            -1, num_token * self.clip_extra_context_tokens, self.cross_attention_dim
        )

        return clip_extra_context_tokens


# MLX: the converted checkpoint names the parameters of the wrapped blocks
# without the wrapper's ``transformer.``, and the output projections
# without their index in ``[Linear, Dropout]``.
_WRAPPED_BLOCK_KEY = re.compile(r"(transformer_blocks\.\d+\.)(?!attn_multiview\.|attn_refview\.|attn_dino\.)")
_TO_OUT_KEY = re.compile(r"\.(to_out(?:_[a-z]+)?)\.(weight|bias)$")


def _checkpoint_key(key: str) -> str:
    """Name in ``UNet2p5DConditionModelMLX`` of a parameter of the converted checkpoint."""
    key = _WRAPPED_BLOCK_KEY.sub(r"\1transformer.", key)
    key = _TO_OUT_KEY.sub(r".\1.0.\2", key)
    return key


class UNet2p5DConditionModelMLX(nn.Module):

    """2.5D UNet extension for multiview PBR generation.

    Enhances standard 2D UNet with:
    - Multiview attention mechanisms
    - Material-aware processing
    - Position-aware conditioning
    - Dual-stream reference processing

    Args:
        unet: Base 2D UNet model
        train_sched: Training scheduler (DDPM)
        val_sched: Validation scheduler (EulerAncestral)
    """

    def __init__(
        self,
        unet: UNet2DConditionModelMLX,
        train_sched=None,
        val_sched=None,
    ) -> None:
        super().__init__()
        self.unet = unet
        self.train_sched = train_sched
        self.val_sched = val_sched

        self.use_ma = True
        self.use_ra = True
        self.use_mda = True
        self.use_dino = True
        self.use_position_rope = True
        self.use_learned_text_clip = True
        self.use_dual_stream = True
        # MLX: a list set as a module attribute would be registered as
        # parameters, so it is stored on the instance directly.
        object.__setattr__(self, "pbr_setting", ["albedo", "mr"])
        self.pbr_token_channels = 77

        if self.use_dual_stream and self.use_ra:
            self.unet_dual = copy.deepcopy(unet)
            self.init_attention(self.unet_dual)

        self.init_attention(
            self.unet,
            use_ma=self.use_ma,
            use_ra=self.use_ra,
            use_dino=self.use_dino,
            use_mda=self.use_mda,
            pbr_setting=self.pbr_setting,
        )
        self.init_condition(use_dino=self.use_dino)

    @staticmethod
    def from_pretrained(pretrained_model_name_or_path, **kwargs):
        # MLX: ``dtype`` for ``torch_dtype``.
        dtype = kwargs.pop("dtype", mx.float32)
        # MLX: the converted repository holds one file for the UNet and no
        # unet/config.json; the defaults of UNet2DConditionModelMLX are the
        # values of that config.
        unet_ckpt_path = os.path.join(pretrained_model_name_or_path, "paint_unet.safetensors")
        unet = UNet2DConditionModelMLX()
        unet_2p5d = UNet2p5DConditionModelMLX(unet)
        conv_in = unet.conv_in
        unet_2p5d.unet.conv_in = nn.Conv2d(
            12,
            conv_in.weight.shape[0],
            kernel_size=conv_in.weight.shape[1:3],
            stride=conv_in.stride,
            padding=conv_in.padding,
            dilation=conv_in.dilation,
            groups=conv_in.groups,
            bias="bias" in conv_in,
        )
        unet_ckpt = mx.load(unet_ckpt_path)
        unet_2p5d.load_weights([(_checkpoint_key(key), value) for key, value in unet_ckpt.items()], strict=True)
        unet_2p5d.set_dtype(dtype)
        return unet_2p5d

    def init_condition(self, use_dino):

        """Initializes conditioning mechanisms for multiview PBR generation.

        Sets up:
        1. Learned text embeddings: Material-specific tokens (albedo, mr) initialized to zeros
        2. DINO projector: Model to process DINO-ViT features for cross-attention

        Args:
            use_dino: Flag to enable DINO feature integration
        """

        if self.use_learned_text_clip:
            for token in self.pbr_setting:
                setattr(self.unet, f"learned_text_clip_{token}", mx.zeros((self.pbr_token_channels, 1024)))
            self.unet.learned_text_clip_ref = mx.zeros((self.pbr_token_channels, 1024))

        if use_dino:
            self.unet.image_proj_model_dino = ImageProjModel(
                cross_attention_dim=self.unet.config.cross_attention_dim,
                clip_embeddings_dim=1536,
                clip_extra_context_tokens=4,
            )

    def init_attention(self, unet, use_ma=False, use_ra=False, use_mda=False, use_dino=False, pbr_setting=None):

        """Recursively replaces standard transformers with enhanced 2.5D blocks.

        Processes UNet architecture:
        1. Downsampling blocks: Replaces transformers in attention layers
        2. Middle block: Upgrades central transformers
        3. Upsampling blocks: Modifies decoder transformers

        Args:
            unet: UNet model to enhance
            use_ma: Enable multiview attention
            use_ra: Enable reference attention
            use_mda: Enable material-specific attention
            use_dino: Enable DINO feature integration
            pbr_setting: List of PBR materials
        """

        for down_block_i, down_block in enumerate(unet.down_blocks):
            if hasattr(down_block, "has_cross_attention") and down_block.has_cross_attention:
                for attn_i, attn in enumerate(down_block.attentions):
                    for transformer_i, transformer in enumerate(attn.transformer_blocks):
                        if isinstance(transformer, BasicTransformerBlock):
                            attn.transformer_blocks[transformer_i] = Basic2p5DTransformerBlock(
                                transformer,
                                f"down_{down_block_i}_{attn_i}_{transformer_i}",
                                use_ma,
                                use_ra,
                                use_mda,
                                use_dino,
                                pbr_setting,
                            )

        if hasattr(unet.mid_block, "has_cross_attention") and unet.mid_block.has_cross_attention:
            for attn_i, attn in enumerate(unet.mid_block.attentions):
                for transformer_i, transformer in enumerate(attn.transformer_blocks):
                    if isinstance(transformer, BasicTransformerBlock):
                        attn.transformer_blocks[transformer_i] = Basic2p5DTransformerBlock(
                            transformer, f"mid_{attn_i}_{transformer_i}", use_ma, use_ra, use_mda, use_dino, pbr_setting
                        )

        for up_block_i, up_block in enumerate(unet.up_blocks):
            if hasattr(up_block, "has_cross_attention") and up_block.has_cross_attention:
                for attn_i, attn in enumerate(up_block.attentions):
                    for transformer_i, transformer in enumerate(attn.transformer_blocks):
                        if isinstance(transformer, BasicTransformerBlock):
                            attn.transformer_blocks[transformer_i] = Basic2p5DTransformerBlock(
                                transformer,
                                f"up_{up_block_i}_{attn_i}_{transformer_i}",
                                use_ma,
                                use_ra,
                                use_mda,
                                use_dino,
                                pbr_setting,
                            )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            # MLX: nn.Module looks an attribute up before it sets it, so
            # the wrapped UNet must not be looked up on itself.
            if name == "unet":
                raise
            return getattr(self.unet, name)

    def __call__(
        self,
        sample,
        timestep,
        encoder_hidden_states,
        *args,
        added_cond_kwargs=None,
        cross_attention_kwargs=None,
        down_intrablock_additional_residuals=None,
        down_block_res_samples=None,
        mid_block_res_sample=None,
        **cached_condition,
    ):

        """Forward pass with multiview/material conditioning.

        Key stages:
        1. Input preparation (concat normal/position maps)
        2. Reference feature extraction (dual-stream)
        3. Position encoding (voxel indices)
        4. DINO feature projection
        5. Main UNet processing with attention conditioning

        Args:
            sample: Input latents [B, N_pbr, N_gen, H, W, C]
            cached_condition: Dictionary containing:
                - embeds_normal: Normal map embeddings
                - embeds_position: Position map embeddings
                - ref_latents: Reference image latents
                - dino_hidden_states: DINO features
                - position_maps: 3D position maps
                - mva_scale: Multiview attention scale
                - ref_scale: Reference attention scale

        Returns:
            tuple: Output features, as the first element
        """

        B, N_pbr, N_gen, H, W, _ = sample.shape
        assert H == W

        if "cache" not in cached_condition:
            cached_condition["cache"] = {}

        sample = [sample]
        if "embeds_normal" in cached_condition:
            sample.append(mx.tile(mx.expand_dims(cached_condition["embeds_normal"], 1), (1, N_pbr, 1, 1, 1, 1)))
        if "embeds_position" in cached_condition:
            sample.append(mx.tile(mx.expand_dims(cached_condition["embeds_position"], 1), (1, N_pbr, 1, 1, 1, 1)))
        sample = mx.concatenate(sample, axis=-1)

        # "b n_pbr n h w c -> (b n_pbr n) h w c"
        sample = sample.reshape(-1, *sample.shape[3:])

        encoder_hidden_states_gen = mx.tile(mx.expand_dims(encoder_hidden_states, -3), (1, 1, N_gen, 1, 1))
        # "b n_pbr n l c -> (b n_pbr n) l c"
        encoder_hidden_states_gen = encoder_hidden_states_gen.reshape(-1, *encoder_hidden_states_gen.shape[3:])

        if added_cond_kwargs is not None:
            text_embeds_gen = mx.tile(mx.expand_dims(added_cond_kwargs["text_embeds"], 1), (1, N_gen, 1))
            # "b n c -> (b n) c"
            text_embeds_gen = text_embeds_gen.reshape(-1, text_embeds_gen.shape[-1])
            time_ids_gen = mx.tile(mx.expand_dims(added_cond_kwargs["time_ids"], 1), (1, N_gen, 1))
            # "b n c -> (b n) c"
            time_ids_gen = time_ids_gen.reshape(-1, time_ids_gen.shape[-1])
            added_cond_kwargs_gen = {"text_embeds": text_embeds_gen, "time_ids": time_ids_gen}
        else:
            added_cond_kwargs_gen = None

        if self.use_position_rope:
            if "position_voxel_indices" in cached_condition["cache"]:
                position_voxel_indices = cached_condition["cache"]["position_voxel_indices"]
            else:
                if "position_maps" in cached_condition:
                    position_voxel_indices = calc_multires_voxel_idxs(
                        # MLX: the indices are computed with numpy, on a
                        # channels-first copy that keeps the dtype of the
                        # maps and that the four resolutions share.
                        np.array(cached_condition["position_maps"]).transpose(0, 1, 4, 2, 3),
                        grid_resolutions=[H, H // 2, H // 4, H // 8],
                        voxel_resolutions=[H * 8, H * 4, H * 2, H],
                    )
                    cached_condition["cache"]["position_voxel_indices"] = position_voxel_indices
        else:
            position_voxel_indices = None

        if self.use_dino:
            if "dino_hidden_states_proj" in cached_condition["cache"]:
                dino_hidden_states = cached_condition["cache"]["dino_hidden_states_proj"]
            else:
                assert "dino_hidden_states" in cached_condition
                dino_hidden_states = cached_condition["dino_hidden_states"]
                dino_hidden_states = self.image_proj_model_dino(dino_hidden_states)
                cached_condition["cache"]["dino_hidden_states_proj"] = dino_hidden_states
        else:
            dino_hidden_states = None

        if self.use_ra:
            if "condition_embed_dict" in cached_condition["cache"]:
                condition_embed_dict = cached_condition["cache"]["condition_embed_dict"]
            else:
                condition_embed_dict = {}
                ref_latents = cached_condition["ref_latents"]
                N_ref = ref_latents.shape[1]

                if not self.use_dual_stream:
                    ref_latents = [ref_latents]
                    if "embeds_normal" in cached_condition:
                        ref_latents.append(mx.zeros_like(ref_latents[0]))
                    if "embeds_position" in cached_condition:
                        ref_latents.append(mx.zeros_like(ref_latents[0]))
                    ref_latents = mx.concatenate(ref_latents, axis=-1)

                # "b n h w c -> (b n) h w c"
                ref_latents = ref_latents.reshape(-1, *ref_latents.shape[2:])

                encoder_hidden_states_ref = mx.tile(self.unet.learned_text_clip_ref, (B, N_ref, 1, 1))

                # "b n l c -> (b n) l c"
                encoder_hidden_states_ref = encoder_hidden_states_ref.reshape(-1, *encoder_hidden_states_ref.shape[2:])

                if added_cond_kwargs is not None:
                    text_embeds_ref = mx.tile(mx.expand_dims(added_cond_kwargs["text_embeds"], 1), (1, N_ref, 1))
                    # "b n c -> (b n) c"
                    text_embeds_ref = text_embeds_ref.reshape(-1, text_embeds_ref.shape[-1])
                    time_ids_ref = mx.tile(mx.expand_dims(added_cond_kwargs["time_ids"], 1), (1, N_ref, 1))
                    # "b n c -> (b n) c"
                    time_ids_ref = time_ids_ref.reshape(-1, time_ids_ref.shape[-1])
                    added_cond_kwargs_ref = {
                        "text_embeds": text_embeds_ref,
                        "time_ids": time_ids_ref,
                    }
                else:
                    added_cond_kwargs_ref = None

                noisy_ref_latents = ref_latents
                timestep_ref = 0
                if self.use_dual_stream:
                    unet_ref = self.unet_dual
                else:
                    unet_ref = self.unet
                unet_ref(
                    noisy_ref_latents,
                    timestep_ref,
                    encoder_hidden_states=encoder_hidden_states_ref,
                    class_labels=None,
                    added_cond_kwargs=added_cond_kwargs_ref,
                    # **kwargs
                    return_dict=False,
                    cross_attention_kwargs={
                        "mode": "w",
                        "num_in_batch": N_ref,
                        "condition_embed_dict": condition_embed_dict,
                    },
                )
                # MLX: arrays are lazy; the features are computed here,
                # once, instead of with the first denoising step.
                mx.eval(list(condition_embed_dict.values()))
                cached_condition["cache"]["condition_embed_dict"] = condition_embed_dict
        else:
            condition_embed_dict = None

        mva_scale = cached_condition.get("mva_scale", 1.0)
        ref_scale = cached_condition.get("ref_scale", 1.0)

        return self.unet(
            sample,
            timestep,
            encoder_hidden_states_gen,
            *args,
            class_labels=None,
            added_cond_kwargs=added_cond_kwargs_gen,
            down_intrablock_additional_residuals=(
                [sample.astype(self.unet.dtype) for sample in down_intrablock_additional_residuals]
                if down_intrablock_additional_residuals is not None
                else None
            ),
            down_block_additional_residuals=(
                [sample.astype(self.unet.dtype) for sample in down_block_res_samples]
                if down_block_res_samples is not None
                else None
            ),
            mid_block_additional_residual=(
                mid_block_res_sample.astype(self.unet.dtype) if mid_block_res_sample is not None else None
            ),
            return_dict=False,
            cross_attention_kwargs={
                "mode": "r",
                "num_in_batch": N_gen,
                "dino_hidden_states": dino_hidden_states,
                "condition_embed_dict": condition_embed_dict,
                "mva_scale": mva_scale,
                "ref_scale": ref_scale,
                "position_voxel_indices": position_voxel_indices,
            },
        )
