"""UNet building blocks for Stable Diffusion 2.1 in MLX.

All tensors use NHWC layout: (batch, height, width, channels).
"""

import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# Timestep Embedding
# ---------------------------------------------------------------------------

def get_timestep_embedding(timesteps: mx.array, embedding_dim: int) -> mx.array:
    """Sinusoidal timestep embedding (B,) → (B, embedding_dim).

    Matches diffusers convention with downscale_freq_shift=0 (SD 2.1).
    """
    half_dim = embedding_dim // 2
    emb = math.log(10000) / half_dim  # was / (half_dim - 1) — off-by-one bug
    emb = mx.exp(mx.arange(half_dim, dtype=mx.float32) * -emb)
    emb = timesteps[:, None].astype(mx.float32) * emb[None, :]
    emb = mx.concatenate([mx.cos(emb), mx.sin(emb)], axis=-1)
    if embedding_dim % 2 == 1:
        emb = mx.pad(emb, [(0, 0), (0, 1)])
    return emb


class TimestepEmbedding(nn.Module):
    """Projects sinusoidal timestep embedding to model dimension."""

    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def __call__(self, sample: mx.array) -> mx.array:
        return self.linear_2(self.act(self.linear_1(sample)))


# ---------------------------------------------------------------------------
# ResnetBlock2D
# ---------------------------------------------------------------------------

class ResnetBlock2D(nn.Module):
    """Residual block with optional timestep conditioning.

    Input/output: (B, H, W, C) NHWC format.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        temb_channels: int = 512,
        groups: int = 32,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(groups, in_channels, pytorch_compatible=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels, pytorch_compatible=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.nonlinearity = nn.SiLU()

        self.time_emb_proj = (
            nn.Linear(temb_channels, out_channels)
            if temb_channels > 0
            else None
        )

        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def __call__(
        self, x: mx.array, temb: Optional[mx.array] = None
    ) -> mx.array:
        residual = x

        h = self.nonlinearity(self.norm1(x))
        h = self.conv1(h)

        if temb is not None and self.time_emb_proj is not None:
            temb_proj = self.nonlinearity(temb)
            temb_proj = self.time_emb_proj(temb_proj)
            # (B, C) → (B, 1, 1, C) for broadcasting
            h = h + temb_proj[:, None, None, :]

        h = self.nonlinearity(self.norm2(h))
        h = self.conv2(h)

        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)

        return h + residual


# ---------------------------------------------------------------------------
# Attention (diffusers.models.attention_processor)
# ---------------------------------------------------------------------------

class AttnProcessor2_0:
    """Scaled dot-product attention: the default processor of ``Attention``.

    Port of ``diffusers.models.attention_processor.AttnProcessor2_0`` for
    (B, L, C) inputs, without attention mask.
    """

    def __call__(
        self,
        attn: "Attention",
        hidden_states: mx.array,
        encoder_hidden_states: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        temb: Optional[mx.array] = None,
        *args,
        **kwargs,
    ) -> mx.array:
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.reshape(batch_size, -1, attn.heads, head_dim).transpose(0, 2, 1, 3)
        key = key.reshape(batch_size, -1, attn.heads, head_dim).transpose(0, 2, 1, 3)
        value = value.reshape(batch_size, -1, attn.heads, head_dim).transpose(0, 2, 1, 3)

        # The fused kernel: an explicit softmax(QK^T)V would allocate the
        # (L, L_ctx) scores of every head.
        hidden_states = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=head_dim ** -0.5, mask=attention_mask
        )

        hidden_states = hidden_states.transpose(0, 2, 1, 3).reshape(batch_size, -1, attn.heads * head_dim)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states


class Attention(nn.Module):
    """Multi-head attention with optional cross-attention.

    Port of ``diffusers.models.attention_processor.Attention``, restricted
    to what the SD 2.1 UNet and the 2.5D processors use: the projections
    and a ``processor`` that does the computation. As in diffusers,
    ``to_out`` is ``[Linear, Dropout]``.

    Input: (B, L, C) where L = H*W for spatial attention.
    """

    def __init__(
        self,
        query_dim: int,
        cross_attention_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        upcast_attention: bool = False,
        out_bias: bool = True,
        processor=None,
    ):
        super().__init__()
        self.inner_dim = dim_head * heads
        self.query_dim = query_dim
        self.is_cross_attention = cross_attention_dim is not None
        self.cross_attention_dim = cross_attention_dim if cross_attention_dim is not None else query_dim
        self.upcast_attention = upcast_attention
        self.rescale_output_factor = 1.0
        self.residual_connection = False
        self.dropout = dropout
        self.scale = dim_head ** -0.5
        self.heads = heads
        # No cross-attention norm, spatial norm or group norm in this UNet.
        self.norm_cross = None

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(self.cross_attention_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(self.cross_attention_dim, self.inner_dim, bias=bias)
        self.to_out = [nn.Linear(self.inner_dim, query_dim, bias=out_bias), nn.Dropout(dropout)]

        if processor is None:
            processor = AttnProcessor2_0()
        self.set_processor(processor)

    def set_processor(self, processor) -> None:
        self.processor = processor

    def prepare_attention_mask(self, attention_mask, target_length, batch_size, out_dim=3):
        raise NotImplementedError("attention masks are not ported; the paint pipeline passes none")

    def __call__(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        **cross_attention_kwargs,
    ) -> mx.array:
        """
        Args:
            hidden_states: (B, L, C)
            encoder_hidden_states: (B, L_ctx, C_ctx) for cross-attention.
            cross_attention_kwargs: passed to the processor.
        """
        return self.processor(
            self,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            **cross_attention_kwargs,
        )


# ---------------------------------------------------------------------------
# BasicTransformerBlock (diffusers.models.attention)
# ---------------------------------------------------------------------------

class BasicTransformerBlock(nn.Module):
    """Standard transformer block with self-attention + cross-attention + FFN.

    Port of ``diffusers.models.attention.BasicTransformerBlock`` with the
    ``layer_norm`` normalization of SD 2.1. In the paint UNets every block
    is wrapped in a ``Basic2p5DTransformerBlock`` (``modules_mlx.py``),
    which reads the attributes set here and has its own forward.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        dropout: float = 0.0,
        cross_attention_dim: Optional[int] = None,
        attention_bias: bool = False,
        only_cross_attention: bool = False,
        upcast_attention: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.attention_bias = attention_bias
        self.only_cross_attention = only_cross_attention

        self.norm_type = "layer_norm"
        self.pos_embed = None

        # 1. Self-Attn
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim if only_cross_attention else None,
            upcast_attention=upcast_attention,
        )

        # 2. Cross-Attn
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = Attention(
            query_dim=dim,
            cross_attention_dim=cross_attention_dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            upcast_attention=upcast_attention,
        )

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: Optional[mx.array] = None,
        encoder_hidden_states: Optional[mx.array] = None,
        encoder_attention_mask: Optional[mx.array] = None,
        timestep: Optional[mx.array] = None,
        cross_attention_kwargs: Optional[dict] = None,
        class_labels: Optional[mx.array] = None,
        added_cond_kwargs: Optional[dict] = None,
    ) -> mx.array:
        """(B, L, C) → (B, L, C)"""
        # 0. Self-Attention
        norm_hidden_states = self.norm1(hidden_states)

        cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}

        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
            attention_mask=attention_mask,
            **cross_attention_kwargs,
        )
        hidden_states = attn_output + hidden_states

        # 3. Cross-Attention
        norm_hidden_states = self.norm2(hidden_states)
        attn_output = self.attn2(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
            **cross_attention_kwargs,
        )
        hidden_states = attn_output + hidden_states

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = ff_output + hidden_states

        return hidden_states


class FeedForward(nn.Module):
    """GEGLU feed-forward network."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner_dim = dim * mult
        # GEGLU: projects to 2*inner_dim, splits, applies gating
        self.proj_in = nn.Linear(dim, inner_dim * 2)
        self.proj_out = nn.Linear(inner_dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.proj_in(x)
        h, gate = mx.split(h, 2, axis=-1)
        h = h * nn.gelu(gate)
        return self.proj_out(h)


# ---------------------------------------------------------------------------
# Transformer2DModel (spatial transformer)
# ---------------------------------------------------------------------------

class Transformer2DModel(nn.Module):
    """Spatial transformer: reshapes spatial dims to sequence, applies
    transformer blocks, reshapes back.

    Input/output: (B, H, W, C) NHWC.
    """

    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        in_channels: int = 320,
        num_layers: int = 1,
        cross_attention_dim: Optional[int] = None,
        norm_num_groups: int = 32,
    ):
        super().__init__()
        inner_dim = num_attention_heads * attention_head_dim
        self.in_channels = in_channels

        # diffusers' Transformer2DModel builds this norm with eps=1e-6; the
        # resnet norms keep the UNet's norm_eps (1e-5, MLX's default).
        self.norm = nn.GroupNorm(norm_num_groups, in_channels, eps=1e-6, pytorch_compatible=True)
        self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = [
            BasicTransformerBlock(
                dim=inner_dim,
                num_attention_heads=num_attention_heads,
                attention_head_dim=attention_head_dim,
                cross_attention_dim=cross_attention_dim,
            )
            for _ in range(num_layers)
        ]

        self.proj_out = nn.Linear(inner_dim, in_channels)

    def __call__(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: Optional[mx.array] = None,
        timestep: Optional[mx.array] = None,
        class_labels: Optional[mx.array] = None,
        cross_attention_kwargs: Optional[dict] = None,
        attention_mask: Optional[mx.array] = None,
        encoder_attention_mask: Optional[mx.array] = None,
    ) -> mx.array:
        """(B, H, W, C) → (B, H, W, C)"""
        residual = hidden_states
        B, H, W, C = hidden_states.shape

        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states.reshape(B, H * W, C)
        hidden_states = self.proj_in(hidden_states)

        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                timestep=timestep,
                cross_attention_kwargs=cross_attention_kwargs,
                class_labels=class_labels,
            )

        hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(B, H, W, C)
        return hidden_states + residual


# ---------------------------------------------------------------------------
# Down/Up sampling
# ---------------------------------------------------------------------------

class Downsample2D(nn.Module):
    """Spatial downsample by 2x using strided convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(x)


class Upsample2D(nn.Module):
    """Spatial upsample by 2x using nearest + convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2.0, mode="nearest")
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(self.upsample(x))


# ---------------------------------------------------------------------------
# UNet Down/Mid/Up Blocks
# ---------------------------------------------------------------------------

class DownBlock2D(nn.Module):
    """UNet down block: ResnetBlocks + optional Downsample."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int = 1280,
        num_layers: int = 2,
        add_downsample: bool = True,
    ):
        super().__init__()
        self.resnets = []
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else out_channels
            self.resnets.append(
                ResnetBlock2D(in_ch, out_channels, temb_channels)
            )

        self.downsamplers = (
            [Downsample2D(out_channels)] if add_downsample else None
        )

    def __call__(
        self, hidden_states: mx.array, temb: mx.array
    ) -> tuple:
        output_states = []
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb)
            output_states.append(hidden_states)

        if self.downsamplers is not None:
            hidden_states = self.downsamplers[0](hidden_states)
            output_states.append(hidden_states)

        return hidden_states, output_states


class CrossAttnDownBlock2D(nn.Module):
    """UNet down block with cross-attention transformers."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int = 1280,
        num_layers: int = 2,
        num_attention_heads: int = 8,
        cross_attention_dim: int = 768,
        add_downsample: bool = True,
        transformer_layers_per_block: int = 1,
    ):
        super().__init__()
        attention_head_dim = out_channels // num_attention_heads

        self.resnets = []
        self.attentions = []
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else out_channels
            self.resnets.append(
                ResnetBlock2D(in_ch, out_channels, temb_channels)
            )
            self.attentions.append(
                Transformer2DModel(
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    in_channels=out_channels,
                    num_layers=transformer_layers_per_block,
                    cross_attention_dim=cross_attention_dim,
                )
            )

        self.downsamplers = (
            [Downsample2D(out_channels)] if add_downsample else None
        )
        self.has_cross_attention = True

    def __call__(
        self,
        hidden_states: mx.array,
        temb: mx.array,
        encoder_hidden_states: Optional[mx.array] = None,
        cross_attention_kwargs: Optional[dict] = None,
    ) -> tuple:
        output_states = []
        for resnet, attn in zip(self.resnets, self.attentions):
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attn(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
            )
            output_states.append(hidden_states)

        if self.downsamplers is not None:
            hidden_states = self.downsamplers[0](hidden_states)
            output_states.append(hidden_states)

        return hidden_states, output_states


class UNetMidBlock2DCrossAttn(nn.Module):
    """UNet middle block: ResNet + CrossAttn + ResNet."""

    def __init__(
        self,
        in_channels: int,
        temb_channels: int = 1280,
        num_attention_heads: int = 8,
        cross_attention_dim: int = 768,
        transformer_layers_per_block: int = 1,
    ):
        super().__init__()
        self.has_cross_attention = True
        attention_head_dim = in_channels // num_attention_heads

        self.resnets = [
            ResnetBlock2D(in_channels, in_channels, temb_channels),
            ResnetBlock2D(in_channels, in_channels, temb_channels),
        ]
        self.attentions = [
            Transformer2DModel(
                num_attention_heads=num_attention_heads,
                attention_head_dim=attention_head_dim,
                in_channels=in_channels,
                num_layers=transformer_layers_per_block,
                cross_attention_dim=cross_attention_dim,
            )
        ]

    def __call__(
        self,
        hidden_states: mx.array,
        temb: mx.array,
        encoder_hidden_states: Optional[mx.array] = None,
        cross_attention_kwargs: Optional[dict] = None,
    ) -> mx.array:
        hidden_states = self.resnets[0](hidden_states, temb)
        hidden_states = self.attentions[0](
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            cross_attention_kwargs=cross_attention_kwargs,
        )
        hidden_states = self.resnets[1](hidden_states, temb)
        return hidden_states


class UpBlock2D(nn.Module):
    """UNet up block: ResnetBlocks + optional Upsample."""

    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int = 1280,
        num_layers: int = 3,
        add_upsample: bool = True,
    ):
        super().__init__()
        self.resnets = []
        for i in range(num_layers):
            # Skip connection channels: last layer gets in_channels, others get out_channels
            res_skip_channels = in_channels if (i == num_layers - 1) else out_channels
            resnet_in = (
                (prev_output_channel if i == 0 else out_channels) + res_skip_channels
            )
            self.resnets.append(
                ResnetBlock2D(resnet_in, out_channels, temb_channels)
            )

        self.upsamplers = (
            [Upsample2D(out_channels)] if add_upsample else None
        )

    def __call__(
        self,
        hidden_states: mx.array,
        temb: mx.array,
        res_hidden_states: list,
    ) -> mx.array:
        for resnet in self.resnets:
            res = res_hidden_states.pop()
            hidden_states = mx.concatenate(
                [hidden_states, res], axis=-1
            )
            hidden_states = resnet(hidden_states, temb)

        if self.upsamplers is not None:
            hidden_states = self.upsamplers[0](hidden_states)

        return hidden_states


class CrossAttnUpBlock2D(nn.Module):
    """UNet up block with cross-attention."""

    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int = 1280,
        num_layers: int = 3,
        num_attention_heads: int = 8,
        cross_attention_dim: int = 768,
        add_upsample: bool = True,
        transformer_layers_per_block: int = 1,
    ):
        super().__init__()
        attention_head_dim = out_channels // num_attention_heads

        self.resnets = []
        self.attentions = []
        for i in range(num_layers):
            res_skip_channels = in_channels if (i == num_layers - 1) else out_channels
            resnet_in = (
                (prev_output_channel if i == 0 else out_channels) + res_skip_channels
            )
            self.resnets.append(
                ResnetBlock2D(resnet_in, out_channels, temb_channels)
            )
            self.attentions.append(
                Transformer2DModel(
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    in_channels=out_channels,
                    num_layers=transformer_layers_per_block,
                    cross_attention_dim=cross_attention_dim,
                )
            )

        self.upsamplers = (
            [Upsample2D(out_channels)] if add_upsample else None
        )
        self.has_cross_attention = True

    def __call__(
        self,
        hidden_states: mx.array,
        temb: mx.array,
        res_hidden_states: list,
        encoder_hidden_states: Optional[mx.array] = None,
        cross_attention_kwargs: Optional[dict] = None,
    ) -> mx.array:
        for resnet, attn in zip(self.resnets, self.attentions):
            res = res_hidden_states.pop()
            hidden_states = mx.concatenate(
                [hidden_states, res], axis=-1
            )
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attn(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
            )

        if self.upsamplers is not None:
            hidden_states = self.upsamplers[0](hidden_states)

        return hidden_states
