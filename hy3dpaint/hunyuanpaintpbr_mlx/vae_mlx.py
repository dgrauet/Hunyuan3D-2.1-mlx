"""MLX port of Stable Diffusion 2.1 AutoencoderKL (VAE).

Encodes images to latent space and decodes latents back to images.
All tensors use NHWC layout: (B, H, W, C).
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------
# Every GroupNorm uses eps=1e-6, the value diffusers gives the VAE
# (``resnet_eps``); MLX defaults to 1e-5.


class ResnetBlock2D(nn.Module):
    """Residual block: GroupNorm -> SiLU -> Conv -> GroupNorm -> SiLU -> Conv + skip."""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_channels, eps=1e-6, pytorch_compatible=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups, out_channels, eps=1e-6, pytorch_compatible=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.conv_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.conv_shortcut = None

    def __call__(self, x: mx.array) -> mx.array:
        residual = x

        h = self.norm1(x)
        h = nn.silu(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = nn.silu(h)
        h = self.conv2(h)

        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)

        return h + residual


class AttentionBlock(nn.Module):
    """Single-head self-attention for VAE mid block.

    input -> GroupNorm -> reshape (B, H*W, C) -> Q,K,V -> attention -> proj_out -> reshape -> + input
    """

    def __init__(self, channels: int, num_groups: int = 32):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, channels, eps=1e-6, pytorch_compatible=True)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.Linear(channels, channels)
        self.channels = channels

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        B, H, W, C = x.shape

        h = self.group_norm(x)
        h = h.reshape(B, H * W, C)

        q = self.to_q(h)
        k = self.to_k(h)
        v = self.to_v(h)

        # Single-head attention: (B, L, C)
        scale = 1.0 / math.sqrt(C)
        scores = (q @ k.transpose(0, 2, 1)) * scale  # (B, L, L)
        weights = mx.softmax(scores, axis=-1)
        attn_out = weights @ v  # (B, L, C)

        attn_out = self.to_out(attn_out)
        attn_out = attn_out.reshape(B, H, W, C)

        return attn_out + residual


class Downsample2D(nn.Module):
    """Spatial downsample via stride-2 convolution.

    Mirrors diffusers ``Downsample2D(use_conv=True, padding=0)`` as built by
    ``DownEncoderBlock2D``: pad one pixel on the bottom/right only, then
    convolve without padding. Symmetric ``padding=1`` has the same output
    shape but reads each window one pixel earlier, shifting the encoding by
    one pixel per stage (7 px at full resolution over the three stages).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        # NHWC equivalent of F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
        x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])
        return self.conv(x)


class Upsample2D(nn.Module):
    """Spatial upsample via nearest-neighbor interpolation + convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2.0, mode="nearest")
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.upsample(x)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Encoder / Decoder Blocks
# ---------------------------------------------------------------------------


class DownEncoderBlock2D(nn.Module):
    """Encoder block: N ResnetBlocks + optional Downsample."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 2,
        add_downsample: bool = True,
    ):
        super().__init__()
        self.resnets = []
        for i in range(num_layers):
            ch_in = in_channels if i == 0 else out_channels
            self.resnets.append(ResnetBlock2D(ch_in, out_channels))

        self.downsamplers = None
        if add_downsample:
            self.downsamplers = [Downsample2D(out_channels)]

    def __call__(self, x: mx.array) -> mx.array:
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            for ds in self.downsamplers:
                x = ds(x)
        return x


class UpDecoderBlock2D(nn.Module):
    """Decoder block: N ResnetBlocks + optional Upsample."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 3,
        add_upsample: bool = True,
    ):
        super().__init__()
        self.resnets = []
        for i in range(num_layers):
            ch_in = in_channels if i == 0 else out_channels
            self.resnets.append(ResnetBlock2D(ch_in, out_channels))

        self.upsamplers = None
        if add_upsample:
            self.upsamplers = [Upsample2D(out_channels)]

    def __call__(self, x: mx.array) -> mx.array:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            for us in self.upsamplers:
                x = us(x)
        return x


class MidBlock2D(nn.Module):
    """Mid block: ResnetBlock -> Attention -> ResnetBlock."""

    def __init__(self, channels: int):
        super().__init__()
        self.resnets = [
            ResnetBlock2D(channels, channels),
            ResnetBlock2D(channels, channels),
        ]
        self.attentions = [AttentionBlock(channels)]

    def __call__(self, x: mx.array) -> mx.array:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


# ---------------------------------------------------------------------------
# Encoder / Decoder
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    """VAE Encoder: image (B, H, W, 3) -> latent parameters (B, H/8, W/8, 8)."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 4,
        block_out_channels: Tuple[int, ...] = (128, 256, 512, 512),
    ):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1)

        self.down_blocks = []
        for i, out_ch in enumerate(block_out_channels):
            in_ch = block_out_channels[i - 1] if i > 0 else block_out_channels[0]
            add_downsample = i < len(block_out_channels) - 1
            self.down_blocks.append(
                DownEncoderBlock2D(in_ch, out_ch, num_layers=2, add_downsample=add_downsample)
            )

        self.mid_block = MidBlock2D(block_out_channels[-1])

        self.conv_norm_out = nn.GroupNorm(32, block_out_channels[-1], eps=1e-6, pytorch_compatible=True)
        # 2 * latent_channels for mean + logvar
        self.conv_out = nn.Conv2d(block_out_channels[-1], 2 * latent_channels, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv_in(x)

        for block in self.down_blocks:
            h = block(h)

        h = self.mid_block(h)

        h = self.conv_norm_out(h)
        h = nn.silu(h)
        h = self.conv_out(h)
        return h


class Decoder(nn.Module):
    """VAE Decoder: latent (B, H/8, W/8, 4) -> image (B, H, W, 3)."""

    def __init__(
        self,
        out_channels: int = 3,
        latent_channels: int = 4,
        block_out_channels: Tuple[int, ...] = (128, 256, 512, 512),
    ):
        super().__init__()
        reversed_channels = list(reversed(block_out_channels))

        self.conv_in = nn.Conv2d(latent_channels, reversed_channels[0], kernel_size=3, padding=1)

        self.mid_block = MidBlock2D(reversed_channels[0])

        self.up_blocks = []
        for i, out_ch in enumerate(reversed_channels):
            in_ch = reversed_channels[i - 1] if i > 0 else reversed_channels[0]
            add_upsample = i < len(reversed_channels) - 1
            self.up_blocks.append(
                UpDecoderBlock2D(in_ch, out_ch, num_layers=3, add_upsample=add_upsample)
            )

        self.conv_norm_out = nn.GroupNorm(32, reversed_channels[-1], eps=1e-6, pytorch_compatible=True)
        self.conv_out = nn.Conv2d(reversed_channels[-1], out_channels, kernel_size=3, padding=1)

    def __call__(self, z: mx.array) -> mx.array:
        h = self.conv_in(z)

        h = self.mid_block(h)

        for block in self.up_blocks:
            h = block(h)

        h = self.conv_norm_out(h)
        h = nn.silu(h)
        h = self.conv_out(h)
        return h


# ---------------------------------------------------------------------------
# AutoencoderKL
# ---------------------------------------------------------------------------


class DiagonalGaussianDistribution(object):
    """Port of ``diffusers.models.autoencoders.vae.DiagonalGaussianDistribution``.

    ``parameters`` is channels-last: the mean and the log-variance are the
    two halves of the last axis. ``kl`` and ``nll`` (training) are not
    ported.
    """

    def __init__(self, parameters: mx.array, deterministic: bool = False):
        self.parameters = parameters
        self.mean, self.logvar = mx.split(parameters, 2, axis=-1)
        self.logvar = mx.clip(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = mx.exp(0.5 * self.logvar)
        self.var = mx.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = mx.zeros_like(self.mean)

    def sample(self, generator: Optional[mx.array] = None) -> mx.array:
        # MLX: the generator is a PRNG key (mx.random.key); None draws from
        # the global stream, as a None torch generator does.
        sample = mx.random.normal(self.mean.shape, dtype=self.parameters.dtype, key=generator)
        x = self.mean + self.std * sample
        return x

    def mode(self) -> mx.array:
        return self.mean


@dataclass
class AutoencoderKLOutput:
    """Output of ``AutoencoderKLMLX.encode``."""

    latent_dist: DiagonalGaussianDistribution


@dataclass
class DecoderOutput:
    """Output of ``AutoencoderKLMLX.decode``."""

    sample: mx.array


class AutoencoderKLMLX(nn.Module):
    """Stable Diffusion 2.1 VAE ported to MLX.

    All tensors are NHWC: (B, H, W, C).
    Encodes images in [-1, 1] to a latent distribution, decodes latents
    back to images. As in diffusers, neither method applies
    ``scaling_factor``: the caller multiplies the sampled latents by it and
    divides by it before decoding.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        latent_channels: int = 4,
        block_out_channels: Tuple[int, ...] = (128, 256, 512, 512),
        scaling_factor: float = 0.18215,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            in_channels=in_channels,
            out_channels=out_channels,
            latent_channels=latent_channels,
            block_out_channels=tuple(block_out_channels),
            scaling_factor=scaling_factor,
        )
        self.scaling_factor = scaling_factor
        self.encoder = Encoder(in_channels, latent_channels, block_out_channels)
        self.decoder = Decoder(out_channels, latent_channels, block_out_channels)
        # Post-quantization conv pair (identity-initialized in SD)
        self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, kernel_size=1)

        self.use_slicing = False

    def enable_slicing(self):
        r"""
        Enable sliced VAE decoding. When this option is enabled, the VAE will split the input tensor in slices to
        compute decoding in several steps. This is useful to save some memory and allow larger batch sizes.
        """
        self.use_slicing = True

    def disable_slicing(self):
        r"""
        Disable sliced VAE decoding. If `enable_slicing` was previously enabled, this method will go back to computing
        decoding in one step.
        """
        self.use_slicing = False

    def encode(self, x: mx.array, return_dict: bool = True):
        """Encode a batch of images into latents.

        Args:
            x: (B, H, W, 3) images in [-1, 1].
            return_dict: Return an ``AutoencoderKLOutput`` instead of a tuple.

        Returns:
            The posterior over (B, H/8, W/8, 4) latents, as
            ``AutoencoderKLOutput.latent_dist`` or the first tuple element.
        """
        h = self.encoder(x)
        h = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(h)

        if not return_dict:
            return (posterior,)

        return AutoencoderKLOutput(latent_dist=posterior)

    def decode(self, z: mx.array, return_dict: bool = True, generator=None):
        """Decode a batch of latents into images.

        Args:
            z: (B, H/8, W/8, 4) latents, already divided by scaling_factor.
            return_dict: Return a ``DecoderOutput`` instead of a tuple.
            generator: Unused, as in diffusers.

        Returns:
            The (B, H, W, 3) decoded images, as ``DecoderOutput.sample`` or
            the first tuple element.
        """
        if self.use_slicing and z.shape[0] > 1:
            decoded_slices = []
            for z_slice in mx.split(z, z.shape[0]):
                decoded_slice = self._decode(z_slice).sample
                # MLX: arrays are lazy; a slice is computed before the
                # next one, or the graph would hold the whole batch.
                mx.eval(decoded_slice)
                decoded_slices.append(decoded_slice)
            decoded = mx.concatenate(decoded_slices)
        else:
            decoded = self._decode(z).sample

        if not return_dict:
            return (decoded,)

        return DecoderOutput(sample=decoded)

    def _decode(self, z: mx.array, return_dict: bool = True):
        z = self.post_quant_conv(z)

        dec = self.decoder(z)

        if not return_dict:
            return (dec,)

        return DecoderOutput(sample=dec)

    def __call__(
        self,
        sample: mx.array,
        sample_posterior: bool = False,
        return_dict: bool = True,
        generator: Optional[mx.array] = None,
    ):
        """Encode then decode.

        Args:
            sample: Input images.
            sample_posterior: Sample the posterior instead of taking its mode.
            return_dict: Return a ``DecoderOutput`` instead of a tuple.
            generator: PRNG key for the posterior sample.
        """
        x = sample
        posterior = self.encode(x).latent_dist
        if sample_posterior:
            z = posterior.sample(generator=generator)
        else:
            z = posterior.mode()
        dec = self.decode(z).sample

        if not return_dict:
            return (dec,)

        return DecoderOutput(sample=dec)


# ---------------------------------------------------------------------------
# Weight Conversion: PyTorch -> MLX
# ---------------------------------------------------------------------------


def convert_vae_weights_to_mlx(pytorch_state_dict: dict) -> dict:
    """Convert PyTorch VAE state dict to MLX format.

    Handles:
    - Conv2d weights: (out_ch, in_ch, kH, kW) -> (out_ch, kH, kW, in_ch)
    - Linear weights: unchanged (MLX stores them (out, in) like PyTorch)
    - GroupNorm weight/bias: unchanged

    Args:
        pytorch_state_dict: PyTorch state dict (already on CPU, as numpy or torch tensors).

    Returns:
        dict of MLX arrays ready for model.load_weights().
    """
    import numpy as np

    mlx_weights = {}

    for key, value in pytorch_state_dict.items():
        # Convert torch tensor to numpy if needed
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        elif not isinstance(value, np.ndarray):
            value = np.array(value)

        if "conv" in key and "weight" in key and value.ndim == 4:
            # Conv2d: PyTorch (out_ch, in_ch, kH, kW) -> MLX (out_ch, kH, kW, in_ch)
            value = np.transpose(value, (0, 2, 3, 1))

        mlx_weights[key] = mx.array(value)

    return mlx_weights


def map_diffusers_vae_keys(diffusers_state_dict: dict) -> dict:
    """Map diffusers VAE key names to AutoencoderKLMLX key names.

    Diffusers uses keys like:
        encoder.down_blocks.0.resnets.0.norm1.weight
        decoder.mid_block.attentions.0.group_norm.weight
        decoder.mid_block.attentions.0.to_q.weight  (as key/query/value)

    This function maps the attention projection keys from diffusers format
    to our format.

    Args:
        diffusers_state_dict: state dict with diffusers key names.

    Returns:
        dict with keys matching AutoencoderKLMLX parameter names.
    """
    mapped = {}

    for key, value in diffusers_state_dict.items():
        new_key = key

        # Diffusers attention uses 'key' for to_k, 'query' for to_q, etc.
        new_key = new_key.replace(".query.", ".to_q.")
        new_key = new_key.replace(".key.", ".to_k.")
        new_key = new_key.replace(".value.", ".to_v.")
        new_key = new_key.replace(".proj_attn.", ".to_out.")

        # Diffusers conv_shortcut is named nin_shortcut in some older checkpoints
        new_key = new_key.replace(".nin_shortcut.", ".conv_shortcut.")

        mapped[new_key] = value

    return mapped
