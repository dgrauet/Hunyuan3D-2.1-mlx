"""DINOv2 Vision Transformer for MLX.

Extracts patch embeddings for conditioning the diffusion model.
Architecture: ViT-giant (1536-dim, 40 heads, 40 layers, patch_size=14).

``Dino_v2MLX`` ports the ``Dino_v2`` wrapper of
``hunyuanpaintpbr/unet/modules.py``: the image processor of
``facebook/dinov2-giant`` followed by the model.
"""

import math
from typing import List, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image


class PatchEmbedding(nn.Module):
    """Image to patch embedding via convolution."""

    def __init__(
        self,
        image_size: int = 518,
        patch_size: int = 14,
        in_channels: int = 3,
        embed_dim: int = 1536,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def __call__(self, x: mx.array) -> mx.array:
        """(B, H, W, 3) → (B, num_patches, embed_dim)"""
        x = self.proj(x)  # (B, H/P, W/P, D)
        B = x.shape[0]
        return x.reshape(B, -1, x.shape[-1])  # (B, N, D)


class ViTAttention(nn.Module):
    """Multi-head self-attention for ViT."""

    def __init__(self, dim: int, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.transpose(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        attn = mx.softmax(attn, axis=-1)
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(x)


class ViTMLP(nn.Module):
    """SwiGLU MLP for DINOv2.

    fc1 (weights_in) projects to 2*hidden_dim, splits into gate + value.
    fc2 (weights_out) projects gated output back to dim.
    """

    def __init__(self, dim: int, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim <= 0:
            hidden_dim = int(dim * 4 * 2 / 3)
        hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.fc1(x)
        gate, value = mx.split(h, 2, axis=-1)
        return self.fc2(nn.silu(gate) * value)


class ViTBlock(nn.Module):
    """Transformer block with optional layer scaling (DINOv2)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        # HF DINOv2 uses layer_norm_eps=1e-6; MLX default is 1e-5. Over 40
        # blocks the 10x eps discrepancy drives the output to diverge
        # super-exponentially from HF (measured: block 0 diff 0.04 ->
        # block 39 diff 435 before the final LayerNorm clips it).
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = ViTAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        # DINOv2 SwiGLU: hidden = dim * 4 * 2/3 (gated), default 0 computes this
        self.mlp = ViTMLP(dim)
        self.layer_scale1 = {"lambda1": mx.ones((dim,))}
        self.layer_scale2 = {"lambda1": mx.ones((dim,))}

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.layer_scale1["lambda1"] * self.attn(self.norm1(x))
        x = x + self.layer_scale2["lambda1"] * self.mlp(self.norm2(x))
        return x


def _bicubic_weights(in_size: int, out_size: int) -> np.ndarray:
    """Weights of ``F.interpolate(mode="bicubic", align_corners=False)``.

    Returns the (out_size, in_size) float32 matrix that resizes one axis:
    cubic convolution with A = -0.75 over four taps, the taps outside the
    input clamped to its border, as PyTorch does. MLX has no bicubic
    resize.
    """
    A = -0.75
    weights = np.zeros((out_size, in_size), dtype=np.float64)
    scale = in_size / out_size
    for i in range(out_size):
        src = scale * (i + 0.5) - 0.5
        i0 = math.floor(src)
        t = src - i0
        coeffs = (
            ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A,
            ((A + 2) * t - (A + 3)) * t * t + 1,
            ((A + 2) * (1 - t) - (A + 3)) * (1 - t) * (1 - t) + 1,
            ((A * (2 - t) - 5 * A) * (2 - t) + 8 * A) * (2 - t) - 4 * A,
        )
        for k, coeff in enumerate(coeffs):
            weights[i, min(max(i0 - 1 + k, 0), in_size - 1)] += coeff
    return weights.astype(np.float32)


class DINOv2MLX(nn.Module):
    """DINOv2 ViT-giant feature extractor.

    Frozen model — used only for inference (no gradients).

    Config for dinov2-giant:
        embed_dim=1536, num_heads=24, depth=40, mlp_ratio=4.0,
        patch_size=14, image_size=518
    """

    def __init__(
        self,
        embed_dim: int = 1536,
        num_heads: int = 24,
        depth: int = 40,
        mlp_ratio: float = 4.0,
        patch_size: int = 14,
        image_size: int = 518,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.image_size = image_size

        self.patch_embed = PatchEmbedding(
            image_size, patch_size, 3, embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = mx.zeros((1, 1, embed_dim))
        self.pos_embed = mx.zeros((1, num_patches + 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self.blocks = [
            ViTBlock(embed_dim, num_heads, mlp_ratio)
            for _ in range(depth)
        ]

    def _interpolate_pos_embed(self, num_patches_in: int) -> mx.array:
        """Interpolate pos_embed to match ``num_patches_in`` patches.

        Same computation as ``Dinov2Embeddings.interpolate_pos_encoding``:
        the trained grid is resized with ``F.interpolate(mode="bicubic",
        align_corners=False)`` (no antialiasing) in float32, then cast back
        to the model dtype. Cached per patch count.
        """
        trained_patches = self.pos_embed.shape[1] - 1
        if num_patches_in == trained_patches:
            return self.pos_embed

        cache = getattr(self, "_pos_embed_cache", {})
        if num_patches_in in cache:
            return cache[num_patches_in]

        g_old = int(round(math.sqrt(trained_patches)))
        g_new = int(round(math.sqrt(num_patches_in)))
        assert g_old * g_old == trained_patches
        assert g_new * g_new == num_patches_in

        pos_np = np.asarray(self.pos_embed.astype(mx.float32))
        cls_np = pos_np[:, :1, :]
        patch_np = pos_np[:, 1:, :].reshape(g_old, g_old, -1)
        weights = _bicubic_weights(g_old, g_new)
        patch_new = np.einsum("ih,hwc,jw->ijc", weights, patch_np, weights)
        patch_new = patch_new.reshape(1, g_new * g_new, -1)
        new_pos = mx.array(
            np.concatenate([cls_np, patch_new], axis=1)
        ).astype(self.pos_embed.dtype)
        cache[num_patches_in] = new_pos
        self._pos_embed_cache = cache
        return new_pos

    def __call__(self, pixel_values: mx.array) -> mx.array:
        """Extract patch features.

        Args:
            pixel_values: (B, H, W, 3) float32 normalized images.

        Returns:
            (B, num_patches + 1, embed_dim) features including CLS token.
        """
        B, H, W, _ = pixel_values.shape

        x = self.patch_embed(pixel_values)  # (B, N, D)
        N = x.shape[1]

        cls = mx.broadcast_to(self.cls_token, (B, 1, self.embed_dim))
        x = mx.concatenate([cls, x], axis=1)  # (B, N+1, D)

        # Interpolate the trained pos_embed to match current patch count.
        pos = self._interpolate_pos_embed(N)
        x = x + pos

        for block in self.blocks:
            x = block(x)

        return self.norm(x)  # (B, N+1, D)

    def extract_features(
        self, images: mx.array, batch_size: int = 1
    ) -> mx.array:
        """Extract and reshape features for diffusion conditioning.

        Args:
            images: (B, N_views, H, W, 3) or (B*N, H, W, 3).

        Returns:
            (batch_size, N_views * (num_patches+1), embed_dim)
        """
        if images.ndim == 5:
            B, N, H, W, C = images.shape
            images = images.reshape(B * N, H, W, C)
        else:
            N = images.shape[0] // batch_size

        features = self(images)  # (B*N, L, D)
        L = features.shape[1]
        features = features.reshape(batch_size, N * L, self.embed_dim)
        return features


# Preprocessing of facebook/dinov2-giant (its preprocessor_config.json),
# which the reference loads with AutoImageProcessor.
DINO_SHORTEST_EDGE = 256
DINO_CROP_SIZE = 224
DINO_RESCALE_FACTOR = 1 / 255
DINO_IMAGE_MEAN = (0.485, 0.456, 0.406)
DINO_IMAGE_STD = (0.229, 0.224, 0.225)


def dino_processor(images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
    """``BitImageProcessor.preprocess`` with the dinov2-giant settings.

    Per image: convert to RGB, resize the shortest edge to 256 (PIL
    bicubic), center crop 224 x 224, rescale by 1/255, normalize with the
    ImageNet mean and std.

    Args:
        images: One PIL image or a list of them.

    Returns:
        (N, 224, 224, 3) float32 pixel values (NHWC, the MLX layout).
    """
    if not isinstance(images, (list, tuple)):
        images = [images]

    all_images = []
    for image in images:
        image = image.convert("RGB")

        width, height = image.size
        short, long = (width, height) if width <= height else (height, width)
        new_short, new_long = DINO_SHORTEST_EDGE, int(DINO_SHORTEST_EDGE * long / short)
        new_width, new_height = (new_short, new_long) if width <= height else (new_long, new_short)
        image = image.resize((new_width, new_height), resample=Image.BICUBIC)
        image = np.asarray(image)

        top = (new_height - DINO_CROP_SIZE) // 2
        left = (new_width - DINO_CROP_SIZE) // 2
        image = image[top : top + DINO_CROP_SIZE, left : left + DINO_CROP_SIZE]

        image = (image.astype(np.float64) * DINO_RESCALE_FACTOR).astype(np.float32)

        mean = np.array(DINO_IMAGE_MEAN, dtype=image.dtype)
        std = np.array(DINO_IMAGE_STD, dtype=image.dtype)
        image = (image - mean) / std

        all_images.append(image)

    return np.stack(all_images, axis=0)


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
