"""Multi-resolution discrete voxel indices for the 3D RoPE.

Port of ``compute_discrete_voxel_indice`` and ``calc_multires_voxel_idxs``
from ``hunyuanpaintpbr/unet/modules.py``. The multiview attention rotates
its queries and keys by these indices, so that texels of different views
which see the same point of the object get the same position.

The reference runs this on fp16 tensors and the result depends on it, in
two ways that this port reproduces with numpy (IEEE half arithmetic):

- ``position.sum`` over a cell accumulates in float32 and rounds the total
  to fp16 (torch does this for half tensors on CUDA and on CPU). MLX sums
  half arrays in half and is off by up to several units for a 4,096 pixel
  cell, so the sum is written out here.
- ``position = position.half()`` returns the tensor itself when it is
  already fp16, which is what the pipeline passes. The masked assignment
  that follows then edits the caller's maps: the first (finest) resolution
  sees the background, and the coarser ones see zeros that count as valid
  pixels. See ``compute_discrete_voxel_indice``.
"""

from typing import Dict, List

import mlx.core as mx
import numpy as np


def compute_discrete_voxel_indice(position, grid_resolution=8, voxel_resolution=128):

    """Quantizes position maps to discrete voxel indices.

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
