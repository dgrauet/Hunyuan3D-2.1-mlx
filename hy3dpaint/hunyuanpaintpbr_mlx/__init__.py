"""MLX port of the HunyuanPaintPBR multiview diffusion pipeline.

Mirrors ``hunyuanpaintpbr/__init__.py``. ``HunyuanPaint`` (the training
module of ``unet/model.py``) is not ported.
"""

from .pipeline_mlx import HunyuanPaintPipelineMLX
from .unet.modules_mlx import (
    Dino_v2MLX,
    Basic2p5DTransformerBlock,
    ImageProjModel,
    UNet2p5DConditionModelMLX,
)
from .unet.attn_processor_mlx import (
    PoseRoPEAttnProcessor2_0,
    SelfAttnProcessor2_0,
    RefAttnProcessor2_0,
)

__all__ = [
    'HunyuanPaintPipelineMLX',
    'Dino_v2MLX',
    'Basic2p5DTransformerBlock',
    'ImageProjModel',
    'UNet2p5DConditionModelMLX',
    'PoseRoPEAttnProcessor2_0',
    'SelfAttnProcessor2_0',
    'RefAttnProcessor2_0',
]
