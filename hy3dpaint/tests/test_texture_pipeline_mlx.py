"""Tests for the MLX texture pipeline wrapper (no weights needed)."""

import importlib.util
import os
import subprocess
import sys

import pytest

_PAINT_DIR = os.path.join(os.path.dirname(__file__), "..")

# The pipeline module needs the mesh stack, which CI does not install.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("trimesh") is None, reason="mesh stack not installed"
)

_SCRIPT = """
import sys
sys.path.insert(0, {paint_dir!r})
import mlx.core as mx
from textureGenPipeline_mlx import Hunyuan3DPaintConfigMLX, Hunyuan3DPaintPipelineMLX

GIB = 1024**3
config = Hunyuan3DPaintConfigMLX(max_num_view=6, resolution=512)
print("default", config.mlx_cache_limit_gb)
config.mlx_cache_limit_gb = {limit_gb!r}
# Skip __init__: it loads the weights.
pipeline = Hunyuan3DPaintPipelineMLX.__new__(Hunyuan3DPaintPipelineMLX)
pipeline.config = config
mx.set_cache_limit(64 * GIB)
pipeline._apply_mlx_cache_limit()
# set_cache_limit returns the limit it replaces.
print("applied", mx.set_cache_limit(64 * GIB) / GIB)
"""


def _run(limit_gb):
    """Run in a subprocess: importing the pipeline loads pymeshlab, whose
    OpenMP runtime crashes PyTorch convolutions in the same process."""
    script = _SCRIPT.format(paint_dir=_PAINT_DIR, limit_gb=limit_gb)
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout
    return dict(line.split(" ", 1) for line in out.strip().splitlines())


def test_cache_limit_defaults_to_2_gib():
    result = _run(2)
    assert result["default"] == "2"
    assert float(result["applied"]) == 2.0


def test_cache_limit_can_be_disabled():
    assert float(_run(None)["applied"]) == 64.0
