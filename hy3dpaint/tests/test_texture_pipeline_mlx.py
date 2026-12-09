"""Tests for the MLX texture pipeline (no weights needed)."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

_PAINT_DIR = os.path.join(os.path.dirname(__file__), "..")

# The pipeline module needs the mesh stack and omegaconf, which CI does not install.
pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("trimesh", "xatlas", "pymeshlab", "omegaconf")),
    reason="mesh stack not installed",
)


def _run(script, *args):
    """Run in a subprocess: importing the pipeline loads pymeshlab, whose
    OpenMP runtime crashes PyTorch convolutions in the same process."""
    out = subprocess.run(
        [sys.executable, "-c", script, _PAINT_DIR, *args], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


_CACHE_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
import mlx.core as mx
from textureGenPipeline_mlx import Hunyuan3DPaintConfigMLX, Hunyuan3DPaintPipelineMLX

GIB = 1024**3
config = Hunyuan3DPaintConfigMLX(max_num_view=6, resolution=512)
default = config.mlx_cache_limit_gb
config.mlx_cache_limit_gb = json.loads(sys.argv[2])
# Skip __init__: it loads the weights.
pipeline = Hunyuan3DPaintPipelineMLX.__new__(Hunyuan3DPaintPipelineMLX)
pipeline.config = config
mx.set_cache_limit(64 * GIB)
pipeline._apply_mlx_cache_limit()
# set_cache_limit returns the limit it replaces.
print(json.dumps({"default": default, "applied": mx.set_cache_limit(64 * GIB) / GIB}))
"""


def test_cache_limit_defaults_to_2_gib():
    result = _run(_CACHE_SCRIPT, "2")
    assert result["default"] == 2
    assert result["applied"] == 2.0


def test_cache_limit_can_be_disabled():
    assert _run(_CACHE_SCRIPT, "null")["applied"] == 64.0


# The whole __call__ on a small mesh, with stand-ins for the two models.
_PIPELINE_SCRIPT = """
import json, os, struct, sys
sys.path.insert(0, sys.argv[1])
out = sys.argv[2]
import numpy as np
import trimesh
from PIL import Image
import textureGenPipeline_mlx as tp

seen = {"wraps": 0, "loaded": []}

def multiview(images, conditions, **kwargs):
    seen["multiview"] = dict(
        kwargs, n_images=len(images), image_size=images[0].size, image_mode=images[0].mode,
        n_conditions=len(conditions), condition_size=conditions[0].size,
    )
    n = len(conditions) // 2
    return {
        "albedo": [Image.new("RGB", (32, 32), (200, 40 * i, 30)) for i in range(n)],
        "mr": [Image.new("RGB", (32, 32), (60, 180, 0)) for i in range(n)],
    }

def super_model(image):
    return image.resize((image.width * 4, image.height * 4))

def load_models(self):
    self._apply_mlx_cache_limit()
    self.models["super_model"] = super_model
    self.models["multiview_model"] = multiview

wrap = tp.mesh_uv_wrap
def counting_wrap(mesh):
    seen["wraps"] += 1
    return wrap(mesh)

tp.Hunyuan3DPaintPipelineMLX.load_models = load_models
tp.mesh_uv_wrap = counting_wrap

config = tp.Hunyuan3DPaintConfigMLX(max_num_view=6, resolution=32)
seen["cfg_path_exists"] = os.path.isfile(config.multiview_cfg_path)
config.render_size, config.texture_size = 64, 128
pipeline = tp.Hunyuan3DPaintPipelineMLX(config)
bake = pipeline.view_processor.bake_from_multiview
def recording_bake(views, *args):
    seen.setdefault("bake_sizes", []).append([view.size[0] for view in views])
    return bake(views, *args)
pipeline.view_processor.bake_from_multiview = recording_bake

# A mesh that already has UVs: the reference unwraps it again.
sphere = trimesh.creation.icosphere(subdivisions=2)
sphere.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(sphere.vertices), 2)))
mesh_path = os.path.join(out, "mesh.obj")
sphere.export(mesh_path)
image = Image.new("RGBA", (40, 40), (255, 0, 0, 0))
image.save(os.path.join(out, "image.png"))

result = pipeline(mesh_path=mesh_path, image_path=os.path.join(out, "image.png"),
                  output_mesh_path=os.path.join(out, "textured.obj"), use_remesh=False)
seen["result"] = os.path.basename(result)
seen["bake_sizes"] = list(seen["bake_sizes"])
seen["wraps_first_call"] = seen["wraps"]
seen["files"] = sorted(os.listdir(out))
seen["texture_sizes"] = {name: Image.open(os.path.join(out, name)).size[0]
                         for name in ("textured.jpg", "textured_metallic.jpg", "textured_roughness.jpg")}
seen["atlas"] = list(pipeline.render.tex.shape)
seen["uv_spread"] = float(np.ptp(np.asarray(pipeline.render.vtx_uv)))
with open(os.path.join(out, "textured.glb"), "rb") as f:
    f.read(12)
    length, _ = struct.unpack("<I4s", f.read(8))
    tree = json.loads(f.read(length))
seen["glb_attributes"] = sorted(tree["meshes"][0]["primitives"][0]["attributes"])
seen["glb_material"] = sorted(tree["materials"][0]["pbrMetallicRoughness"])
albedo = np.asarray(Image.open(os.path.join(out, "textured.jpg")).convert("RGB")).reshape(-1, 3)
seen["albedo_red_median"] = float(np.median(albedo[:, 0]))

# A PIL image, a list, no GLB, default output name.
other = os.path.join(out, "other")
os.makedirs(other)
sphere.export(os.path.join(other, "mesh.obj"))
bake_sizes = seen.pop("bake_sizes")
pipeline(mesh_path=os.path.join(other, "mesh.obj"), image_path=[Image.new("RGB", (40, 40))], save_glb=False)
seen["bake_sizes"] = bake_sizes
seen["other_files"] = sorted(os.listdir(other))
print(json.dumps(seen))
"""


def test_call_runs_the_reference_steps(tmp_path):
    seen = _run(_PIPELINE_SCRIPT, str(tmp_path))
    assert seen["cfg_path_exists"]

    # One reference image, flattened on white and resized to 512; normal maps then position maps.
    assert seen["multiview"] == {
        "prompt": "high quality", "custom_view_size": 32, "resize_input": True,
        "n_images": 1, "image_size": [512, 512], "image_mode": "RGB",
        "n_conditions": 12, "condition_size": [64, 64],
    }
    # The mesh is unwrapped even though it came with UVs.
    assert seen["wraps_first_call"] == 1
    assert seen["uv_spread"] > 0.5
    # Super-resolved views are 128 px. As upstream, only the first two are
    # resized to render_size; the bake runs once for the albedo, once for the MR.
    assert seen["bake_sizes"] == [[64, 64, 128, 128, 128, 128]] * 2

    assert seen["result"] == "textured.obj"
    written = {"textured.obj", "textured.mtl", "textured.jpg", "textured_metallic.jpg", "textured_roughness.jpg"}
    assert written | {"textured.glb"} <= set(seen["files"])
    # save_mesh(downsample=True): the 128 px atlas is written at 64 px.
    assert seen["atlas"] == [128, 128, 3]
    assert seen["texture_sizes"] == {"textured.jpg": 64, "textured_metallic.jpg": 64, "textured_roughness.jpg": 64}
    assert seen["glb_attributes"] == ["NORMAL", "POSITION", "TEXCOORD_0"]
    assert {"baseColorTexture", "metallicRoughnessTexture"} <= set(seen["glb_material"])
    assert 180 < seen["albedo_red_median"] < 215

    # Second call: a list of PIL images, the default output name, no GLB.
    assert {name.replace("textured", "textured_mesh") for name in written} <= set(seen["other_files"])
    assert "textured_mesh.glb" not in seen["other_files"]
