"""Tests for the MLX multiview diffusion wrapper (no weights needed)."""

import os
import random
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("omegaconf")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.scheduler_mlx import SchedulerConfig, UniPCMultistepSchedulerMLX  # noqa: E402
from utils import multiview_utils_mlx  # noqa: E402
from utils.multiview_utils_mlx import multiviewDiffusionNetMLX  # noqa: E402

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "cfgs", "hunyuan-paint-pbr.yaml")
DINO_TOKENS = mx.zeros((1, 257, 1536), dtype=mx.float16)


class FakePipeline:
    """Stands in for ``HunyuanPaintPipelineMLX``: records its calls and returns numbered images."""

    def __init__(self, scheduler=None):
        self.scheduler = scheduler or UniPCMultistepSchedulerMLX()
        self.unet = SimpleNamespace(use_dino=True)
        self.vae = SimpleNamespace(sliced=False, enable_slicing=lambda: setattr(self.vae, "sliced", True))
        self.calls = []
        self.progress_bar_config = None
        self.in_eval = False

    def set_progress_bar_config(self, **kwargs):
        self.progress_bar_config = kwargs

    def eval(self):
        self.in_eval = True

    def __call__(self, images, **kwargs):
        self.calls.append((images, kwargs))
        n, size = kwargs["num_in_batch"], kwargs["width"]
        levels = list(range(n)) + list(range(100, 100 + n))  # albedo views, then mr views
        return SimpleNamespace(images=[Image.new("RGB", (size, size), (level,) * 3) for level in levels])


@pytest.fixture
def net():
    """A wrapper around a fake pipeline; ``net.pipeline.calls`` records each generation."""
    net = multiviewDiffusionNetMLX.__new__(multiviewDiffusionNetMLX)
    net.pipeline = FakePipeline()
    net.pipeline.view_size = 512
    net.mode = "hunyuanpaintpbr"
    net.dino_inputs = []

    def dino_v2(image):
        net.dino_inputs.append(image)
        return DINO_TOKENS

    net.dino_v2 = dino_v2
    return net


def _conditions(n_views=6, size=96):
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)) for _ in range(2 * n_views)]


class TestForwardOne:
    def test_generation_settings_are_the_reference_ones(self, net):
        style = Image.new("RGB", (512, 512), (10, 20, 30))
        net([style], _conditions(), prompt="high quality", custom_view_size=64, resize_input=True)
        (images, kwargs), = net.pipeline.calls
        assert kwargs["num_inference_steps"] == 15
        assert kwargs["guidance_scale"] == 3.0
        assert kwargs["width"] == kwargs["height"] == 64
        assert kwargs["num_in_batch"] == 6
        assert kwargs["prompt"] == "high quality" and kwargs["sync_condition"] is None
        # The reference passes no camera azimuths: the view-dependent guidance scale is 1.
        assert "camera_azims" not in kwargs
        assert set(kwargs) == {
            "num_inference_steps", "prompt", "sync_condition", "guidance_scale", "generator", "width", "height",
            "num_in_batch", "images_normal", "images_position", "dino_hidden_states",
        }

    def test_the_generator_is_the_key_of_seed_zero(self, net):
        """``torch.Generator().manual_seed(0)`` in the reference."""
        net([Image.new("RGB", (512, 512))], _conditions(n_views=1, size=32), custom_view_size=32)
        generator = net.pipeline.calls[0][1]["generator"]
        assert mx.array_equal(generator, mx.random.key(0)).item()

    def test_conditions_are_split_and_resized(self, net):
        """The pipeline gets the PIL images, one list of views per batch, and converts them itself."""
        conditions = _conditions()
        expected = [np.asarray(image.resize((64, 64))) for image in conditions]
        net([Image.new("RGB", (512, 512))], conditions, custom_view_size=64, resize_input=True)
        kwargs = net.pipeline.calls[0][1]
        (normals,), (positions,) = kwargs["images_normal"], kwargs["images_position"]
        assert len(normals) == len(positions) == 6
        for got, want in zip(normals + positions, expected):
            assert isinstance(got, Image.Image) and got.size == (64, 64)
            np.testing.assert_array_equal(np.asarray(got), want)
        # Like the reference, the caller's list is resized in place.
        assert all(image.size == (64, 64) for image in conditions)

    @pytest.mark.parametrize("resize_input,expected", [(True, 64), (False, 512)])
    def test_reference_image_size(self, net, resize_input, expected):
        style = Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8))
        net(style, _conditions(), custom_view_size=64, resize_input=resize_input)
        (reference_image,) = net.pipeline.calls[0][0]
        assert isinstance(reference_image, Image.Image)
        np.testing.assert_array_equal(np.array(reference_image), np.array(style.resize((expected, expected))))

    def test_only_the_first_reference_image_is_used(self, net):
        """``input_images[0:1]``."""
        styles = [Image.new("RGB", (64, 64), (level,) * 3) for level in (10, 20)]
        net(styles, _conditions(), custom_view_size=64, resize_input=True)
        (reference_image,) = net.pipeline.calls[0][0]
        assert np.array(reference_image)[0, 0, 0] == 10

    @pytest.mark.parametrize("resize_input,expected", [(True, 64), (False, 512)])
    def test_dino_sees_the_resized_reference_image(self, net, resize_input, expected):
        """The reference calls ``self.dino_v2(input_images[0])`` after the resize."""
        style = Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8))
        net(style, _conditions(), custom_view_size=64, resize_input=resize_input)
        (seen,) = net.dino_inputs
        assert isinstance(seen, Image.Image)
        np.testing.assert_array_equal(np.array(seen), np.array(style.resize((expected, expected))))
        assert net.pipeline.calls[0][1]["dino_hidden_states"] is DINO_TOKENS

    def test_no_dino_states_without_the_dino_branch(self, net):
        net.pipeline.unet.use_dino = False
        net([Image.new("RGB", (512, 512))], _conditions(n_views=1, size=32), custom_view_size=32)
        assert "dino_hidden_states" not in net.pipeline.calls[0][1] and not net.dino_inputs

    def test_view_size_defaults_to_the_model_view_size(self, net):
        net([Image.new("RGB", (512, 512))], _conditions(n_views=2, size=32))
        kwargs = net.pipeline.calls[0][1]
        assert kwargs["width"] == kwargs["height"] == 512

    def test_output_is_split_into_albedo_and_mr(self, net):
        out = net([Image.new("RGB", (512, 512))], _conditions(), custom_view_size=64, resize_input=True)
        assert set(out) == {"albedo", "mr"}
        assert [np.array(image)[0, 0, 0] for image in out["albedo"]] == list(range(6))
        assert [np.array(image)[0, 0, 0] for image in out["mr"]] == list(range(100, 106))
        assert all(isinstance(image, Image.Image) and image.size == (64, 64) for image in out["albedo"] + out["mr"])

    def test_every_generator_is_seeded(self, net):
        def draw():
            net([Image.new("RGB", (512, 512))], _conditions(n_views=1, size=32), custom_view_size=32)
            return random.random(), np.random.rand(), np.array(mx.random.normal((4,))), os.environ["PL_GLOBAL_SEED"]

        a, b = draw(), draw()
        assert a[:2] == b[:2]
        np.testing.assert_array_equal(a[2], b[2])
        assert a[3] == "0"


def test_init_builds_the_pipeline_like_the_reference(monkeypatch, tmp_path):
    from hunyuanpaintpbr_mlx.unet import modules_mlx

    # A checkpoint scheduler config with another spacing: the wrapper asks for "trailing".
    checkpoint_scheduler = UniPCMultistepSchedulerMLX(SchedulerConfig(timestep_spacing="leading"))
    pipeline = FakePipeline(checkpoint_scheduler)
    seen = []

    def from_pretrained(pretrained_model_name_or_path, dtype=None):
        seen.append((pretrained_model_name_or_path, dtype))
        return pipeline

    monkeypatch.setattr(multiview_utils_mlx.HunyuanPaintPipelineMLX, "from_pretrained", staticmethod(from_pretrained))

    class FakeDino:
        def __init__(self, dino_v2_path):
            self.path = dino_v2_path
            self.dtype = None

        def set_dtype(self, dtype):
            self.dtype = dtype

    monkeypatch.setattr(modules_mlx, "Dino_v2MLX", FakeDino)
    monkeypatch.delenv("HUNYUAN3D_MLX_WEIGHTS_DIR", raising=False)
    config = SimpleNamespace(
        device="gpu",
        multiview_cfg_path=CFG_PATH,
        multiview_pretrained_path=str(tmp_path),
        dino_ckpt_path="paint_dino.safetensors",
    )
    net = multiviewDiffusionNetMLX(config)
    # fp16, like torch_dtype=torch.float16 in the reference.
    assert seen == [(str(tmp_path), mx.float16)]
    assert net.pipeline is pipeline
    assert net.pipeline.view_size == 512
    assert net.mode == "hunyuanpaintpbr"
    # UniPCMultistepScheduler.from_config(pipeline.scheduler.config, timestep_spacing="trailing")
    assert isinstance(pipeline.scheduler, UniPCMultistepSchedulerMLX) and pipeline.scheduler is not checkpoint_scheduler
    assert pipeline.scheduler.config.timestep_spacing == "trailing"
    assert pipeline.progress_bar_config == {"disable": True}
    assert pipeline.in_eval
    # MLX: one view at a time through the VAE decoder.
    assert pipeline.vae.sliced
    # DINOv2 is the wrapper's, loaded from config.dino_ckpt_path next to the
    # paint weights, in fp16 like the reference.
    assert net.dino_v2.path == str(tmp_path / "paint_dino.safetensors")
    assert net.dino_v2.dtype == mx.float16
