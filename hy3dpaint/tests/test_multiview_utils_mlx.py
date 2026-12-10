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

from hunyuanpaintpbr_mlx.scheduler_mlx import UniPCMultistepSchedulerMLX  # noqa: E402
from utils import multiview_utils_mlx  # noqa: E402
from utils.multiview_utils_mlx import multiviewDiffusionNetMLX  # noqa: E402

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "cfgs", "hunyuan-paint-pbr.yaml")
DINO_TOKENS = mx.zeros((1, 257, 1536), dtype=mx.float16)


@pytest.fixture
def net(monkeypatch):
    """A wrapper around a fake model; ``net.calls`` records each generation."""
    net = multiviewDiffusionNetMLX.__new__(multiviewDiffusionNetMLX)
    net.pipeline = SimpleNamespace(view_size=512, scheduler=UniPCMultistepSchedulerMLX())
    net.mode = "hunyuanpaintpbr"
    net.calls = []
    net.dino_inputs = []

    def dino_v2(image):
        net.dino_inputs.append(image)
        return DINO_TOKENS

    net.dino_v2 = dino_v2

    def generate(model, **kwargs):
        net.calls.append((model, kwargs))
        n, size = len(kwargs["normal_maps"]), kwargs["view_size"]
        return {
            "albedo": [np.full((size, size, 3), i, dtype=np.uint8) for i in range(n)],
            "mr": [np.full((size, size, 3), 100 + i, dtype=np.uint8) for i in range(n)],
        }

    monkeypatch.setattr(multiview_utils_mlx, "generate_multiview_pbr", generate)
    return net


def _conditions(n_views=6, size=96):
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)) for _ in range(2 * n_views)]


class TestForwardOne:
    def test_generation_settings_are_the_reference_ones(self, net):
        style = Image.new("RGB", (512, 512), (10, 20, 30))
        net([style], _conditions(), prompt="high quality", custom_view_size=64, resize_input=True)
        (model, kwargs), = net.calls
        assert model is net.pipeline
        assert kwargs["seed"] == 0
        assert kwargs["num_inference_steps"] == 15
        assert kwargs["guidance_scale"] == 3.0
        assert kwargs["view_size"] == 64
        # The reference passes no camera azimuths: the view-dependent guidance scale is 1.
        assert "camera_azims" not in kwargs

    def test_conditions_are_split_resized_and_scaled(self, net):
        conditions = _conditions()
        expected = [np.asarray(image.resize((64, 64)), dtype=np.float32) / 255.0 for image in conditions]
        net([Image.new("RGB", (512, 512))], conditions, custom_view_size=64, resize_input=True)
        kwargs = net.calls[0][1]
        assert len(kwargs["normal_maps"]) == len(kwargs["position_maps"]) == 6
        for got, want in zip(kwargs["normal_maps"] + kwargs["position_maps"], expected):
            assert got.dtype == np.float32 and got.shape == (64, 64, 3)
            np.testing.assert_array_equal(got, want)
        # Like the reference, the caller's list is resized in place.
        assert all(image.size == (64, 64) for image in conditions)

    @pytest.mark.parametrize("resize_input,expected", [(True, 64), (False, 512)])
    def test_reference_image_size(self, net, resize_input, expected):
        style = Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8))
        net(style, _conditions(), custom_view_size=64, resize_input=resize_input)
        reference_image = net.calls[0][1]["reference_image"]
        assert reference_image.dtype == np.uint8
        np.testing.assert_array_equal(reference_image, np.array(style.resize((expected, expected))))

    @pytest.mark.parametrize("resize_input,expected", [(True, 64), (False, 512)])
    def test_dino_sees_the_resized_reference_image(self, net, resize_input, expected):
        """The reference calls ``self.dino_v2(input_images[0])`` after the resize."""
        style = Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8))
        net(style, _conditions(), custom_view_size=64, resize_input=resize_input)
        (seen,) = net.dino_inputs
        assert isinstance(seen, Image.Image)
        np.testing.assert_array_equal(np.array(seen), np.array(style.resize((expected, expected))))
        assert net.calls[0][1]["dino_hidden_states"] is DINO_TOKENS

    def test_view_size_defaults_to_the_model_view_size(self, net):
        net([Image.new("RGB", (512, 512))], _conditions(n_views=2, size=32))
        assert net.calls[0][1]["view_size"] == 512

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


def test_init_reads_the_reference_config_file(monkeypatch, tmp_path):
    from hunyuanpaintpbr_mlx import dino_mlx

    model = SimpleNamespace(scheduler=UniPCMultistepSchedulerMLX())
    seen = []
    monkeypatch.setattr(
        multiview_utils_mlx.HunyuanPaintModelMLX, "from_pretrained", staticmethod(lambda src: seen.append(src) or model)
    )

    class FakeDino:
        def __init__(self, dino_v2_path):
            self.path = dino_v2_path
            self.dtype = None

        def set_dtype(self, dtype):
            self.dtype = dtype

    monkeypatch.setattr(dino_mlx, "Dino_v2MLX", FakeDino)
    monkeypatch.delenv("HUNYUAN3D_MLX_WEIGHTS_DIR", raising=False)
    config = SimpleNamespace(
        device="gpu",
        multiview_cfg_path=CFG_PATH,
        multiview_pretrained_path=str(tmp_path),
        dino_ckpt_path="paint_dino.safetensors",
    )
    net = multiviewDiffusionNetMLX(config)
    assert seen == [str(tmp_path)]
    assert net.pipeline is model
    assert net.pipeline.view_size == 512
    assert net.mode == "hunyuanpaintpbr"
    # DINOv2 is the wrapper's, loaded from config.dino_ckpt_path next to the
    # paint weights, in fp16 like the reference.
    assert net.dino_v2.path == str(tmp_path / "paint_dino.safetensors")
    assert net.dino_v2.dtype == mx.float16
