"""Tests for the MLX DINOv2 and its ``Dino_v2`` wrapper.

The oracles are transformers' ``BitImageProcessor`` and ``Dinov2Model``,
which the reference wrapper (``hunyuanpaintpbr/unet/modules.py``) loads from
``facebook/dinov2-giant``. They need torch and transformers and are skipped
without them.
"""

import glob
import os
import sys

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.dino_mlx import (  # noqa: E402
    DINOv2MLX,
    _bicubic_weights,
    dino_processor,
)
from hunyuanpaintpbr_mlx.unet.modules_mlx import Dino_v2MLX  # noqa: E402


def _image(width, height, seed=0, mode="RGB"):
    rng = np.random.default_rng(seed)
    channels = len(mode)
    return Image.fromarray(rng.integers(0, 256, (height, width, channels), dtype=np.uint8), mode)


# ---------------------------------------------------------------------------
# Bicubic resize of the position embeddings
# ---------------------------------------------------------------------------


class TestBicubicWeights:
    @pytest.mark.parametrize("in_size,out_size", [(37, 16), (16, 37), (5, 3), (37, 36), (4, 9)])
    def test_matches_torch_interpolate(self, in_size, out_size):
        torch = pytest.importorskip("torch")
        grid = np.random.default_rng(0).normal(size=(in_size, in_size, 6)).astype(np.float32)
        expected = torch.nn.functional.interpolate(
            torch.from_numpy(grid).permute(2, 0, 1)[None],
            size=(out_size, out_size),
            mode="bicubic",
            align_corners=False,
        )[0].permute(1, 2, 0).numpy()
        weights = _bicubic_weights(in_size, out_size)
        got = np.einsum("ih,hwc,jw->ijc", weights, grid, weights)
        np.testing.assert_allclose(got, expected, atol=2e-5)

    def test_is_not_the_antialiased_resize(self):
        """HF does not pass antialias=True; downsampling with it gives other values."""
        torch = pytest.importorskip("torch")
        grid = np.random.default_rng(0).normal(size=(37, 37, 6)).astype(np.float32)
        antialiased = torch.nn.functional.interpolate(
            torch.from_numpy(grid).permute(2, 0, 1)[None], size=(16, 16), mode="bicubic", antialias=True
        )[0].permute(1, 2, 0).numpy()
        weights = _bicubic_weights(37, 16)
        got = np.einsum("ih,hwc,jw->ijc", weights, grid, weights)
        assert np.abs(got - antialiased).max() > 0.1

    @pytest.mark.parametrize("in_size,out_size", [(37, 16), (16, 37), (7, 7)])
    def test_rows_sum_to_one(self, in_size, out_size):
        weights = _bicubic_weights(in_size, out_size)
        assert weights.shape == (out_size, in_size) and weights.dtype == np.float32
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)

    def test_same_size_is_the_identity(self):
        np.testing.assert_array_equal(_bicubic_weights(7, 7), np.eye(7, dtype=np.float32))

    def test_four_taps_with_the_border_clamped(self):
        weights = _bicubic_weights(37, 16)
        assert ((weights != 0).sum(axis=1) <= 4).all()
        # First output sample: src = 37 / 16 * 0.5 - 0.5 = 0.65625, taps -1..2
        # with tap -1 clamped onto index 0.
        assert np.flatnonzero(weights[0]).tolist() == [0, 1, 2]


# ---------------------------------------------------------------------------
# Image processor
# ---------------------------------------------------------------------------


class TestDinoProcessor:
    def test_output_layout(self):
        out = dino_processor(_image(512, 512))
        assert out.shape == (1, 224, 224, 3) and out.dtype == np.float32
        out = dino_processor([_image(512, 512), _image(300, 280, seed=1)])
        assert out.shape == (2, 224, 224, 3)

    def test_constant_image_is_rescaled_and_normalized(self):
        out = dino_processor(Image.new("RGB", (512, 512), (255, 128, 0)))
        expected = (np.array([255, 128, 0], dtype=np.float64) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        np.testing.assert_allclose(out[0, 0, 0], expected, rtol=1e-6)
        np.testing.assert_allclose(out[0], np.broadcast_to(expected, (224, 224, 3)), rtol=1e-6)

    def test_resizes_to_256_then_crops_the_center(self):
        image = _image(512, 512)
        resized = np.asarray(image.resize((256, 256), resample=Image.BICUBIC))[16:240, 16:240]
        expected = (resized.astype(np.float64) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        np.testing.assert_allclose(dino_processor(image)[0], expected, atol=1e-6)

    def test_rgba_is_converted_by_dropping_alpha(self):
        """``convert_to_rgb`` is PIL's ``convert("RGB")``: no compositing."""
        image = _image(256, 256, mode="RGBA")
        np.testing.assert_array_equal(dino_processor(image), dino_processor(image.convert("RGB")))

    @pytest.mark.parametrize("size", [(512, 512), (300, 200), (200, 300), (518, 518), (257, 400)])
    def test_matches_the_transformers_processor(self, size):
        pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        # The reference pins transformers 4.46, whose BitImageProcessor
        # resizes with PIL. Later versions keep that one as
        # BitImageProcessorPil and resize with torchvision by default, which
        # rounds a few pixels differently.
        processor_class = getattr(transformers, "BitImageProcessorPil", transformers.BitImageProcessor)
        processor = processor_class(
            do_resize=True,
            size={"shortest_edge": 256},
            resample=3,
            do_center_crop=True,
            crop_size={"height": 224, "width": 224},
            do_rescale=True,
            rescale_factor=0.00392156862745098,
            do_normalize=True,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
            do_convert_rgb=True,
        )
        image = _image(*size)
        expected = processor(images=image, return_tensors="np").pixel_values
        np.testing.assert_allclose(dino_processor(image), expected.transpose(0, 2, 3, 1), atol=1e-6)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

SMALL = dict(embed_dim=48, num_heads=4, depth=2, patch_size=14, image_size=70)


def _hf_small_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Dinov2Config(
        hidden_size=SMALL["embed_dim"],
        num_hidden_layers=SMALL["depth"],
        num_attention_heads=SMALL["num_heads"],
        mlp_ratio=4,
        image_size=SMALL["image_size"],
        patch_size=SMALL["patch_size"],
        use_swiglu_ffn=True,
        layer_norm_eps=1e-6,
    )
    model = transformers.Dinov2Model(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lambda1" in name or "position_embeddings" in name or "cls_token" in name:
                param.copy_(torch.randn_like(param))
    return model


def _to_mlx_weights(hf_model):
    """transformers Dinov2Model state dict -> DINOv2MLX parameter names."""
    weights = {}
    state = {k: v.numpy() for k, v in hf_model.state_dict().items()}
    weights["cls_token"] = state["embeddings.cls_token"]
    weights["pos_embed"] = state["embeddings.position_embeddings"]
    weights["patch_embed.proj.weight"] = state["embeddings.patch_embeddings.projection.weight"].transpose(0, 2, 3, 1)
    weights["patch_embed.proj.bias"] = state["embeddings.patch_embeddings.projection.bias"]
    weights["norm.weight"] = state["layernorm.weight"]
    weights["norm.bias"] = state["layernorm.bias"]
    for i in range(hf_model.config.num_hidden_layers):
        src, dst = f"encoder.layer.{i}.", f"blocks.{i}."
        for norm in ("norm1", "norm2"):
            weights[dst + norm + ".weight"] = state[src + norm + ".weight"]
            weights[dst + norm + ".bias"] = state[src + norm + ".bias"]
        for part in ("weight", "bias"):
            weights[dst + "attn.qkv." + part] = np.concatenate(
                [state[src + f"attention.attention.{name}.{part}"] for name in ("query", "key", "value")], axis=0
            )
            weights[dst + "attn.proj." + part] = state[src + "attention.output.dense." + part]
            weights[dst + "mlp.fc1." + part] = state[src + "mlp.weights_in." + part]
            weights[dst + "mlp.fc2." + part] = state[src + "mlp.weights_out." + part]
        weights[dst + "layer_scale1.lambda1"] = state[src + "layer_scale1.lambda1"]
        weights[dst + "layer_scale2.lambda1"] = state[src + "layer_scale2.lambda1"]
    return [(k, mx.array(v)) for k, v in weights.items()]


class TestDINOv2MLX:
    @pytest.mark.parametrize("size", [70, 42, 28, 98])
    def test_matches_transformers_at_any_input_size(self, size):
        """70 px is the trained grid (5 x 5); the others interpolate pos_embed."""
        torch = pytest.importorskip("torch")
        hf = _hf_small_model()
        model = DINOv2MLX(**SMALL)
        model.load_weights(_to_mlx_weights(hf))

        x = np.random.default_rng(1).normal(size=(2, size, size, 3)).astype(np.float32)
        with torch.no_grad():
            expected = hf(torch.from_numpy(x).permute(0, 3, 1, 2))[0].numpy()
        got = np.array(model(mx.array(x)))
        assert got.shape == (2, 1 + (size // 14) ** 2, SMALL["embed_dim"])
        np.testing.assert_allclose(got, expected, atol=2e-5)

    def test_interpolated_pos_embed_keeps_the_model_dtype(self):
        model = DINOv2MLX(**SMALL)
        model.pos_embed = mx.random.normal(model.pos_embed.shape)
        model.set_dtype(mx.float16)
        pos = model._interpolate_pos_embed(9)
        assert pos.dtype == mx.float16 and pos.shape == (1, 10, SMALL["embed_dim"])
        # The class token position is not interpolated.
        assert mx.array_equal(pos[:, 0], model.pos_embed[:, 0]).item()
        out = model(mx.zeros((1, 42, 42, 3), dtype=mx.float16))
        assert out.dtype == mx.float16

    def test_interpolation_needs_no_torch(self, monkeypatch):
        """End users do not have torch installed."""
        monkeypatch.setitem(sys.modules, "torch", None)
        model = DINOv2MLX(**SMALL)
        assert model(mx.zeros((1, 28, 28, 3))).shape == (1, 5, SMALL["embed_dim"])


# ---------------------------------------------------------------------------
# Dino_v2 wrapper
# ---------------------------------------------------------------------------


@pytest.fixture
def wrapper():
    """A ``Dino_v2MLX`` around a small random model (``__init__`` loads the giant)."""
    wrapper = Dino_v2MLX.__new__(Dino_v2MLX)
    Dino_v2MLX.__bases__[0].__init__(wrapper)
    wrapper.dino_processor = dino_processor
    wrapper.dino_v2 = DINOv2MLX(**SMALL)
    wrapper.dino_v2.pos_embed = mx.random.normal(wrapper.dino_v2.pos_embed.shape)
    return wrapper


class TestDinoV2Wrapper:
    def test_runs_the_processor_then_the_model(self, wrapper):
        image = _image(512, 512)
        got = wrapper(image)
        expected = wrapper.dino_v2(mx.array(dino_processor(image)))
        # 224 px -> 16 x 16 patches + the class token
        assert got.shape == (1, 257, SMALL["embed_dim"])
        assert mx.array_equal(got, expected).item()

    def test_several_images_are_concatenated_along_the_tokens(self, wrapper):
        """rearrange "(b n) l c -> b (n l) c" with b = 1."""
        images = [_image(512, 512), _image(300, 280, seed=1)]
        got = wrapper(images)
        assert got.shape == (1, 2 * 257, SMALL["embed_dim"])
        np.testing.assert_allclose(np.array(got[:, :257]), np.array(wrapper(images[0])), atol=1e-5)
        np.testing.assert_allclose(np.array(got[:, 257:]), np.array(wrapper(images[1])), atol=1e-5)

    def test_runs_in_the_model_dtype(self, wrapper):
        wrapper.set_dtype(mx.float16)
        assert wrapper.dino_v2.pos_embed.dtype == mx.float16
        assert wrapper(_image(512, 512)).dtype == mx.float16

    def test_arrays_are_not_supported(self, wrapper):
        with pytest.raises(NotImplementedError):
            wrapper(mx.zeros((1, 1, 3, 224, 224)))

    def test_init_loads_the_weights_file(self, tmp_path, monkeypatch):
        from hunyuanpaintpbr_mlx.unet import modules_mlx

        small = DINOv2MLX(**SMALL)
        small.pos_embed = mx.random.normal(small.pos_embed.shape)
        path = str(tmp_path / "paint_dino.safetensors")
        small.save_weights(path)
        monkeypatch.setattr(modules_mlx, "DINOv2MLX", lambda: DINOv2MLX(**SMALL))
        loaded = Dino_v2MLX(path)
        assert mx.array_equal(loaded.dino_v2.pos_embed, small.pos_embed).item()
        assert loaded.dino_processor is dino_processor
        assert loaded.dino_v2.training is False


# ---------------------------------------------------------------------------
# Converted weights against facebook/dinov2-giant (both must be cached)
# ---------------------------------------------------------------------------


def _cached(pattern):
    found = glob.glob(os.path.expanduser(os.path.join("~/.cache/huggingface/hub", pattern)))
    return found[0] if found else None


MLX_DINO = os.environ.get("HUNYUAN3D_MLX_WEIGHTS_DIR") and os.path.join(
    os.environ["HUNYUAN3D_MLX_WEIGHTS_DIR"], "paint_dino.safetensors"
) or _cached("models--dgrauet--hunyuan3d-2.1-mlx/snapshots/*/paint_dino.safetensors")
HF_DINO = _cached("models--facebook--dinov2-giant/snapshots/*/model.safetensors")


@pytest.mark.skipif(not (MLX_DINO and os.path.exists(MLX_DINO) and HF_DINO), reason="needs both DINOv2 weights cached")
@pytest.mark.parametrize("dtype,tolerance", [(mx.float32, 2e-3), (mx.float16, 6e-3)])
def test_converted_giant_matches_the_reference_tokens(dtype, tolerance):
    """The 257 tokens the reference wrapper feeds the UNet, at full scale.

    The oracle runs in float32; the reference runs DINOv2 in fp16, as the
    port does, so fp16 only has to stay close.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    image = Image.open(os.path.join(os.path.dirname(__file__), "..", "assets", "case_2", "image.png"))
    image = image.resize((512, 512))
    white_bg = Image.new("RGB", image.size, (255, 255, 255))
    white_bg.paste(image, mask=image.getchannel("A"))

    hf = transformers.AutoModel.from_pretrained(os.path.dirname(HF_DINO)).eval()
    with torch.no_grad():
        pixel_values = torch.from_numpy(dino_processor(white_bg)).permute(0, 3, 1, 2)
        expected = hf(pixel_values)[0].numpy()
    del hf

    wrapper = Dino_v2MLX(MLX_DINO)
    wrapper.set_dtype(dtype)
    got = np.array(wrapper(white_bg).astype(mx.float32))
    assert got.shape == expected.shape == (1, 257, 1536)
    assert np.abs(got - expected).mean() / np.abs(expected).mean() < tolerance
