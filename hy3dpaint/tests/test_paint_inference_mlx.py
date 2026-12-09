"""Tests for the conditioning of ``generate_multiview_pbr`` (no weights needed).

A stand-in model records what the VAE, the UNet and the DINO projection
receive, to check the statements ported from ``hunyuanpaintpbr/pipeline.py``:
posterior sampling in ``encode_images``, the DINO states of the three
classifier-free guidance batches, and the two random streams.
"""

import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.inference import encode_images, generate_multiview_pbr  # noqa: E402
from hunyuanpaintpbr_mlx.vae_mlx import DiagonalGaussianDistribution  # noqa: E402

VIEW_SIZE = 64
N_VIEWS = 2
STD = 0.5


class FakeVAE:
    """Posterior mean: the image subsampled by 8 (4 channels); std: 0.5."""

    scaling_factor = 0.18215

    def __init__(self, dtype=mx.float16):
        self.quant_conv = SimpleNamespace(weight=mx.zeros((1,), dtype=dtype))
        self.encoded = []
        self.decoded = []

    @staticmethod
    def mean_of(x):
        sub = x[:, ::8, ::8, :]
        return mx.concatenate([sub, sub[..., :1]], axis=-1)

    def encode(self, x):
        self.encoded.append(x)
        mean = self.mean_of(x)
        logvar = mx.full(mean.shape, 2 * float(np.log(STD)), dtype=mean.dtype)
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(mx.concatenate([mean, logvar], axis=-1)))

    def decode(self, z, return_dict=True):
        self.decoded.append(z)
        dec = mx.zeros((z.shape[0], z.shape[1] * 8, z.shape[2] * 8, 3), dtype=z.dtype)
        return (dec,) if not return_dict else SimpleNamespace(sample=dec)


class FakeUNet:
    def __init__(self, in_channels=12):
        self.in_channels = in_channels
        self.calls = []

    def __call__(self, x, t, text, **kwargs):
        self.calls.append(SimpleNamespace(x=x, t=t, text=text, kwargs=kwargs))
        return mx.zeros((*x.shape[:-1], 4), dtype=x.dtype)


class FakeScheduler:
    """Two steps; ``step`` returns the sample unchanged."""

    def set_timesteps(self, num_inference_steps):
        self.timesteps = [10, 5][:num_inference_steps]

    def step(self, model_output, timestep, sample):
        return sample


def image_proj(dino_hidden_states):
    # Like the real projection, it does not map zeros to zeros.
    return dino_hidden_states[..., :8] + 1


@pytest.fixture
def model():
    return SimpleNamespace(
        vae=FakeVAE(),
        unet=FakeUNet(),
        unet_dual=FakeUNet(in_channels=4),
        image_proj=image_proj,
        learned_text_clip={k: mx.zeros((77, 1024), dtype=mx.float16) for k in ("albedo", "mr", "ref")},
        scheduler=FakeScheduler(),
    )


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    maps = [rng.integers(0, 256, (VIEW_SIZE, VIEW_SIZE, 3), dtype=np.uint8) for _ in range(2 * N_VIEWS)]
    return dict(
        normal_maps=[m.astype(np.float32) / 255.0 for m in maps[:N_VIEWS]],
        position_maps=[m.astype(np.float32) / 255.0 for m in maps[N_VIEWS:]],
        reference_image=rng.integers(0, 256, (VIEW_SIZE, VIEW_SIZE, 3), dtype=np.uint8),
        dino_hidden_states=mx.array(rng.normal(size=(1, 5, 16)).astype(np.float16)),
        num_inference_steps=2,
        view_size=VIEW_SIZE,
    )


def _generate(model, global_seed=0, **overrides):
    mx.random.seed(global_seed)
    return generate_multiview_pbr(model, **{**_inputs(), **overrides})


class TestEncodeImages:
    def test_latents_are_a_scaled_posterior_sample(self, model):
        images = mx.random.uniform(shape=(1, 3, VIEW_SIZE, VIEW_SIZE, 3)).astype(mx.float16)
        mx.random.seed(5)
        latents = encode_images(model, images)

        flat = (images.reshape(3, VIEW_SIZE, VIEW_SIZE, 3) - 0.5) * 2.0
        mean = FakeVAE.mean_of(flat)
        mx.random.seed(5)
        noise = mx.random.normal(mean.shape, dtype=mx.float16)
        expected = (mean + STD * noise) * FakeVAE.scaling_factor
        assert latents.shape == (1, 3, 8, 8, 4) and latents.dtype == mx.float16
        assert mx.array_equal(latents[0], expected).item()
        # Not the posterior mean.
        assert not mx.allclose(latents[0], mean * FakeVAE.scaling_factor, atol=1e-3).item()

    def test_images_go_to_the_vae_in_its_dtype_and_range(self, model):
        images = mx.random.uniform(shape=(1, 2, VIEW_SIZE, VIEW_SIZE, 3))  # float32
        encode_images(model, images)
        (seen,) = model.vae.encoded
        assert seen.dtype == mx.float16 and seen.shape == (2, VIEW_SIZE, VIEW_SIZE, 3)
        assert mx.allclose(seen, ((images[0] - 0.5) * 2.0).astype(mx.float16)).item()
        assert seen.min().item() >= -1 and seen.max().item() <= 1


class TestConditioning:
    def test_encodes_reference_then_normals_then_positions(self, model):
        """The order the reference draws its three posterior samples in."""
        inputs = _inputs()
        _generate(model)
        ref, normal, position = model.vae.encoded
        assert ref.shape[0] == 1 and normal.shape[0] == position.shape[0] == N_VIEWS

        def scaled(img):
            return (mx.array(img.astype(np.float16)) - 0.5) * 2.0

        assert mx.array_equal(ref[0], scaled(inputs["reference_image"] / 255.0)).item()
        assert mx.array_equal(normal[1], scaled(inputs["normal_maps"][1])).item()
        assert mx.array_equal(position[0], scaled(inputs["position_maps"][0])).item()

    def test_uncond_and_ref_batches_attend_to_projected_zero_states(self, model):
        """pipeline.py:307-312 zeroes the DINO states before the projection."""
        inputs = _inputs()
        _generate(model)
        # (uncond, ref, full) per step; the reference-feature pass runs on
        # the dual-stream UNet.
        calls = model.unet.calls
        assert len(calls) == 2 * 3 and len(model.unet_dual.calls) == 1
        n = 2 * N_VIEWS
        proj_zero = image_proj(mx.zeros_like(inputs["dino_hidden_states"]))
        proj_full = image_proj(inputs["dino_hidden_states"])
        for step in range(2):
            uncond, ref, full = calls[3 * step : 3 * step + 3]
            for call, expected in ((uncond, proj_zero), (ref, proj_zero), (full, proj_full)):
                dino = call.kwargs["dino_features"]
                assert dino.shape == (n, 5, 8) and dino.dtype == mx.float16
                assert mx.array_equal(dino, mx.broadcast_to(expected, dino.shape)).item()
            assert "ref_features" not in uncond.kwargs
            assert "ref_features" in ref.kwargs and "ref_features" in full.kwargs
        assert not mx.array_equal(proj_zero, mx.zeros_like(proj_zero)).item()

    def test_reference_feature_pass_gets_the_sampled_reference_latent(self, model):
        _generate(model, global_seed=3)
        ref_image = model.vae.encoded[0]
        mx.random.seed(3)
        noise = mx.random.normal((1, 8, 8, 4), dtype=mx.float16)
        expected = (FakeVAE.mean_of(ref_image) + STD * noise) * FakeVAE.scaling_factor
        (first,) = model.unet_dual.calls
        assert mx.array_equal(first.x, expected).item()

    def test_unet_inputs_are_fp16(self, model):
        _generate(model)
        for call in model.unet.calls + model.unet_dual.calls:
            assert call.x.dtype == mx.float16

    def test_reference_feature_pass_without_a_dual_unet_stays_fp16(self, model):
        """The main UNet then takes the reference latent padded to 12 channels."""
        model.unet_dual = None
        _generate(model)
        first = model.unet.calls[0]
        assert first.x.shape[-1] == 12 and first.x.dtype == mx.float16


class TestRandomStreams:
    def _first_step_input(self, model, **kwargs):
        model.unet.calls.clear()
        _generate(model, **kwargs)
        return model.unet.calls[0].x

    def test_initial_latents_come_from_the_seed_only(self, model):
        """The reference draws them from ``generator``, not the global stream."""
        x = self._first_step_input(model, global_seed=0, seed=0)
        expected = mx.random.normal((2 * N_VIEWS, 8, 8, 4), dtype=mx.float16, key=mx.random.key(0))
        assert mx.array_equal(x[..., :4], expected).item()

        other_global = self._first_step_input(model, global_seed=9, seed=0)
        assert mx.array_equal(other_global[..., :4], x[..., :4]).item()
        other_seed = self._first_step_input(model, global_seed=0, seed=1)
        assert not mx.array_equal(other_seed[..., :4], x[..., :4]).item()

    def test_posterior_samples_come_from_the_global_stream(self, model):
        x = self._first_step_input(model, global_seed=0, seed=0)
        same = self._first_step_input(model, global_seed=0, seed=0)
        other_global = self._first_step_input(model, global_seed=9, seed=0)
        other_seed = self._first_step_input(model, global_seed=0, seed=1)
        # Channels 4: are the normal and position latents.
        assert mx.array_equal(same[..., 4:], x[..., 4:]).item()
        assert not mx.array_equal(other_global[..., 4:], x[..., 4:]).item()
        assert mx.array_equal(other_seed[..., 4:], x[..., 4:]).item()


class TestDecode:
    def test_latents_are_divided_by_the_scaling_factor(self, model):
        out = _generate(model, seed=0)
        latents = mx.random.normal((2 * N_VIEWS, 8, 8, 4), dtype=mx.float16, key=mx.random.key(0))
        decoded = mx.concatenate(model.vae.decoded, axis=0)
        assert mx.array_equal(decoded, latents / FakeVAE.scaling_factor).item()
        assert set(out) == {"albedo", "mr"}
        for images in out.values():
            assert len(images) == N_VIEWS
            assert all(im.shape == (VIEW_SIZE, VIEW_SIZE, 3) and im.dtype == np.uint8 for im in images)
