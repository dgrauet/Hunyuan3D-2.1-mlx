"""Tests for the conditioning of ``generate_multiview_pbr`` (no weights needed).

A stand-in model records what the VAE, the UNet and the DINO projection
receive, to check the statements ported from ``hunyuanpaintpbr/pipeline.py``:
posterior sampling in ``encode_images``, the DINO states of the three
classifier-free guidance batches, the two random streams, the voxel indices
of the position RoPE and the quantization of the decoded images.
"""

import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.inference import cam_mapping, encode_images, generate_multiview_pbr  # noqa: E402
from hunyuanpaintpbr_mlx.unet.voxel_indices import calc_multires_voxel_idxs  # noqa: E402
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
        self.decode_value = 0.0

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
        dec = mx.full((z.shape[0], z.shape[1] * 8, z.shape[2] * 8, 3), self.decode_value, dtype=z.dtype)
        return (dec,) if not return_dict else SimpleNamespace(sample=dec)


class FakeUNet:
    def __init__(self, in_channels=12):
        self.in_channels = in_channels
        self.calls = []

    def __call__(self, x, t, text, **kwargs):
        self.calls.append(SimpleNamespace(x=x, t=t, text=text, kwargs=kwargs))
        return mx.zeros((*x.shape[:-1], 4), dtype=x.dtype)


class ConstantUNet(FakeUNet):
    """Predicts a constant that depends on whether reference features are given."""

    UNCOND, REF = 0.25, 1.0

    def __call__(self, x, t, text, **kwargs):
        super().__call__(x, t, text, **kwargs)
        value = self.REF if "ref_features" in kwargs else self.UNCOND
        return mx.full((*x.shape[:-1], 4), value, dtype=x.dtype)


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

    @pytest.mark.parametrize("level", [100.75, 37.6, 254.7])
    def test_images_are_rounded_to_8_bits(self, model, level):
        """``VaeImageProcessor.numpy_to_pil`` rounds; a plain cast truncates."""
        model.vae.decode_value = (level / 255.0 - 0.5) * 2.0
        out = _generate(model)
        for image in out["albedo"] + out["mr"]:
            assert (image == round(level)).all()

    def test_decoded_images_are_clipped(self, model):
        model.vae.decode_value = 3.0
        assert all((image == 255).all() for image in _generate(model)["albedo"])
        model.vae.decode_value = -3.0
        assert all((image == 0).all() for image in _generate(model)["mr"])


class TestPositionVoxelIndices:
    def test_come_from_the_fp16_position_maps_at_the_latent_resolutions(self, model):
        """modules.py:991-995: grids H .. H/8 and voxels 8H .. H, H the latent size."""
        inputs = _inputs()
        _generate(model)
        H = VIEW_SIZE // 8
        position_maps = np.stack(inputs["position_maps"]).astype(np.float16).transpose(0, 3, 1, 2)[None]
        expected = calc_multires_voxel_idxs(
            position_maps, [H, H // 2, H // 4, H // 8], [H * 8, H * 4, H * 2, H]
        )
        for call in model.unet.calls:
            seen = call.kwargs["position_voxel_indices"]
            assert list(seen) == [N_VIEWS * g * g for g in (H, H // 2, H // 4, H // 8)]
            for length in expected:
                assert seen[length]["voxel_resolution"] == expected[length]["voxel_resolution"]
                assert mx.array_equal(seen[length]["voxel_indices"], expected[length]["voxel_indices"]).item()

    def test_the_encoded_position_maps_are_not_the_edited_ones(self, model):
        """The voxel indices zero the background of their copy, after the VAE saw the maps."""
        inputs = _inputs()
        inputs["position_maps"][0][:8, :8] = 1.0
        mx.random.seed(0)
        generate_multiview_pbr(model, **inputs)
        position = model.vae.encoded[2]
        assert position[0, :8, :8].min().item() == 1.0


class TestCamMapping:
    def test_reference_values(self):
        assert cam_mapping(0) == 1.0
        assert cam_mapping(45) == 1.5
        assert cam_mapping(90) == cam_mapping(180) == cam_mapping(329) == 2.0
        assert cam_mapping(330) == pytest.approx(4 / 3)
        # The reference does not wrap the azimuth.
        assert cam_mapping(-90) == 6.0

    @pytest.mark.parametrize("camera_azims,scales", [(None, [1.0, 1.0]), ([0, 90], [1.0, 2.0])])
    def test_guidance_uses_the_view_scale(self, model, camera_azims, scales):
        """uncond + g * s * (ref - uncond) + g * s * (full - ref), s = 1 without azimuths.

        The reference wrapper passes no camera_azims.
        """
        model.unet = ConstantUNet()
        model.scheduler.step = lambda model_output, timestep, sample: model_output
        _generate(model, camera_azims=camera_azims)
        guided = mx.concatenate(model.vae.decoded, axis=0) * FakeVAE.scaling_factor
        uncond, ref = ConstantUNet.UNCOND, ConstantUNet.REF
        for index, scale in enumerate(scales * 2):  # albedo views, then mr views
            expected = uncond + 3.0 * scale * (ref - uncond)
            assert np.allclose(np.array(guided[index]), expected, rtol=2e-3)
