"""Tests for the rotary embedding, the DINO projection and the UniPC scheduler.

The attention processors and the 2.5D transformer block are covered in
``test_unet_2p5d_mlx.py``.
"""

import sys
import os

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.unet.attn_processor_mlx import RotaryEmbedding
from hunyuanpaintpbr_mlx.unet.modules_mlx import ImageProjModel
from hunyuanpaintpbr_mlx.scheduler_mlx import (
    SchedulerConfig,
    SchedulerOutput,
    UniPCMultistepSchedulerMLX,
)


# ---------------------------------------------------------------------------
# RotaryEmbedding
# ---------------------------------------------------------------------------

class TestRotaryEmbedding:
    def test_1d_shape(self):
        pos = mx.arange(32)
        cos, sin = RotaryEmbedding.get_1d_rotary_pos_embed(96, pos)
        assert cos.shape == (32, 96)
        assert sin.shape == (32, 96)

    def test_1d_values_normalized(self):
        pos = mx.arange(16)
        cos, sin = RotaryEmbedding.get_1d_rotary_pos_embed(64, pos)
        mx.synchronize()
        # cos^2 + sin^2 should be 1 for each position
        magnitude = np.array(cos * cos + sin * sin)
        np.testing.assert_allclose(magnitude, 1.0, atol=1e-5)

    def test_3d_shape(self):
        position = mx.zeros((2, 100, 3), dtype=mx.int32)
        cos, sin = RotaryEmbedding.get_3d_rotary_pos_embed(position, 96, 128)
        assert cos.shape == (2, 100, 96)
        assert sin.shape == (2, 100, 96)

    def test_apply_rotary_preserves_shape(self):
        x = mx.random.normal((2, 8, 64, 96))  # batch, heads, tokens, head_dim
        position = mx.zeros((2, 64, 3), dtype=mx.int32)
        cos, sin = RotaryEmbedding.get_3d_rotary_pos_embed(position, 96, 128)  # batch, tokens, head_dim
        result = RotaryEmbedding.apply_rotary_emb(x, (cos, sin))
        assert result.shape == x.shape

    def test_apply_rotary_keeps_the_dtype_and_the_norm(self):
        """A rotation of each pair of channels, computed in float32 and cast back."""
        x = mx.random.normal((2, 4, 16, 16)).astype(mx.float16)
        position = mx.array(np.random.default_rng(0).integers(0, 32, (2, 16, 3)).astype(np.int32))
        cos, sin = RotaryEmbedding.get_3d_rotary_pos_embed(position, 16, 32)
        assert cos.dtype == sin.dtype == mx.float32
        result = RotaryEmbedding.apply_rotary_emb(x, (cos, sin))
        assert result.dtype == mx.float16
        pairs = lambda a: np.array(a.astype(mx.float32)).reshape(2, 4, 16, 8, 2)  # noqa: E731
        np.testing.assert_allclose(
            np.linalg.norm(pairs(result), axis=-1), np.linalg.norm(pairs(x), axis=-1), atol=5e-3
        )

    def test_3d_embedding_is_a_lookup_per_axis(self):
        """x and y share a table of 3/8 of the channels each, z has the last 2/8."""
        position = mx.array([[[3, 5, 7], [5, 3, 7]]], dtype=mx.int32)
        cos, _ = RotaryEmbedding.get_3d_rotary_pos_embed(position, 16, 32)
        cos = np.array(cos)[0]
        assert np.allclose(cos[0, :6], cos[1, 6:12]) and np.allclose(cos[0, 6:12], cos[1, :6])
        assert np.allclose(cos[0, 12:], cos[1, 12:])
        assert not np.allclose(cos[0, :6], cos[0, 6:12])


# ---------------------------------------------------------------------------
# ImageProjModel
# ---------------------------------------------------------------------------

class TestImageProjModel:
    def test_output_shape(self):
        model = ImageProjModel(
            cross_attention_dim=768,
            clip_embeddings_dim=1536,
            clip_extra_context_tokens=4,
        )
        x = mx.random.normal((1, 100, 1536))
        out = model(x)
        mx.synchronize()
        assert out.shape == (1, 400, 768)  # 100 * 4 = 400

    def test_2d_input(self):
        model = ImageProjModel(
            cross_attention_dim=768,
            clip_embeddings_dim=1536,
            clip_extra_context_tokens=4,
        )
        x = mx.random.normal((50, 1536))
        out = model(x)
        mx.synchronize()
        assert out.shape == (50, 4, 768)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

class TestUniPCScheduler:
    def test_set_timesteps(self):
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(15)
        assert len(sched.timesteps) == 15
        assert sched.timesteps[0] > sched.timesteps[-1]  # descending

    def test_step_shape(self):
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(15)
        sample = mx.random.normal((4, 4, 64, 64))
        noise_pred = mx.random.normal((4, 4, 64, 64))
        t = sched.timesteps[0]
        result = sched.step(noise_pred, t, sample)
        assert isinstance(result, SchedulerOutput)
        assert result.prev_sample.shape == (4, 4, 64, 64)

    def test_step_returns_a_tuple_without_return_dict(self):
        """What the pipeline asks for: ``step(..., return_dict=False)[0]``."""
        outs = []
        for return_dict in (True, False):
            sched = UniPCMultistepSchedulerMLX()
            sched.set_timesteps(15)
            mx.random.seed(0)
            sample = mx.random.normal((1, 8, 8, 4))
            noise_pred = mx.random.normal((1, 8, 8, 4))
            outs.append(sched.step(noise_pred, sched.timesteps[0], sample, return_dict=return_dict))
        assert isinstance(outs[1], tuple) and len(outs[1]) == 1
        assert mx.array_equal(outs[0].prev_sample, outs[1][0]).item()

    def test_from_config_overrides_and_keeps_the_rest(self):
        """``UniPCMultistepScheduler.from_config(config, timestep_spacing="trailing")`` in the wrapper."""
        base = UniPCMultistepSchedulerMLX(SchedulerConfig(timestep_spacing="linspace", solver_order=3))
        sched = UniPCMultistepSchedulerMLX.from_config(base.config, timestep_spacing="trailing")
        assert sched.config.timestep_spacing == "trailing" and sched.config.solver_order == 3
        assert base.config.timestep_spacing == "linspace"
        assert sched.config.prediction_type == "v_prediction"

    def test_multi_step_denoising(self):
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(5)
        sample = mx.random.normal((1, 4, 8, 8))
        for t in sched.timesteps:
            noise = mx.random.normal(sample.shape)
            sample = sched.step(noise, int(t), sample).prev_sample
        mx.synchronize()
        assert sample.shape == (1, 4, 8, 8)
        # After denoising, values should be finite
        assert not mx.isnan(sample).any().item()

    def test_sigmas_follow_the_trailing_timesteps(self):
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(15)
        assert sched.timesteps.tolist() == [
            999, 932, 866, 799, 732, 666, 599, 532, 466, 399, 332, 266, 199, 132, 66,
        ]
        sigmas = np.asarray(sched.sigmas)
        assert sigmas.shape == (16,)
        assert np.all(np.diff(sigmas) < 0)
        assert sigmas[-1] == 0.0
        # Zero terminal SNR: alphas_cumprod[-1] is pinned to 2**-24.
        np.testing.assert_allclose(sigmas[0], 4096.0, rtol=1e-4)

    def test_single_step_returns_the_x0_prediction(self):
        """With one step the predictor jumps to sigma 0, i.e. to x0."""
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(1)
        sample = mx.random.normal((1, 4, 8, 8))
        v_pred = mx.random.normal((1, 4, 8, 8))
        out = sched.step(v_pred, int(sched.timesteps[0]), sample).prev_sample

        sigma = float(sched.sigmas[0])
        alpha_t = 1.0 / (sigma**2 + 1.0) ** 0.5
        sigma_t = sigma * alpha_t
        expected = alpha_t * np.array(sample) - sigma_t * np.array(v_pred)
        np.testing.assert_allclose(np.array(out), expected, atol=1e-5)

    def test_step_depends_on_the_previous_model_output(self):
        """UniPC is a multistep solver: a first-order (DDIM) step is not."""
        rng = np.random.default_rng(0)
        sample = mx.array(rng.standard_normal((1, 4, 8, 8)).astype(np.float32))
        v_now = mx.array(rng.standard_normal((1, 4, 8, 8)).astype(np.float32))

        outs = []
        for seed in (1, 2):
            sched = UniPCMultistepSchedulerMLX()
            sched.set_timesteps(5)
            v_first = mx.array(
                np.random.default_rng(seed).standard_normal((1, 4, 8, 8)).astype(np.float32)
            )
            sched.step(v_first, int(sched.timesteps[0]), sample)
            outs.append(np.array(sched.step(v_now, int(sched.timesteps[1]), sample).prev_sample))
        assert np.abs(outs[0] - outs[1]).max() > 1e-3

    def test_step_keeps_fp16(self):
        """fp32 schedule scalars must not upcast fp16 latents."""
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(4)
        sample = mx.random.normal((1, 4, 8, 8)).astype(mx.float16)
        for t in sched.timesteps:
            v_pred = mx.random.normal((1, 4, 8, 8)).astype(mx.float16)
            sample = sched.step(v_pred, t, sample, return_dict=False)[0]
            assert sample.dtype == mx.float16
        assert not mx.isnan(sample).any().item()

    @pytest.mark.parametrize("num_inference_steps", [5, 15])
    @pytest.mark.parametrize("solver_order", [2, 3])
    def test_matches_diffusers_unipc(self, num_inference_steps, solver_order):
        """Step-for-step parity with the reference sampler (dev-only deps).

        The reference is built like ``utils/multiview_utils.py``: the
        checkpoint's DDIM config handed to ``UniPCMultistepScheduler``.
        """
        torch = pytest.importorskip("torch")
        diffusers = pytest.importorskip("diffusers")

        ddim = diffusers.DDIMScheduler(
            beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085,
            clip_sample=False, num_train_timesteps=1000,
            prediction_type="v_prediction", set_alpha_to_one=True, steps_offset=1,
            timestep_spacing="trailing", rescale_betas_zero_snr=True,
        )
        reference = diffusers.UniPCMultistepScheduler.from_config(
            ddim.config, timestep_spacing="trailing", solver_order=solver_order,
        )
        reference.set_timesteps(num_inference_steps)
        sched = UniPCMultistepSchedulerMLX(SchedulerConfig(solver_order=solver_order))
        sched.set_timesteps(num_inference_steps)

        assert sched.timesteps.tolist() == reference.timesteps.tolist()
        np.testing.assert_allclose(
            np.asarray(sched.sigmas), reference.sigmas.numpy(), rtol=1e-5
        )

        # Exact denoiser of +-1 data, E[x0 | x_t] = tanh(alpha x / sigma^2):
        # nonlinear enough for the second-order terms to matter.
        alphas_cumprod = reference.alphas_cumprod.numpy().astype(np.float64)
        rng = np.random.default_rng(0)
        noise = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)
        sample_pt, sample_mx = torch.from_numpy(noise), mx.array(noise)
        for t in reference.timesteps:
            alpha_t = np.sqrt(alphas_cumprod[int(t)])
            sigma_t = np.sqrt(1.0 - alphas_cumprod[int(t)])
            x = sample_pt.numpy().astype(np.float64)
            x0_hat = np.tanh(alpha_t * x / sigma_t**2)
            v_pred = ((alpha_t * x - x0_hat) / sigma_t).astype(np.float32)
            sample_pt = reference.step(torch.from_numpy(v_pred), t, sample_pt).prev_sample
            sample_mx = sched.step(mx.array(v_pred), int(t), sample_mx).prev_sample
            np.testing.assert_allclose(
                np.array(sample_mx), sample_pt.numpy(), rtol=0, atol=2e-5
            )

    def test_scale_model_input_identity(self):
        sched = UniPCMultistepSchedulerMLX()
        sample = mx.ones((1, 4, 8, 8))
        result = sched.scale_model_input(sample, 500)
        np.testing.assert_array_equal(np.array(result), np.array(sample))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

