"""Tests for MLX diffusion model components (Phase 1 + Phase 2)."""

import sys
import os

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.unet.attn_processor_mlx import (
    ImageProjModel,
    PoseRoPEAttnProcessor,
    RefAttnProcessor,
    RotaryEmbedding,
    SelfAttnProcessor,
    reshape_for_attention,
    reshape_from_attention,
    scaled_dot_product_attention,
)
from hunyuanpaintpbr_mlx.scheduler_mlx import (
    SchedulerConfig,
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
        x = mx.random.normal((2, 8, 64, 96))
        pos = mx.arange(64)
        cos, sin = RotaryEmbedding.get_1d_rotary_pos_embed(96, pos)
        result = RotaryEmbedding.apply_rotary_emb(x, (cos, sin))
        assert result.shape == x.shape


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
# Attention utilities
# ---------------------------------------------------------------------------

class TestAttentionUtils:
    def test_reshape_roundtrip(self):
        x = mx.random.normal((2, 64, 768))
        reshaped = reshape_for_attention(x, 8)
        assert reshaped.shape == (2, 8, 64, 96)  # 768/8 = 96
        back = reshape_from_attention(reshaped)
        assert back.shape == (2, 64, 768)
        mx.synchronize()
        np.testing.assert_allclose(np.array(back), np.array(x), atol=1e-5)

    def test_sdpa_shape(self):
        q = mx.random.normal((2, 8, 64, 96))
        k = mx.random.normal((2, 8, 32, 96))
        v = mx.random.normal((2, 8, 32, 96))
        out = scaled_dot_product_attention(q, k, v)
        mx.synchronize()
        assert out.shape == (2, 8, 64, 96)

    def test_sdpa_self_attention(self):
        q = mx.random.normal((1, 1, 4, 8))
        out = scaled_dot_product_attention(q, q, q)
        mx.synchronize()
        assert out.shape == (1, 1, 4, 8)


# ---------------------------------------------------------------------------
# Attention Processors
# ---------------------------------------------------------------------------

class TestSelfAttnProcessor:
    def test_output_shape(self):
        import mlx.nn as nn
        proc = SelfAttnProcessor(query_dim=768, num_heads=8, pbr_settings=("albedo", "mr"))
        to_q = nn.Linear(768, 768)
        to_k = nn.Linear(768, 768)
        to_v = nn.Linear(768, 768)
        to_out = nn.Linear(768, 768)
        hs = mx.random.normal((1, 2, 6, 64, 768))
        out = proc(hs, to_q, to_k, to_v, to_out, n_views=6)
        mx.synchronize()
        assert out.shape == (1, 2, 6, 64, 768)


class TestPoseRoPEAttnProcessor:
    def test_output_shape(self):
        proc = PoseRoPEAttnProcessor(query_dim=768, num_heads=8)
        hs = mx.random.normal((2, 384, 768))  # 2 materials, 6*64=384 tokens
        out = proc(hs)
        mx.synchronize()
        assert out.shape == (2, 384, 768)

    def test_with_rope(self):
        proc = PoseRoPEAttnProcessor(query_dim=768, num_heads=8)
        hs = mx.random.normal((2, 384, 768))
        pos_idx = {
            "voxel_indices": mx.zeros((2, 384, 3), dtype=mx.int32),
            "voxel_resolution": 128,
        }
        out = proc(hs, position_indices=pos_idx)
        mx.synchronize()
        assert out.shape == (2, 384, 768)


class TestRefAttnProcessor:
    def test_output_shape(self):
        proc = RefAttnProcessor(query_dim=768, num_heads=8, pbr_settings=("albedo", "mr"))
        hs = mx.random.normal((1, 384, 768))
        ref = mx.random.normal((1, 64, 768))
        out = proc(hs, ref)
        mx.synchronize()
        assert out.shape == (1, 2, 384, 768)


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
        mx.synchronize()
        assert result.shape == (4, 4, 64, 64)

    def test_multi_step_denoising(self):
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(5)
        sample = mx.random.normal((1, 4, 8, 8))
        for t in sched.timesteps:
            noise = mx.random.normal(sample.shape)
            sample = sched.step(noise, int(t), sample)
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
        out = sched.step(v_pred, int(sched.timesteps[0]), sample)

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
            outs.append(np.array(sched.step(v_now, int(sched.timesteps[1]), sample)))
        assert np.abs(outs[0] - outs[1]).max() > 1e-3

    def test_step_keeps_fp16(self):
        """fp32 schedule scalars must not upcast fp16 latents."""
        sched = UniPCMultistepSchedulerMLX()
        sched.set_timesteps(4)
        sample = mx.random.normal((1, 4, 8, 8)).astype(mx.float16)
        for t in sched.timesteps:
            v_pred = mx.random.normal((1, 4, 8, 8)).astype(mx.float16)
            sample = sched.step(v_pred, int(t), sample)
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
            sample_mx = sched.step(mx.array(v_pred), int(t), sample_mx)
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


# ---------------------------------------------------------------------------
# DINO token pooling
# ---------------------------------------------------------------------------

class TestPoolDinoTokens:
    def test_pools_patch_grid_to_16x16(self):
        from hunyuanpaintpbr_mlx.inference import _pool_dino_tokens

        feat = mx.random.normal((1, 1 + 37 * 37, 8))
        out = _pool_dino_tokens(feat)
        assert out.shape == (1, 1 + 16 * 16, 8)
        # CLS token passes through untouched.
        np.testing.assert_array_equal(np.array(out[:, 0]), np.array(feat[:, 0]))

    def test_small_grid_is_returned_unchanged(self):
        from hunyuanpaintpbr_mlx.inference import _pool_dino_tokens

        feat = mx.random.normal((1, 1 + 16 * 16, 8))
        assert _pool_dino_tokens(feat) is feat

    @pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
    def test_keeps_input_dtype(self, dtype):
        """nn.Upsample(mode="linear") returns fp32 for fp16 input.

        An fp32 DINO context upcasts every transformer block of the "full"
        CFG pass, i.e. one UNet forward out of three ran in fp32.
        """
        from hunyuanpaintpbr_mlx.inference import _pool_dino_tokens

        feat = mx.random.normal((1, 1 + 37 * 37, 8)).astype(dtype)
        assert _pool_dino_tokens(feat).dtype == dtype
