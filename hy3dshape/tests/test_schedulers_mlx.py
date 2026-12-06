"""Tests for the MLX flow-matching scheduler (Stage 1).

Hunyuan3D's scheduler runs *reversed* relative to diffusers: sigmas ascend
from 0 to 1 and a terminal ``1.0`` is appended so the last Euler step is a
no-op. A diffusers-convention scheduler (terminal ``0.0``) turns that last
step into ``dt = -1`` and collapses the latents to a flat SDF.
"""

import importlib.util
import os

import mlx.core as mx
import numpy as np
import pytest

_PKG_DIR = os.path.join(os.path.dirname(__file__), "..", "hy3dshape")


def _load(filename, name):
    """Load a module by path: the package ``__init__`` imports PyTorch."""
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_PKG_DIR, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scheduler_cls():
    return _load("schedulers_mlx.py", "schedulers_mlx").FlowMatchEulerDiscreteScheduler


def _pipeline_sigmas(num_inference_steps):
    # Same schedule ShapePipeline.__call__ builds (pipelines.py: "we start from 0").
    return np.linspace(0, 1, num_inference_steps)


@pytest.mark.parametrize("num_inference_steps", [2, 5, 50])
def test_terminal_sigma_is_one(scheduler_cls, num_inference_steps):
    scheduler = scheduler_cls(num_train_timesteps=1000, shift=1.0)
    scheduler.set_timesteps(
        num_inference_steps, sigmas=_pipeline_sigmas(num_inference_steps)
    )

    sigmas = np.array(scheduler.sigmas)
    assert sigmas.shape == (num_inference_steps + 1,)
    assert sigmas[-1] == 1.0
    np.testing.assert_allclose(
        sigmas[:-1], _pipeline_sigmas(num_inference_steps), rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        np.array(scheduler.timesteps), sigmas[:-1] * 1000, rtol=0, atol=1e-4
    )


def test_last_step_is_a_noop(scheduler_cls):
    num_inference_steps = 5
    scheduler = scheduler_cls()
    scheduler.set_timesteps(
        num_inference_steps, sigmas=_pipeline_sigmas(num_inference_steps)
    )

    sample = mx.zeros((1, 4, 8))
    velocity = mx.ones((1, 4, 8))
    trajectory = []
    for t in scheduler.timesteps:
        sample = scheduler.step(velocity, t, sample)
        trajectory.append(float(sample[0, 0, 0]))

    # dt = 0.25 for the first four steps, then 1.0 - 1.0 = 0 for the last.
    np.testing.assert_allclose(trajectory, [0.25, 0.5, 0.75, 1.0, 1.0], atol=1e-6)


def test_default_schedule_ascends(scheduler_cls):
    scheduler = scheduler_cls(num_train_timesteps=1000)
    scheduler.set_timesteps(10)

    sigmas = np.array(scheduler.sigmas)
    assert np.all(np.diff(sigmas) >= 0)
    np.testing.assert_allclose(sigmas[0], 0.001, atol=1e-7)
    assert sigmas[-2] == 1.0 and sigmas[-1] == 1.0


def test_shift_is_applied(scheduler_cls):
    shift = 3.0
    scheduler = scheduler_cls(shift=shift)
    raw = _pipeline_sigmas(8)
    scheduler.set_timesteps(8, sigmas=raw)

    expected = shift * raw / (1 + (shift - 1) * raw)
    np.testing.assert_allclose(np.array(scheduler.sigmas)[:-1], expected, atol=1e-6)
    assert float(scheduler.sigmas[-1]) == 1.0


def test_step_returns_model_dtype(scheduler_cls):
    """fp32 sigmas must not leak fp32 latents into an fp16 pipeline."""
    scheduler = scheduler_cls()
    scheduler.set_timesteps(4, sigmas=_pipeline_sigmas(4))

    sample = mx.zeros((1, 2, 2), dtype=mx.float16)
    velocity = mx.ones((1, 2, 2), dtype=mx.float16)
    out = scheduler.step(velocity, scheduler.timesteps[0], sample)
    assert out.dtype == mx.float16


def test_pipeline_uses_the_reversed_scheduler():
    """The pipeline must not fall back to a diffusers-convention scheduler."""
    with open(os.path.join(_PKG_DIR, "pipeline_mlx.py")) as f:
        source = f.read()
    assert "from .schedulers_mlx import FlowMatchEulerDiscreteScheduler" in source
    assert "from mlx_arsenal.diffusion import FlowMatchEulerDiscreteScheduler" not in source


@pytest.mark.parametrize("shift", [1.0, 3.0])
def test_matches_pytorch_reference(scheduler_cls, shift):
    """Step-for-step parity with upstream ``schedulers.py`` (dev-only deps)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    reference_cls = _load("schedulers.py", "schedulers_pt").FlowMatchEulerDiscreteScheduler

    num_inference_steps = 20
    raw = _pipeline_sigmas(num_inference_steps)
    reference = reference_cls(num_train_timesteps=1000, shift=shift)
    reference.set_timesteps(sigmas=raw)
    scheduler = scheduler_cls(num_train_timesteps=1000, shift=shift)
    scheduler.set_timesteps(num_inference_steps, sigmas=raw)

    np.testing.assert_allclose(
        np.array(scheduler.sigmas), reference.sigmas.numpy(), rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        np.array(scheduler.timesteps), reference.timesteps.numpy(), rtol=0, atol=1e-4
    )

    rng = np.random.default_rng(0)
    sample = rng.standard_normal((1, 16, 8)).astype(np.float32)
    sample_pt, sample_mx = torch.from_numpy(sample), mx.array(sample)
    for i in range(num_inference_steps):
        velocity = rng.standard_normal((1, 16, 8)).astype(np.float32)
        sample_pt = reference.step(
            torch.from_numpy(velocity), reference.timesteps[i], sample_pt
        ).prev_sample
        sample_mx = scheduler.step(mx.array(velocity), scheduler.timesteps[i], sample_mx)
    np.testing.assert_allclose(np.array(sample_mx), sample_pt.numpy(), rtol=0, atol=1e-5)
