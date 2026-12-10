"""Tests for ``HunyuanPaintPipelineMLX`` (no weights needed).

Stand-ins for the VAE, the 2.5D UNet and the scheduler record what they
receive, to check the statements ported from ``hunyuanpaintpbr/pipeline.py``:
the conversion of the images, posterior sampling in ``encode_images``, the
three classifier-free guidance batches and their conditions, the two random
streams, the view-dependent guidance scale and the post-processing of the
decoded images.
"""

import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.diffusers_mlx import (  # noqa: E402
    StableDiffusionPipelineOutput,
    VaeImageProcessor,
    rescale_noise_cfg,
    retrieve_timesteps,
)
from hunyuanpaintpbr_mlx.pipeline_mlx import HunyuanPaintPipelineMLX, to_rgb_image  # noqa: E402
from hunyuanpaintpbr_mlx.unet.modules_mlx import UNet2p5DConditionModelMLX  # noqa: E402
from hunyuanpaintpbr_mlx.unet.unet_mlx import UNet2DConditionModelMLX  # noqa: E402
from hunyuanpaintpbr_mlx.vae_mlx import DiagonalGaussianDistribution  # noqa: E402

VIEW_SIZE = 64
N_VIEWS = 2
STD = 0.5
SCALING_FACTOR = 0.18215


class FakeVAE:
    """Posterior mean: the image subsampled by 8 (4 channels); std: 0.5."""

    def __init__(self, dtype=mx.float16):
        self.config = SimpleNamespace(block_out_channels=(1, 2, 3, 4), scaling_factor=SCALING_FACTOR)
        self.weight = mx.zeros((1,), dtype=dtype)
        self.encoded = []
        self.decoded = []
        self.decode_value = 0.0
        self.in_eval = False

    def parameters(self):
        return {"weight": self.weight}

    def eval(self):
        self.in_eval = True

    @staticmethod
    def mean_of(x):
        sub = x[:, ::8, ::8, :]
        return mx.concatenate([sub, sub[..., :1]], axis=-1)

    def encode(self, x):
        self.encoded.append(x)
        mean = self.mean_of(x)
        logvar = mx.full(mean.shape, 2 * float(np.log(STD)), dtype=mean.dtype)
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(mx.concatenate([mean, logvar], axis=-1)))

    def decode(self, z, return_dict=True, generator=None):
        self.decoded.append(z)
        dec = mx.full((z.shape[0], z.shape[1] * 8, z.shape[2] * 8, 3), self.decode_value, dtype=z.dtype)
        return (dec,) if not return_dict else SimpleNamespace(sample=dec)


class FakeUNet:
    """Stands in for ``UNet2p5DConditionModelMLX``: records its calls, predicts zeros."""

    def __init__(self, dtype=mx.float16):
        self.dtype = dtype
        self.config = SimpleNamespace(in_channels=4, sample_size=8, time_cond_proj_dim=None)
        self.use_ra = True
        self.use_dino = True
        self.use_learned_text_clip = True
        self.pbr_setting = ["albedo", "mr"]
        self.learned_text_clip_albedo = mx.full((77, 1024), 1.0, dtype=dtype)
        self.learned_text_clip_mr = mx.full((77, 1024), 2.0, dtype=dtype)
        self.calls = []
        self.in_eval = False

    def eval(self):
        self.in_eval = True

    def predict(self, sample):
        return mx.zeros(sample.shape, dtype=sample.dtype)

    def __call__(self, sample, timestep, encoder_hidden_states=None, **kwargs):
        self.calls.append(SimpleNamespace(sample=sample, t=timestep, text=encoder_hidden_states, kwargs=kwargs))
        pred = self.predict(sample)
        return (pred.reshape(-1, *pred.shape[3:]),)


class GuidanceUNet(FakeUNet):
    """A constant per guidance batch: unconditional, reference, full."""

    UNCOND, REF, FULL = 0.25, 1.0, 1.5

    def predict(self, sample):
        values = mx.array([self.UNCOND, self.REF, self.FULL][: sample.shape[0]]).astype(sample.dtype)
        return mx.broadcast_to(values.reshape(-1, 1, 1, 1, 1, 1), sample.shape)


class FakeScheduler:
    """Two steps; ``step`` returns the sample unchanged."""

    order = 1
    init_noise_sigma = 1.0

    def __init__(self):
        self.steps = []
        self.scaled = []

    def set_timesteps(self, num_inference_steps):
        self.timesteps = np.array([10, 5][:num_inference_steps])

    def scale_model_input(self, sample, timestep):
        self.scaled.append(timestep)
        return sample

    def step(self, model_output, timestep, sample, return_dict=True):
        self.steps.append(SimpleNamespace(model_output=model_output, t=timestep, sample=sample))
        return (sample,)


class OutputScheduler(FakeScheduler):
    """``step`` returns the guided prediction, so that it reaches the decoder."""

    def step(self, model_output, timestep, sample, return_dict=True):
        return (model_output,)


def _pipeline(unet=None, scheduler=None, vae=None):
    return HunyuanPaintPipelineMLX(
        vae=vae or FakeVAE(),
        text_encoder=None,
        tokenizer=None,
        unet=unet or FakeUNet(),
        scheduler=scheduler or FakeScheduler(),
        feature_extractor=None,
    )


@pytest.fixture
def pipeline():
    return _pipeline()


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    image = lambda: Image.fromarray(rng.integers(0, 256, (VIEW_SIZE, VIEW_SIZE, 3), dtype=np.uint8))  # noqa: E731
    return SimpleNamespace(
        normals=[image() for _ in range(N_VIEWS)],
        positions=[image() for _ in range(N_VIEWS)],
        reference=image(),
        dino=mx.array(rng.normal(size=(1, 5, 16)).astype(np.float16)),
    )


def _generate(pipeline, inputs=None, global_seed=0, seed=0, **overrides):
    """The call of ``multiviewDiffusionNetMLX.forward_one``."""
    inputs = inputs or _inputs()
    mx.random.seed(global_seed)
    kwargs = dict(
        num_inference_steps=2,
        prompt=None,
        sync_condition=None,
        guidance_scale=3.0,
        generator=mx.random.key(seed),
        width=VIEW_SIZE,
        height=VIEW_SIZE,
        num_in_batch=N_VIEWS,
        images_normal=[inputs.normals],
        images_position=[inputs.positions],
        dino_hidden_states=inputs.dino,
    )
    kwargs.update(overrides)
    return pipeline([inputs.reference], **kwargs)


def _scaled(image):
    """What the VAE gets for a PIL image: [0, 1] in fp16, then [-1, 1]."""
    return (mx.array((np.asarray(image, dtype=np.float32) / 255.0).astype(np.float16)) - 0.5) * 2.0


class TestToRgbImage:
    def test_rgb_is_returned_as_it_is(self):
        image = Image.new("RGB", (4, 4), (1, 2, 3))
        assert to_rgb_image(image) is image

    def test_rgba_is_pasted_on_gray(self):
        rgba = Image.new("RGBA", (4, 4), (200, 100, 50, 255))
        rgba.putpixel((0, 0), (200, 100, 50, 0))
        out = to_rgb_image(rgba)
        assert out.mode == "RGB"
        assert out.getpixel((1, 1)) == (200, 100, 50)
        assert out.getpixel((0, 0)) == (127, 127, 127)

    def test_other_modes_are_refused(self):
        with pytest.raises(ValueError):
            to_rgb_image(Image.new("L", (4, 4)))


class TestInit:
    def test_scale_factor_and_image_processor(self, pipeline):
        assert pipeline.vae_scale_factor == 8
        assert isinstance(pipeline.image_processor, VaeImageProcessor)
        assert pipeline.safety_checker is None and pipeline.text_encoder is None

    def test_a_plain_unet_is_wrapped(self):
        """``UNet2p5DConditionModel(self.unet, None, self.scheduler)`` in the reference."""
        unet = UNet2DConditionModelMLX(
            block_out_channels=(32, 64), attention_head_dim=(2, 4), layers_per_block=1, sample_size=8
        )
        scheduler = FakeScheduler()
        pipeline = _pipeline(unet=unet, scheduler=scheduler)
        assert isinstance(pipeline.unet, UNet2p5DConditionModelMLX)
        assert pipeline.unet.unet is unet and pipeline.unet.val_sched is scheduler
        assert pipeline.unet.train_sched is None

    def test_eval_reaches_both_models(self, pipeline):
        pipeline.eval()
        assert pipeline.unet.in_eval and pipeline.vae.in_eval

    def test_set_pbr_settings(self, pipeline):
        pipeline.set_pbr_settings(["albedo"])
        assert pipeline.pbr_settings == ["albedo"]


class TestEncodeImages:
    def test_latents_are_a_scaled_posterior_sample(self, pipeline):
        images = mx.random.uniform(shape=(1, 3, VIEW_SIZE, VIEW_SIZE, 3)).astype(mx.float16)
        mx.random.seed(5)
        latents = pipeline.encode_images(images)

        flat = (images.reshape(3, VIEW_SIZE, VIEW_SIZE, 3) - 0.5) * 2.0
        mean = FakeVAE.mean_of(flat)
        mx.random.seed(5)
        noise = mx.random.normal(mean.shape, dtype=mx.float16)
        expected = (mean + STD * noise) * SCALING_FACTOR
        assert latents.shape == (1, 3, 8, 8, 4) and latents.dtype == mx.float16
        assert mx.array_equal(latents[0], expected).item()
        # Not the posterior mean.
        assert not mx.allclose(latents[0], mean * SCALING_FACTOR, atol=1e-3).item()

    def test_images_go_to_the_vae_in_its_dtype_and_range(self, pipeline):
        images = mx.random.uniform(shape=(1, 2, VIEW_SIZE, VIEW_SIZE, 3))  # float32
        pipeline.encode_images(images)
        (seen,) = pipeline.vae.encoded
        assert seen.dtype == mx.float16 and seen.shape == (2, VIEW_SIZE, VIEW_SIZE, 3)
        assert mx.allclose(seen, ((images[0] - 0.5) * 2.0).astype(mx.float16)).item()
        assert seen.min().item() >= -1 and seen.max().item() <= 1


class TestConditioning:
    def test_encodes_reference_then_normals_then_positions(self, pipeline):
        """The order the reference draws its three posterior samples in."""
        inputs = _inputs()
        _generate(pipeline, inputs)
        ref, normal, position = pipeline.vae.encoded
        assert ref.shape[0] == 1 and normal.shape[0] == position.shape[0] == N_VIEWS
        # np.array(image) / 255.0 in float64 for the reference image, float32 for the maps;
        # the same fp16 values either way.
        expected = (mx.array((np.array(inputs.reference) / 255.0).astype(np.float16)) - 0.5) * 2.0
        assert mx.array_equal(ref[0], expected).item()
        assert mx.array_equal(normal[1], _scaled(inputs.normals[1])).item()
        assert mx.array_equal(position[0], _scaled(inputs.positions[0])).item()

    def test_maps_with_alpha_are_composited_on_white(self, pipeline):
        """``convert_pil_list_to_tensor``."""
        inputs = _inputs()
        rgba = np.zeros((VIEW_SIZE, VIEW_SIZE, 4), dtype=np.uint8)
        rgba[..., :3] = 100
        rgba[: VIEW_SIZE // 2, :, 3] = 255
        inputs.normals[0] = Image.fromarray(rgba, "RGBA")
        _generate(pipeline, inputs)
        normal = pipeline.vae.encoded[1][0]
        opaque = (np.float16(np.float32(100) / 255.0) - 0.5) * 2.0
        assert np.allclose(np.array(normal[0, 0]), opaque, atol=2e-3)
        assert np.allclose(np.array(normal[-1, 0]), 1.0)

    def test_an_rgba_reference_image_is_pasted_on_gray(self, pipeline):
        inputs = _inputs()
        inputs.reference = Image.new("RGBA", (VIEW_SIZE, VIEW_SIZE), (0, 0, 0, 0))
        _generate(pipeline, inputs)
        ref = pipeline.vae.encoded[0]
        assert np.allclose(np.array(ref), (127 / 255.0 - 0.5) * 2.0, atol=2e-3)

    def test_one_unet_call_per_step_on_the_three_guidance_batches(self, pipeline):
        _generate(pipeline)
        calls = pipeline.unet.calls
        assert [int(call.t) for call in calls] == [10, 5]
        for call in calls:
            # b n_pbr n h w c, b = (unconditional, reference, full)
            assert call.sample.shape == (3, 2, N_VIEWS, 8, 8, 4) and call.sample.dtype == mx.float16
            assert mx.array_equal(call.sample[0], call.sample[1]).item()
            assert mx.array_equal(call.sample[0], call.sample[2]).item()
        assert pipeline.scheduler.scaled == [10, 5]

    def test_text_embeddings_are_the_learned_ones_for_the_three_batches(self, pipeline):
        """Negative and positive prompts are the same learned material tokens."""
        _generate(pipeline)
        text = pipeline.unet.calls[0].text
        assert text.shape == (3, 2, 77, 1024) and text.dtype == mx.float16
        for batch in range(3):
            assert mx.array_equal(text[batch, 0], pipeline.unet.learned_text_clip_albedo).item()
            assert mx.array_equal(text[batch, 1], pipeline.unet.learned_text_clip_mr).item()

    def test_conditions_are_repeated_for_the_three_batches(self, pipeline):
        inputs = _inputs()
        _generate(pipeline, inputs, global_seed=3)
        kwargs = pipeline.unet.calls[0].kwargs
        assert kwargs["num_in_batch"] == N_VIEWS
        for name, shape in (
            ("ref_latents", (3, 1, 8, 8, 4)),
            ("embeds_normal", (3, N_VIEWS, 8, 8, 4)),
            ("embeds_position", (3, N_VIEWS, 8, 8, 4)),
            ("position_maps", (3, N_VIEWS, VIEW_SIZE, VIEW_SIZE, 3)),
        ):
            value = kwargs[name]
            assert value.shape == shape and value.dtype == mx.float16, name
            assert mx.array_equal(value[0], value[1]).item() and mx.array_equal(value[0], value[2]).item(), name

        # The reference latents are the posterior sample of the first encode.
        mx.random.seed(3)
        noise = mx.random.normal((1, 8, 8, 4), dtype=mx.float16)
        expected = (FakeVAE.mean_of(pipeline.vae.encoded[0]) + STD * noise) * SCALING_FACTOR
        assert mx.array_equal(kwargs["ref_latents"][0], expected).item()
        # The position maps are the images in [0, 1], not their latents.
        expected = np.asarray(inputs.positions[1], dtype=np.float32) / 255.0
        assert np.array_equal(np.array(kwargs["position_maps"][2, 1]), expected.astype(np.float16))

    def test_the_unconditional_batch_has_no_reference_and_no_dino(self, pipeline):
        """ref_scale [0, 1, 1] and DINO states [0, 0, dino]."""
        inputs = _inputs()
        _generate(pipeline, inputs)
        kwargs = pipeline.unet.calls[0].kwargs
        assert kwargs["ref_scale"].dtype == mx.float16
        assert kwargs["ref_scale"].tolist() == [0.0, 1.0, 1.0]
        dino = kwargs["dino_hidden_states"]
        assert dino.shape == (3, 5, 16) and dino.dtype == mx.float16
        assert not mx.any(dino[:2] != 0).item()
        assert mx.array_equal(dino[2], inputs.dino[0]).item()

    def test_the_cache_is_opened_once_and_shared_by_the_steps(self, pipeline):
        _generate(pipeline)
        first, second = pipeline.unet.calls
        assert first.kwargs["cache"] == {} and first.kwargs["cache"] is second.kwargs["cache"]
        _generate(pipeline)
        assert pipeline.unet.calls[2].kwargs["cache"] is not first.kwargs["cache"]

    def test_without_guidance_there_is_one_batch(self, pipeline):
        inputs = _inputs()
        _generate(pipeline, inputs, guidance_scale=1.0)
        call = pipeline.unet.calls[0]
        assert call.sample.shape == (1, 2, N_VIEWS, 8, 8, 4) and call.text.shape == (1, 2, 77, 1024)
        assert call.kwargs["ref_latents"].shape[0] == 1 and "ref_scale" not in call.kwargs
        assert mx.array_equal(call.kwargs["dino_hidden_states"], inputs.dino).item()
        # The prediction goes to the scheduler as it is.
        assert pipeline.scheduler.steps[0].model_output.shape == (2 * N_VIEWS, 8, 8, 4)

    def test_the_scheduler_gets_the_latents_and_the_timestep(self, pipeline):
        _generate(pipeline)
        steps = pipeline.scheduler.steps
        assert [int(step.t) for step in steps] == [10, 5]
        for step in steps:
            assert step.sample.shape == step.model_output.shape == (2 * N_VIEWS, 8, 8, 4)
            assert step.sample.dtype == step.model_output.dtype == mx.float16

    def test_everything_stays_in_the_model_dtype(self):
        pipeline = _pipeline(unet=FakeUNet(mx.float32), vae=FakeVAE(mx.float32))
        _generate(pipeline)
        call = pipeline.unet.calls[0]
        assert call.sample.dtype == call.text.dtype == mx.float32
        assert call.kwargs["ref_latents"].dtype == call.kwargs["ref_scale"].dtype == mx.float32
        # The maps are converted with .half() whatever the model dtype.
        assert call.kwargs["position_maps"].dtype == mx.float16

    def test_images_are_required_and_one_batch_only(self, pipeline):
        with pytest.raises(ValueError, match="pass an image"):
            pipeline(None, num_in_batch=N_VIEWS)
        with pytest.raises(AssertionError):
            _generate(pipeline, num_images_per_prompt=2)

    def test_sizes_must_be_multiples_of_eight(self, pipeline):
        with pytest.raises(ValueError, match="divisible by 8"):
            _generate(pipeline, width=VIEW_SIZE + 4)


class TestRandomStreams:
    def _first_step(self, pipeline, **kwargs):
        pipeline.unet.calls.clear()
        _generate(pipeline, **kwargs)
        return pipeline.unet.calls[0]

    def test_initial_latents_come_from_the_generator_only(self, pipeline):
        """The reference draws them from ``generator``, not the global stream."""
        x = self._first_step(pipeline, global_seed=0, seed=0).sample
        expected = mx.random.normal((2 * N_VIEWS, 8, 8, 4), dtype=mx.float16, key=mx.random.key(0))
        assert mx.array_equal(x[0].reshape(2 * N_VIEWS, 8, 8, 4), expected).item()

        other_global = self._first_step(pipeline, global_seed=9, seed=0).sample
        assert mx.array_equal(other_global, x).item()
        other_seed = self._first_step(pipeline, global_seed=0, seed=1).sample
        assert not mx.array_equal(other_seed, x).item()

    def test_posterior_samples_come_from_the_global_stream(self, pipeline):
        names = ("ref_latents", "embeds_normal", "embeds_position")
        conditions = lambda **kwargs: [  # noqa: E731
            self._first_step(pipeline, **kwargs).kwargs[name] for name in names
        ]
        x = conditions(global_seed=0, seed=0)
        same = conditions(global_seed=0, seed=0)
        other_global = conditions(global_seed=9, seed=0)
        other_seed = conditions(global_seed=0, seed=1)
        for i in range(3):
            assert mx.array_equal(same[i], x[i]).item()
            assert not mx.array_equal(other_global[i], x[i]).item()
            assert mx.array_equal(other_seed[i], x[i]).item()

    def test_given_latents_are_used(self, pipeline):
        latents = mx.random.normal((2 * N_VIEWS, 8, 8, 4)).astype(mx.float16)
        x = self._first_step(pipeline, latents=latents).sample
        assert mx.array_equal(x[1].reshape(2 * N_VIEWS, 8, 8, 4), latents).item()


class TestGuidance:
    @pytest.mark.parametrize(
        "camera_azims,scales", [(None, [1.0, 1.0]), ([0, 90], [1.0, 2.0]), ([45, 330], [1.5, 4 / 3])]
    )
    def test_guidance_uses_the_view_scale(self, camera_azims, scales):
        """uncond + g * s * (ref - uncond) + g * s * (full - ref), s = 1 without azimuths.

        The reference wrapper passes no camera_azims.
        """
        pipeline = _pipeline(unet=GuidanceUNet(), scheduler=OutputScheduler())
        overrides = {} if camera_azims is None else {"camera_azims": camera_azims}
        _generate(pipeline, **overrides)
        (decoded,) = pipeline.vae.decoded
        guided = decoded * SCALING_FACTOR
        assert guided.dtype == mx.float16
        uncond, ref, full = GuidanceUNet.UNCOND, GuidanceUNet.REF, GuidanceUNet.FULL
        for index, scale in enumerate(scales * 2):  # albedo views, then mr views
            expected = uncond + 3.0 * scale * (ref - uncond) + 3.0 * scale * (full - ref)
            assert np.allclose(np.array(guided[index]), expected, rtol=2e-3)

    def test_cam_mapping_does_not_wrap_the_azimuth(self):
        pipeline = _pipeline(unet=GuidanceUNet(), scheduler=OutputScheduler())
        _generate(pipeline, camera_azims=[-90, 329], guidance_scale=1.5)
        guided = pipeline.vae.decoded[0] * SCALING_FACTOR
        uncond, full = GuidanceUNet.UNCOND, GuidanceUNet.FULL
        for index, scale in enumerate([6.0, 2.0]):
            assert np.allclose(np.array(guided[index]), uncond + 1.5 * scale * (full - uncond), rtol=2e-3)

    def test_guidance_rescale(self):
        """Off by default; ``rescale_noise_cfg`` brings the std back to the reference prediction's."""
        rng = np.random.default_rng(0)
        cfg = mx.array(rng.normal(size=(2, 4, 4, 4)).astype(np.float32)) * 3.0
        text = mx.array(rng.normal(size=(2, 4, 4, 4)).astype(np.float32))
        out = np.array(rescale_noise_cfg(cfg, text, guidance_rescale=1.0))
        assert np.allclose(out.reshape(2, -1).std(axis=1, ddof=1), np.array(text).reshape(2, -1).std(axis=1, ddof=1))
        assert np.allclose(np.array(rescale_noise_cfg(cfg, text, guidance_rescale=0.0)), np.array(cfg))


class TestCallback:
    def test_callback_on_step_end_sees_and_replaces_the_latents(self, pipeline):
        seen = []

        def on_step_end(pipe, i, t, callback_kwargs):
            seen.append((pipe, i, int(t), callback_kwargs["latents"]))
            return {"latents": callback_kwargs["latents"] + 1.0}

        _generate(pipeline, callback_on_step_end=on_step_end)
        assert [(pipe, i, t) for pipe, i, t, _ in seen] == [(pipeline, 0, 10), (pipeline, 1, 5)]
        initial = mx.random.normal((2 * N_VIEWS, 8, 8, 4), dtype=mx.float16, key=mx.random.key(0))
        assert mx.array_equal(seen[0][3], initial).item()
        assert mx.allclose(seen[1][3], initial + 1.0).item()
        (decoded,) = pipeline.vae.decoded
        assert mx.allclose(decoded * SCALING_FACTOR, initial + 2.0, atol=2e-2).item()

    def test_only_declared_tensors_can_be_requested(self, pipeline):
        with pytest.raises(ValueError, match="callback_on_step_end_tensor_inputs"):
            _generate(pipeline, callback_on_step_end=lambda *a: {}, callback_on_step_end_tensor_inputs=["noise_pred"])


class TestDecode:
    def test_latents_are_divided_by_the_scaling_factor_and_decoded_together(self, pipeline):
        out = _generate(pipeline, seed=0)
        latents = mx.random.normal((2 * N_VIEWS, 8, 8, 4), dtype=mx.float16, key=mx.random.key(0))
        (decoded,) = pipeline.vae.decoded
        assert mx.array_equal(decoded, latents / SCALING_FACTOR).item()
        assert isinstance(out, StableDiffusionPipelineOutput) and out.nsfw_content_detected is None
        # Albedo views, then mr views.
        assert len(out.images) == 2 * N_VIEWS
        assert all(isinstance(im, Image.Image) and im.size == (VIEW_SIZE, VIEW_SIZE) for im in out.images)
        assert all(im.mode == "RGB" for im in out.images)

    @pytest.mark.parametrize("level", [100.75, 37.6, 254.7])
    def test_images_are_rounded_to_8_bits(self, pipeline, level):
        """``VaeImageProcessor.numpy_to_pil`` rounds; a plain cast truncates."""
        pipeline.vae.decode_value = (level / 255.0 - 0.5) * 2.0
        for image in _generate(pipeline).images:
            assert (np.array(image) == round(level)).all()

    def test_decoded_images_are_clipped(self, pipeline):
        pipeline.vae.decode_value = 3.0
        assert all((np.array(image) == 255).all() for image in _generate(pipeline).images)
        pipeline.vae.decode_value = -3.0
        assert all((np.array(image) == 0).all() for image in _generate(pipeline).images)

    def test_output_types(self, pipeline):
        pipeline.vae.decode_value = 0.5
        arrays = _generate(pipeline, output_type="np").images
        assert isinstance(arrays, np.ndarray) and arrays.dtype == np.float32
        assert arrays.shape == (2 * N_VIEWS, VIEW_SIZE, VIEW_SIZE, 3) and np.allclose(arrays, 0.75)

        latents = _generate(pipeline, output_type="latent").images
        assert isinstance(latents, mx.array) and latents.shape == (2 * N_VIEWS, 8, 8, 4)
        assert len(pipeline.vae.decoded) == 1  # not decoded

    def test_return_dict_false_gives_a_tuple(self, pipeline):
        images, nsfw = _generate(pipeline, return_dict=False)
        assert len(images) == 2 * N_VIEWS and nsfw is None


class TestDiffusersStandIns:
    def test_retrieve_timesteps_sets_the_schedule(self):
        scheduler = FakeScheduler()
        timesteps, num_inference_steps = retrieve_timesteps(scheduler, 2, None, None, None)
        assert timesteps.tolist() == [10, 5] and num_inference_steps == 2
        with pytest.raises(NotImplementedError):
            retrieve_timesteps(scheduler, 2, None, [10, 5], None)

    def test_postprocess_denormalizes_per_image(self):
        processor = VaeImageProcessor(vae_scale_factor=8)
        image = mx.full((2, 4, 4, 3), 0.5)
        out = processor.postprocess(image, output_type="np", do_denormalize=[True, False])
        assert np.allclose(out[0], 0.75) and np.allclose(out[1], 0.5)
        with pytest.raises(ValueError):
            processor.postprocess(np.zeros((1, 4, 4, 3)))

    def test_progress_bar_can_be_disabled(self, pipeline):
        pipeline.set_progress_bar_config(disable=True)
        with pipeline.progress_bar(total=3) as progress_bar:
            progress_bar.update()

    def test_what_the_checkpoint_has_no_use_for_is_not_ported(self, pipeline):
        with pytest.raises(NotImplementedError):
            pipeline.encode_prompt("a prompt")
        pipeline.safety_checker = object()
        with pytest.raises(NotImplementedError):
            pipeline.run_safety_checker(None, None, None)
