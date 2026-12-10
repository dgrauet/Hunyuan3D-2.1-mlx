"""MLX stand-ins for the diffusers classes ``pipeline.py`` builds on.

``HunyuanPaintPipeline`` extends ``StableDiffusionPipeline`` and calls a
dozen of its methods and helpers. This module holds their MLX ports, with
the diffusers names, restricted to what the paint pipeline executes:

- ``StableDiffusionPipelineMLX``: the inherited methods and properties.
- ``VaeImageProcessor``: the post-processing of the decoded images.
- ``retrieve_timesteps``, ``rescale_noise_cfg``,
  ``StableDiffusionPipelineOutput``.

What needs a text encoder, an IP-Adapter or a safety checker raises
``NotImplementedError``: the checkpoint has none of them (its text
conditioning is a set of learned embeddings).
"""

import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional

import mlx.core as mx
import numpy as np
from PIL import Image


@dataclass
class StableDiffusionPipelineOutput:
    """Output of the pipeline: the images and, per image, the safety checker's verdict (None without checker)."""

    images: List[Image.Image]
    nsfw_content_detected: Optional[List[bool]]


def numpy_dtype(dtype):
    """The numpy dtype of an MLX floating dtype.

    MLX has no float64 on the GPU: values that the reference casts from
    float64 to the model dtype are cast with numpy, so that they are
    rounded once and not through float32.
    """
    return {mx.float16: np.float16, mx.float32: np.float32}[dtype]


def retrieve_timesteps(scheduler, num_inference_steps=None, device=None, timesteps=None, sigmas=None, **kwargs):
    """Calls the scheduler's ``set_timesteps`` and retrieves its timesteps.

    Returns:
        The timestep schedule and the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None or sigmas is not None:
        raise NotImplementedError("custom timesteps and sigmas are not ported")
    # MLX: no device.
    scheduler.set_timesteps(num_inference_steps, **kwargs)
    timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def rescale_noise_cfg(noise_cfg, noise_pred_text, guidance_rescale=0.0):
    """Rescales ``noise_cfg`` to fix overexposure (arXiv:2305.08891, section 3.4)."""
    std_text = mx.std(noise_pred_text, axis=list(range(1, noise_pred_text.ndim)), keepdims=True, ddof=1)
    std_cfg = mx.std(noise_cfg, axis=list(range(1, noise_cfg.ndim)), keepdims=True, ddof=1)
    # rescale the results from guidance (fixes overexposure)
    noise_pred_rescaled = noise_cfg * (std_text / std_cfg)
    # mix with the original results from guidance by factor guidance_rescale to avoid "plain looking" images
    noise_cfg = guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * noise_cfg
    return noise_cfg


class VaeImageProcessor:
    """Image processor for VAE outputs (``diffusers.image_processor.VaeImageProcessor``).

    Only the post-processing is ported. Images are channels-last.
    """

    def __init__(self, do_resize: bool = True, vae_scale_factor: int = 8, do_normalize: bool = True):
        self.config = SimpleNamespace(
            do_resize=do_resize, vae_scale_factor=vae_scale_factor, do_normalize=do_normalize
        )

    @staticmethod
    def numpy_to_pil(images: np.ndarray) -> List[Image.Image]:
        """Convert a numpy image or a batch of images to a PIL image."""
        if images.ndim == 3:
            images = images[None, ...]
        images = (images * 255).round().astype("uint8")
        if images.shape[-1] == 1:
            # special case for grayscale (single channel) images
            pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
        else:
            pil_images = [Image.fromarray(image) for image in images]

        return pil_images

    @staticmethod
    def pt_to_numpy(images: mx.array) -> np.ndarray:
        """Convert an array of images to float32 numpy (already channels-last)."""
        images = np.array(images).astype(np.float32)
        return images

    @staticmethod
    def denormalize(images: mx.array) -> mx.array:
        """Denormalize an image array to [0,1]."""
        return mx.clip(images / 2 + 0.5, 0, 1)

    def _denormalize_conditionally(self, images: mx.array, do_denormalize: Optional[List[bool]] = None) -> mx.array:
        """Denormalize a batch of images based on a condition list."""
        if do_denormalize is None:
            return self.denormalize(images) if self.config.do_normalize else images

        return mx.stack(
            [self.denormalize(images[i]) if do_denormalize[i] else images[i] for i in range(images.shape[0])]
        )

    def postprocess(self, image: mx.array, output_type: str = "pil", do_denormalize: Optional[List[bool]] = None):
        """Postprocess the image output from array to ``output_type``."""
        if not isinstance(image, mx.array):
            raise ValueError(f"Input for postprocessing is in incorrect format: {type(image)}. We only support mlx array")
        if output_type not in ["latent", "pt", "np", "pil"]:
            raise ValueError(f"the output_type {output_type} is not supported")

        if output_type == "latent":
            return image

        image = self._denormalize_conditionally(image, do_denormalize)

        if output_type == "pt":
            return image

        image = self.pt_to_numpy(image)

        if output_type == "np":
            return image

        if output_type == "pil":
            return self.numpy_to_pil(image)


class _NoProgressBar:
    """What ``progress_bar`` yields when tqdm is not installed."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n=1):
        pass


class StableDiffusionPipelineMLX:
    """The part of ``StableDiffusionPipeline`` that ``HunyuanPaintPipeline`` relies on."""

    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds"]

    def register_modules(self, **kwargs):
        for name, module in kwargs.items():
            setattr(self, name, module)

    def set_progress_bar_config(self, **kwargs):
        self._progress_bar_config = kwargs

    def progress_bar(self, iterable=None, total=None):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}
        elif not isinstance(self._progress_bar_config, dict):
            raise ValueError(
                f"`self._progress_bar_config` should be of type `dict`, but is {type(self._progress_bar_config)}."
            )

        try:
            from tqdm.auto import tqdm
        except ImportError:
            return iterable if iterable is not None else _NoProgressBar()

        if iterable is not None:
            return tqdm(iterable, **self._progress_bar_config)
        elif total is not None:
            return tqdm(total=total, **self._progress_bar_config)
        else:
            raise ValueError("Either `total` or `iterable` has to be defined.")

    @property
    def _execution_device(self):
        # MLX: no device.
        return None

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def guidance_rescale(self):
        return self._guidance_rescale

    @property
    def clip_skip(self):
        return self._clip_skip

    # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
    # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
    # corresponds to doing no classifier free guidance.
    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None

    @property
    def cross_attention_kwargs(self):
        return self._cross_attention_kwargs

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def interrupt(self):
        return self._interrupt

    def encode_prompt(self, *args, **kwargs):
        raise NotImplementedError("no text encoder in the MLX pipeline; the checkpoint uses learned text embeddings")

    def prepare_ip_adapter_image_embeds(self, *args, **kwargs):
        raise NotImplementedError("IP-Adapter is not ported")

    def get_guidance_scale_embedding(self, *args, **kwargs):
        raise NotImplementedError("guidance scale embeddings are not ported; the UNet has no time_cond_proj_dim")

    def run_safety_checker(self, image, device, dtype):
        if self.safety_checker is None:
            has_nsfw_concept = None
        else:
            raise NotImplementedError("the safety checker is not ported")
        return image, has_nsfw_concept

    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(
        self,
        prompt,
        height,
        width,
        callback_steps,
        negative_prompt=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        ip_adapter_image=None,
        ip_adapter_image_embeds=None,
        callback_on_step_end_tensor_inputs=None,
    ):
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )
        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found"
                f" {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and negative_prompt_embeds is not None:
            if prompt_embeds.shape != negative_prompt_embeds.shape:
                raise ValueError(
                    "`prompt_embeds` and `negative_prompt_embeds` must have the same shape when passed directly, but"
                    f" got: `prompt_embeds` {prompt_embeds.shape} != `negative_prompt_embeds`"
                    f" {negative_prompt_embeds.shape}."
                )

        if ip_adapter_image is not None and ip_adapter_image_embeds is not None:
            raise ValueError(
                "Provide either `ip_adapter_image` or `ip_adapter_image_embeds`. Cannot leave both"
                " `ip_adapter_image` and `ip_adapter_image_embeds` defined."
            )

    def prepare_latents(self, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        # MLX: channels-last, and the generator is a PRNG key
        # (mx.random.key); None draws from the global stream.
        shape = (
            batch_size,
            int(height) // self.vae_scale_factor,
            int(width) // self.vae_scale_factor,
            num_channels_latents,
        )
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = mx.random.normal(shape, dtype=dtype, key=generator)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def maybe_free_model_hooks(self):
        # MLX: no offloading hooks.
        pass
