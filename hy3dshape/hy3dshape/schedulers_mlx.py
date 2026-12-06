"""Flow-matching Euler discrete scheduler in MLX.

MLX port of ``FlowMatchEulerDiscreteScheduler`` from ``schedulers.py``.

NOTE: like the reference, this is very similar to
``diffusers.FlowMatchEulerDiscreteScheduler`` except the timesteps are
reversed: sigmas ascend from ~0 to 1 and the schedule is terminated with
``1.0``. Diffusers-convention schedulers (``mlx_arsenal.diffusion`` since
0.12.0, ``diffusers`` itself) descend from 1 and terminate with ``0.0``;
feeding them Hunyuan's ascending sigmas makes the final Euler step
``dt = 0 - 1 = -1`` instead of the reference's no-op ``dt = 1 - 1 = 0``,
which collapses the latents. Keep this file a mirror of ``schedulers.py``.
"""

from typing import Optional

import mlx.core as mx
import numpy as np


class FlowMatchEulerDiscreteScheduler:
    """Euler scheduler with reversed (ascending) timesteps.

    Args:
        num_train_timesteps: The number of diffusion steps to train the model.
        shift: The shift value for the timestep schedule.
    """

    order = 1

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 1.0):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift

        timesteps = np.linspace(
            1, num_train_timesteps, num_train_timesteps, dtype=np.float32
        )
        sigmas = timesteps / num_train_timesteps
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        self.timesteps = mx.array(sigmas * num_train_timesteps, dtype=mx.float32)
        self.num_inference_steps = None

        self._step_index = None
        self._begin_index = None

        self.sigmas = mx.array(sigmas, dtype=mx.float32)
        self.sigma_min = float(sigmas[-1])
        self.sigma_max = float(sigmas[0])

    @property
    def step_index(self):
        """The index counter for current timestep. It will increase 1 after each scheduler step."""
        return self._step_index

    @property
    def begin_index(self):
        """The index for the first timestep. It should be set from pipeline with `set_begin_index` method."""
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0):
        """Sets the begin index for the scheduler."""
        self._begin_index = begin_index

    def _sigma_to_t(self, sigma):
        return sigma * self.num_train_timesteps

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        sigmas=None,
    ):
        """Sets the discrete timesteps used for the diffusion chain (to be run before inference).

        Args:
            num_inference_steps: The number of diffusion steps used when
                generating samples with a pre-trained model.
            sigmas: Optional custom sigma schedule (ascending, in ``[0, 1]``).
        """
        if sigmas is None:
            timesteps = np.linspace(
                self._sigma_to_t(self.sigma_max),
                self._sigma_to_t(self.sigma_min),
                num_inference_steps,
            )
            sigmas = timesteps / self.num_train_timesteps
        else:
            sigmas = np.asarray(sigmas)
            if num_inference_steps is None:
                num_inference_steps = len(sigmas)
        self.num_inference_steps = num_inference_steps

        sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)

        sigmas = sigmas.astype(np.float32)
        timesteps = sigmas * self.num_train_timesteps

        self.timesteps = mx.array(timesteps, dtype=mx.float32)
        # Reversed schedule: terminate with 1.0 (reference: torch.ones(1)),
        # not the 0.0 a diffusers-convention scheduler appends.
        self.sigmas = mx.array(
            np.concatenate([sigmas, np.ones(1, dtype=np.float32)]), dtype=mx.float32
        )

        self._step_index = None
        self._begin_index = None

    def index_for_timestep(self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps

        indices = np.nonzero(
            np.array(schedule_timesteps) == np.array(timestep)
        )[0]

        # The sigma index that is taken for the **very** first `step`
        # is always the second index (or the last index if there is only 1)
        # This way we can ensure we don't accidentally skip a sigma in
        # case we start in the middle of the denoising schedule (e.g. for image-to-image)
        pos = 1 if len(indices) > 1 else 0

        return int(indices[pos])

    def _init_step_index(self, timestep):
        if self.begin_index is None:
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def step(self, model_output: mx.array, timestep: mx.array, sample: mx.array) -> mx.array:
        """Predict the sample at the next timestep with one Euler step.

        Args:
            model_output: The direct output from the learned diffusion model.
            timestep: The current discrete timestep in the diffusion chain.
            sample: A current instance of a sample created by the diffusion process.

        Returns:
            The sample at the next timestep, in ``model_output``'s dtype.
        """
        if self.step_index is None:
            self._init_step_index(timestep)

        # Upcast to avoid precision issues when computing prev_sample
        sample = sample.astype(mx.float32)

        sigma = self.sigmas[self.step_index]
        sigma_next = self.sigmas[self.step_index + 1]

        prev_sample = sample + (sigma_next - sigma) * model_output

        # Cast sample back to model compatible dtype
        prev_sample = prev_sample.astype(model_output.dtype)

        # upon completion increase step index by one
        self._step_index += 1

        return prev_sample

    def __len__(self):
        return self.num_train_timesteps
