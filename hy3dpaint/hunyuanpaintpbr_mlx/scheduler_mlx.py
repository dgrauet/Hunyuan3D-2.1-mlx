"""UniPC multistep scheduler in MLX.

MLX port of ``diffusers.UniPCMultistepScheduler`` for inference, restricted
to the configuration the paint pipeline runs: ``utils/multiview_utils.py``
swaps the checkpoint's DDIM scheduler for
``UniPCMultistepScheduler.from_config(config, timestep_spacing="trailing")``
and samples in 15 steps. Method names and call order mirror the diffusers
class so the two can be diffed side by side.

Unsupported diffusers options (Karras / exponential / beta / flow sigmas,
thresholding, ``solver_p``, dynamic shifting) are left out; none of them is
enabled by the reference config.
"""

from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import mlx.core as mx
import numpy as np


@dataclass
class SchedulerConfig:
    """Scheduler config: checkpoint values, then diffusers UniPC defaults."""

    # hunyuan3d-paintpbr-v2-1/scheduler/scheduler_config.json
    num_train_timesteps: int = 1000
    beta_start: float = 0.00085
    beta_end: float = 0.012
    beta_schedule: str = "scaled_linear"
    prediction_type: str = "v_prediction"
    timestep_spacing: str = "trailing"
    steps_offset: int = 1
    rescale_betas_zero_snr: bool = True
    # diffusers UniPCMultistepScheduler defaults
    solver_order: int = 2
    predict_x0: bool = True
    solver_type: str = "bh2"
    lower_order_final: bool = True
    disable_corrector: List[int] = field(default_factory=list)
    final_sigmas_type: str = "zero"


@dataclass
class SchedulerOutput:
    """Output of ``UniPCMultistepSchedulerMLX.step``."""

    prev_sample: mx.array


def rescale_zero_terminal_snr(betas: np.ndarray) -> np.ndarray:
    """Rescale betas to have zero terminal SNR (arXiv:2305.08891, Alg. 1)."""
    # Convert betas to alphas_bar_sqrt
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    alphas_bar_sqrt = np.sqrt(alphas_cumprod)

    # Store old values.
    alphas_bar_sqrt_0 = alphas_bar_sqrt[0].copy()
    alphas_bar_sqrt_T = alphas_bar_sqrt[-1].copy()

    # Shift so the last timestep is zero.
    alphas_bar_sqrt -= alphas_bar_sqrt_T

    # Scale so the first timestep is back to the old value.
    alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)

    # Convert alphas_bar_sqrt to betas
    alphas_bar = alphas_bar_sqrt**2  # Revert sqrt
    alphas = alphas_bar[1:] / alphas_bar[:-1]  # Revert cumprod
    alphas = np.concatenate([alphas_bar[0:1], alphas])
    betas = 1 - alphas

    return betas


class UniPCMultistepSchedulerMLX:
    """UniPC: unified predictor-corrector multistep solver (arXiv:2302.04867).

    Schedule tables and solver coefficients are fp32 NumPy scalars, like the
    fp32 0-d tensors of the reference. They reach the samples as Python
    floats: PyTorch treats 0-d tensors as weak in type promotion, MLX only
    treats Python scalars that way, so this keeps fp16 samples in fp16.
    """

    order = 1

    def __init__(self, config: Optional[SchedulerConfig] = None):
        if config is None:
            config = SchedulerConfig()
        self.config = config

        if config.beta_schedule == "linear":
            self.betas = np.linspace(
                config.beta_start, config.beta_end, config.num_train_timesteps,
                dtype=np.float32,
            )
        elif config.beta_schedule == "scaled_linear":
            # this schedule is very specific to the latent diffusion model.
            self.betas = np.linspace(
                config.beta_start**0.5, config.beta_end**0.5,
                config.num_train_timesteps, dtype=np.float32,
            ) ** 2
        else:
            raise NotImplementedError(
                f"{config.beta_schedule} is not implemented for {self.__class__}"
            )

        if config.rescale_betas_zero_snr:
            self.betas = rescale_zero_terminal_snr(self.betas)

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)

        if config.rescale_betas_zero_snr:
            # Close to 0 without being 0 so first sigma is not inf
            # FP16 smallest positive subnormal works well here
            self.alphas_cumprod[-1] = 2**-24

        # Currently we only support VP-type noise schedule
        self.alpha_t = np.sqrt(self.alphas_cumprod)
        self.sigma_t = np.sqrt(1 - self.alphas_cumprod)
        self.lambda_t = np.log(self.alpha_t) - np.log(self.sigma_t)
        self.sigmas = ((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5

        # standard deviation of the initial noise distribution
        self.init_noise_sigma = 1.0

        if config.solver_type not in ["bh1", "bh2"]:
            raise NotImplementedError(
                f"{config.solver_type} is not implemented for {self.__class__}"
            )

        self.predict_x0 = config.predict_x0
        # setable values
        self.num_inference_steps = None
        self.timesteps = np.linspace(
            0, config.num_train_timesteps - 1, config.num_train_timesteps,
            dtype=np.float32,
        )[::-1].copy()
        self.model_outputs: List[Optional[mx.array]] = [None] * config.solver_order
        self.timestep_list: List[Optional[int]] = [None] * config.solver_order
        self.lower_order_nums = 0
        self.disable_corrector = config.disable_corrector
        self.last_sample = None
        self._step_index = None
        self._begin_index = None

    @classmethod
    def from_config(cls, config: SchedulerConfig, **kwargs):
        """A scheduler from another one's config, with ``kwargs`` overriding it (``ConfigMixin.from_config``)."""
        return cls(replace(config, **kwargs))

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

    def set_timesteps(self, num_inference_steps: int):
        """Sets the discrete timesteps used for the diffusion chain (to be run before inference).

        Args:
            num_inference_steps: The number of diffusion steps used when
                generating samples with a pre-trained model.
        """
        # "linspace", "leading", "trailing" corresponds to annotation of Table 2. of https://huggingface.co/papers/2305.08891
        if self.config.timestep_spacing == "linspace":
            timesteps = (
                np.linspace(0, self.config.num_train_timesteps - 1, num_inference_steps + 1)
                .round()[::-1][:-1]
                .copy()
                .astype(np.int64)
            )
        elif self.config.timestep_spacing == "leading":
            step_ratio = self.config.num_train_timesteps // (num_inference_steps + 1)
            # creates integer timesteps by multiplying by ratio
            # casting to int to avoid issues when num_inference_step is power of 3
            timesteps = (np.arange(0, num_inference_steps + 1) * step_ratio).round()[::-1][:-1].copy().astype(np.int64)
            timesteps += self.config.steps_offset
        elif self.config.timestep_spacing == "trailing":
            step_ratio = self.config.num_train_timesteps / num_inference_steps
            # creates integer timesteps by multiplying by ratio
            # casting to int to avoid issues when num_inference_step is power of 3
            timesteps = np.arange(self.config.num_train_timesteps, 0, -step_ratio).round().copy().astype(np.int64)
            timesteps -= 1
        else:
            raise ValueError(
                f"{self.config.timestep_spacing} is not supported. Please make sure to choose one of 'linspace', 'leading' or 'trailing'."
            )

        sigmas = np.array(((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5)
        sigmas = np.interp(timesteps, np.arange(0, len(sigmas)), sigmas)
        if self.config.final_sigmas_type == "sigma_min":
            sigma_last = ((1 - self.alphas_cumprod[0]) / self.alphas_cumprod[0]) ** 0.5
        elif self.config.final_sigmas_type == "zero":
            sigma_last = 0
        else:
            raise ValueError(
                f"`final_sigmas_type` must be one of 'zero', or 'sigma_min', but got {self.config.final_sigmas_type}"
            )
        sigmas = np.concatenate([sigmas, [sigma_last]]).astype(np.float32)

        self.sigmas = sigmas
        self.timesteps = timesteps

        self.num_inference_steps = len(timesteps)

        self.model_outputs = [
            None,
        ] * self.config.solver_order
        self.lower_order_nums = 0
        self.last_sample = None

        # add an index counter for schedulers that allow duplicated timesteps
        self._step_index = None
        self._begin_index = None

    def _sigma_to_alpha_sigma_t(self, sigma: np.float32) -> Tuple[np.float32, np.float32]:
        """Convert sigma values to alpha_t and sigma_t values."""
        alpha_t = 1 / ((sigma**2 + 1) ** 0.5)
        sigma_t = sigma * alpha_t

        return alpha_t, sigma_t

    def _lambda(self, alpha_t: np.float32, sigma_t: np.float32) -> np.float32:
        """``log(alpha_t) - log(sigma_t)``; ``+inf`` at the terminal sigma 0."""
        with np.errstate(divide="ignore"):
            return np.log(alpha_t) - np.log(sigma_t)

    def convert_model_output(self, model_output: mx.array, sample: mx.array) -> mx.array:
        """Convert the model output to the corresponding type the UniPC algorithm needs.

        Args:
            model_output: The direct output from the learned diffusion model.
            sample: A current instance of a sample created by the diffusion process.

        Returns:
            The converted model output.
        """
        sigma = self.sigmas[self.step_index]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma)
        alpha_t, sigma_t = float(alpha_t), float(sigma_t)

        if self.predict_x0:
            if self.config.prediction_type == "epsilon":
                x0_pred = (sample - sigma_t * model_output) / alpha_t
            elif self.config.prediction_type == "sample":
                x0_pred = model_output
            elif self.config.prediction_type == "v_prediction":
                x0_pred = alpha_t * sample - sigma_t * model_output
            else:
                raise ValueError(
                    f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, `sample`, "
                    "or `v_prediction` for the UniPCMultistepScheduler."
                )

            return x0_pred
        else:
            if self.config.prediction_type == "epsilon":
                return model_output
            elif self.config.prediction_type == "sample":
                epsilon = (sample - alpha_t * model_output) / sigma_t
                return epsilon
            elif self.config.prediction_type == "v_prediction":
                epsilon = alpha_t * model_output + sigma_t * sample
                return epsilon
            else:
                raise ValueError(
                    f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, `sample`, or"
                    " `v_prediction` for the UniPCMultistepScheduler."
                )

    def _bh_coefficients(self, rks: List[np.float32], h: np.float32, order: int):
        """Shared predictor/corrector coefficients: ``R``, ``b``, ``h_phi_1``, ``B_h``."""
        rks = np.array(rks, dtype=np.float32)

        R = []
        b = []

        hh = -h if self.predict_x0 else h
        with np.errstate(invalid="ignore"):
            h_phi_1 = np.expm1(hh)  # h\phi_1(h) = e^h - 1
            h_phi_k = h_phi_1 / hh - 1

            factorial_i = 1

            if self.config.solver_type == "bh1":
                B_h = hh
            elif self.config.solver_type == "bh2":
                B_h = np.expm1(hh)
            else:
                raise NotImplementedError()

            for i in range(1, order + 1):
                R.append(np.power(rks, i - 1))
                b.append(h_phi_k * factorial_i / B_h)
                factorial_i *= i + 1
                h_phi_k = h_phi_k / hh - 1 / factorial_i

        R = np.stack(R)
        b = np.array(b, dtype=np.float32)
        return R, b, h_phi_1, B_h

    def multistep_uni_p_bh_update(self, model_output: mx.array, sample: mx.array, order: int) -> mx.array:
        """One step for the UniP (B(h) version).

        Args:
            model_output: The direct output from the learned diffusion model at the current timestep.
            sample: A current instance of a sample created by the diffusion process.
            order: The order of UniP at this timestep (corresponds to the *p* in UniPC-p).

        Returns:
            The sample tensor at the previous timestep.
        """
        model_output_list = self.model_outputs

        m0 = model_output_list[-1]
        x = sample

        sigma_t, sigma_s0 = self.sigmas[self.step_index + 1], self.sigmas[self.step_index]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

        lambda_t = self._lambda(alpha_t, sigma_t)
        lambda_s0 = self._lambda(alpha_s0, sigma_s0)

        h = lambda_t - lambda_s0

        rks = []
        D1s = []
        for i in range(1, order):
            si = self.step_index - i
            mi = model_output_list[-(i + 1)]
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si])
            lambda_si = self._lambda(alpha_si, sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            D1s.append((mi - m0) / float(rk))

        rks.append(1.0)
        R, b, h_phi_1, B_h = self._bh_coefficients(rks, h, order)

        if len(D1s) > 0:
            # for order 2, we use a simplified version
            if order == 2:
                rhos_p = np.array([0.5], dtype=np.float32)
            else:
                rhos_p = np.linalg.solve(R[:-1, :-1], b[:-1])
        else:
            D1s = None

        if self.predict_x0:
            x_t_ = float(sigma_t / sigma_s0) * x - float(alpha_t * h_phi_1) * m0
            if D1s is not None:
                pred_res = sum(float(rho) * D1 for rho, D1 in zip(rhos_p, D1s))
            else:
                pred_res = 0
            x_t = x_t_ - float(alpha_t * B_h) * pred_res
        else:
            x_t_ = float(alpha_t / alpha_s0) * x - float(sigma_t * h_phi_1) * m0
            if D1s is not None:
                pred_res = sum(float(rho) * D1 for rho, D1 in zip(rhos_p, D1s))
            else:
                pred_res = 0
            x_t = x_t_ - float(sigma_t * B_h) * pred_res

        x_t = x_t.astype(x.dtype)
        return x_t

    def multistep_uni_c_bh_update(
        self,
        this_model_output: mx.array,
        last_sample: mx.array,
        this_sample: mx.array,
        order: int,
    ) -> mx.array:
        """One step for the UniC (B(h) version).

        Args:
            this_model_output: The model outputs at `x_t`.
            last_sample: The generated sample before the last predictor `x_{t-1}`.
            this_sample: The generated sample after the last predictor `x_{t}`.
            order: The `p` of UniC-p at this step. The effective order of accuracy
                should be `order + 1`.

        Returns:
            The corrected sample tensor at the current timestep.
        """
        model_output_list = self.model_outputs

        m0 = model_output_list[-1]
        x = last_sample
        model_t = this_model_output

        sigma_t, sigma_s0 = self.sigmas[self.step_index], self.sigmas[self.step_index - 1]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

        lambda_t = self._lambda(alpha_t, sigma_t)
        lambda_s0 = self._lambda(alpha_s0, sigma_s0)

        h = lambda_t - lambda_s0

        rks = []
        D1s = []
        for i in range(1, order):
            si = self.step_index - (i + 1)
            mi = model_output_list[-(i + 1)]
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si])
            lambda_si = self._lambda(alpha_si, sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            D1s.append((mi - m0) / float(rk))

        rks.append(1.0)
        R, b, h_phi_1, B_h = self._bh_coefficients(rks, h, order)

        if len(D1s) == 0:
            D1s = None

        # for order 1, we use a simplified version
        if order == 1:
            rhos_c = np.array([0.5], dtype=np.float32)
        else:
            rhos_c = np.linalg.solve(R, b)

        if self.predict_x0:
            x_t_ = float(sigma_t / sigma_s0) * x - float(alpha_t * h_phi_1) * m0
            if D1s is not None:
                corr_res = sum(float(rho) * D1 for rho, D1 in zip(rhos_c[:-1], D1s))
            else:
                corr_res = 0
            D1_t = model_t - m0
            x_t = x_t_ - float(alpha_t * B_h) * (corr_res + float(rhos_c[-1]) * D1_t)
        else:
            x_t_ = float(alpha_t / alpha_s0) * x - float(sigma_t * h_phi_1) * m0
            if D1s is not None:
                corr_res = sum(float(rho) * D1 for rho, D1 in zip(rhos_c[:-1], D1s))
            else:
                corr_res = 0
            D1_t = model_t - m0
            x_t = x_t_ - float(sigma_t * B_h) * (corr_res + float(rhos_c[-1]) * D1_t)
        x_t = x_t.astype(x.dtype)
        return x_t

    def index_for_timestep(self, timestep, schedule_timesteps=None) -> int:
        """Find the index for a given timestep in the schedule."""
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps

        index_candidates = np.nonzero(np.asarray(schedule_timesteps) == int(timestep))[0]

        if len(index_candidates) == 0:
            step_index = len(self.timesteps) - 1
        # The sigma index that is taken for the **very** first `step`
        # is always the second index (or the last index if there is only 1)
        # This way we can ensure we don't accidentally skip a sigma in
        # case we start in the middle of the denoising schedule (e.g. for image-to-image)
        elif len(index_candidates) > 1:
            step_index = int(index_candidates[1])
        else:
            step_index = int(index_candidates[0])

        return step_index

    def _init_step_index(self, timestep):
        """Initialize the step_index counter for the scheduler."""
        if self.begin_index is None:
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def step(self, model_output: mx.array, timestep: int, sample: mx.array, return_dict: bool = True):
        """Predict the sample from the previous timestep by reversing the SDE.

        This function propagates the sample with the multistep UniPC.

        Args:
            model_output: The direct output from the learned diffusion model.
            timestep: The current discrete timestep in the diffusion chain.
            sample: A current instance of a sample created by the diffusion process.
            return_dict: Return a ``SchedulerOutput`` instead of a tuple.

        Returns:
            The sample at the previous timestep, in ``sample``'s dtype, as
            ``SchedulerOutput.prev_sample`` or the first tuple element.
        """
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
            )

        if self.step_index is None:
            self._init_step_index(timestep)

        use_corrector = (
            self.step_index > 0 and self.step_index - 1 not in self.disable_corrector and self.last_sample is not None
        )

        model_output_convert = self.convert_model_output(model_output, sample=sample)
        if use_corrector:
            sample = self.multistep_uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )

        for i in range(self.config.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]

        self.model_outputs[-1] = model_output_convert
        self.timestep_list[-1] = timestep

        if self.config.lower_order_final:
            this_order = min(self.config.solver_order, len(self.timesteps) - self.step_index)
        else:
            this_order = self.config.solver_order

        self.this_order = min(this_order, self.lower_order_nums + 1)  # warmup for multistep
        assert self.this_order > 0

        self.last_sample = sample
        prev_sample = self.multistep_uni_p_bh_update(
            model_output=model_output,
            sample=sample,
            order=self.this_order,
        )

        if self.lower_order_nums < self.config.solver_order:
            self.lower_order_nums += 1

        # upon completion increase step index by one
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)

        return SchedulerOutput(prev_sample=prev_sample)

    def scale_model_input(self, sample: mx.array, *args, **kwargs) -> mx.array:
        """Ensures interchangeability with schedulers that need to scale the denoising model input."""
        return sample

    def __len__(self) -> int:
        return self.config.num_train_timesteps
