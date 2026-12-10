"""MLX multiview diffusion wrapper for the Hunyuan3D texture pipeline.

Port of ``multiview_utils.py``: the same class, methods and statements, with
the diffusers pipeline replaced by ``HunyuanPaintPipelineMLX``. Differences
are marked ``MLX:``.
"""

import os
import mlx.core as mx
import random
import numpy as np
from PIL import Image
from typing import List
from omegaconf import OmegaConf

from hunyuanpaintpbr_mlx.pipeline_mlx import HunyuanPaintPipelineMLX
from hunyuanpaintpbr_mlx.scheduler_mlx import UniPCMultistepSchedulerMLX
from utils.image_super_utils_mlx import resolve_ckpt_path


class multiviewDiffusionNetMLX:
    def __init__(self, config) -> None:
        self.device = config.device

        cfg_path = config.multiview_cfg_path
        cfg = OmegaConf.load(cfg_path)
        self.cfg = cfg
        self.mode = self.cfg.model.params.stable_diffusion_config.custom_pipeline[2:]

        # MLX: the pipeline class is imported, not named by custom_pipeline,
        # and it downloads the converted weights itself.
        pipeline = HunyuanPaintPipelineMLX.from_pretrained(config.multiview_pretrained_path, dtype=mx.float16)

        pipeline.scheduler = UniPCMultistepSchedulerMLX.from_config(
            pipeline.scheduler.config, timestep_spacing="trailing"
        )
        pipeline.set_progress_bar_config(disable=True)
        pipeline.eval()
        # MLX: the views are decoded one at a time (diffusers'
        # enable_slicing). Decoding the 12 views of a 512 px run in one
        # batch, as the reference does, peaks at 24 GB of unified memory,
        # against 9 GB for the denoising loop; the images are the same.
        pipeline.vae.enable_slicing()
        setattr(pipeline, "view_size", cfg.model.params.get("view_size", 320))
        # MLX: no device.
        self.pipeline = pipeline

        if hasattr(self.pipeline.unet, "use_dino") and self.pipeline.unet.use_dino:
            from hunyuanpaintpbr_mlx.unet.modules_mlx import Dino_v2MLX

            # MLX: config.dino_ckpt_path names the converted weights, which
            # ship with the paint weights.
            self.dino_v2 = Dino_v2MLX(resolve_ckpt_path(config.dino_ckpt_path, config))
            self.dino_v2.set_dtype(mx.float16)

    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        mx.random.seed(seed)
        os.environ["PL_GLOBAL_SEED"] = str(seed)

    def __call__(self, images, conditions, prompt=None, custom_view_size=None, resize_input=False):
        pils = self.forward_one(
            images, conditions, prompt=prompt, custom_view_size=custom_view_size, resize_input=resize_input
        )
        return pils

    def forward_one(self, input_images, control_images, prompt=None, custom_view_size=None, resize_input=False):
        self.seed_everything(0)
        custom_view_size = custom_view_size if custom_view_size is not None else self.pipeline.view_size
        if not isinstance(input_images, List):
            input_images = [input_images]
        if not resize_input:
            input_images = [
                input_image.resize((self.pipeline.view_size, self.pipeline.view_size)) for input_image in input_images
            ]
        else:
            input_images = [input_image.resize((custom_view_size, custom_view_size)) for input_image in input_images]
        for i in range(len(control_images)):
            control_images[i] = control_images[i].resize((custom_view_size, custom_view_size))
            if control_images[i].mode == "L":
                control_images[i] = control_images[i].point(lambda x: 255 if x > 1 else 0, mode="1")
        # MLX: the generator is a PRNG key.
        kwargs = dict(generator=mx.random.key(0))

        num_view = len(control_images) // 2
        normal_image = [[control_images[i] for i in range(num_view)]]
        position_image = [[control_images[i + num_view] for i in range(num_view)]]

        kwargs["width"] = custom_view_size
        kwargs["height"] = custom_view_size
        kwargs["num_in_batch"] = num_view
        kwargs["images_normal"] = normal_image
        kwargs["images_position"] = position_image

        if hasattr(self.pipeline.unet, "use_dino") and self.pipeline.unet.use_dino:
            dino_hidden_states = self.dino_v2(input_images[0])
            kwargs["dino_hidden_states"] = dino_hidden_states

        sync_condition = None

        infer_steps_dict = {
            "EulerAncestralDiscreteScheduler": 30,
            "UniPCMultistepScheduler": 15,
            "DDIMScheduler": 50,
            "ShiftSNRScheduler": 15,
        }

        mvd_image = self.pipeline(
            input_images[0:1],
            num_inference_steps=infer_steps_dict[self.pipeline.scheduler.__class__.__name__.removesuffix("MLX")],
            prompt=prompt,
            sync_condition=sync_condition,
            guidance_scale=3.0,
            **kwargs,
        ).images

        if "pbr" in self.mode:
            mvd_image = {"albedo": mvd_image[:num_view], "mr": mvd_image[num_view:]}
            # mvd_image = {'albedo':mvd_image[:num_view]}
        else:
            mvd_image = {"hdr": mvd_image}

        return mvd_image
