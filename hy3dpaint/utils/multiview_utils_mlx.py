"""MLX multiview diffusion wrapper for the Hunyuan3D texture pipeline.

Port of ``multiview_utils.py``: the same class, methods and statements, with
the diffusers pipeline replaced by ``HunyuanPaintModelMLX`` and its call by
``generate_multiview_pbr``. Differences are marked ``MLX:``.
"""

import os
import mlx.core as mx
import random
import numpy as np
from PIL import Image
from typing import List
from omegaconf import OmegaConf

from hunyuanpaintpbr_mlx.inference import generate_multiview_pbr
from hunyuanpaintpbr_mlx.load_model import HunyuanPaintModelMLX
from utils.image_super_utils_mlx import resolve_ckpt_path


class multiviewDiffusionNetMLX:
    def __init__(self, config) -> None:
        self.device = config.device

        cfg_path = config.multiview_cfg_path
        cfg = OmegaConf.load(cfg_path)
        self.cfg = cfg
        self.mode = self.cfg.model.params.stable_diffusion_config.custom_pipeline[2:]

        # MLX: one call loads the converted UNet and VAE, in fp16 like the
        # reference. The model carries the scheduler the reference sets here
        # (UniPC, trailing timestep spacing).
        pipeline = HunyuanPaintModelMLX.from_pretrained(config.multiview_pretrained_path)
        setattr(pipeline, "view_size", cfg.model.params.get("view_size", 320))
        self.pipeline = pipeline

        # MLX: the converted UNet always has the DINO branch (use_dino), and
        # config.dino_ckpt_path names the converted weights, which ship with
        # the paint weights.
        from hunyuanpaintpbr_mlx.dino_mlx import Dino_v2MLX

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
        # MLX: the generator is a seed, drawn from mx.random.
        kwargs = dict(seed=0)

        num_view = len(control_images) // 2
        normal_image = [[control_images[i] for i in range(num_view)]]
        position_image = [[control_images[i + num_view] for i in range(num_view)]]

        # MLX: generate_multiview_pbr takes one size and float arrays; the
        # reference pipeline converts the PIL lists itself. The reference
        # passes no camera_azims, so the view-dependent guidance scale is 1
        # for every view; none are passed here either.
        kwargs["view_size"] = custom_view_size
        kwargs["normal_maps"] = [
            np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0 for image in normal_image[0]
        ]
        kwargs["position_maps"] = [
            np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0 for image in position_image[0]
        ]

        dino_hidden_states = self.dino_v2(input_images[0])
        kwargs["dino_hidden_states"] = dino_hidden_states

        sync_condition = None

        infer_steps_dict = {
            "EulerAncestralDiscreteScheduler": 30,
            "UniPCMultistepScheduler": 15,
            "DDIMScheduler": 50,
            "ShiftSNRScheduler": 15,
        }

        # MLX: the prompt is not passed; the model uses its learned material
        # embeddings, as the reference pipeline does with this checkpoint.
        mvd_image = generate_multiview_pbr(
            self.pipeline,
            reference_image=np.array(input_images[0].convert("RGB")),
            num_inference_steps=infer_steps_dict[self.pipeline.scheduler.__class__.__name__.removesuffix("MLX")],
            guidance_scale=3.0,
            **kwargs,
        )
        mvd_image = [Image.fromarray(image) for image in mvd_image["albedo"] + mvd_image["mr"]]

        if "pbr" in self.mode:
            mvd_image = {"albedo": mvd_image[:num_view], "mr": mvd_image[num_view:]}
            # mvd_image = {'albedo':mvd_image[:num_view]}
        else:
            mvd_image = {"hdr": mvd_image}

        return mvd_image
