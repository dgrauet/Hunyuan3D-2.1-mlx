"""MLX texture generation pipeline.

Port of ``textureGenPipeline.py``: the same classes, methods and statements,
with the renderer, the view processor, the multiview diffusion and the
super-resolution replaced by their MLX counterparts. Differences are marked
``MLX:``.
"""

import os
import mlx.core as mx
import copy
import trimesh
import numpy as np
from PIL import Image
from typing import List
from DifferentiableRenderer.mesh_render_mlx import MeshRenderMLX
from utils.simplify_mesh_utils import remesh_mesh
from utils.multiview_utils_mlx import multiviewDiffusionNetMLX
from utils.pipeline_utils_mlx import ViewProcessorMLX
from utils.image_super_utils_mlx import imageSuperNetMLX
from utils.uvwrap_utils import mesh_uv_wrap
from DifferentiableRenderer.mesh_utils_mlx import convert_obj_to_glb
import warnings

warnings.filterwarnings("ignore")


class Hunyuan3DPaintConfigMLX:
    def __init__(self, max_num_view, resolution):
        self.device = "gpu"

        # MLX: absolute, so the pipeline runs from any working directory.
        self.multiview_cfg_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "cfgs", "hunyuan-paint-pbr.yaml"
        )
        self.custom_pipeline = "hunyuanpaintpbr_mlx"
        # MLX: the converted weights sit together in one HuggingFace
        # repository or local directory (HUNYUAN3D_MLX_WEIGHTS_DIR overrides
        # it). DINOv2 is loaded with the multiview model, and the RealESRGAN
        # file is looked up in the same place.
        self.multiview_pretrained_path = "dgrauet/hunyuan3d-2.1-mlx"
        self.dino_ckpt_path = "paint_dino.safetensors"
        self.realesrgan_ckpt_path = "realesrgan_x4plus.safetensors"

        # MLX: cap on the buffer cache, in GiB (None keeps the MLX default).
        # MLX keeps freed buffers for reuse up to its memory limit, so over
        # the denoising loop the cache grows to ~21 GiB next to ~10 GiB of
        # live arrays. Capping it holds the footprint near the live set and
        # measured no slower (the 6-view diffusion was ~12% faster).
        self.mlx_cache_limit_gb = 2

        self.raster_mode = "mlx"
        self.bake_mode = "back_sample"
        self.render_size = 1024 * 2
        self.texture_size = 1024 * 4
        self.max_selected_view_num = max_num_view
        self.resolution = resolution
        self.bake_exp = 4
        self.merge_method = "fast"

        # view selection
        self.candidate_camera_azims = [0, 90, 180, 270, 0, 180]
        self.candidate_camera_elevs = [0, 0, 0, 0, 90, -90]
        self.candidate_view_weights = [1, 0.1, 0.5, 0.1, 0.05, 0.05]

        for azim in range(0, 360, 30):
            self.candidate_camera_azims.append(azim)
            self.candidate_camera_elevs.append(20)
            self.candidate_view_weights.append(0.01)

            self.candidate_camera_azims.append(azim)
            self.candidate_camera_elevs.append(-20)
            self.candidate_view_weights.append(0.01)


class Hunyuan3DPaintPipelineMLX:

    def __init__(self, config=None) -> None:
        self.config = config if config is not None else Hunyuan3DPaintConfigMLX()
        self.models = {}
        self.stats_logs = {}
        self.render = MeshRenderMLX(
            default_resolution=self.config.render_size,
            texture_size=self.config.texture_size,
            bake_mode=self.config.bake_mode,
            raster_mode=self.config.raster_mode,
        )
        self.view_processor = ViewProcessorMLX(self.config, self.render)
        self.load_models()

    def load_models(self):
        # MLX: where the reference empties the CUDA cache
        self._apply_mlx_cache_limit()
        self.models["super_model"] = imageSuperNetMLX(self.config)
        self.models["multiview_model"] = multiviewDiffusionNetMLX(self.config)
        print("Models Loaded.")

    def _apply_mlx_cache_limit(self) -> None:
        """MLX: cap the buffer cache at ``config.mlx_cache_limit_gb``.

        The limit is process-wide and stays in place after the pipeline
        returns; it also releases what an earlier stage left in the cache.
        """
        limit_gb = getattr(self.config, "mlx_cache_limit_gb", None)
        if limit_gb is None:
            return
        mx.set_cache_limit(int(limit_gb * 1024**3))

    def __call__(self, mesh_path=None, image_path=None, output_mesh_path=None, use_remesh=True, save_glb=True):
        """Generate texture for 3D mesh using multiview diffusion"""
        # Ensure image_prompt is a list
        if isinstance(image_path, str):
            image_prompt = Image.open(image_path)
        elif isinstance(image_path, Image.Image):
            image_prompt = image_path
        else:
            # MLX: the reference leaves image_prompt unbound for a list
            image_prompt = image_path
        if not isinstance(image_prompt, List):
            image_prompt = [image_prompt]
        else:
            image_prompt = image_path

        # Process mesh
        path = os.path.dirname(mesh_path)
        if use_remesh:
            processed_mesh_path = os.path.join(path, "white_mesh_remesh.obj")
            remesh_mesh(mesh_path, processed_mesh_path)
        else:
            processed_mesh_path = mesh_path

        # Output path
        if output_mesh_path is None:
            output_mesh_path = os.path.join(path, f"textured_mesh.obj")

        # Load mesh
        mesh = trimesh.load(processed_mesh_path)
        mesh = mesh_uv_wrap(mesh)
        self.render.load_mesh(mesh=mesh)

        ########### View Selection #########
        selected_camera_elevs, selected_camera_azims, selected_view_weights = self.view_processor.bake_view_selection(
            self.config.candidate_camera_elevs,
            self.config.candidate_camera_azims,
            self.config.candidate_view_weights,
            self.config.max_selected_view_num,
        )

        normal_maps = self.view_processor.render_normal_multiview(
            selected_camera_elevs, selected_camera_azims, use_abs_coor=True
        )
        position_maps = self.view_processor.render_position_multiview(selected_camera_elevs, selected_camera_azims)

        ##########  Style  ###########
        image_caption = "high quality"
        image_style = []
        for image in image_prompt:
            image = image.resize((512, 512))
            if image.mode == "RGBA":
                white_bg = Image.new("RGB", image.size, (255, 255, 255))
                white_bg.paste(image, mask=image.getchannel("A"))
                image = white_bg
            image_style.append(image)
        image_style = [image.convert("RGB") for image in image_style]

        ###########  Multiview  ##########
        multiviews_pbr = self.models["multiview_model"](
            image_style,
            normal_maps + position_maps,
            prompt=image_caption,
            custom_view_size=self.config.resolution,
            resize_input=True,
        )
        ###########  Enhance  ##########
        enhance_images = {}
        enhance_images["albedo"] = copy.deepcopy(multiviews_pbr["albedo"])
        enhance_images["mr"] = copy.deepcopy(multiviews_pbr["mr"])

        for i in range(len(enhance_images["albedo"])):
            enhance_images["albedo"][i] = self.models["super_model"](enhance_images["albedo"][i])
            enhance_images["mr"][i] = self.models["super_model"](enhance_images["mr"][i])

        ###########  Bake  ##########
        # As upstream: len(enhance_images) counts the two maps, not the
        # views, so only the first two views are resized. back_project
        # takes each view at its own size.
        for i in range(len(enhance_images)):
            enhance_images["albedo"][i] = enhance_images["albedo"][i].resize(
                (self.config.render_size, self.config.render_size)
            )
            enhance_images["mr"][i] = enhance_images["mr"][i].resize((self.config.render_size, self.config.render_size))
        texture, mask = self.view_processor.bake_from_multiview(
            enhance_images["albedo"], selected_camera_elevs, selected_camera_azims, selected_view_weights
        )
        mask_np = (mask.squeeze(-1) * 255).astype(np.uint8)
        texture_mr, mask_mr = self.view_processor.bake_from_multiview(
            enhance_images["mr"], selected_camera_elevs, selected_camera_azims, selected_view_weights
        )
        mask_mr_np = (mask_mr.squeeze(-1) * 255).astype(np.uint8)

        ##########  inpaint  ###########
        texture = self.view_processor.texture_inpaint(texture, mask_np)
        self.render.set_texture(texture, force_set=True)
        if "mr" in enhance_images:
            texture_mr = self.view_processor.texture_inpaint(texture_mr, mask_mr_np)
            self.render.set_texture_mr(texture_mr)

        self.render.save_mesh(output_mesh_path, downsample=True)

        if save_glb:
            convert_obj_to_glb(output_mesh_path, output_mesh_path.replace(".obj", ".glb"))
            output_glb_path = output_mesh_path.replace(".obj", ".glb")

        return output_mesh_path
