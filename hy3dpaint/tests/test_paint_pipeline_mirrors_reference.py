"""The MLX paint pipeline files mirror their reference file.

Both sources are parsed, not imported: the reference needs torch, diffusers
and Blender. Statements are compared through ``ast.unparse``, which ignores
comments and formatting.
"""

import ast
import os

import pytest

PAINT_DIR = os.path.join(os.path.dirname(__file__), "..")


def _tree(path):
    with open(os.path.join(PAINT_DIR, path)) as f:
        return ast.parse(f.read())


def _functions(body):
    return {node.name: node for node in body if isinstance(node, ast.FunctionDef)}


def _class(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def _signature(function):
    args = function.args
    defaults = [None] * (len(args.args) - len(args.defaults)) + [ast.unparse(d) for d in args.defaults]
    return list(zip([a.arg for a in args.args], defaults))


def _source(function):
    """The function's statements, without its docstring."""
    body = function.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return "\n".join(ast.unparse(statement) for statement in body)


# (reference file, class, MLX file, class, methods only the MLX class has)
CLASSES = [
    ("utils/pipeline_utils.py", "ViewProcessor", "utils/pipeline_utils_mlx.py", "ViewProcessorMLX", set()),
    ("textureGenPipeline.py", "Hunyuan3DPaintConfig", "textureGenPipeline_mlx.py", "Hunyuan3DPaintConfigMLX", set()),
    (
        "textureGenPipeline.py",
        "Hunyuan3DPaintPipeline",
        "textureGenPipeline_mlx.py",
        "Hunyuan3DPaintPipelineMLX",
        {"_apply_mlx_cache_limit"},
    ),
    ("utils/multiview_utils.py", "multiviewDiffusionNet", "utils/multiview_utils_mlx.py", "multiviewDiffusionNetMLX", set()),
    ("utils/image_super_utils.py", "imageSuperNet", "utils/image_super_utils_mlx.py", "imageSuperNetMLX", set()),
]


@pytest.mark.parametrize("ref_file,ref_class,new_file,new_class,mlx_only", CLASSES)
def test_same_methods_in_the_same_order_with_the_same_signatures(ref_file, ref_class, new_file, new_class, mlx_only):
    ref = _functions(_class(_tree(ref_file), ref_class).body)
    new = _functions(_class(_tree(new_file), new_class).body)
    assert [name for name in new if name not in mlx_only] == list(ref)
    assert mlx_only <= set(new)
    for name in ref:
        assert _signature(new[name]) == _signature(ref[name]), name


class TestViewProcessor:
    def test_statements_are_the_reference_ones(self):
        ref = _functions(_class(_tree("utils/pipeline_utils.py"), "ViewProcessor").body)
        new = _functions(_class(_tree("utils/pipeline_utils_mlx.py"), "ViewProcessorMLX").body)
        for name in ("__init__", "render_normal_multiview", "render_position_multiview", "bake_view_selection",
                     "bake_from_multiview"):
            assert _source(new[name]) == _source(ref[name]), name
        # texture_inpaint differs by its two tensor constructions only.
        ref_lines = _source(ref["texture_inpaint"]).splitlines()
        new_lines = _source(new["texture_inpaint"]).splitlines()
        assert len(new_lines) == len(ref_lines)
        differing = [r for r, n in zip(ref_lines, new_lines) if r != n]
        assert len(differing) == 2 and all("torch.tensor" in line for line in differing)


class TestPipeline:
    # Values that name CUDA, torch checkpoints or the CUDA rasterizer in the reference.
    MLX_VALUES = {
        "device", "multiview_cfg_path", "custom_pipeline", "multiview_pretrained_path", "dino_ckpt_path",
        "realesrgan_ckpt_path", "raster_mode",
    }
    MLX_ONLY = {"mlx_cache_limit_gb"}

    @staticmethod
    def _config(path, name):
        init = _functions(_class(_tree(path), name).body)["__init__"]
        values = {}
        for node in ast.walk(init):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
                values[node.targets[0].attr] = ast.unparse(node.value)
        return init, values

    def test_config_defaults_are_the_reference_ones(self):
        ref_init, ref = self._config("textureGenPipeline.py", "Hunyuan3DPaintConfig")
        new_init, new = self._config("textureGenPipeline_mlx.py", "Hunyuan3DPaintConfigMLX")
        assert [name for name in new if name not in self.MLX_ONLY] == list(ref)
        for name, value in ref.items():
            if name not in self.MLX_VALUES:
                assert new[name] == value, name
        assert new["raster_mode"] == "'mlx'" and ref["raster_mode"] == "'cr'"
        # The candidate views are built by the same loop.
        assert ast.unparse(new_init.body[-1]) == ast.unparse(ref_init.body[-1])

    def test_call_differs_from_the_reference_only_where_marked(self):
        ref = _functions(_class(_tree("textureGenPipeline.py"), "Hunyuan3DPaintPipeline").body)["__call__"]
        new = _functions(_class(_tree("textureGenPipeline_mlx.py"), "Hunyuan3DPaintPipelineMLX").body)["__call__"]
        assert not new.decorator_list  # torch.no_grad has no counterpart
        ref_source = _source(ref).replace(".squeeze(-1).cpu().numpy()", ".squeeze(-1)")
        # MLX: a list of images is accepted; the reference leaves image_prompt unbound.
        new_source = _source(new).replace("else:\n    image_prompt = image_path\nif not", "if not", 1)
        assert new_source == ref_source

    def test_init_and_load_models(self):
        ref = _functions(_class(_tree("textureGenPipeline.py"), "Hunyuan3DPaintPipeline").body)
        new = _functions(_class(_tree("textureGenPipeline_mlx.py"), "Hunyuan3DPaintPipelineMLX").body)
        renames = {
            "Hunyuan3DPaintConfig()": "Hunyuan3DPaintConfigMLX()",
            "MeshRender(": "MeshRenderMLX(",
            "ViewProcessor(": "ViewProcessorMLX(",
            "imageSuperNet(": "imageSuperNetMLX(",
            "multiviewDiffusionNet(": "multiviewDiffusionNetMLX(",
            "torch.cuda.empty_cache()": "self._apply_mlx_cache_limit()",
        }
        for name in ("__init__", "load_models"):
            source = _source(ref[name])
            for old, replacement in renames.items():
                source = source.replace(old, replacement)
            assert _source(new[name]) == source, name


class TestMultiviewWrapper:
    def test_forward_one_differs_from_the_reference_only_where_marked(self):
        ref = _source(_functions(_class(_tree("utils/multiview_utils.py"), "multiviewDiffusionNet").body)["forward_one"])
        new = _source(
            _functions(_class(_tree("utils/multiview_utils_mlx.py"), "multiviewDiffusionNetMLX").body)["forward_one"]
        )
        # MLX: the generator is a PRNG key, and the scheduler class has the MLX suffix.
        ref = ref.replace(
            "torch.Generator(device=self.pipeline.device).manual_seed(0)", "mx.random.key(0)"
        ).replace("self.pipeline.scheduler.__class__.__name__", "self.pipeline.scheduler.__class__.__name__.removesuffix('MLX')")
        assert new == ref
        # The reference never passes camera_azims: the view-dependent guidance scale stays 1.
        assert "camera_azims" not in ref

    def test_init_sets_the_pipeline_up_like_the_reference(self):
        ref = _source(_functions(_class(_tree("utils/multiview_utils.py"), "multiviewDiffusionNet").body)["__init__"])
        new = _source(
            _functions(_class(_tree("utils/multiview_utils_mlx.py"), "multiviewDiffusionNetMLX").body)["__init__"]
        )
        for statement in (
            "pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config, timestep_spacing='trailing')",
            "pipeline.set_progress_bar_config(disable=True)",
            "pipeline.eval()",
            "setattr(pipeline, 'view_size', cfg.model.params.get('view_size', 320))",
            "if hasattr(self.pipeline.unet, 'use_dino') and self.pipeline.unet.use_dino:",
        ):
            assert statement in ref, statement
            assert statement.replace("UniPCMultistepScheduler.", "UniPCMultistepSchedulerMLX.") in new, statement
        assert "torch_dtype=torch.float16" in ref and "dtype=mx.float16" in new


def _full_signature(function):
    """Positional, variadic and keyword-only arguments with their defaults; annotations are left out."""
    args = function.args
    kw_defaults = [None if d is None else ast.unparse(d) for d in args.kw_defaults]
    return (
        _signature(function),
        args.vararg.arg if args.vararg else None,
        list(zip([a.arg for a in args.kwonlyargs], kw_defaults)),
        args.kwarg.arg if args.kwarg else None,
    )


def _nested(function, name):
    return next(n for n in ast.walk(function) if isinstance(n, ast.FunctionDef) and n.name == name)


# (reference file, class, MLX file, class, reference methods that are not ported, methods only the MLX class has)
DIFFUSION_CLASSES = [
    (
        "hunyuanpaintpbr/pipeline.py",
        "HunyuanPaintPipeline",
        "hunyuanpaintpbr_mlx/pipeline_mlx.py",
        "HunyuanPaintPipelineMLX",
        {"set_learned_parameters"},  # training
        {"from_pretrained"},  # DiffusionPipeline.from_pretrained
    ),
    ("hunyuanpaintpbr/unet/modules.py", "Dino_v2", "hunyuanpaintpbr_mlx/unet/modules_mlx.py", "Dino_v2MLX", set(), set()),
    (
        "hunyuanpaintpbr/unet/modules.py",
        "Basic2p5DTransformerBlock",
        "hunyuanpaintpbr_mlx/unet/modules_mlx.py",
        "Basic2p5DTransformerBlock",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/modules.py",
        "ImageProjModel",
        "hunyuanpaintpbr_mlx/unet/modules_mlx.py",
        "ImageProjModel",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/modules.py",
        "UNet2p5DConditionModel",
        "hunyuanpaintpbr_mlx/unet/modules_mlx.py",
        "UNet2p5DConditionModelMLX",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "AttnUtils",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "AttnUtils",
        {"check_pytorch_compatibility", "handle_deprecation_warning"},  # guards against old torch and diffusers
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "BaseAttnProcessor",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "BaseAttnProcessor",
        set(),
        {"register_module"},  # torch.nn.Module.register_module
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "RotaryEmbedding",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "RotaryEmbedding",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "AttnCore",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "AttnCore",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "PoseRoPEAttnProcessor2_0",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "PoseRoPEAttnProcessor2_0",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "SelfAttnProcessor2_0",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "SelfAttnProcessor2_0",
        set(),
        set(),
    ),
    (
        "hunyuanpaintpbr/unet/attn_processor.py",
        "RefAttnProcessor2_0",
        "hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py",
        "RefAttnProcessor2_0",
        set(),
        set(),
    ),
]


class TestDiffusionPipeline:
    """``pipeline.py``, ``unet/modules.py`` and ``unet/attn_processor.py`` against their MLX ports."""

    @pytest.mark.parametrize("ref_file,ref_class,new_file,new_class,not_ported,mlx_only", DIFFUSION_CLASSES)
    def test_same_methods_in_the_same_order_with_the_same_signatures(
        self, ref_file, ref_class, new_file, new_class, not_ported, mlx_only
    ):
        """``forward`` is ``__call__`` in MLX; everything else keeps its name."""
        ref = _functions(_class(_tree(ref_file), ref_class).body)
        new = _functions(_class(_tree(new_file), new_class).body)
        assert not_ported <= set(ref) and mlx_only <= set(new)
        ref = {("__call__" if name == "forward" else name): f for name, f in ref.items() if name not in not_ported}
        assert [name for name in new if name not in mlx_only] == list(ref)
        for name in ref:
            assert _full_signature(new[name]) == _full_signature(ref[name]), name

    def test_module_level_definitions_are_in_the_reference_order(self):
        def names(path):
            return [n.name for n in _tree(path).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]

        renames = {"Dino_v2": "Dino_v2MLX", "UNet2p5DConditionModel": "UNet2p5DConditionModelMLX"}
        not_ported = {"compute_voxel_grid_mask", "compute_multi_resolution_mask"}  # attention masks, unused
        ref = [renames.get(n, n) for n in names("hunyuanpaintpbr/unet/modules.py") if n not in not_ported]
        new = [n for n in names("hunyuanpaintpbr_mlx/unet/modules_mlx.py") if not n.startswith("_") or n in ref]
        assert new == ref

        assert names("hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py") == names("hunyuanpaintpbr/unet/attn_processor.py")
        assert names("hunyuanpaintpbr_mlx/pipeline_mlx.py") == ["to_rgb_image", "HunyuanPaintPipelineMLX"]
        assert names("hunyuanpaintpbr/pipeline.py") == ["to_rgb_image", "HunyuanPaintPipeline"]

    def test_module_level_functions_keep_their_signatures(self):
        for ref_file, new_file in (
            ("hunyuanpaintpbr/pipeline.py", "hunyuanpaintpbr_mlx/pipeline_mlx.py"),
            ("hunyuanpaintpbr/unet/modules.py", "hunyuanpaintpbr_mlx/unet/modules_mlx.py"),
        ):
            ref, new = _functions(_tree(ref_file).body), _functions(_tree(new_file).body)
            for name in set(ref) & set(new):
                assert _full_signature(new[name]) == _full_signature(ref[name]), name

    def test_statements_without_tensors_are_the_reference_ones(self):
        ref_tree, new_tree = _tree("hunyuanpaintpbr/pipeline.py"), _tree("hunyuanpaintpbr_mlx/pipeline_mlx.py")
        assert _source(_functions(new_tree.body)["to_rgb_image"]) == _source(_functions(ref_tree.body)["to_rgb_image"])
        ref = _functions(_class(ref_tree, "HunyuanPaintPipeline").body)
        new = _functions(_class(new_tree, "HunyuanPaintPipelineMLX").body)
        for name in ("eval", "set_pbr_settings"):
            assert _source(new[name]) == _source(ref[name]), name
        # The view-dependent guidance scale.
        assert _source(_nested(new["denoise"], "cam_mapping")) == _source(_nested(ref["denoise"], "cam_mapping"))

        ref = _functions(_class(_tree("hunyuanpaintpbr/unet/modules.py"), "UNet2p5DConditionModel").body)
        new = _functions(_class(_tree("hunyuanpaintpbr_mlx/unet/modules_mlx.py"), "UNet2p5DConditionModelMLX").body)
        assert _source(new["init_attention"]) == _source(ref["init_attention"])

    def test_the_2p5d_unet_settings_are_the_reference_ones(self):
        """The flags and constants ``UNet2p5DConditionModel.__init__`` sets."""

        def settings(path, name):
            init = _functions(_class(_tree(path), name).body)["__init__"]
            values = {}
            for node in ast.walk(init):
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
                    if isinstance(node.value, ast.Constant):
                        values[node.targets[0].attr] = node.value.value
            return values

        ref = settings("hunyuanpaintpbr/unet/modules.py", "UNet2p5DConditionModel")
        new = settings("hunyuanpaintpbr_mlx/unet/modules_mlx.py", "UNet2p5DConditionModelMLX")
        assert new == ref
        assert ref["use_dual_stream"] is True and ref["pbr_token_channels"] == 77

    def test_call_defaults_are_the_reference_ones(self):
        """Guidance scale, size and step count of ``HunyuanPaintPipeline.__call__``."""
        new = _functions(_class(_tree("hunyuanpaintpbr_mlx/pipeline_mlx.py"), "HunyuanPaintPipelineMLX").body)
        defaults = dict(_full_signature(new["__call__"])[2])
        assert defaults["guidance_scale"] == "3.0" and defaults["num_inference_steps"] == "15"
        assert defaults["width"] == defaults["height"] == "512"


class TestMeshUtils:
    # Blender scene handling, with no counterpart outside Blender.
    BLENDER_ONLY = {"_setup_blender_scene", "_clear_scene_objects", "_select_mesh_objects", "_apply_auto_smooth"}
    MLX_ONLY = {"_read_mtl_texture_maps"}
    # Same role, other arguments: they act on a trimesh instead of the Blender selection.
    ADAPTED = {"_merge_vertices_if_needed", "_apply_shading", "convert_obj_to_glb"}

    def test_functions(self):
        ref = _functions(_tree("DifferentiableRenderer/mesh_utils.py").body)
        new = _functions(_tree("DifferentiableRenderer/mesh_utils_mlx.py").body)
        assert [n for n in new if n not in self.MLX_ONLY] == [n for n in ref if n not in self.BLENDER_ONLY]
        for name in ref:
            if name in self.BLENDER_ONLY:
                continue
            if name not in self.ADAPTED:
                assert _source(new[name]) == _source(ref[name]), name
                assert _signature(new[name]) == _signature(ref[name]), name
        assert _signature(new["convert_obj_to_glb"]) == _signature(ref["convert_obj_to_glb"])
