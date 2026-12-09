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
    def test_forward_one_keeps_the_reference_preprocessing_and_settings(self):
        ref = _source(_functions(_class(_tree("utils/multiview_utils.py"), "multiviewDiffusionNet").body)["forward_one"])
        new = _source(
            _functions(_class(_tree("utils/multiview_utils_mlx.py"), "multiviewDiffusionNetMLX").body)["forward_one"]
        )
        # Everything up to the generator, then the view split, are the reference statements.
        head = ref[: ref.index("kwargs = dict(")]
        assert new.startswith(head)
        for statement in (
            "num_view = len(control_images) // 2",
            "normal_image = [[control_images[i] for i in range(num_view)]]",
            "position_image = [[control_images[i + num_view] for i in range(num_view)]]",
            "guidance_scale=3.0",
            "'UniPCMultistepScheduler': 15",
            "dino_hidden_states = self.dino_v2(input_images[0])",
            "kwargs['dino_hidden_states'] = dino_hidden_states",
        ):
            assert statement in ref and statement in new, statement
        assert ref[ref.index("if 'pbr' in self.mode"):] == new[new.index("if 'pbr' in self.mode"):]
        # The reference never passes camera_azims: the view-dependent guidance scale stays 1.
        assert "camera_azims" not in ref and "camera_azims" not in new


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
