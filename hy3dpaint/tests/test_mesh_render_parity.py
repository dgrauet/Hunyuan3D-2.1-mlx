"""MeshRenderMLX against the reference MeshRender, method by method.

The reference class runs unmodified on the torch CPU device. Its only
missing piece off CUDA is the ``custom_rasterizer`` extension, replaced here
by a stand-in built on the same mlx-arsenal rasterizer the port uses, so
every difference these tests see comes from the renderer code itself.

Needs torch and trimesh (dev-only dependencies): skipped where they are not
installed, CI included.
"""

import os
import sys
import types

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlx_arsenal.rasterize import rasterize_triangles  # noqa: E402

from DifferentiableRenderer import mesh_render_mlx as port  # noqa: E402
from DifferentiableRenderer.mesh_render_mlx import MeshRenderMLX  # noqa: E402


def _custom_rasterizer_stand_in():
    module = types.ModuleType("custom_rasterizer")

    def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
        findices, barycentric = rasterize_triangles(
            mx.array(pos[0].numpy()), mx.array(tri.numpy()), resolution[1], resolution[0]
        )
        return torch.from_numpy(np.array(findices)), torch.from_numpy(np.array(barycentric))

    def interpolate(col, findices, barycentric, tri):
        # custom_rasterizer/render.py, verbatim
        f = findices - 1 + (findices == 0)
        vcol = col[0, tri.long()[f.long()]]
        result = barycentric.view(*barycentric.shape, 1) * vcol
        result = torch.sum(result, axis=-2)
        return result.view(1, *result.shape)

    module.rasterize = rasterize
    module.interpolate = interpolate
    return module


@pytest.fixture(scope="module")
def reference():
    """The reference module, importable without CUDA."""
    saved = sys.modules.get("custom_rasterizer")
    sys.modules["custom_rasterizer"] = _custom_rasterizer_stand_in()
    from DifferentiableRenderer import MeshRender as module

    yield module
    if saved is None:
        del sys.modules["custom_rasterizer"]
    else:
        sys.modules["custom_rasterizer"] = saved


def _mesh():
    """A bumpy sphere with a spherical UV layout (642 vertices, 1280 faces)."""
    sphere = trimesh.creation.icosphere(subdivisions=3)
    v = np.asarray(sphere.vertices, dtype=np.float32)
    bump = 1.0 + 0.25 * np.sin(3 * v[:, 0]) * np.cos(4 * v[:, 1]) + 0.15 * v[:, 2]
    v = (v * bump[:, None] * np.array([1.0, 0.8, 1.2]) + np.array([0.3, -0.2, 0.1])).astype(np.float32)
    n = np.asarray(sphere.vertices)
    uv = np.stack(
        [0.05 + 0.9 * (np.arctan2(n[:, 1], n[:, 0]) / (2 * np.pi) + 0.5), 0.05 + 0.9 * (n[:, 2] * 0.5 + 0.5)], axis=1
    ).astype(np.float32)
    return v, np.asarray(sphere.faces, dtype=np.int32), uv


def _pair(reference, resolution=96, texture_size=128, auto_center=True, **kwargs):
    v, f, uv = _mesh()
    ref = reference.MeshRender(
        default_resolution=resolution, texture_size=texture_size, raster_mode="cr", device="cpu", **kwargs
    )
    new = MeshRenderMLX(default_resolution=resolution, texture_size=texture_size, **kwargs)
    # The reference edits the arrays it is given in place: hand out copies.
    ref.set_mesh(v.copy(), f.copy(), uv.copy(), f.copy(), auto_center=auto_center)
    new.set_mesh(v.copy(), f.copy(), uv.copy(), f.copy(), auto_center=auto_center)
    return ref, new


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.numpy()
    if isinstance(x, Image.Image):
        return np.array(x)
    return np.array(x)


def _assert_close(ref, new, atol=2e-6, bad_frac=0.0):
    """Arrays agree within ``atol``, except on at most ``bad_frac`` of the pixels.

    The two renderers build their clip-space vertices with different float32
    libraries, so a pixel exactly on a triangle edge can go to either side.
    """
    ref, new = _np(ref), _np(new)
    assert ref.shape == new.shape
    assert ref.dtype == new.dtype
    bad = np.abs(ref.astype(np.float64) - new.astype(np.float64)) > atol
    if bad.ndim > 2:
        bad = bad.reshape(bad.shape[0], bad.shape[1], -1).any(-1)
    assert bad.mean() <= bad_frac, f"{bad.sum()} of {bad.size} differ (allowed {bad_frac:.2%})"


VIEWS = [(0, 0), (20, 130), (-35, 250), (90, 0)]
EDGE = 0.001  # share of pixels allowed to sit on the other side of an edge (none do today)


class TestSetMesh:
    @pytest.mark.parametrize("auto_center", [True, False])
    def test_geometry_and_normalization(self, reference, auto_center):
        ref, new = _pair(reference, auto_center=auto_center)
        _assert_close(ref.vtx_pos, new.vtx_pos, atol=1e-6)
        np.testing.assert_array_equal(_np(ref.pos_idx), _np(new.pos_idx))
        _assert_close(ref.vtx_uv, new.vtx_uv, atol=0)
        np.testing.assert_array_equal(_np(ref.uv_idx), _np(new.uv_idx))
        assert new.scale_factor == ref.scale_factor
        assert type(new.mesh_normalize_scale_factor) is type(ref.mesh_normalize_scale_factor)
        assert new.mesh_normalize_scale_factor == pytest.approx(ref.mesh_normalize_scale_factor, rel=1e-6)
        np.testing.assert_allclose(new.mesh_normalize_scale_center, ref.mesh_normalize_scale_center, atol=1e-6)
        assert new.get_face_num() == ref.get_face_num()
        assert new.get_vertex_num() == ref.get_vertex_num()

    @pytest.mark.parametrize("normalize", [True, False])
    def test_get_mesh(self, reference, normalize):
        ref, new = _pair(reference)
        for a, b in zip(ref.get_mesh(normalize=normalize), new.get_mesh(normalize=normalize)):
            assert a.dtype == b.dtype
            np.testing.assert_allclose(b, a, atol=2e-6)

    @pytest.mark.parametrize("from_one_index", [True, False])
    def test_get_face_areas(self, reference, from_one_index):
        ref, new = _pair(reference)
        a, b = ref.get_face_areas(from_one_index), new.get_face_areas(from_one_index)
        assert a.dtype == b.dtype
        np.testing.assert_allclose(b, a, rtol=1e-5)

    def test_extract_textiles(self, reference):
        ref, new = _pair(reference)
        np.testing.assert_array_equal(new.tex_grid, _np(ref.tex_grid))
        np.testing.assert_array_equal(new.texture_indices, _np(ref.texture_indices))
        assert new.tex_grid.dtype == _np(ref.tex_grid).dtype
        assert new.texture_indices.dtype == _np(ref.texture_indices).dtype
        _assert_close(ref.tex_position, new.tex_position)
        _assert_close(ref.tex_normal, new.tex_normal)


class TestRender:
    @pytest.mark.parametrize("shader_type", ["face", "vertex"])
    @pytest.mark.parametrize("use_abs_coor", [True, False])
    @pytest.mark.parametrize("normalize_rgb", [True, False])
    def test_render_normal(self, reference, shader_type, use_abs_coor, normalize_rgb):
        ref, new = _pair(reference, shader_type=shader_type)
        for elev, azim in VIEWS:
            kwargs = dict(use_abs_coor=use_abs_coor, normalize_rgb=normalize_rgb, bg_color=[0.2, 0.4, 0.6])
            a = ref.render_normal(elev, azim, **kwargs)
            b = new.render_normal(elev, azim, **kwargs)
            assert isinstance(b, mx.array)
            _assert_close(a, b, atol=1e-5, bad_frac=EDGE)

    def test_positional_arguments_are_in_the_reference_order(self, reference):
        ref, new = _pair(reference)
        args = (20, 130, 1.7, [0.05, -0.1, 0.0], 64)
        _assert_close(ref.render_normal(*args, [1, 1, 1], True), new.render_normal(*args, [1, 1, 1], True),
                      atol=1e-5, bad_frac=EDGE)
        _assert_close(ref.render_position(*args), new.render_position(*args), atol=1e-5, bad_frac=EDGE)
        a, b = ref.render_alpha(*args, "np"), new.render_alpha(*args, "np")
        assert b.shape == (1, 64, 64, 1)
        _assert_close(a, b, atol=0, bad_frac=EDGE)

    @pytest.mark.parametrize("return_type", ["th", "np", "pl"])
    def test_return_types(self, reference, return_type):
        ref, new = _pair(reference)
        for render in ("render_normal", "render_position"):
            a = getattr(ref, render)(20, 130, return_type=return_type)
            b = getattr(new, render)(20, 130, return_type=return_type)
            expected = {"th": mx.array, "np": np.ndarray, "pl": Image.Image}[return_type]
            assert isinstance(b, expected)
            if return_type == "pl":
                assert b.size == a.size and b.mode == a.mode
                # 8-bit truncation: a value on an integer boundary can land one step apart
                _assert_close(a, b, atol=1, bad_frac=EDGE)
            else:
                _assert_close(a, b, atol=1e-5, bad_frac=EDGE)

    def test_render_alpha(self, reference):
        ref, new = _pair(reference)
        for elev, azim in VIEWS:
            a = ref.render_alpha(elev, azim, return_type="np")
            b = new.render_alpha(elev, azim, return_type="np")
            assert b.dtype == np.int64
            _assert_close(a, b, atol=0, bad_frac=EDGE)
        assert isinstance(new.render_alpha(0, 0), mx.array)
        with pytest.raises(Exception, match="PIL format not supported"):
            new.render_alpha(0, 0, return_type="pl")

    def test_render_uvpos(self, reference):
        ref, new = _pair(reference)
        _assert_close(ref.render_uvpos(), new.render_uvpos(), atol=1e-6)
        _assert_close(ref.render_uvpos(return_type="np"), new.render_uvpos(return_type="np"), atol=1e-6)

    @pytest.mark.parametrize("bg", [None, 0.5])
    def test_uv_feature_map(self, reference, bg):
        ref, new = _pair(reference)
        # The reference mask is (H, W, 1): its bg fill only takes one channel.
        channel = 5 if bg is None else 1
        feat = np.random.default_rng(0).random((ref.get_vertex_num(), channel)).astype(np.float32)
        a = ref.uv_feature_map(torch.from_numpy(feat), bg=bg)
        b = new.uv_feature_map(mx.array(feat), bg=bg)
        _assert_close(a, b, atol=1e-6)

    def test_perspective_camera(self, reference):
        ref, new = _pair(reference, camera_type="perspective")
        np.testing.assert_allclose(new.camera_proj_mat, ref.camera_proj_mat, atol=1e-7)
        _assert_close(ref.render_position(20, 130), new.render_position(20, 130), atol=1e-5, bad_frac=EDGE)


def _view_image(resolution, channel=3, seed=0):
    return np.random.default_rng(seed).random((resolution, resolution, channel)).astype(np.float32)


class TestBackProject:
    @pytest.mark.parametrize("shader_type", ["face", "vertex"])
    @pytest.mark.parametrize("scale", [0, 16])
    @pytest.mark.parametrize("method", [None, "back_sample", "linear"])
    def test_back_project(self, reference, shader_type, scale, method):
        ref, new = _pair(reference, shader_type=shader_type)
        ref.set_boundary_unreliable_scale(scale)
        new.set_boundary_unreliable_scale(scale)
        assert new.bake_unreliable_kernel_size == ref.bake_unreliable_kernel_size
        image = _view_image(96)
        for elev, azim in VIEWS:
            a = ref.back_project(torch.from_numpy(image), elev, azim, method=method)
            b = new.back_project(image, elev, azim, method=method)
            assert (_np(a[1]) > 0).any()
            for name, x, y in zip(("texture", "cos_map", "boundary_map"), a, b):
                x = _np(x)
                if name == "boundary_map":
                    # The reference leaves it flat with back_sample.
                    x = x.reshape(y.shape)
                _assert_close(x, y, atol=2e-5, bad_frac=EDGE)

    def test_bake_mode_is_the_default_method(self, reference):
        ref, new = _pair(reference, bake_mode="linear")
        image = _view_image(96)
        a = ref.back_project(torch.from_numpy(image), 0, 0)
        b = new.back_project(image, 0, 0)
        _assert_close(a[0], b[0], atol=2e-5, bad_frac=EDGE)
        c = new.back_project(image, 0, 0, method="back_sample")
        assert not np.allclose(b[0], c[0])

    @pytest.mark.parametrize("kind", ["pil", "gray", "array"])
    def test_image_inputs(self, reference, kind):
        ref, new = _pair(reference)
        image = (_view_image(96) * 255).astype(np.uint8)
        if kind == "pil":
            a = ref.back_project(Image.fromarray(image), 20, 130)
            b = new.back_project(Image.fromarray(image), 20, 130)
        elif kind == "gray":
            gray = image[..., 0].astype(np.float32) / 255
            a = ref.back_project(gray, 20, 130)
            b = new.back_project(gray, 20, 130)
            assert b[0].shape == (128, 128, 1)
        else:
            a = ref.back_project(torch.from_numpy(image / 255.0), 20, 130)
            b = new.back_project(mx.array(image / 255.0), 20, 130)
        _assert_close(a[0], b[0], atol=2e-5, bad_frac=EDGE)
        _assert_close(a[1], b[1], atol=2e-5, bad_frac=EDGE)

    def test_unknown_method_and_mip_map_fail_like_the_reference(self, reference):
        ref, new = _pair(reference)
        image = _view_image(96)
        with pytest.raises(AttributeError, match="vtx_map"):
            ref.back_project(torch.from_numpy(image), 0, 0, method="mip-map")
        with pytest.raises(AttributeError, match="vtx_map"):
            new.back_project(image, 0, 0, method="mip-map")
        with pytest.raises(ValueError, match="No bake mode"):
            new.back_project(image, 0, 0, method="nearest")

    def test_bake_texture(self, reference):
        ref, new = _pair(reference)
        elevs, azims = zip(*VIEWS)
        images = [(_view_image(96, seed=i) * 255).astype(np.uint8) for i in range(len(VIEWS))]
        weights = [1, 0.1, 0.5, 0.05]
        a = ref.bake_texture([Image.fromarray(i) for i in images], elevs, azims, exp=4, weights=weights)
        b = new.bake_texture([Image.fromarray(i) for i in images], elevs, azims, exp=4, weights=weights)
        _assert_close(a[0], b[0], atol=2e-5, bad_frac=EDGE)
        assert b[1].dtype == np.bool_ and b[1].shape == (128, 128, 1)
        assert (_np(a[1]) != b[1]).mean() <= EDGE

    def test_bake_texture_from_a_batch(self, reference):
        ref, new = _pair(reference)
        elevs, azims = zip(*VIEWS)
        batch = np.stack([_view_image(96, seed=i) for i in range(len(VIEWS))]).transpose(0, 3, 1, 2)
        a = ref.bake_texture(torch.from_numpy(batch), elevs, azims)
        b = new.bake_texture(mx.array(batch), elevs, azims)
        _assert_close(a[0], b[0], atol=2e-5, bad_frac=EDGE)

    def test_fast_bake_texture(self, reference):
        ref, new = _pair(reference)
        rng = np.random.default_rng(0)
        textures = [rng.random((128, 128, 3)).astype(np.float32) for _ in range(4)]
        cos_maps = [rng.random((128, 128, 1)).astype(np.float32) for _ in range(4)]
        cos_maps[0][:, 64:] = 0  # left half
        cos_maps[1][:, :64] = 0  # right half
        cos_maps[2][:] = (cos_maps[2] > 0.5) * cos_maps[2]  # fully painted already: skipped
        cos_maps[3][:] = 0  # sees nothing
        a = ref.fast_bake_texture([torch.from_numpy(t) for t in textures], [torch.from_numpy(c) for c in cos_maps])
        b = new.fast_bake_texture(textures, cos_maps)
        _assert_close(a[0], b[0], atol=1e-6)
        np.testing.assert_array_equal(b[1], _np(a[1]))
        expected = (textures[0] * cos_maps[0] + textures[1] * cos_maps[1]) / (cos_maps[0] + cos_maps[1])
        np.testing.assert_allclose(b[0], expected, atol=1e-6)


class TestTextures:
    @pytest.mark.parametrize("setter,getter", [
        ("set_texture", "get_texture"),
        ("set_texture_mr", "get_texture_mr"),
        ("set_texture_normal", "get_texture_normal"),
    ])
    @pytest.mark.parametrize("kind", ["array", "tensor", "pil", "forced"])
    def test_set_and_get(self, reference, setter, getter, kind):
        ref, new = _pair(reference)
        tex = np.random.default_rng(0).random((64, 96, 3)).astype(np.float32)
        if kind == "array":
            a_in, b_in, force = tex.copy(), tex.copy(), False
        elif kind == "tensor":
            a_in, b_in, force = torch.from_numpy(tex), mx.array(tex), False
        elif kind == "pil":
            image = Image.fromarray((tex * 255).astype(np.uint8))
            a_in, b_in, force = image, image.copy(), False
        else:
            a_in, b_in, force = torch.from_numpy(tex), tex.copy(), True
        getattr(ref, setter)(a_in, force_set=force)
        getattr(new, setter)(b_in, force_set=force)
        a, b = getattr(ref, getter)(), getattr(new, getter)()
        if getter == "get_texture_mr":
            assert len(b) == 2
        else:
            a, b = [a], [b]
        for x, y in zip(a, b):
            assert y.dtype == x.dtype and y.shape == x.shape
            np.testing.assert_array_equal(y, x)

    def test_unset_textures(self, reference):
        ref, new = _pair(reference)
        assert new.get_texture_mr() == ref.get_texture_mr() == (None, None)
        assert new.get_texture_normal() is ref.get_texture_normal() is None

    def test_convert_normal_map(self, reference):
        ref, new = _pair(reference)
        image = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8)
        image[:4] = 255
        for wrap in (Image.fromarray, np.array):
            a, b = ref.convert_normal_map(wrap(image)), new.convert_normal_map(wrap(image))
            np.testing.assert_array_equal(np.array(b), np.array(a))

    def test_color_rgb_to_srgb(self, reference):
        ref, new = _pair(reference)
        image = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
        image[0, 0] = 0.001
        a, b = ref.color_rgb_to_srgb(image), new.color_rgb_to_srgb(image)
        assert isinstance(b, np.ndarray) and b.dtype == a.dtype
        np.testing.assert_allclose(b, a, atol=1e-6)
        b = new.color_rgb_to_srgb(mx.array(image))
        assert isinstance(b, mx.array)
        np.testing.assert_allclose(np.array(b), a, atol=1e-6)

    def test_sketches(self, reference):
        ref, new = _pair(reference)
        normal = ref.render_normal(20, 130)
        depth = ref.render_position(20, 130)[..., :1]
        a = ref.render_sketch_from_geometry(normal, depth)
        b = new.render_sketch_from_geometry(mx.array(normal.numpy()), mx.array(depth.numpy()))
        assert isinstance(b, mx.array)
        np.testing.assert_array_equal(np.array(b), a.numpy())
        assert a.sum() > 0
        a = ref.render_sketch_from_depth(depth)
        b = new.render_sketch_from_depth(depth.numpy())
        assert isinstance(b, np.ndarray) and b.dtype == np.float32
        np.testing.assert_array_equal(b, a.numpy())


class TestGridPut:
    def _points(self, n=4000, channel=3, seed=0):
        rng = np.random.default_rng(seed)
        coords = rng.random((n, 2)).astype(np.float32)
        coords[:4] = [[0, 0], [1, 1], [0, 1], [1, 0]]
        return coords, rng.random((n, channel)).astype(np.float32)

    def test_stride_from_shape(self, reference):
        for shape in [(4,), (4, 5), (4, 5, 6)]:
            assert port.stride_from_shape(shape) == reference.stride_from_shape(shape)

    @pytest.mark.parametrize("with_weights", [True, False])
    def test_scatter_add_nd_with_count(self, reference, with_weights):
        rng = np.random.default_rng(0)
        indices = rng.integers(0, [6, 7], size=(200, 2))
        values = rng.random((200, 3)).astype(np.float32)
        weights = rng.random((200, 1)).astype(np.float32) if with_weights else None
        a = reference.scatter_add_nd_with_count(
            torch.zeros(6, 7, 3), torch.zeros(6, 7, 1), torch.from_numpy(indices), torch.from_numpy(values),
            None if weights is None else torch.from_numpy(weights),
        )
        b = port.scatter_add_nd_with_count(
            np.zeros((6, 7, 3), np.float32), np.zeros((6, 7, 1), np.float32), indices, values, weights
        )
        for x, y in zip(a, b):
            _assert_close(x, y, atol=1e-5)

    @pytest.mark.parametrize("return_count", [True, False])
    @pytest.mark.parametrize("size", [(32, 32), (24, 40)])
    def test_linear_grid_put_2d(self, reference, return_count, size):
        coords, values = self._points()
        a = reference.linear_grid_put_2d(*size, torch.from_numpy(coords), torch.from_numpy(values), return_count)
        b = port.linear_grid_put_2d(*size, coords, values, return_count)
        for x, y in zip(a if return_count else [a], b if return_count else [b]):
            _assert_close(x, y, atol=1e-4)

    @pytest.mark.parametrize("return_count", [True, False])
    def test_mipmap_linear_grid_put_2d(self, reference, return_count):
        coords, values = self._points(n=300)
        a = reference.mipmap_linear_grid_put_2d(
            64, 64, torch.from_numpy(coords), torch.from_numpy(values), min_resolution=8, return_count=return_count
        )
        b = port.mipmap_linear_grid_put_2d(64, 64, coords, values, min_resolution=8, return_count=return_count)
        for x, y in zip(a if return_count else [a], b if return_count else [b]):
            _assert_close(x, y, atol=1e-4)

    @pytest.mark.parametrize("src,dst", [((8, 8), (64, 64)), ((64, 64), (64, 64)), ((5, 9), (33, 20)), ((40, 40), (16, 24))])
    def test_interpolate_bilinear(self, src, dst):
        x = np.random.default_rng(0).random((*src, 3)).astype(np.float32)
        a = torch.nn.functional.interpolate(
            torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0), dst, mode="bilinear", align_corners=False
        ).squeeze(0).permute(1, 2, 0)
        _assert_close(a, port._interpolate_bilinear(x, dst), atol=1e-6)

    def test_normalize_and_cosine_similarity(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(50, 3)).astype(np.float32)
        x[0] = 0
        x[1] *= 1e-7
        a = torch.nn.functional.normalize(torch.from_numpy(x), dim=-1)
        _assert_close(a, port._normalize(mx.array(x)), atol=1e-6)
        lookat = torch.tensor([[0, 0, -1]])
        a = torch.nn.functional.cosine_similarity(lookat, torch.from_numpy(x))
        b = port._cosine_similarity(np.array([[0, 0, -1]], dtype=np.float32), x)
        _assert_close(a, b, atol=1e-6)

    def test_box_filter_and_max_pool(self):
        rng = np.random.default_rng(0)
        x = (rng.random((40, 56, 1)) > 0.97).astype(np.float32)
        for kernel_size in (1, 3, 9):
            kernel = torch.ones((1, 1, kernel_size, kernel_size))
            a = torch.nn.functional.conv2d(torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0), kernel, padding=kernel_size // 2)
            a = (a > 0).float().squeeze(0).permute(1, 2, 0)
            np.testing.assert_array_equal(port._conv2d_ones_gt0(x, kernel_size), a.numpy())
        y = rng.normal(size=(40, 56)).astype(np.float32)
        a = torch.nn.functional.max_pool2d(torch.from_numpy(y).view(1, 1, 40, 56), kernel_size=3, stride=1, padding=1)
        np.testing.assert_array_equal(port._max_pool2d_3x3(y), a.view(40, 56).numpy())


class TestHelpers:
    def test_format_helpers(self, reference):
        assert port._ensure_resolution_format(None, (3, 4)) == reference._ensure_resolution_format(None, (3, 4))
        assert port._ensure_resolution_format(7, (3, 4)) == reference._ensure_resolution_format(7, (3, 4))
        assert port._ensure_resolution_format([5, 6], (3, 4)) == reference._ensure_resolution_format([5, 6], (3, 4))
        image = Image.fromarray((np.random.default_rng(0).random((8, 8, 3)) * 255).astype(np.uint8))
        np.testing.assert_array_equal(port._normalize_image_input(image), reference._normalize_image_input(image))
        for enum in ("RenderMode", "ReturnType", "TextureType"):
            assert {e.name: e.value for e in getattr(port, enum)} == {e.name: e.value for e in getattr(reference, enum)}
        config = port.RenderConfig(10, 20)
        assert (config.bg_color, config.return_type) == ([1, 1, 1], "th")

    def test_save_mesh_downsample_halves_every_texture(self, reference, tmp_path):
        _, new = _pair(reference)
        rng = np.random.default_rng(0)
        new.set_texture(rng.random((128, 128, 3)).astype(np.float32), force_set=True)
        new.set_texture_mr(rng.random((128, 128, 3)).astype(np.float32))
        new.save_mesh(str(tmp_path / "mesh.obj"), downsample=True)
        for name in ("mesh.jpg", "mesh_metallic.jpg", "mesh_roughness.jpg"):
            assert Image.open(tmp_path / name).size == (64, 64), name
        new.save_mesh(str(tmp_path / "mesh.obj"))
        assert Image.open(tmp_path / "mesh.jpg").size == (128, 128)


class TestViewProcessor:
    """ViewProcessorMLX on MeshRenderMLX against ViewProcessor on MeshRender."""

    class Config:
        bake_exp = 4

    def _processors(self, reference, **kwargs):
        from utils.pipeline_utils import ViewProcessor
        from utils.pipeline_utils_mlx import ViewProcessorMLX

        ref, new = _pair(reference, **kwargs)
        return ViewProcessor(self.Config, ref), ViewProcessorMLX(self.Config, new)

    def test_render_multiview(self, reference):
        ref, new = self._processors(reference)
        elevs, azims = zip(*VIEWS)
        for a, b in zip(ref.render_normal_multiview(elevs, azims), new.render_normal_multiview(elevs, azims)):
            _assert_close(a, b, atol=1, bad_frac=EDGE)
        for a, b in zip(ref.render_position_multiview(elevs, azims), new.render_position_multiview(elevs, azims)):
            _assert_close(a, b, atol=1, bad_frac=EDGE)

    @pytest.mark.parametrize("max_views", [6, 8, 12])
    def test_bake_view_selection(self, reference, max_views):
        ref, new = self._processors(reference)
        # The pipeline's candidates: six fixed views, then two rings at +-20 degrees.
        azims, elevs, weights = [0, 90, 180, 270, 0, 180], [0, 0, 0, 0, 90, -90], [1, 0.1, 0.5, 0.1, 0.05, 0.05]
        for azim in range(0, 360, 30):
            azims += [azim, azim]
            elevs += [20, -20]
            weights += [0.01, 0.01]
        a = ref.bake_view_selection(elevs, azims, weights, max_views)
        b = new.bake_view_selection(elevs, azims, weights, max_views)
        assert b == a
        assert len(b[0]) >= 6
        assert new.render.default_resolution == ref.render.default_resolution == (96, 96)

    def test_bake_from_multiview_and_inpaint(self, reference, monkeypatch):
        from DifferentiableRenderer.mesh_inpaint_py import meshVerticeInpaint

        # The reference's compiled inpaint extension is not built here; its
        # Python port (tested on its own) stands in for it.
        monkeypatch.setattr(reference, "meshVerticeInpaint", meshVerticeInpaint, raising=False)
        ref, new = self._processors(reference)
        elevs, azims = zip(*VIEWS)
        weights = [1, 0.1, 0.5, 0.05]
        views = [Image.fromarray((_view_image(96, seed=i) * 255).astype(np.uint8)) for i in range(len(VIEWS))]
        texture_ref, mask_ref = ref.bake_from_multiview(views, elevs, azims, weights)
        texture_new, mask_new = new.bake_from_multiview(views, elevs, azims, weights)
        _assert_close(texture_ref, texture_new, atol=2e-5, bad_frac=EDGE)
        assert mask_new.dtype == np.bool_ and mask_new.shape == (128, 128, 1)
        np.testing.assert_array_equal(mask_new, _np(mask_ref))
        assert 0 < mask_new.mean() < 1

        # The pipeline's next statements: mask to uint8, then inpaint.
        mask_np = (mask_new.squeeze(-1) * 255).astype(np.uint8)
        np.testing.assert_array_equal(mask_np, (mask_ref.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
        # Same input on both sides, so the comparison is exact.
        inpainted_ref = ref.texture_inpaint(torch.from_numpy(texture_new.copy()), mask_np)
        inpainted_new = new.texture_inpaint(texture_new.copy(), mask_np)
        assert inpainted_new.dtype == np.float32
        np.testing.assert_array_equal(inpainted_new, inpainted_ref.numpy())

    def test_texture_inpaint_with_a_default_value(self, reference):
        ref, new = self._processors(reference)
        rng = np.random.default_rng(0)
        texture = rng.random((128, 128, 3)).astype(np.float32)
        mask = (rng.random((128, 128)) > 0.5).astype(np.uint8) * 255
        a = ref.texture_inpaint(torch.from_numpy(texture.copy()), mask, defualt=[0.5, 0.25, 1.0])
        b = new.texture_inpaint(texture.copy(), mask, defualt=[0.5, 0.25, 1.0])
        np.testing.assert_array_equal(b, a.numpy())
        assert (b[mask == 0] == np.float32([0.5, 0.25, 1.0])).all()
