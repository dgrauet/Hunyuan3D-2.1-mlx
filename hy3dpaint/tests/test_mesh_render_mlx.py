"""Tests for MLX mesh renderer and camera utilities."""

import math
import sys
import os

import mlx.core as mx
import numpy as np
import pytest

# Add hy3dpaint to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from DifferentiableRenderer.camera_utils_mlx import (
    get_mv_matrix,
    get_orthographic_projection_matrix,
    get_perspective_projection_matrix,
    transform_pos,
)
from DifferentiableRenderer.mesh_render_mlx import (
    MLXRasterizer,
    MeshRenderMLX,
    _conv2d_ones_gt0,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cube_mesh():
    """A unit cube with outward-pointing normals (CCW winding from outside)."""
    verts = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
        [0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5],
        [0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
    ], dtype=np.float32)
    # Winding reversed vs naive ordering so cross(e1,e2) points outward
    faces = np.array([
        [0,2,1],[0,3,2],  # front  (normal -Z)
        [4,5,6],[4,6,7],  # back   (normal +Z)
        [0,4,7],[0,7,3],  # left   (normal -X)
        [1,2,6],[1,6,5],  # right  (normal +X)
        [3,7,6],[3,6,2],  # top    (normal +Y)
        [0,1,5],[0,5,4],  # bottom (normal -Y)
    ], dtype=np.int32)
    return verts, faces


def _make_single_triangle():
    """A single large triangle in XY plane."""
    verts = np.array([
        [-0.8, -0.8, 0.0],
        [ 0.8, -0.8, 0.0],
        [ 0.0,  0.8, 0.0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return verts, faces


# ---------------------------------------------------------------------------
# Camera utilities
# ---------------------------------------------------------------------------

class TestCameraUtils:
    def test_transform_pos_shape(self):
        mtx = np.eye(4, dtype=np.float32)
        pos = mx.zeros((10, 3))
        result = transform_pos(mtx, pos)
        assert result.shape == (1, 10, 4)

    def test_transform_pos_keepdim(self):
        mtx = np.eye(4, dtype=np.float32)
        pos = mx.zeros((10, 3))
        result = transform_pos(mtx, pos, keepdim=True)
        assert result.shape == (10, 4)

    def test_transform_pos_identity(self):
        mtx = np.eye(4, dtype=np.float32)
        pos = mx.array([[1.0, 2.0, 3.0]])
        result = transform_pos(mtx, pos, keepdim=True)
        mx.synchronize()
        expected = [1.0, 2.0, 3.0, 1.0]
        np.testing.assert_allclose(np.array(result[0]), expected, atol=1e-6)

    def test_transform_pos_with_4d_input(self):
        mtx = np.eye(4, dtype=np.float32)
        pos = mx.array([[1.0, 2.0, 3.0, 1.0]])
        result = transform_pos(mtx, pos, keepdim=True)
        mx.synchronize()
        np.testing.assert_allclose(np.array(result[0]), [1.0, 2.0, 3.0, 1.0], atol=1e-6)

    def test_mv_matrix_shape(self):
        mv = get_mv_matrix(0, 0, 1.45)
        assert mv.shape == (4, 4)
        assert mv.dtype == np.float32

    def test_mv_matrix_is_rigid(self):
        mv = get_mv_matrix(30, 45, 2.0)
        R = mv[:3, :3]
        # R^T @ R should be identity for a rotation matrix
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-5)

    def test_orthographic_projection(self):
        proj = get_orthographic_projection_matrix()
        assert proj.shape == (4, 4)
        # Origin should map to origin
        result = proj @ np.array([0, 0, -1, 1])
        assert result[3] == 1.0  # w unchanged in ortho

    def test_perspective_projection(self):
        proj = get_perspective_projection_matrix(49.13, 1.0, 0.01, 100.0)
        assert proj.shape == (4, 4)
        assert proj[3, 2] == -1.0  # perspective divide


# ---------------------------------------------------------------------------
# Rasterizer adapter
# ---------------------------------------------------------------------------

class TestMLXRasterizer:
    def test_rasterize_single_triangle(self):
        verts = mx.array([
            [-0.5, -0.5, 0.5, 1.0],
            [ 0.5, -0.5, 0.5, 1.0],
            [ 0.0,  0.5, 0.5, 1.0],
        ], dtype=mx.float32)
        faces = mx.array([[0, 1, 2]], dtype=mx.int32)

        fi, bary = MLXRasterizer.rasterize(
            mx.expand_dims(verts, 0), faces, (16, 16)
        )
        mx.synchronize()
        assert fi.shape == (16, 16)
        assert bary.shape == (16, 16, 3)
        covered = (fi > 0).astype(mx.int32).sum().item()
        assert covered > 0

    def test_interpolate_shape(self):
        verts = mx.array([
            [-0.5, -0.5, 0.5, 1.0],
            [ 0.5, -0.5, 0.5, 1.0],
            [ 0.0,  0.5, 0.5, 1.0],
        ], dtype=mx.float32)
        faces = mx.array([[0, 1, 2]], dtype=mx.int32)

        fi, bary = MLXRasterizer.rasterize(
            mx.expand_dims(verts, 0), faces, (16, 16)
        )
        colors = mx.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=mx.float32)
        result = MLXRasterizer.interpolate(
            mx.expand_dims(colors, 0), fi, bary, faces
        )
        mx.synchronize()
        assert result.shape == (1, 16, 16, 3)


# ---------------------------------------------------------------------------
# MeshRenderMLX
# ---------------------------------------------------------------------------

class TestMeshRenderMLX:
    def setup_method(self):
        self.renderer = MeshRenderMLX(
            default_resolution=32,
            shader_type="face",
        )
        verts, faces = _make_cube_mesh()
        self.renderer.set_mesh(verts, faces)

    def test_render_normal_shape(self):
        result = self.renderer.render_normal(0, 0, return_type="np")
        assert result.shape == (32, 32, 3)
        assert result.dtype == np.float32

    def test_render_normal_coverage(self):
        result = self.renderer.render_normal(0, 0, bg_color=(1, 1, 1), return_type="np")
        # The cube should cover a portion of the image
        # Background is (1,1,1) after normalization
        # Non-background pixels should differ from pure white
        bg_pixel = np.array([1.0, 1.0, 1.0])
        not_bg = np.any(np.abs(result - bg_pixel) > 0.01, axis=-1)
        coverage = not_bg.sum()
        total = 32 * 32
        assert coverage > total * 0.05, f"Too little normal coverage: {coverage}/{total}"

    def test_render_position_shape(self):
        result = self.renderer.render_position(0, 0, return_type="np")
        assert result.shape == (32, 32, 3)

    def test_render_position_values_in_range(self):
        result = self.renderer.render_position(0, 0, bg_color=(1, 1, 1), return_type="np")
        # Position values should be in [0, 1] range
        assert result.min() >= -0.01
        assert result.max() <= 1.01

    def test_render_alpha_shape(self):
        result = self.renderer.render_alpha(0, 0, return_type="np")
        # Returns (1, H, W, 1) face indices matching original MeshRender
        assert result.shape == (1, 32, 32, 1)

    def test_render_alpha_face_indices(self):
        result = self.renderer.render_alpha(0, 0, return_type="np")
        # Should contain face indices: 0 = background, >0 = face IDs
        assert result.dtype == np.int64
        assert (result >= 0).all()

    def test_render_alpha_has_coverage(self):
        result = self.renderer.render_alpha(0, 0, return_type="np")
        covered = (result > 0).sum()
        assert covered > 0, "Cube should be visible from front"

    def test_render_from_different_angles(self):
        """Verify rendering from different elevations produces different results."""
        # Use elevation change (not azimuth) since a cube is rotationally
        # symmetric under 90-degree azimuth steps with face shading.
        n1 = self.renderer.render_normal(0, 0, return_type="np")
        n2 = self.renderer.render_normal(45, 0, return_type="np")
        diff = np.abs(n1 - n2).sum()
        assert diff > 1.0, "Different elevations should produce different normals"


class TestMeshRenderMLXTriangle:
    def setup_method(self):
        self.renderer = MeshRenderMLX(
            default_resolution=16,
            shader_type="face",
        )
        verts, faces = _make_single_triangle()
        self.renderer.set_mesh(verts, faces, auto_center=True)

    def test_render_normal_nonzero(self):
        result = self.renderer.render_normal(0, 0, return_type="np")
        assert result.shape == (16, 16, 3)
        # Should have some non-background pixels
        bg = np.array([1.0, 1.0, 1.0])
        not_bg = np.any(np.abs(result - bg) > 0.01, axis=-1)
        assert not_bg.sum() > 0


class TestMeshNormalization:
    def test_auto_center(self):
        renderer = MeshRenderMLX(default_resolution=16)
        verts = np.array([
            [10.0, 10.0, 10.0],
            [12.0, 10.0, 10.0],
            [11.0, 12.0, 10.0],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        renderer.set_mesh(verts, faces, auto_center=True)

        # After normalization, mesh should be centered near origin
        vtx = np.array(renderer.vtx_pos)
        center = vtx.mean(axis=0)
        np.testing.assert_allclose(center, [0, 0, 0], atol=0.5)

    def test_no_auto_center(self):
        renderer = MeshRenderMLX(default_resolution=16)
        verts, faces = _make_cube_mesh()
        renderer.set_mesh(verts, faces, auto_center=False)
        assert renderer.scale_factor == 1.0


def _make_cube_with_uvs():
    """A cube with simple UV coordinates."""
    verts, faces = _make_cube_mesh()
    # Simple planar UV mapping (use xy projected to [0,1])
    uv = np.zeros((len(verts), 2), dtype=np.float32)
    uv[:, 0] = (verts[:, 0] - verts[:, 0].min()) / (verts[:, 0].max() - verts[:, 0].min())
    uv[:, 1] = (verts[:, 1] - verts[:, 1].min()) / (verts[:, 1].max() - verts[:, 1].min())
    return verts, faces, uv


# ---------------------------------------------------------------------------
# Texture baking
# ---------------------------------------------------------------------------

class TestExtractTextiles:
    def test_textiles_populated(self):
        renderer = MeshRenderMLX(default_resolution=32, texture_size=32)
        verts, faces, uv = _make_cube_with_uvs()
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)
        assert renderer.tex_position is not None
        assert renderer.tex_grid is not None
        assert len(renderer.tex_position) > 0

    def test_textiles_shape(self):
        renderer = MeshRenderMLX(default_resolution=32, texture_size=16)
        verts, faces, uv = _make_cube_with_uvs()
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)
        k = len(renderer.tex_position)
        assert renderer.tex_position.shape == (k, 4)
        assert renderer.tex_normal.shape == (k, 3)
        assert renderer.tex_grid.shape == (k, 2)
        assert renderer.texture_indices.shape == (16, 16)

    @pytest.mark.parametrize("texture_size", [(16, 16), (8, 4096)])
    def test_texels_sample_the_reference_grid(self, texture_size):
        # The reference rasterizer maps texel (row, col) to
        # uv = (col / (W - 1), row / (H - 1)), at every atlas size.
        th, tw = texture_size
        renderer = MeshRenderMLX(default_resolution=32, texture_size=texture_size)
        # One quad over the whole atlas whose position encodes its own uv:
        # set_mesh maps (x, y, z) to (-x, z, -y) and v to 1 - v.
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        verts = np.concatenate([uv, np.zeros((4, 1), dtype=np.float32)], axis=1)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces, auto_center=False)

        rows, cols = renderer.tex_grid[:, 0], renderer.tex_grid[:, 1]
        u = -renderer.tex_position[:, 0]
        v = 1.0 + renderer.tex_position[:, 2]
        # The fill rule leaves out the row and column on the far edges.
        assert len(rows) == (th - 1) * (tw - 1)
        assert np.abs(u * (tw - 1) - cols).max() < 0.1
        assert np.abs(v * (th - 1) - rows).max() < 0.1

    def test_rasterizes_with_the_uv_topology(self):
        # Two triangles sharing an edge in 3D but split into two UV islands:
        # the atlas must be rasterized with uv_idx, not pos_idx.
        size = 64
        renderer = MeshRenderMLX(default_resolution=32, texture_size=size)
        verts = np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32
        )
        pos_idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        uv = np.array(
            [[0.0, 0.0], [0.4, 0.0], [0.4, 0.4],
             [0.6, 0.6], [1.0, 1.0], [0.6, 1.0]],
            dtype=np.float32,
        )
        uv_idx = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        renderer.set_mesh(verts, pos_idx, vtx_uv=uv, uv_idx=uv_idx, auto_center=False)

        def texel(corners):
            u, v = uv[corners].mean(axis=0)
            return round((1.0 - v) * (size - 1)), round(u * (size - 1))

        vtx_pos = np.array(renderer.vtx_pos)
        for face in range(2):
            row, col = texel(uv_idx[face])
            k = renderer.texture_indices[row, col]
            assert k >= 0
            np.testing.assert_allclose(
                renderer.tex_position[k, :3],
                vtx_pos[pos_idx[face]].mean(axis=0),
                atol=0.02,
            )
        # Covered texels: the two islands and nothing else (8% of the atlas each).
        covered = (renderer.texture_indices >= 0).mean()
        assert 0.14 < covered < 0.18


class TestUvFeatureMap:
    def test_shape(self):
        renderer = MeshRenderMLX(default_resolution=32, texture_size=16)
        verts, faces, uv = _make_cube_with_uvs()
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)
        feat = mx.ones((len(verts), 3))
        result = renderer.uv_feature_map(feat)
        mx.synchronize()
        assert result.shape == (16, 16, 3)


def _reorder(mesh):
    """``get_mesh`` order -> ``meshVerticeInpaint`` argument order."""
    vtx_pos, pos_idx, vtx_uv, uv_idx = mesh
    return vtx_pos, vtx_uv, pos_idx, uv_idx


class TestUvInpaint:
    """``uv_inpaint`` is the reference recipe: vertex stamps, then cv2 NS."""

    def setup_method(self):
        self.renderer = MeshRenderMLX(default_resolution=32, texture_size=32)
        verts, faces, uv = _make_cube_with_uvs()
        self.renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)
        rng = np.random.default_rng(0)
        self.texture = rng.uniform(size=(32, 32, 3)).astype(np.float32)
        self.mask = (rng.uniform(size=(32, 32)) < 0.4).astype(np.uint8) * 255

    def test_signature_matches_the_reference(self):
        import inspect

        params = list(inspect.signature(MeshRenderMLX.uv_inpaint).parameters.values())
        assert [p.name for p in params] == [
            "self", "texture", "mask", "vertex_inpaint", "method", "return_float",
        ]
        assert [p.default for p in params[3:]] == [True, "NS", False]

    def test_is_vertex_inpaint_followed_by_navier_stokes(self):
        import cv2
        from DifferentiableRenderer.mesh_inpaint_py import meshVerticeInpaint

        vtx_pos, pos_idx, vtx_uv, uv_idx = self.renderer.get_mesh()
        stamped, stamped_mask = meshVerticeInpaint(
            self.texture, self.mask, vtx_pos, vtx_uv, pos_idx, uv_idx
        )
        expected = cv2.inpaint(
            (stamped * 255).astype(np.uint8), 255 - stamped_mask, 3, cv2.INPAINT_NS
        )

        result = self.renderer.uv_inpaint(self.texture, self.mask)

        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    def test_painted_texels_off_the_vertices_are_kept(self):
        from DifferentiableRenderer.mesh_inpaint_py import (
            MeshData,
            calculateUVCoordinates,
        )

        data = MeshData(self.texture, self.mask, *_reorder(self.renderer.get_mesh()))
        rows, cols = calculateUVCoordinates(np.arange(len(data.vtx_uv)), data)
        vertex_texel = np.zeros((32, 32), dtype=bool)
        vertex_texel[rows, cols] = True

        result = self.renderer.uv_inpaint(self.texture, self.mask)

        # cv2.inpaint only writes where the mask is 0, and the vertex pass
        # only writes vertex texels: every other painted texel is kept.
        kept = (self.mask > 0) & ~vertex_texel
        assert kept.sum() > 100
        np.testing.assert_array_equal(
            result[kept], (self.texture * 255).astype(np.uint8)[kept]
        )

    def test_without_vertex_inpaint_is_plain_navier_stokes(self):
        import cv2

        expected = cv2.inpaint(
            (self.texture * 255).astype(np.uint8), 255 - self.mask, 3, cv2.INPAINT_NS
        )
        result = self.renderer.uv_inpaint(self.texture, self.mask, vertex_inpaint=False)
        np.testing.assert_array_equal(result, expected)


class TestBackProject:
    def setup_method(self):
        self.renderer = MeshRenderMLX(default_resolution=32, texture_size=32)
        self.renderer.set_boundary_unreliable_scale(0)
        verts, faces, uv = _make_cube_with_uvs()
        self.renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)

    def test_output_shapes(self):
        # Render a solid red image and back-project
        image = np.ones((32, 32, 3), dtype=np.float32) * np.array([1, 0, 0])
        texture, cos_map, boundary = self.renderer.back_project(image, 0, 0)
        assert texture.shape == (32, 32, 3)
        assert cos_map.shape == (32, 32, 1)
        assert boundary.shape == (32, 32, 1)

    def test_nonzero_texture(self):
        image = np.ones((32, 32, 3), dtype=np.float32) * 0.5
        texture, cos_map, _ = self.renderer.back_project(image, 0, 0)
        # Some texture pixels should be filled
        filled = (cos_map > 0).sum()
        assert filled > 0, "back_project should fill some texture pixels"


class TestConv2dOnesGt0:
    """``_conv2d_ones_gt0`` stands in for ``F.conv2d(x, ones) > 0`` in ``back_project``.

    The reference binarizes an exact box convolution. An FFT-based filter
    leaves ~1e-13 noise far from any edge, which a ``> 0`` test turns into
    large blocks of rejected pixels.
    """

    @pytest.mark.parametrize("scale", [2, 4, 8])
    def test_only_a_band_around_the_positive_pixels_is_set(self, scale):
        size = 2048
        kernel_size = scale * 2 + 1
        x = np.zeros((size, size, 1), dtype=np.float32)
        x[300:1700, 400:1600] = 1.0

        out = _conv2d_ones_gt0(x, kernel_size)

        expected = np.zeros((size, size, 1), dtype=np.float32)
        expected[300 - scale:1700 + scale, 400 - scale:1600 + scale] = 1.0
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, expected)

    def test_the_border_counts_as_zero(self):
        x = np.zeros((16, 16, 1), dtype=np.float32)
        x[0, 0] = 0.25
        out = _conv2d_ones_gt0(x, 5)
        expected = np.zeros((16, 16, 1), dtype=np.float32)
        expected[:3, :3] = 1.0
        np.testing.assert_array_equal(out, expected)


class TestBackProjectShrink:
    """The unreliable band at the silhouette is left out of the bake."""

    def _cos_map(self, scale):
        renderer = MeshRenderMLX(default_resolution=64, texture_size=64)
        renderer.set_boundary_unreliable_scale(scale)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        verts = np.concatenate([uv - 0.5, np.zeros((4, 1), dtype=np.float32)], axis=1)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces, auto_center=False)
        assert renderer.bake_unreliable_kernel_size == int(scale / 512 * 64)
        image = np.ones((64, 64, 3), dtype=np.float32)
        # The quad faces the camera placed at azim 180 after set_mesh's flip.
        for azim in (0, 180):
            _, cos_map, _ = renderer.back_project(image, 0, azim)
            if (cos_map > 0).any():
                return cos_map
        raise AssertionError("the quad is visible from neither side")

    def test_a_wider_band_leaves_fewer_texels(self):
        full = (self._cos_map(0) > 0).sum()
        shrunk = (self._cos_map(16) > 0).sum()
        more = (self._cos_map(32) > 0).sum()
        assert full > shrunk > more > 0


class TestBakeTexture:
    def test_multi_view_bake(self):
        renderer = MeshRenderMLX(default_resolution=32, texture_size=32)
        renderer.set_boundary_unreliable_scale(0)
        verts, faces, uv = _make_cube_with_uvs()
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)

        # Bake from 2 views with solid colors
        img1 = np.ones((32, 32, 3), dtype=np.float32) * 0.8
        img2 = np.ones((32, 32, 3), dtype=np.float32) * 0.6

        texture, trust = renderer.bake_texture(
            [img1, img2], [0, 0], [0, 90], exp=1,
        )
        assert texture.shape == (32, 32, 3)
        assert trust.shape == (32, 32, 1)
        filled = trust.sum()
        assert filled > 0, "Baked texture should have some coverage"

    def test_coverage_increases_with_views(self):
        renderer = MeshRenderMLX(default_resolution=32, texture_size=32)
        renderer.set_boundary_unreliable_scale(0)
        verts, faces, uv = _make_cube_with_uvs()
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)

        img = np.ones((32, 32, 3), dtype=np.float32) * 0.5

        _, trust1 = renderer.bake_texture([img], [0], [0], exp=1)
        _, trust2 = renderer.bake_texture(
            [img, img], [0, 0], [0, 90], exp=1,
        )
        c1 = trust1.sum()
        c2 = trust2.sum()
        assert c2 >= c1, "More views should give equal or more coverage"


class TestFastBakeTexture:
    def test_signature_matches_the_reference(self):
        import inspect

        params = inspect.signature(MeshRenderMLX.fast_bake_texture).parameters
        assert list(params) == ["self", "textures", "cos_maps"]

    def test_weighted_merge(self):
        renderer = MeshRenderMLX(texture_size=4)
        # Two views covering different halves: no 99% overlap skip
        t1 = np.ones((4, 4, 3), dtype=np.float32)
        t2 = np.ones((4, 4, 3), dtype=np.float32) * 0.5
        c1 = np.zeros((4, 4, 1), dtype=np.float32)
        c2 = np.zeros((4, 4, 1), dtype=np.float32)
        c1[:2, :] = 1.0  # top half
        c2[2:, :] = 1.0  # bottom half
        merged, trust = renderer.fast_bake_texture([t1, t2], [c1, c2])
        # Top half = 1.0, bottom half = 0.5
        np.testing.assert_allclose(merged[:2], 1.0, atol=1e-6)
        np.testing.assert_allclose(merged[2:], 0.5, atol=1e-6)
        assert trust.all()


# ---------------------------------------------------------------------------
# Pipeline integration (ViewProcessorMLX + MeshRenderMLX)
# ---------------------------------------------------------------------------

class TestMeshManagement:
    def test_get_face_areas(self):
        renderer = MeshRenderMLX(default_resolution=16)
        verts, faces = _make_cube_mesh()
        renderer.set_mesh(verts, faces)
        areas = renderer.get_face_areas()
        assert areas.shape == (12,)
        assert (areas > 0).all()

    def test_get_face_areas_one_indexed(self):
        renderer = MeshRenderMLX(default_resolution=16)
        verts, faces = _make_cube_mesh()
        renderer.set_mesh(verts, faces)
        areas = renderer.get_face_areas(from_one_index=True)
        assert areas.shape == (13,)  # 12 faces + 1 padding
        assert areas[0] == 0.0

    def test_render_alpha_returns_face_indices(self):
        renderer = MeshRenderMLX(default_resolution=32)
        verts, faces = _make_cube_mesh()
        renderer.set_mesh(verts, faces)
        alpha = renderer.render_alpha(0, 0, return_type="np")
        assert alpha.shape == (1, 32, 32, 1)
        assert alpha.dtype == np.int64
        # Should have face indices > 0 for visible faces
        unique = np.unique(alpha)
        assert 0 in unique  # background
        assert len(unique) > 1  # at least one face visible

    def test_set_get_texture(self):
        renderer = MeshRenderMLX(default_resolution=16, texture_size=8)
        tex = np.random.rand(8, 8, 3).astype(np.float32)
        renderer.set_texture(tex, force_set=True)
        got = renderer.get_texture()
        np.testing.assert_array_equal(got, tex)

    def test_set_texture_quantizes_and_resizes_unless_forced(self):
        renderer = MeshRenderMLX(default_resolution=16, texture_size=8)
        tex = np.random.rand(16, 16, 3).astype(np.float32)
        renderer.set_texture(tex)
        got = renderer.get_texture()
        assert got.shape == (8, 8, 3)
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, np.round(got * 255) / np.float32(255))

    def test_metallic_roughness_and_normal_textures(self):
        renderer = MeshRenderMLX(default_resolution=16, texture_size=8)
        assert renderer.get_texture_mr() == (None, None)
        assert renderer.get_texture_normal() is None
        mr = np.random.rand(8, 8, 3).astype(np.float32)
        normal = np.random.rand(8, 8, 3).astype(np.float32)
        renderer.set_texture_mr(mr, force_set=True)
        renderer.set_texture_normal(normal, force_set=True)
        metallic, roughness = renderer.get_texture_mr()
        np.testing.assert_array_equal(metallic, np.repeat(mr[..., 0:1], 3, axis=2))
        np.testing.assert_array_equal(roughness, np.repeat(mr[..., 1:2], 3, axis=2))
        np.testing.assert_array_equal(renderer.get_texture_normal(), normal)

    def test_get_mesh_roundtrip(self):
        renderer = MeshRenderMLX(default_resolution=16)
        verts, faces, uv = _make_cube_with_uvs()
        renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)
        vtx_out, idx_out, uv_out, uv_idx_out = renderer.get_mesh(normalize=False)
        # set_mesh's flips, centering and scaling are undone
        np.testing.assert_allclose(vtx_out, verts, atol=1e-6)
        np.testing.assert_array_equal(idx_out, faces)
        np.testing.assert_allclose(uv_out, uv, atol=1e-6)
        np.testing.assert_array_equal(uv_idx_out, faces)

    def test_render_normal_pil(self):
        from PIL import Image as PILImage
        renderer = MeshRenderMLX(default_resolution=16)
        verts, faces = _make_cube_mesh()
        renderer.set_mesh(verts, faces)
        result = renderer.render_normal(0, 0, return_type="pl")
        assert isinstance(result, PILImage.Image)
        assert result.size == (16, 16)

    def test_set_default_render_resolution(self):
        renderer = MeshRenderMLX(default_resolution=32)
        assert renderer.default_resolution == (32, 32)
        renderer.set_default_render_resolution(64)
        assert renderer.default_resolution == (64, 64)


class TestViewProcessorMLX:
    def setup_method(self):
        from utils.pipeline_utils_mlx import ViewProcessorMLX

        class FakeConfig:
            bake_exp = 4

        self.renderer = MeshRenderMLX(default_resolution=32, texture_size=32)

        self.renderer.set_boundary_unreliable_scale(0)
        verts, faces, uv = _make_cube_with_uvs()
        self.renderer.set_mesh(verts, faces, vtx_uv=uv, uv_idx=faces)
        self.vp = ViewProcessorMLX(FakeConfig(), self.renderer)

    def test_render_normal_multiview(self):
        from PIL import Image as PILImage
        normals = self.vp.render_normal_multiview([0, 0], [0, 90])
        assert len(normals) == 2
        assert isinstance(normals[0], PILImage.Image)

    def test_render_position_multiview(self):
        from PIL import Image as PILImage
        positions = self.vp.render_position_multiview([0], [0])
        assert len(positions) == 1
        assert isinstance(positions[0], PILImage.Image)

    def test_bake_from_multiview(self):
        img1 = np.ones((32, 32, 3), dtype=np.float32) * 0.7
        img2 = np.ones((32, 32, 3), dtype=np.float32) * 0.3
        texture, trust = self.vp.bake_from_multiview(
            [img1, img2], [0, 0], [0, 90], [1.0, 1.0],
        )
        assert texture.shape == (32, 32, 3)
        assert trust.shape == (32, 32, 1)

    def test_bake_view_selection(self):
        elevs = [0, 0, 0, 0, 90, -90]
        azims = [0, 90, 180, 270, 0, 180]
        weights = [1, 0.1, 0.5, 0.1, 0.05, 0.05]
        sel_e, sel_a, sel_w = self.vp.bake_view_selection(
            elevs, azims, weights, max_selected_view_num=6,
        )
        assert len(sel_e) == 6
        assert len(sel_a) == 6
        assert len(sel_w) == 6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# Structure: mesh_render_mlx.py mirrors MeshRender.py
# ---------------------------------------------------------------------------

class TestMirrorsTheReference:
    """Read both sources: the reference cannot be imported without torch."""

    RENDERER_DIR = os.path.join(os.path.dirname(__file__), "..", "DifferentiableRenderer")
    # Stand-ins for what the reference gets from custom_rasterizer and torch.nn.functional.
    MLX_ONLY = {
        "MLXRasterizer", "_normalize", "_cosine_similarity", "_conv2d_ones_gt0",
        "_max_pool2d_3x3", "_interpolate_bilinear",
    }
    INIT_DEFAULTS = {"raster_mode": ("'cr'", "'mlx'"), "device": ("'cuda'", "'gpu'")}

    @classmethod
    def _parse(cls, filename):
        import ast

        with open(os.path.join(cls.RENDERER_DIR, filename)) as f:
            tree = ast.parse(f.read())
        names, methods = [], {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.append(node.name)
            if isinstance(node, ast.ClassDef) and node.name in ("MeshRender", "MeshRenderMLX"):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        args = item.args
                        defaults = [None] * (len(args.args) - len(args.defaults)) + [
                            ast.unparse(d) for d in args.defaults
                        ]
                        methods[item.name] = list(zip([a.arg for a in args.args], defaults))
        return names, methods

    def test_module_level_names_in_the_same_order(self):
        ref_names, _ = self._parse("MeshRender.py")
        new_names, _ = self._parse("mesh_render_mlx.py")
        ref_names[ref_names.index("MeshRender")] = "MeshRenderMLX"
        assert [n for n in new_names if n not in self.MLX_ONLY] == ref_names
        assert self.MLX_ONLY <= set(new_names)

    def test_methods_in_the_same_order(self):
        _, ref = self._parse("MeshRender.py")
        _, new = self._parse("mesh_render_mlx.py")
        assert list(new) == list(ref)

    def test_method_signatures(self):
        _, ref = self._parse("MeshRender.py")
        _, new = self._parse("mesh_render_mlx.py")
        for name, ref_params in ref.items():
            if name == "__init__":
                ref_params = [
                    (p, self.INIT_DEFAULTS[p][1]) if p in self.INIT_DEFAULTS else (p, d) for p, d in ref_params
                ]
                assert all(dict(ref[name])[p] == d[0] for p, d in self.INIT_DEFAULTS.items())
            assert new[name] == ref_params, name
