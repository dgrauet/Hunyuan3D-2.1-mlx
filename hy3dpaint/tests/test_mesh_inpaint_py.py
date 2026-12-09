"""Tests for the Python port of ``mesh_inpaint_processor.cpp``.

The reference stamps one texel per face corner and leaves the rest of the
atlas to ``cv2.inpaint``. These tests pin that behaviour on hand-built meshes
and, when the reference extension has been built with
``compile_mesh_painter.sh``, compare against it directly.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from DifferentiableRenderer.mesh_inpaint_py import (  # noqa: E402
    MeshData,
    calculateUVCoordinates,
    meshVerticeColor,
    meshVerticeInpaint,
)

RED = np.array([1.0, 0.0, 0.0], dtype=np.float32)
GREEN = np.array([0.0, 1.0, 0.0], dtype=np.float32)
BLUE = np.array([0.0, 0.0, 1.0], dtype=np.float32)

SIZE = 9


def _fan():
    """Two triangles sharing vertex 0, one UV vertex per vertex.

    Vertex 0 has outgoing edges to 1 (distance 1) and 2 (distance 2).
    """
    vtx_pos = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 2, 0], [-1, 0, 0]], dtype=np.float32
    )
    pos_idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    # Texels (row, col) for an 9x9 atlas: v0 (4, 4), v1 (8, 8), v2 (0, 4), v3 (8, 0).
    vtx_uv = np.array(
        [[0.5, 0.5], [1.0, 0.0], [0.5, 1.0], [0.0, 0.0]], dtype=np.float32
    )
    return vtx_pos, vtx_uv, pos_idx


def _atlas(painted):
    """An atlas with the given ``{(row, col): color}`` texels painted."""
    texture = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for (row, col), color in painted.items():
        texture[row, col] = color
        mask[row, col] = 255
    return texture, mask


def test_uv_coordinates_flip_v_and_round_half_away_from_zero():
    # 0.5625 * 8 = 4.5: C's round gives 5, NumPy's round-half-even gives 4.
    vtx_uv = np.array([[0.0, 0.0], [1.0, 1.0], [0.5625, 0.25]], dtype=np.float32)
    data = MeshData(
        np.zeros((5, 9, 3)), np.zeros((5, 9)), np.zeros((3, 3)), vtx_uv,
        np.array([[0, 1, 2]]), np.array([[0, 1, 2]]),
    )
    uv_u, uv_v = calculateUVCoordinates(np.arange(3), data)
    assert uv_v.tolist() == [0, 8, 5]  # columns: u * (W - 1)
    assert uv_u.tolist() == [4, 0, 3]  # rows: (1 - v) * (H - 1)


def test_unpainted_vertex_gets_the_inverse_square_distance_average():
    vtx_pos, vtx_uv, pos_idx = _fan()
    texture, mask = _atlas({(8, 8): RED, (0, 4): BLUE, (8, 0): GREEN})

    new_texture, new_mask = meshVerticeInpaint(
        texture, mask, vtx_pos, vtx_uv, pos_idx, pos_idx
    )

    # Weights 1 / 1**2 for vertex 1 and 1 / 2**2 for vertex 2.
    expected = (RED + 0.25 * BLUE) / 1.25
    np.testing.assert_allclose(new_texture[4, 4], expected, atol=1e-6)
    assert new_mask[4, 4] == 255


def test_only_vertex_texels_are_stamped():
    vtx_pos, vtx_uv, pos_idx = _fan()
    texture, mask = _atlas({(8, 8): RED, (0, 4): BLUE, (8, 0): GREEN})

    new_texture, new_mask = meshVerticeInpaint(
        texture, mask, vtx_pos, vtx_uv, pos_idx, pos_idx
    )

    # Face interiors are left to cv2.inpaint: the only new texel is vertex 0's.
    changed = np.argwhere(new_mask != mask).tolist()
    assert changed == [[4, 4]]
    untouched = np.ones((SIZE, SIZE), dtype=bool)
    untouched[4, 4] = False
    np.testing.assert_array_equal(new_texture[untouched], texture[untouched])
    # The inputs are not modified.
    assert mask[4, 4] == 0


def test_last_painted_corner_wins_and_is_stamped_on_every_corner():
    vtx_pos, vtx_uv, pos_idx = _fan()
    # Vertex 0 sits on two UV islands: UV vertex 0 in the first face and UV
    # vertex 4 (texel (6, 2)) in the second.
    vtx_uv = np.concatenate([vtx_uv, np.array([[0.25, 0.25]], dtype=np.float32)])
    uv_idx = np.array([[0, 1, 2], [4, 2, 3]], dtype=np.int32)
    texture, mask = _atlas(
        {(4, 4): RED, (6, 2): GREEN, (8, 8): BLUE, (0, 4): BLUE, (8, 0): BLUE}
    )

    new_texture, _ = meshVerticeInpaint(
        texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx
    )

    np.testing.assert_array_equal(new_texture[6, 2], GREEN)
    np.testing.assert_array_equal(new_texture[4, 4], GREEN)


def test_nothing_painted_leaves_the_atlas_unchanged():
    vtx_pos, vtx_uv, pos_idx = _fan()
    texture, mask = _atlas({})

    new_texture, new_mask = meshVerticeInpaint(
        texture, mask, vtx_pos, vtx_uv, pos_idx, pos_idx
    )

    np.testing.assert_array_equal(new_texture, texture)
    np.testing.assert_array_equal(new_mask, mask)


def test_forward_propagates_from_the_painted_vertices():
    vtx_pos, vtx_uv, pos_idx = _fan()
    # Only vertex 3 is painted; its single outgoing edge reaches vertex 0,
    # which then reaches 1 and 2.
    texture, mask = _atlas({(8, 0): GREEN})

    new_texture, new_mask = meshVerticeInpaint(
        texture, mask, vtx_pos, vtx_uv, pos_idx, pos_idx, method="forward"
    )

    for row, col in [(4, 4), (8, 8), (0, 4)]:
        np.testing.assert_allclose(new_texture[row, col], GREEN, atol=1e-6)
        assert new_mask[row, col] == 255


def test_vertice_color_marks_smoothed_vertices_with_2():
    vtx_pos, vtx_uv, pos_idx = _fan()
    texture, mask = _atlas({(8, 8): RED, (0, 4): BLUE, (8, 0): GREEN})

    vtx_color, vtx_mask = meshVerticeColor(
        texture, mask, vtx_pos, vtx_uv, pos_idx, pos_idx
    )

    assert vtx_color.shape == (4, 3)
    assert vtx_mask.dtype == np.uint8
    assert vtx_mask.tolist() == [2, 1, 1, 1]
    np.testing.assert_allclose(vtx_color[0], (RED + 0.25 * BLUE) / 1.25, atol=1e-6)
    np.testing.assert_array_equal(vtx_color[1], RED)


def test_invalid_method_raises():
    vtx_pos, vtx_uv, pos_idx = _fan()
    texture, mask = _atlas({})
    with pytest.raises(ValueError):
        meshVerticeInpaint(
            texture, mask, vtx_pos, vtx_uv, pos_idx, pos_idx, method="nearest"
        )


def _random_mesh(seed, grid=24, size=96):
    """A closed grid torus with one UV island per quad row and a random mask."""
    rng = np.random.default_rng(seed)
    ii, jj = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    theta, phi = ii * 2 * np.pi / grid, jj * 2 * np.pi / grid
    vtx_pos = np.stack(
        [
            (1 + 0.4 * np.cos(phi)) * np.cos(theta),
            (1 + 0.4 * np.cos(phi)) * np.sin(theta),
            0.4 * np.sin(phi),
        ],
        axis=-1,
    ).reshape(-1, 3)
    vtx_pos = (vtx_pos + rng.normal(scale=0.01, size=vtx_pos.shape)).astype(np.float32)

    def vid(i, j):
        return (i % grid) * grid + (j % grid)

    faces = []
    for i in range(grid):
        for j in range(grid):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            faces += [[a, b, c], [a, c, d]]
    pos_idx = np.array(faces, dtype=np.int32)

    # More UV vertices than vertices, so some vertices sit on several texels.
    vtx_uv = rng.uniform(0.02, 0.98, size=(2 * len(vtx_pos), 2)).astype(np.float32)
    uv_idx = pos_idx.copy()
    seam = rng.uniform(size=uv_idx.shape) < 0.2
    uv_idx[seam] += len(vtx_pos)

    texture = rng.uniform(size=(size, size, 3)).astype(np.float32)
    mask = (rng.uniform(size=(size, size)) < 0.35).astype(np.uint8) * 255
    return texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx


@pytest.mark.parametrize("method", ["smooth", "forward"])
def test_matches_the_reference_extension(method):
    """Parity with the compiled ``mesh_inpaint_processor`` (dev-only)."""
    reference = pytest.importorskip("DifferentiableRenderer.mesh_inpaint_processor")
    args = _random_mesh(seed=0)

    ref_texture, ref_mask = reference.meshVerticeInpaint(*args, method=method)
    new_texture, new_mask = meshVerticeInpaint(*args, method=method)

    np.testing.assert_array_equal(new_mask, ref_mask)
    # The reference accumulates in float, the port in double.
    np.testing.assert_allclose(new_texture, ref_texture, rtol=0, atol=1e-4)


def test_vertice_color_matches_the_reference_extension():
    reference = pytest.importorskip("DifferentiableRenderer.mesh_inpaint_processor")
    args = _random_mesh(seed=1)

    ref_color, ref_mask = reference.meshVerticeColor(*args)
    vtx_color, vtx_mask = meshVerticeColor(*args)

    np.testing.assert_array_equal(vtx_mask, ref_mask)
    np.testing.assert_allclose(vtx_color, ref_color, rtol=0, atol=1e-4)
