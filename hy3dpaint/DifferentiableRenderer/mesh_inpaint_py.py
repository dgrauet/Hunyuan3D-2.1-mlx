"""Python port of ``mesh_inpaint_processor.cpp`` (mesh-aware texture inpainting).

The reference builds a pybind11 extension with ``compile_mesh_painter.sh``.
This module transposes it function by function, with the same names and the
same traversal order, so the MLX pipeline needs no C++ toolchain.

``meshVerticeInpaint`` reads a color for every vertex from the painted texel
it lands on, propagates colors to the unpainted vertices along the mesh
edges, and stamps each colored vertex back on its texel. It writes one texel
per face corner and nothing else: face interiors are left to the
``cv2.inpaint`` call that follows in ``uv_inpaint``.

Two things differ from the C++ and neither changes the algorithm:

- Loops over face corners that carry no dependency between iterations are
  NumPy operations. Where the reference overwrites sequentially, the last
  write is selected explicitly.
- The vertex sweeps accumulate in double precision; the reference uses
  ``float``. Edge weights are rounded to ``float`` like the reference. Stamped
  colors agree to about 1e-6.
"""

from collections import deque
from typing import List, Tuple

import numpy as np


class MeshData:
    """Inputs cast to the element types the reference declares."""

    def __init__(self, texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx):
        self.texture = np.asarray(texture, dtype=np.float32)
        self.texture_height, self.texture_width, self.texture_channel = self.texture.shape
        # The reference indexes the mask as a flat (height * width) buffer.
        self.mask = np.asarray(mask, dtype=np.uint8).reshape(
            self.texture_height, self.texture_width
        )

        self.vtx_pos = np.asarray(vtx_pos, dtype=np.float32)
        self.vtx_num = self.vtx_pos.shape[0]
        self.vtx_uv = np.asarray(vtx_uv, dtype=np.float32)
        self.pos_idx = np.asarray(pos_idx, dtype=np.int32)
        self.uv_idx = np.asarray(uv_idx, dtype=np.int32)


def _round(x: np.ndarray) -> np.ndarray:
    """C ``round``: halfway cases away from zero, as an integer array."""
    magnitude = np.abs(x)
    floor = np.floor(magnitude)
    # magnitude - floor is exact, unlike magnitude + 0.5.
    rounded = floor + (magnitude - floor >= 0.5)
    return (np.sign(x) * rounded).astype(np.int64)


def _last_occurrence(keys: np.ndarray) -> np.ndarray:
    """Index of the last occurrence of every distinct value in ``keys``."""
    _, first_reversed = np.unique(keys[::-1], return_index=True)
    return len(keys) - 1 - first_reversed


def calculateUVCoordinates(vtx_uv_idx, data: MeshData) -> Tuple[np.ndarray, np.ndarray]:
    """Texel ``(row, col)`` of the given UV vertices.

    The column product is a ``float`` and the row product a ``double``, like
    the reference expressions.
    """
    vtx_uv = data.vtx_uv[vtx_uv_idx]
    uv_v = _round(vtx_uv[..., 0] * np.float32(data.texture_width - 1))
    uv_u = _round((1.0 - vtx_uv[..., 1].astype(np.float64)) * (data.texture_height - 1))
    return uv_u, uv_v


def calculateDistanceWeight(vtx_0: np.ndarray, vtx1: np.ndarray) -> np.ndarray:
    """Inverse squared distance, the distance clamped at 1e-4."""
    diff = (vtx_0 - vtx1).astype(np.float64)
    dist_weight = (
        1.0 / np.maximum(np.sqrt((diff * diff).sum(axis=-1)), 1E-4)
    ).astype(np.float32)
    return dist_weight * dist_weight


def buildGraph(data: MeshData) -> List[List[int]]:
    """Outgoing edges of every vertex, in face order.

    Each face adds the directed edges of its winding only; a closed mesh
    gets the opposite direction from the neighbouring face.
    """
    G = [[] for _ in range(data.vtx_num)]
    for face in data.pos_idx.tolist():
        for k in range(3):
            G[face[k]].append(face[(k + 1) % 3])
    return G


def _edgeWeights(data: MeshData, G: List[List[int]]) -> List[List[float]]:
    """``calculateDistanceWeight`` of every edge of ``G``.

    The reference recomputes the weight at each visit. It only depends on the
    two endpoints, so compute all of them once.
    """
    degree = np.array([len(connected) for connected in G], dtype=np.int64)
    if degree.sum() == 0:
        return [[] for _ in G]
    source = np.repeat(np.arange(data.vtx_num), degree)
    target = np.concatenate([np.asarray(connected, dtype=np.int64) for connected in G])
    weights = calculateDistanceWeight(data.vtx_pos[source], data.vtx_pos[target]).tolist()
    offsets = np.concatenate([[0], np.cumsum(degree)]).tolist()
    return [weights[offsets[i]:offsets[i + 1]] for i in range(data.vtx_num)]


def initializeVertexDataGeneric(data: MeshData, mask_value=1.0):
    """Seed the vertex colors from the painted texels.

    Returns ``(vtx_mask, vtx_color, uncolored_vtxs)``. A vertex reached
    through several face corners keeps the color of the last painted one, and
    is queued in ``uncolored_vtxs`` once per unpainted corner, even if another
    corner painted it.
    """
    vtx_idx = data.pos_idx.reshape(-1)
    uv_u, uv_v = calculateUVCoordinates(data.uv_idx.reshape(-1), data)
    painted = data.mask[uv_u, uv_v] > 0

    vtx_mask = np.zeros(data.vtx_num, dtype=np.asarray(mask_value).dtype)
    vtx_color = np.zeros((data.vtx_num, data.texture_channel), dtype=np.float32)

    corners = np.nonzero(painted)[0]
    corners = corners[_last_occurrence(vtx_idx[corners])]
    vtx_mask[vtx_idx[corners]] = mask_value
    vtx_color[vtx_idx[corners]] = data.texture[uv_u[corners], uv_v[corners]]

    uncolored_vtxs = vtx_idx[~painted].tolist()
    return vtx_mask, vtx_color, uncolored_vtxs


def performSmoothingAlgorithm(data: MeshData, G, vtx_mask, vtx_color, uncolored_vtxs,
                              colored_value) -> None:
    """Sweep the queued vertices until no new one gets a color.

    Every queued vertex takes the inverse-square-distance average of its
    colored neighbours, in place, so a vertex colored earlier in a sweep
    feeds the ones after it. Updates ``vtx_mask`` and ``vtx_color``.

    Both reference instantiations treat ``mask > 0`` as colored; they differ
    in the value written for a newly colored vertex, ``colored_value``.
    """
    weights = _edgeWeights(data, G)
    mask = vtx_mask.tolist()
    color = vtx_color.tolist()
    channels = range(data.texture_channel)

    smooth_count = 2
    last_uncolored_vtx_count = 0

    while smooth_count > 0:
        uncolored_vtx_count = 0

        for vtx_idx in uncolored_vtxs:
            sum_color = [0.0 for _ in channels]
            total_weight = 0.0

            for connected_idx, dist_weight in zip(G[vtx_idx], weights[vtx_idx]):
                if mask[connected_idx] > 0:
                    connected_color = color[connected_idx]
                    for c in channels:
                        sum_color[c] += connected_color[c] * dist_weight
                    total_weight += dist_weight

            if total_weight > 0.0:
                color[vtx_idx] = [s / total_weight for s in sum_color]
                mask[vtx_idx] = colored_value
            else:
                uncolored_vtx_count += 1

        if last_uncolored_vtx_count == uncolored_vtx_count:
            smooth_count -= 1
        else:
            smooth_count += 1
        last_uncolored_vtx_count = uncolored_vtx_count

    vtx_mask[:] = mask
    vtx_color[:] = color


def performForwardPropagation(data: MeshData, G, vtx_mask, vtx_color, active_vtxs) -> None:
    """Flood colors outwards from ``active_vtxs``, one ring per wave.

    While a vertex is being reached its mask holds minus the sum of the
    weights received. Updates ``vtx_mask`` and ``vtx_color``.
    """
    weights = _edgeWeights(data, G)
    mask = vtx_mask.tolist()
    color = vtx_color.tolist()
    channels = range(data.texture_channel)

    while active_vtxs:
        pending_active_vtxs = deque()

        while active_vtxs:
            vtx_idx = active_vtxs.popleft()
            vtx_idx_color = color[vtx_idx]

            for connected_idx, dist_weight in zip(G[vtx_idx], weights[vtx_idx]):
                if mask[connected_idx] > 0:
                    continue

                connected_color = color[connected_idx]
                for c in channels:
                    connected_color[c] += vtx_idx_color[c] * dist_weight

                if mask[connected_idx] == 0:
                    pending_active_vtxs.append(connected_idx)
                mask[connected_idx] -= dist_weight

        while pending_active_vtxs:
            vtx_idx = pending_active_vtxs.popleft()

            color[vtx_idx] = [value / -mask[vtx_idx] for value in color[vtx_idx]]
            mask[vtx_idx] = 1.0
            active_vtxs.append(vtx_idx)

    vtx_mask[:] = mask
    vtx_color[:] = color


def createOutputArrays(data: MeshData, vtx_mask, vtx_color) -> Tuple[np.ndarray, np.ndarray]:
    """Stamp every colored vertex on the texel of each of its face corners."""
    # Copy original texture and mask to new arrays
    new_texture = data.texture.copy()
    new_mask = data.mask.copy()

    vtx_idx = data.pos_idx.reshape(-1)
    corners = np.nonzero(vtx_mask[vtx_idx] == 1.0)[0]
    uv_u, uv_v = calculateUVCoordinates(data.uv_idx.reshape(-1)[corners], data)

    # Several corners can land on one texel: the last one written stays.
    last = _last_occurrence(uv_u * data.texture_width + uv_v)
    new_texture[uv_u[last], uv_v[last]] = vtx_color[vtx_idx[corners[last]]]
    new_mask[uv_u, uv_v] = 255

    return new_texture, new_mask


def createVertexColorOutput(data: MeshData, vtx_mask, vtx_color) -> Tuple[np.ndarray, np.ndarray]:
    py_vtx_color = np.array(vtx_color, dtype=np.float32)
    py_vtx_mask = np.array(vtx_mask).astype(np.uint8)

    return py_vtx_color, py_vtx_mask


def meshVerticeInpaint_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx):
    data = MeshData(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)

    vtx_mask, vtx_color, uncolored_vtxs = initializeVertexDataGeneric(data, np.float32(1.0))
    G = buildGraph(data)

    performSmoothingAlgorithm(data, G, vtx_mask, vtx_color, uncolored_vtxs, colored_value=1.0)

    return createOutputArrays(data, vtx_mask, vtx_color)


def meshVerticeInpaint_forward(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx):
    data = MeshData(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)

    vtx_mask, vtx_color, _ = initializeVertexDataGeneric(data, np.float32(1.0))
    G = buildGraph(data)

    active_vtxs = deque(np.nonzero(vtx_mask == 1.0)[0].tolist())

    performForwardPropagation(data, G, vtx_mask, vtx_color, active_vtxs)

    return createOutputArrays(data, vtx_mask, vtx_color)


def meshVerticeInpaint(
    texture: np.ndarray,
    mask: np.ndarray,
    vtx_pos: np.ndarray,
    vtx_uv: np.ndarray,
    pos_idx: np.ndarray,
    uv_idx: np.ndarray,
    method: str = "smooth",
) -> Tuple[np.ndarray, np.ndarray]:
    """Propagate texel colors across the mesh and stamp them on the vertices.

    Args:
        texture: (H, W, C) float texture in [0, 1].
        mask: (H, W) uint8, > 0 where the texture is painted.
        vtx_pos: (V, 3) vertex positions.
        vtx_uv: (V_uv, 2) UV coordinates as returned by ``get_mesh`` (V up).
        pos_idx: (F, 3) face -> vertex indices.
        uv_idx: (F, 3) face -> UV vertex indices.
        method: ``"smooth"`` (the pipeline default) or ``"forward"``.

    Returns:
        ``(new_texture, new_mask)``: float32 and uint8 copies in which the
        texel of every colored vertex is stamped and marked 255.
    """
    if method == "smooth":
        return meshVerticeInpaint_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)
    elif method == "forward":
        return meshVerticeInpaint_forward(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)
    else:
        raise ValueError("Invalid method. Use 'smooth' or 'forward'.")


def meshVerticeColor_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx):
    data = MeshData(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)

    vtx_mask, vtx_color, uncolored_vtxs = initializeVertexDataGeneric(data, np.int32(1))
    G = buildGraph(data)

    performSmoothingAlgorithm(data, G, vtx_mask, vtx_color, uncolored_vtxs, colored_value=2)

    return createVertexColorOutput(data, vtx_mask, vtx_color)


def meshVerticeColor(
    texture: np.ndarray,
    mask: np.ndarray,
    vtx_pos: np.ndarray,
    vtx_uv: np.ndarray,
    pos_idx: np.ndarray,
    uv_idx: np.ndarray,
    method: str = "smooth",
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-vertex colors instead of a stamped texture.

    Returns:
        ``(vtx_color, vtx_mask)``: (V, C) float32 colors and a (V,) uint8 mask
        holding 1 for vertices read from the texture, 2 for vertices colored
        by the sweeps and 0 for the rest.
    """
    if method == "smooth":
        return meshVerticeColor_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)
    else:
        raise ValueError("Invalid method. Use 'smooth' or 'forward'.")
