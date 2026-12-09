"""Mesh I/O for the MLX renderer.

Counterpart of ``mesh_utils.py``, which cannot be imported without Blender
(``bpy``). ``load_mesh`` is the reference function unchanged; ``save_mesh``
replaces the OBJ writer and the Blender GLB conversion with a trimesh export.
"""

from typing import Any, Optional

import numpy as np
from PIL import Image


def _safe_extract_attribute(obj: Any, attr_path: str, default: Any = None) -> Any:
    """Extract nested attribute safely from object."""
    try:
        for attr in attr_path.split("."):
            obj = getattr(obj, attr)
        return obj
    except AttributeError:
        return default


def _convert_to_numpy(data: Any, dtype: np.dtype) -> Optional[np.ndarray]:
    """Convert data to numpy array with specified dtype, handling None values."""
    if data is None:
        return None
    return np.asarray(data, dtype=dtype)


def load_mesh(mesh):
    """Load mesh data including vertices, faces, UV coordinates and texture."""
    # Extract vertex positions and face indices
    vtx_pos = _safe_extract_attribute(mesh, "vertices")
    pos_idx = _safe_extract_attribute(mesh, "faces")

    # Extract UV coordinates (reusing face indices for UV indices)
    vtx_uv = _safe_extract_attribute(mesh, "visual.uv")
    uv_idx = pos_idx  # Reuse face indices for UV mapping

    # Convert to numpy arrays with appropriate dtypes
    vtx_pos = _convert_to_numpy(vtx_pos, np.float32)
    pos_idx = _convert_to_numpy(pos_idx, np.int32)
    vtx_uv = _convert_to_numpy(vtx_uv, np.float32)
    uv_idx = _convert_to_numpy(uv_idx, np.int32)

    texture_data = None
    return vtx_pos, pos_idx, vtx_uv, uv_idx, texture_data


def save_mesh(mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=None, roughness=None, normal=None):
    """Save the mesh with trimesh and return the exported ``trimesh.Trimesh``.

    MLX: the reference writes an OBJ/MTL by hand (``save_obj_mesh``) and turns
    it into a GLB with Blender. Here the mesh carries a glTF ``PBRMaterial``
    so the same object exports to OBJ and, from the returned mesh, to GLB:
    an OBJ/MTL round trip would drop the metallic-roughness texture, the
    double-sided flag and the sRGB tag of the base color. ``normal`` has no
    slot in that material and is not written.
    """
    import trimesh

    mesh = trimesh.Trimesh(vertices=vtx_pos, faces=pos_idx, process=False)
    if vtx_uv is not None and texture is not None:
        tex_img = Image.fromarray((np.clip(texture, 0, 1) * 255).astype(np.uint8))
        kwargs = dict(name="paint_pbr", baseColorTexture=tex_img)
        if metallic is not None and roughness is not None:
            # glTF packs roughness in G and metallic in B; R is unused.
            metallic_ch = (np.clip(metallic[..., 0], 0, 1) * 255).astype(np.uint8)
            roughness_ch = (np.clip(roughness[..., 0], 0, 1) * 255).astype(np.uint8)
            mr_gltf = np.stack([np.zeros_like(metallic_ch), roughness_ch, metallic_ch], axis=-1)
            kwargs["metallicRoughnessTexture"] = Image.fromarray(mr_gltf)
            kwargs["metallicFactor"] = 1.0
            kwargs["roughnessFactor"] = 1.0
        else:
            kwargs["metallicFactor"] = 0.0
            kwargs["roughnessFactor"] = 1.0
        material = trimesh.visual.material.PBRMaterial(**kwargs)
        # Without doubleSided, viewers cull back faces and thin parts of the
        # silhouette turn see-through.
        material.doubleSided = True
        mesh.visual = trimesh.visual.TextureVisuals(uv=vtx_uv, material=material)

    mesh.export(mesh_path)
    return mesh
