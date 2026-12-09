"""Mesh I/O for the MLX renderer.

Counterpart of ``mesh_utils.py``, which cannot be imported without Blender
(``bpy``). Everything up to ``save_mesh`` is the reference code, so the OBJ,
the MTL and the texture files are the ones the reference writes.
``convert_obj_to_glb`` is the only function that differs: it builds the GLB
with trimesh instead of importing the OBJ in Blender and exporting it.
"""

import os
import cv2
import numpy as np
from io import StringIO
from typing import Optional, Tuple, Dict, Any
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


def _get_base_path_and_name(mesh_path: str) -> Tuple[str, str]:
    """Get base path without extension and mesh name."""
    base_path = os.path.splitext(mesh_path)[0]
    name = os.path.basename(base_path)
    return base_path, name


def _save_texture_map(
    texture: np.ndarray,
    base_path: str,
    suffix: str = "",
    image_format: str = ".jpg",
    color_convert: Optional[int] = None,
) -> str:
    """Save texture map with optional color conversion."""
    path = f"{base_path}{suffix}{image_format}"
    processed_texture = (texture * 255).astype(np.uint8)

    if color_convert is not None:
        processed_texture = cv2.cvtColor(processed_texture, color_convert)
        cv2.imwrite(path, processed_texture)
    else:
        cv2.imwrite(path, processed_texture[..., ::-1])  # RGB to BGR

    return os.path.basename(path)


def _write_mtl_properties(f, properties: Dict[str, Any]):
    """Write material properties to MTL file."""
    for key, value in properties.items():
        if isinstance(value, (list, tuple)):
            f.write(f"{key} {' '.join(map(str, value))}\n")
        else:
            f.write(f"{key} {value}\n")


def _create_obj_content(
    vtx_pos: np.ndarray, vtx_uv: np.ndarray, pos_idx: np.ndarray, uv_idx: np.ndarray, name: str
) -> str:
    """Create OBJ file content."""
    buffer = StringIO()

    # Write header and vertices
    buffer.write(f"mtllib {name}.mtl\no {name}\n")
    np.savetxt(buffer, vtx_pos, fmt="v %.6f %.6f %.6f")
    np.savetxt(buffer, vtx_uv, fmt="vt %.6f %.6f")
    buffer.write("s 0\nusemtl Material\n")

    # Write faces
    pos_idx_plus1 = pos_idx + 1
    uv_idx_plus1 = uv_idx + 1
    face_format = np.frompyfunc(lambda *x: f"{int(x[0])}/{int(x[1])}", 2, 1)
    faces = face_format(pos_idx_plus1, uv_idx_plus1)
    face_strings = [f"f {' '.join(face)}" for face in faces]
    buffer.write("\n".join(face_strings) + "\n")

    return buffer.getvalue()


def save_obj_mesh(mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=None, roughness=None, normal=None):
    """Save mesh as OBJ file with textures and material."""
    # Convert inputs to numpy arrays
    vtx_pos = _convert_to_numpy(vtx_pos, np.float32)
    vtx_uv = _convert_to_numpy(vtx_uv, np.float32)
    pos_idx = _convert_to_numpy(pos_idx, np.int32)
    uv_idx = _convert_to_numpy(uv_idx, np.int32)

    base_path, name = _get_base_path_and_name(mesh_path)

    # Create and save OBJ content
    obj_content = _create_obj_content(vtx_pos, vtx_uv, pos_idx, uv_idx, name)
    with open(mesh_path, "w") as obj_file:
        obj_file.write(obj_content)

    # Save texture maps
    texture_maps = {}
    texture_maps["diffuse"] = _save_texture_map(texture, base_path)

    if metallic is not None:
        texture_maps["metallic"] = _save_texture_map(metallic, base_path, "_metallic", color_convert=cv2.COLOR_RGB2GRAY)
    if roughness is not None:
        texture_maps["roughness"] = _save_texture_map(
            roughness, base_path, "_roughness", color_convert=cv2.COLOR_RGB2GRAY
        )
    if normal is not None:
        texture_maps["normal"] = _save_texture_map(normal, base_path, "_normal")

    # Create MTL file
    _create_mtl_file(base_path, texture_maps, metallic is not None)


def _create_mtl_file(base_path: str, texture_maps: Dict[str, str], is_pbr: bool):
    """Create MTL material file."""
    mtl_path = f"{base_path}.mtl"

    with open(mtl_path, "w") as f:
        f.write("newmtl Material\n")

        if is_pbr:
            # PBR material properties
            properties = {
                "Kd": [0.800, 0.800, 0.800],
                "Ke": [0.000, 0.000, 0.000],
                "Ni": 1.500,
                "d": 1.0,
                "illum": 2,
                "map_Kd": texture_maps["diffuse"],
            }
            _write_mtl_properties(f, properties)

            # Additional PBR maps
            map_configs = [("metallic", "map_Pm"), ("roughness", "map_Pr"), ("normal", "map_Bump -bm 1.0")]

            for texture_key, mtl_key in map_configs:
                if texture_key in texture_maps:
                    f.write(f"{mtl_key} {texture_maps[texture_key]}\n")
        else:
            # Standard material properties
            properties = {
                "Ns": 250.000000,
                "Ka": [0.200, 0.200, 0.200],
                "Kd": [0.800, 0.800, 0.800],
                "Ks": [0.500, 0.500, 0.500],
                "Ke": [0.000, 0.000, 0.000],
                "Ni": 1.500,
                "d": 1.0,
                "illum": 3,
                "map_Kd": texture_maps["diffuse"],
            }
            _write_mtl_properties(f, properties)


def save_mesh(mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=None, roughness=None, normal=None):
    """Save mesh using OBJ format."""
    save_obj_mesh(
        mesh_path, vtx_pos, pos_idx, vtx_uv, uv_idx, texture, metallic=metallic, roughness=roughness, normal=normal
    )


def _read_mtl_texture_maps(obj_path: str) -> Dict[str, str]:
    """MLX: paths of the texture maps named in the OBJ's material file.

    Stands in for Blender's OBJ importer, which reads the same ``map_*``
    statements (``map_Pm`` and ``map_Pr`` are the PBR extension the
    reference writes).
    """
    base_path, _ = _get_base_path_and_name(obj_path)
    keys = {"map_Kd": "diffuse", "map_Pm": "metallic", "map_Pr": "roughness", "map_Bump": "normal"}
    texture_maps = {}
    with open(f"{base_path}.mtl") as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] in keys:
                # The file name is the last token ("map_Bump -bm 1.0 name.jpg").
                texture_maps[keys[parts[0]]] = os.path.join(os.path.dirname(obj_path), parts[-1])
    return texture_maps


def _merge_vertices_if_needed(mesh, merge_vertices: bool):
    """Merge duplicate vertices if requested.

    MLX: returns the merged positions and, for each vertex, the one it was
    merged into (Blender's ``remove_doubles``, 0.0001). The mesh keeps its
    vertices, since a glTF vertex cannot carry two UVs; the merge only
    changes which faces are shaded together.
    """
    if not merge_vertices:
        return mesh.vertices, np.arange(len(mesh.vertices))

    keys = np.round(np.asarray(mesh.vertices) / 1e-4).astype(np.int64)
    _, index, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return mesh.vertices[index], inverse.reshape(-1)


def _apply_shading(mesh, merged_vertices, merged_index, shade_type: str, auto_smooth_angle: float):
    """Vertex normals for the shading type, or None for flat shading.

    MLX: Blender stores the shading on the mesh and its glTF exporter writes
    the normals; here they are computed and handed to the exporter. A glTF
    primitive without normals is flat-shaded by the viewer. Like the
    reference, an unknown type leaves the mesh as imported (flat).
    """
    import trimesh

    if shade_type == "SMOOTH":
        # Angle-weighted mean of the face normals around each vertex, as
        # Blender's smooth shading.
        merged = trimesh.Trimesh(vertices=merged_vertices, faces=merged_index[mesh.faces], process=False)
        return np.asarray(merged.vertex_normals)[merged_index]
    if shade_type == "AUTO_SMOOTH":
        raise NotImplementedError("AUTO_SMOOTH needs Blender's split normals; use SMOOTH or FLAT")
    return None


def convert_obj_to_glb(
    obj_path: str,
    glb_path: str,
    shade_type: str = "SMOOTH",
    auto_smooth_angle: float = 60,
    merge_vertices: bool = False,
) -> bool:
    """Convert OBJ file to GLB format using trimesh.

    MLX: the reference imports the OBJ in Blender and exports the scene.
    The GLB written here holds what that round trip produces: the OBJ's
    vertices and UVs, the shading normals, and a double-sided
    metallic-roughness material whose textures are the files the MTL names
    (glTF packs roughness in G and metallic in B).
    """
    try:
        import trimesh

        # Import OBJ file
        mesh = trimesh.load(obj_path, force="mesh", process=False, maintain_order=True)
        texture_maps = {key: Image.open(path) for key, path in _read_mtl_texture_maps(obj_path).items()}

        # Process meshes
        merged_vertices, merged_index = _merge_vertices_if_needed(mesh, merge_vertices)
        vertex_normals = _apply_shading(mesh, merged_vertices, merged_index, shade_type, auto_smooth_angle)

        # trimesh re-encodes a JPEG at PIL's default quality when it writes
        # the GLB; a copy without the format tag is stored losslessly.
        material = dict(name="Material", baseColorTexture=texture_maps["diffuse"].convert("RGB").copy())
        if "metallic" in texture_maps and "roughness" in texture_maps:
            metallic = np.asarray(texture_maps["metallic"].convert("L"))
            roughness = np.asarray(texture_maps["roughness"].convert("L"))
            packed = np.stack([np.zeros_like(metallic), roughness, metallic], axis=-1)
            material["metallicRoughnessTexture"] = Image.fromarray(packed)
            material["metallicFactor"] = 1.0
            material["roughnessFactor"] = 1.0
        else:
            # Without the maps (not a case the pipeline produces): a plain
            # non-metallic surface rather than glTF's fully metallic default.
            material["metallicFactor"] = 0.0
            material["roughnessFactor"] = 1.0
        if "normal" in texture_maps:
            material["normalTexture"] = texture_maps["normal"].convert("RGB").copy()
        material = trimesh.visual.material.PBRMaterial(**material)
        # Blender materials do not cull back faces, which exports as doubleSided.
        material.doubleSided = True

        mesh = trimesh.Trimesh(
            vertices=mesh.vertices,
            faces=mesh.faces,
            vertex_normals=vertex_normals,
            visual=trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=material),
            process=False,
        )

        # Export to GLB
        mesh.export(glb_path, include_normals=vertex_normals is not None)
        return True
    except Exception:
        return False
