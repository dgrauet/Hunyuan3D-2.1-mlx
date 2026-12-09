"""Tests for the mesh export of the MLX renderer (mesh_utils_mlx.py)."""

import filecmp
import json
import os
import struct
import sys
import types

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from DifferentiableRenderer import mesh_utils_mlx  # noqa: E402


def _octahedron():
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
    f = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int32
    )
    uv = np.array([[0.9, 0.5], [0.1, 0.5], [0.5, 0.9], [0.5, 0.1], [0.3, 0.3], [0.7, 0.7]], dtype=np.float32)
    return v, f, uv


def _textures(size=32):
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    texture = np.stack([xx, yy, 0.5 * np.ones_like(xx)], axis=-1).astype(np.float32)
    metallic = np.repeat((xx * yy)[..., None], 3, axis=2).astype(np.float32)
    roughness = np.repeat((1 - xx)[..., None], 3, axis=2).astype(np.float32)
    return texture, metallic, roughness


def _save(module, directory, pbr=True):
    v, f, uv = _octahedron()
    texture, metallic, roughness = _textures()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(str(directory), "mesh.obj")
    if pbr:
        module.save_mesh(path, v, f, uv, f, texture, metallic=metallic, roughness=roughness)
    else:
        module.save_mesh(path, v, f, uv, f, texture)
    return path


def _gltf(path):
    with open(path, "rb") as f:
        f.read(12)
        length, _ = struct.unpack("<I4s", f.read(8))
        return json.loads(f.read(length))


def _normals(path):
    """The NORMAL accessor of the first primitive, read from the file."""
    with open(path, "rb") as f:
        f.read(12)
        length, _ = struct.unpack("<I4s", f.read(8))
        tree = json.loads(f.read(length))
        f.read(8)
        binary = f.read()
    accessor = tree["accessors"][tree["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]]
    view = tree["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(binary, dtype=np.float32, count=accessor["count"] * 3, offset=offset).reshape(-1, 3)


@pytest.fixture(scope="module")
def reference():
    """The reference module; it only needs Blender for the GLB conversion."""
    saved = sys.modules.get("bpy")
    sys.modules["bpy"] = types.ModuleType("bpy")
    from DifferentiableRenderer import mesh_utils as module

    yield module
    if saved is None:
        del sys.modules["bpy"]
    else:
        sys.modules["bpy"] = saved


class TestSaveMesh:
    @pytest.mark.parametrize("pbr", [True, False])
    def test_writes_the_files_the_reference_writes(self, reference, tmp_path, pbr):
        _save(reference, tmp_path / "ref", pbr)
        _save(mesh_utils_mlx, tmp_path / "new", pbr)
        names = sorted(os.listdir(tmp_path / "ref"))
        expected = ["mesh.jpg", "mesh.mtl", "mesh.obj"]
        if pbr:
            expected += ["mesh_metallic.jpg", "mesh_roughness.jpg"]
        assert names == sorted(expected)
        assert sorted(os.listdir(tmp_path / "new")) == names
        for name in names:
            assert filecmp.cmp(tmp_path / "ref" / name, tmp_path / "new" / name, shallow=False), name

    def test_obj_and_mtl_content(self, tmp_path):
        path = _save(mesh_utils_mlx, tmp_path)
        lines = open(path).read().splitlines()
        assert lines[0] == "mtllib mesh.mtl"
        assert sum(line.startswith("v ") for line in lines) == 6
        assert sum(line.startswith("vt ") for line in lines) == 6
        assert lines[-1] == "f 1/1 4/4 6/6"
        mtl = open(tmp_path / "mesh.mtl").read().splitlines()
        assert mtl[-3:] == ["map_Kd mesh.jpg", "map_Pm mesh_metallic.jpg", "map_Pr mesh_roughness.jpg"]
        texture, _, _ = _textures()
        stored = cv2.imread(str(tmp_path / "mesh.jpg"))[..., ::-1]
        assert np.abs(stored.astype(np.float32) - texture * 255).mean() < 2.0


class TestConvertObjToGlb:
    def setup_method(self):
        pytest.importorskip("trimesh")

    def test_glb_holds_the_obj_mesh_with_its_pbr_material(self, tmp_path):
        import trimesh

        path = _save(mesh_utils_mlx, tmp_path)
        glb = str(tmp_path / "mesh.glb")
        assert mesh_utils_mlx.convert_obj_to_glb(path, glb) is True

        tree = _gltf(glb)
        assert set(tree["meshes"][0]["primitives"][0]["attributes"]) == {"POSITION", "TEXCOORD_0", "NORMAL"}
        material = tree["materials"][0]
        assert material["doubleSided"] is True
        assert set(material["pbrMetallicRoughness"]) >= {"baseColorTexture", "metallicRoughnessTexture"}
        assert material["pbrMetallicRoughness"]["metallicFactor"] == 1.0
        assert material["pbrMetallicRoughness"]["roughnessFactor"] == 1.0

        v, f, uv = _octahedron()
        mesh = trimesh.load(glb, process=False, force="mesh")
        np.testing.assert_allclose(mesh.vertices, v, atol=1e-6)
        np.testing.assert_array_equal(mesh.faces, f)
        np.testing.assert_allclose(mesh.visual.uv, uv, atol=1e-6)
        # Smooth shading: on an octahedron the vertex normals point outwards.
        np.testing.assert_allclose(_normals(glb), v, atol=1e-6)

        # The textures are the pixels of the files the MTL names, not re-compressed.
        base = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
        np.testing.assert_array_equal(base, np.asarray(Image.open(tmp_path / "mesh.jpg").convert("RGB")))
        packed = np.asarray(mesh.visual.material.metallicRoughnessTexture)
        np.testing.assert_array_equal(packed[..., 1], np.asarray(Image.open(tmp_path / "mesh_roughness.jpg")))
        np.testing.assert_array_equal(packed[..., 2], np.asarray(Image.open(tmp_path / "mesh_metallic.jpg")))
        assert packed[..., 0].max() == 0

    def test_flat_shading_writes_no_normals(self, tmp_path):
        path = _save(mesh_utils_mlx, tmp_path)
        glb = str(tmp_path / "flat.glb")
        assert mesh_utils_mlx.convert_obj_to_glb(path, glb, shade_type="FLAT") is True
        assert set(_gltf(glb)["meshes"][0]["primitives"][0]["attributes"]) == {"POSITION", "TEXCOORD_0"}

    def test_merge_vertices_smooths_across_duplicated_vertices(self, tmp_path):
        import trimesh

        # Two triangles folded along an edge whose vertices are duplicated, as along a UV seam.
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
        f = np.array([[0, 1, 2], [4, 3, 5]], dtype=np.int32)
        uv = np.random.default_rng(0).random((6, 2)).astype(np.float32)
        path = str(tmp_path / "fold.obj")
        mesh_utils_mlx.save_mesh(path, v, f, uv, f, _textures()[0])
        normals = {}
        for merge in (False, True):
            glb = str(tmp_path / f"fold_{merge}.glb")
            assert mesh_utils_mlx.convert_obj_to_glb(path, glb, merge_vertices=merge) is True
            mesh = trimesh.load(glb, process=False, force="mesh")
            assert len(mesh.vertices) == 6  # the UV seam keeps its two copies
            normals[merge] = _normals(glb)
        np.testing.assert_allclose(normals[False][[0, 3]], [[0, 0, 1], [0, 1, 0]], atol=1e-6)
        np.testing.assert_allclose(normals[True][[0, 3]], [[0, 0.5**0.5, 0.5**0.5]] * 2, atol=1e-6)

    def test_material_without_pbr_maps(self, tmp_path):
        path = _save(mesh_utils_mlx, tmp_path, pbr=False)
        glb = str(tmp_path / "mesh.glb")
        assert mesh_utils_mlx.convert_obj_to_glb(path, glb) is True
        pbr = _gltf(glb)["materials"][0]["pbrMetallicRoughness"]
        assert "metallicRoughnessTexture" not in pbr
        assert (pbr["metallicFactor"], pbr["roughnessFactor"]) == (0.0, 1.0)

    def test_failure_returns_false_like_the_reference(self, tmp_path):
        assert mesh_utils_mlx.convert_obj_to_glb(str(tmp_path / "missing.obj"), str(tmp_path / "out.glb")) is False
        path = _save(mesh_utils_mlx, tmp_path)
        # Split normals by angle need Blender.
        assert mesh_utils_mlx.convert_obj_to_glb(path, str(tmp_path / "auto.glb"), shade_type="AUTO_SMOOTH") is False
