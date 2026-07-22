from __future__ import annotations

import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .curvature import multiscale_curvature
from .mesh import ObjMesh, compact_submesh


@dataclass(frozen=True)
class Crop:
    """One tooth-sized patch of the scan, in the scan's own coordinate frame.

    `compact_submesh` keeps the original vertex positions, so the crop can be drawn at
    identity transform and lines up exactly with the full scan. Everything downstream --
    drawing, region solving, storage -- works in local indices and converts to original
    ids only at the edges.
    """

    token: str
    local_vertices: np.ndarray
    local_faces: np.ndarray
    original_vertex_ids: np.ndarray
    original_face_ids: np.ndarray
    face_neighbors: np.ndarray
    curvature: np.ndarray
    # Boundaries of teeth already annotated that pass through this crop, in local indices.
    # Teeth touch, so the neighbour's boundary *is* this tooth's boundary along the contact
    # and the region solver has to cut on it exactly as it cuts on a freshly drawn line.
    neighbor_strokes: list[dict[str, Any]] = field(default_factory=list)


def build_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> Crop:
    local_vertices, local_faces, local_vertex_ids = compact_submesh(mesh, original_face_ids)
    if len(local_faces) < 1:
        raise ValueError("Crop is empty")
    try:
        curvature = multiscale_curvature(local_vertices, local_faces)
    except Exception:
        curvature = np.zeros(len(local_vertices), dtype=np.float64)
    return Crop(
        token=secrets.token_hex(8),
        local_vertices=local_vertices,
        local_faces=local_faces.astype(np.int32),
        original_vertex_ids=local_vertex_ids.astype(np.int32),
        original_face_ids=np.asarray(original_face_ids, dtype=np.int32),
        face_neighbors=face_neighbors(local_faces, len(local_vertices)),
        curvature=np.asarray(curvature, dtype=np.float64),
    )


def face_neighbors(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """`out[f, k]` is the face across edge k of face f, or -1 if that edge is a boundary.

    Edge k runs from corner k to corner k+1, which is the convention the tracer and the
    region solver both index by: a point leaving face f through edge k arrives in
    `out[f, k]`, and the two faces see the same undirected edge.
    """
    faces = np.asarray(faces, dtype=np.int64)
    face_count = len(faces)
    corners = np.arange(3)
    starts = faces[:, corners]
    ends = faces[:, (corners + 1) % 3]
    low = np.minimum(starts, ends).reshape(-1)
    high = np.maximum(starts, ends).reshape(-1)
    codes = low * (vertex_count + 1) + high

    order = np.argsort(codes, kind="stable")
    paired = np.flatnonzero(codes[order][1:] == codes[order][:-1])
    left = order[paired]
    right = order[paired + 1]
    neighbors = np.full(face_count * 3, -1, dtype=np.int32)
    # A non-manifold edge (more than two faces) leaves the extra sides unpaired, which
    # reads downstream as a boundary -- strokes stop there rather than picking a side.
    neighbors[left] = right // 3
    neighbors[right] = left // 3
    return neighbors.reshape(face_count, 3)


def texture_uvs_for_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> list[list[list[float | None]]]:
    ids = np.asarray(original_face_ids, dtype=np.int64)
    tex_ids = mesh.face_texcoords[ids]
    valid = (tex_ids >= 0) & (tex_ids < len(mesh.texcoords))
    uvs = np.zeros((len(ids), 3, 2), dtype=np.float64)
    if mesh.texcoords.size:
        uvs[valid] = mesh.texcoords[tex_ids[valid]]
    result = uvs.tolist()
    for i, j in np.argwhere(~valid):
        result[i][j] = [None, None]
    return result


def face_materials_for_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> list[str | None]:
    return [mesh.face_materials[int(face_id)] for face_id in original_face_ids]


def neighbor_strokes(annotation: dict[str, Any], crop: Crop) -> list[dict[str, Any]]:
    """Strokes from already-saved instances, re-expressed in this crop's local indices.

    Stored stroke points are `face_id` + barycentric on the original scan, so a
    neighbouring tooth's outline needs no reprojection to show up here -- only a lookup
    and a split wherever the outline leaves the crop.
    """
    local_by_original = {int(face): index for index, face in enumerate(crop.original_face_ids)}
    result: list[dict[str, Any]] = []
    for instance in annotation.get("instances", []):
        for stroke_index, stroke in enumerate(instance.get("strokes", [])):
            for run_index, run in enumerate(_runs_inside_crop(stroke.get("points", []), local_by_original)):
                result.append(
                    {
                        "instance_id": instance.get("id"),
                        "reference_id": f"{instance.get('id')}:{stroke_index}:{run_index}",
                        "points": run,
                    }
                )
    return result


def _runs_inside_crop(points: list[dict[str, Any]], local_by_original: dict[int, int]) -> list[list[dict[str, Any]]]:
    runs: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for point in points:
        local_face = local_by_original.get(int(point.get("face_id", -1)), None)
        bary = point.get("barycentric")
        if local_face is None or not bary or any(value is None for value in bary):
            if len(current) >= 2:
                runs.append(current)
            current = []
            continue
        current.append({"face": local_face, "bary": [float(value) for value in bary]})
    if len(current) >= 2:
        runs.append(current)
    return runs


class CropCache:
    """Keeps recent crops server-side so drawing does not re-upload the mesh.

    The client holds the same crop and only ever sends stroke points against the token,
    which is a few hundred numbers instead of the ten-plus megabytes the crop itself is.
    """

    def __init__(self, capacity: int = 8) -> None:
        self._capacity = capacity
        self._items: OrderedDict[str, Crop] = OrderedDict()

    def put(self, crop: Crop) -> Crop:
        self._items[crop.token] = crop
        self._items.move_to_end(crop.token)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)
        return crop

    def get(self, token: str) -> Crop | None:
        crop = self._items.get(token)
        if crop is not None:
            self._items.move_to_end(token)
        return crop
