from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import igl
import numpy as np
from shapely.geometry import Polygon

from .mesh import ObjMesh, compact_submesh, count_boundary_loops


@dataclass(frozen=True)
class UVCrop:
    local_vertices: np.ndarray
    local_faces: np.ndarray
    original_vertex_ids: np.ndarray
    original_face_ids: np.ndarray
    uv: np.ndarray
    curvature: np.ndarray
    boundary_loop_count: int


def build_uv_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> UVCrop:
    local_vertices, local_faces, original_vertex_ids = compact_submesh(mesh, original_face_ids)
    boundary_loop_count = count_boundary_loops(local_faces)
    if boundary_loop_count != 1:
        raise ValueError(f"Crop must have exactly one open boundary loop, got {boundary_loop_count}")

    faces64 = local_faces.astype(np.int64)
    boundary = igl.boundary_loop(local_faces).astype(np.int64)
    if len(boundary) < 3:
        raise ValueError("Crop boundary is too small for harmonic mapping")
    boundary_uv = igl.map_vertices_to_circle(local_vertices, boundary.astype(np.int32))
    uv = igl.harmonic(local_vertices, faces64, boundary, boundary_uv, 1)

    try:
        _pd1, _pd2, pv1, pv2, _bad = igl.principal_curvature(local_vertices, faces64)
        curvature = 0.5 * (pv1 + pv2)
    except Exception:
        curvature = np.zeros(len(local_vertices), dtype=np.float64)

    return UVCrop(
        local_vertices=local_vertices,
        local_faces=local_faces,
        original_vertex_ids=original_vertex_ids,
        original_face_ids=original_face_ids.astype(np.int32),
        uv=np.asarray(uv, dtype=np.float64),
        curvature=np.asarray(curvature, dtype=np.float64),
        boundary_loop_count=boundary_loop_count,
    )


def texture_uvs_for_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> list[list[list[float | None]]]:
    result: list[list[list[float | None]]] = []
    for face_id in original_face_ids:
        item: list[list[float | None]] = []
        for tex_id in mesh.face_texcoords[int(face_id)]:
            if tex_id < 0 or tex_id >= len(mesh.texcoords):
                item.append([None, None])
            else:
                uv = mesh.texcoords[int(tex_id)]
                item.append([float(uv[0]), float(uv[1])])
        result.append(item)
    return result


def face_materials_for_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> list[str | None]:
    return [mesh.face_materials[int(face_id)] for face_id in original_face_ids]


def project_polygon_to_surface(crop: dict[str, Any], polygon_uv: list[list[float]]) -> tuple[list[dict[str, Any]], list[int]]:
    uv = np.asarray(crop["uv"], dtype=np.float64)
    vertices = np.asarray(crop["local_vertices"], dtype=np.float64)
    faces = np.asarray(crop["local_faces"], dtype=np.int32)
    original_face_ids = np.asarray(crop["original_face_ids"], dtype=np.int32)
    polygon = np.asarray(polygon_uv, dtype=np.float64)
    if len(polygon) < 3:
        return [], []

    exact_boundary = uv_points_to_surface(polygon, vertices, faces, uv, original_face_ids)
    surface_labels = polygon_surface_labels(polygon, uv, faces, original_face_ids, threshold=0.5)
    return exact_boundary, surface_labels


def uv_points_to_surface(
    query_uv: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    original_face_ids: np.ndarray,
    eps: float = 1e-8,
) -> list[dict[str, Any]]:
    p0 = uv[faces[:, 0]]
    p1 = uv[faces[:, 1]]
    p2 = uv[faces[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    d00 = np.einsum("ij,ij->i", e1, e1)
    d01 = np.einsum("ij,ij->i", e1, e2)
    d11 = np.einsum("ij,ij->i", e2, e2)
    denom = d00 * d11 - d01 * d01

    points: list[dict[str, Any]] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for q in query_uv:
            vq = q - p0
            d20 = np.einsum("ij,ij->i", vq, e1)
            d21 = np.einsum("ij,ij->i", vq, e2)
            b1 = (d11 * d20 - d01 * d21) / denom
            b2 = (d00 * d21 - d01 * d20) / denom
            b0 = 1.0 - b1 - b2
            candidates = np.where((b0 >= -eps) & (b1 >= -eps) & (b2 >= -eps))[0]
            if not len(candidates):
                points.append({"face_id": -1, "barycentric": [None, None, None], "xyz": [None, None, None]})
                continue
            local_face = int(candidates[0])
            bary = np.asarray([b0[local_face], b1[local_face], b2[local_face]], dtype=np.float64)
            xyz = (
                bary[0] * vertices[faces[local_face, 0]]
                + bary[1] * vertices[faces[local_face, 1]]
                + bary[2] * vertices[faces[local_face, 2]]
            )
            points.append(
                {
                    "face_id": int(original_face_ids[local_face]),
                    "barycentric": [float(x) for x in bary],
                    "xyz": [float(x) for x in xyz],
                }
            )
    return points


def polygon_surface_labels(
    polygon_uv: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    original_face_ids: np.ndarray,
    threshold: float,
) -> list[int]:
    poly = Polygon(polygon_uv)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return []

    labels: list[int] = []
    for local_face, tri in enumerate(faces):
        tri_poly = Polygon(uv[tri])
        area = tri_poly.area
        if area <= 1e-14:
            continue
        ratio = tri_poly.intersection(poly).area / area
        if ratio >= threshold:
            labels.append(int(original_face_ids[local_face]))
    return labels


def reusable_boundaries(annotation: dict[str, Any], crop: UVCrop) -> list[dict[str, Any]]:
    local_by_original = {int(face): i for i, face in enumerate(crop.original_face_ids)}
    result: list[dict[str, Any]] = []
    for instance in annotation.get("instances", []):
        runs: list[dict[str, Any]] = []
        current: list[list[float]] = []
        current_indices: list[int] = []
        current_start: int | None = None
        boundary = instance.get("exact_boundary", [])

        def flush_run(end_index: int) -> None:
            nonlocal current, current_indices, current_start
            if len(current) >= 2 and current_start is not None:
                runs.append({"start": current_start, "end": end_index, "samples": current, "source_indices": current_indices})
            current = []
            current_indices = []
            current_start = None

        for index, point in enumerate(boundary):
            face_id = point.get("face_id")
            bary = point.get("barycentric")
            if face_id not in local_by_original or not bary or any(v is None for v in bary):
                flush_run(index - 1)
                continue
            local_face = local_by_original[int(face_id)]
            tri = crop.local_faces[local_face]
            uv_point = (
                float(bary[0]) * crop.uv[tri[0]]
                + float(bary[1]) * crop.uv[tri[1]]
                + float(bary[2]) * crop.uv[tri[2]]
            )
            if current_start is None:
                current_start = index
            current.append([float(uv_point[0]), float(uv_point[1])])
            current_indices.append(index)
        flush_run(len(boundary) - 1)

        if len(runs) > 1 and runs[0]["start"] == 0 and runs[-1]["end"] == len(boundary) - 1:
            merged = {
                "start": runs[-1]["start"],
                "end": runs[0]["end"],
                "samples": runs[-1]["samples"] + runs[0]["samples"],
                "source_indices": runs[-1]["source_indices"] + runs[0]["source_indices"],
            }
            runs = [merged] + runs[1:-1]

        for run_index, run in enumerate(runs):
            result.append(
                {
                    "instance_id": instance.get("id"),
                    "reference_id": f"{instance.get('id')}:{run_index}:{run['start']}",
                    "source_start_index": run["start"],
                    "source_indices": run["source_indices"],
                    "samples": run["samples"],
                }
            )
    return result
