from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ObjMesh:
    vertices: np.ndarray
    texcoords: np.ndarray
    faces: np.ndarray
    face_texcoords: np.ndarray
    face_materials: list[str | None]
    materials: dict[str, str | None]

    @cached_property
    def centroids(self) -> np.ndarray:
        return self.vertices[self.faces].mean(axis=1)

    @cached_property
    def adjacency(self) -> list[list[int]]:
        edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        for face_id, tri in enumerate(self.faces):
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edge_faces[tuple(sorted((int(a), int(b))))].append(face_id)

        neighbors = [set() for _ in range(len(self.faces))]
        for items in edge_faces.values():
            if len(items) < 2:
                continue
            for i, face_a in enumerate(items):
                for face_b in items[i + 1 :]:
                    neighbors[face_a].add(face_b)
                    neighbors[face_b].add(face_a)
        return [sorted(items) for items in neighbors]

    @cached_property
    def edge_use_counts(self) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = defaultdict(int)
        for tri in self.faces:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                counts[tuple(sorted((int(a), int(b))))] += 1
        return counts


def parse_mtl(path: Path | None) -> dict[str, str | None]:
    if path is None or not path.exists():
        return {}
    materials: dict[str, str | None] = {}
    current: str | None = None
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            parts = raw.strip().split()
            if not parts:
                continue
            if parts[0] == "newmtl" and len(parts) >= 2:
                current = parts[1]
                materials[current] = None
            elif parts[0] == "map_Kd" and current and len(parts) >= 2:
                materials[current] = parts[-1]
    return materials


def parse_obj(path: Path) -> ObjMesh:
    vertices: list[list[float]] = []
    texcoords: list[list[float]] = []
    faces: list[list[int]] = []
    face_texcoords: list[list[int]] = []
    face_materials: list[str | None] = []
    current_material: str | None = None
    material_lib: Path | None = None

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            if raw.startswith("v "):
                _, x, y, z, *_ = raw.split()
                vertices.append([float(x), float(y), float(z)])
            elif raw.startswith("vt "):
                parts = raw.split()
                texcoords.append([float(parts[1]), float(parts[2])])
            elif raw.startswith("mtllib "):
                material_lib = path.parent / raw.split(maxsplit=1)[1].strip()
            elif raw.startswith("usemtl "):
                current_material = raw.split(maxsplit=1)[1].strip()
            elif raw.startswith("f "):
                corners = raw.split()[1:]
                v_idx: list[int] = []
                vt_idx: list[int] = []
                for corner in corners:
                    vals = corner.split("/")
                    v_idx.append(_obj_index(vals[0], len(vertices)))
                    vt_idx.append(_obj_index(vals[1], len(texcoords)) if len(vals) > 1 and vals[1] else -1)
                for i in range(1, len(v_idx) - 1):
                    faces.append([v_idx[0], v_idx[i], v_idx[i + 1]])
                    face_texcoords.append([vt_idx[0], vt_idx[i], vt_idx[i + 1]])
                    face_materials.append(current_material)

    return ObjMesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        texcoords=np.asarray(texcoords, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int32),
        face_texcoords=np.asarray(face_texcoords, dtype=np.int32),
        face_materials=face_materials,
        materials=parse_mtl(material_lib),
    )


def _obj_index(value: str, count: int) -> int:
    raw = int(value)
    return raw - 1 if raw > 0 else count + raw


def select_cylinder_crop(mesh: ObjMesh, hit_face_id: int, hit_point: np.ndarray, axis: np.ndarray, radius: float) -> np.ndarray:
    if hit_face_id < 0 or hit_face_id >= len(mesh.faces):
        raise ValueError("hit_face_id is outside the mesh")
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("view_direction must be non-zero")
    axis = axis / norm

    tri_points = mesh.vertices[mesh.faces]
    rel_vertices = tri_points - hit_point[None, None, :]
    rel_centroids = mesh.centroids - hit_point[None, :]
    vertex_dist = np.linalg.norm(rel_vertices - np.sum(rel_vertices * axis, axis=2, keepdims=True) * axis, axis=2)
    centroid_dist = np.linalg.norm(rel_centroids - np.sum(rel_centroids * axis, axis=1, keepdims=True) * axis, axis=1)
    candidate = (centroid_dist <= radius) | np.any(vertex_dist <= radius, axis=1)

    selected: list[int] = []
    visited = np.zeros(len(mesh.faces), dtype=bool)
    queue: deque[int] = deque([hit_face_id])
    visited[hit_face_id] = True
    while queue:
        face = queue.popleft()
        if not candidate[face]:
            continue
        selected.append(face)
        for next_face in mesh.adjacency[face]:
            if visited[next_face] or not candidate[next_face]:
                continue
            visited[next_face] = True
            queue.append(next_face)
    return np.asarray(selected, dtype=np.int32)


def compact_submesh(mesh: ObjMesh, original_face_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_faces = mesh.faces[original_face_ids]
    original_vertex_ids, inverse = np.unique(original_faces.reshape(-1), return_inverse=True)
    local_faces = inverse.reshape(-1, 3).astype(np.int32)
    local_vertices = mesh.vertices[original_vertex_ids]
    return local_vertices, local_faces, original_vertex_ids.astype(np.int32)


def count_boundary_loops(local_faces: np.ndarray) -> int:
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for tri in local_faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_counts[tuple(sorted((int(a), int(b))))] += 1
    boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    if not boundary_edges:
        return 0
    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in boundary_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    seen: set[int] = set()
    loops = 0
    for start in adjacency:
        if start in seen:
            continue
        loops += 1
        queue = [start]
        seen.add(start)
        while queue:
            node = queue.pop()
            for next_node in adjacency[node]:
                if next_node in seen:
                    continue
                seen.add(next_node)
                queue.append(next_node)
    return loops
