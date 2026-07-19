from __future__ import annotations

import numpy as np

from app.mesh import count_boundary_loops
from app.topology import (
    _build_edge_faces,
    _edge_key,
    _homology_edge_signatures,
    make_disk,
    ordered_boundary_loops,
    shortest_nonseparating_cycle,
    surface_genus,
)
from app.uv import project_polygon_to_surface


def grid_mesh(nx: int, ny: int, skip_quads: set[tuple[int, int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    skip_quads = skip_quads or set()
    vertices = np.array([[i, j, 0.0] for j in range(ny + 1) for i in range(nx + 1)], dtype=np.float64)
    faces = []
    for j in range(ny):
        for i in range(nx):
            if (i, j) in skip_quads:
                continue
            a = j * (nx + 1) + i
            b = a + 1
            c = a + nx + 2
            d = a + nx + 1
            faces.append([a, b, c])
            faces.append([a, c, d])
    return vertices, np.asarray(faces, dtype=np.int32)


def torus_mesh(nu: int = 24, nv: int = 12, major: float = 3.0, minor: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    for i in range(nu):
        theta = 2 * np.pi * i / nu
        for j in range(nv):
            phi = 2 * np.pi * j / nv
            x = (major + minor * np.cos(phi)) * np.cos(theta)
            y = (major + minor * np.cos(phi)) * np.sin(theta)
            z = minor * np.sin(phi)
            vertices.append([x, y, z])
    faces = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def test_ordered_boundary_loops_on_grid() -> None:
    _vertices, faces = grid_mesh(3, 3, skip_quads={(1, 1)})
    loops = ordered_boundary_loops(faces)
    assert len(loops) == 2
    assert sorted(len(loop) for loop in loops) == [4, 12]


def test_surface_genus_torus() -> None:
    _vertices, faces = torus_mesh()
    assert surface_genus(faces, 0) == 1
    assert count_boundary_loops(faces) == 0


def test_make_disk_fills_hole() -> None:
    vertices, faces = grid_mesh(4, 4, skip_quads={(1, 1)})
    disk = make_disk(vertices, faces)
    assert disk.holes_filled == 1
    assert disk.handles_cut == 0
    assert len(disk.virtual_patches) == 1
    assert disk.virtual_patches[0]["kind"] == "hole"
    combined = np.vstack([disk.faces, disk.virtual_faces])
    assert count_boundary_loops(combined) == 1
    assert surface_genus(combined, 1) == 0
    # centroid vertex is virtual
    assert disk.vertex_source[disk.virtual_patches[0]["centroid"]] == -1


def test_make_disk_cuts_torus_handle() -> None:
    vertices, faces = torus_mesh()
    faces = faces[1:]  # remove one triangle so the surface has an outer boundary
    disk = make_disk(vertices, faces)
    assert disk.handles_cut == 1
    assert len([p for p in disk.virtual_patches if p["kind"] == "handle"]) == 2
    combined = np.vstack([disk.faces, disk.virtual_faces])
    assert count_boundary_loops(combined) == 1
    assert surface_genus(combined, 1) == 0
    # duplicated vertices keep the source geometry
    for new_id, source in enumerate(disk.vertex_source):
        if source >= 0:
            assert np.allclose(disk.vertices[new_id], vertices[source])


def test_shortest_cycle_finds_torus_waist() -> None:
    vertices, faces = torus_mesh()
    faces64 = faces.astype(np.int64)
    cycle = shortest_nonseparating_cycle(vertices, faces64, faces64, forbidden=set())
    assert cycle is not None
    pts = vertices[cycle]
    length = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())
    # the tube waist has circumference ~2*pi*minor; allow discretization slack
    assert length < 1.5 * 2 * np.pi * 1.0


def test_homology_signatures_complete_under_relabeling() -> None:
    # The signature basis must not depend on vertex enumeration order. The old
    # (uncapped) construction lost handle generators for some orderings, which
    # disabled the non-separating prefilter and produced monster handle cuts.
    vertices, faces = torus_mesh()
    nv = 12
    # Remove a 6x6 patch of quads: a single boundary loop long enough that the
    # uncapped dual forest fragments along it (short boundaries mask the bug).
    removed = {2 * (i * nv + j) + k for i in range(6) for j in range(6) for k in (0, 1)}
    faces = faces[[k for k in range(len(faces)) if k not in removed]].astype(np.int64)
    rng = np.random.default_rng(0)
    for _ in range(10):
        perm = rng.permutation(len(vertices)).astype(np.int64)
        relabeled = perm[faces]
        signatures = _homology_edge_signatures(relabeled, _build_edge_faces(relabeled))
        used_bits = 0
        for value in signatures.values():
            used_bits |= value
        assert bin(used_bits).count("1") == 2  # complete basis: 2g leftover bits
        for i in (9, 14, 20):  # meridian rings away from the opened patch
            ring = [int(perm[i * nv + j]) for j in range(nv)]
            sig = 0
            for k in range(nv):
                sig ^= signatures.get(_edge_key(ring[k], ring[(k + 1) % nv]), 0)
            assert sig != 0  # non-separating waist ring must be visible to the prefilter


def make_crop_with_hole() -> dict:
    vertices, faces = grid_mesh(4, 4, skip_quads={(2, 2)})
    disk = make_disk(vertices, faces)
    return {
        "local_vertices": disk.vertices.tolist(),
        "local_faces": disk.faces.tolist(),
        "original_face_ids": list(range(len(disk.faces))),
        "uv": disk.vertices[:, :2].tolist(),
        "virtual_faces": disk.virtual_faces.tolist(),
        "virtual_patches": [
            {"rim": [int(v) for v in p["rim"]], "centroid": int(p["centroid"]), "kind": p["kind"]}
            for p in disk.virtual_patches
        ],
    }


def test_projection_reroutes_polygon_over_virtual_patch() -> None:
    crop = make_crop_with_hole()
    polygon = [[0.5, 2.2], [3.6, 2.2], [3.6, 2.8], [0.5, 2.8]]
    boundary, labels = project_polygon_to_surface(crop, polygon)
    assert boundary
    assert all(point["face_id"] >= 0 for point in boundary)
    assert all(point["loop"] == 0 for point in boundary)
    # rerouted points must lie on the hole rim (x in {2, 3} or y in {2, 3})
    rim_points = [p for p in boundary if p["polygon_index"] is None]
    assert rim_points
    for point in rim_points:
        x, y, _z = point["xyz"]
        on_rim = (
            (abs(x - 2) < 1e-9 or abs(x - 3) < 1e-9) and 2 - 1e-9 <= y <= 3 + 1e-9
        ) or (
            (abs(y - 2) < 1e-9 or abs(y - 3) < 1e-9) and 2 - 1e-9 <= x <= 3 + 1e-9
        )
        assert on_rim, (x, y)
    assert labels


def test_projection_adds_rim_loop_for_enclosed_patch() -> None:
    crop = make_crop_with_hole()
    polygon = [[1.2, 1.2], [3.8, 1.2], [3.8, 3.8], [1.2, 3.8]]
    boundary, _labels = project_polygon_to_surface(crop, polygon)
    loops = sorted({point["loop"] for point in boundary})
    assert loops == [0, 1]
    rim_loop = [point for point in boundary if point["loop"] == 1]
    assert len(rim_loop) == 4
    assert all(point["face_id"] >= 0 for point in rim_loop)


def test_projection_without_patches_matches_polygon() -> None:
    vertices, faces = grid_mesh(2, 2)
    crop = {
        "local_vertices": vertices.tolist(),
        "local_faces": faces.tolist(),
        "original_face_ids": list(range(len(faces))),
        "uv": vertices[:, :2].tolist(),
    }
    polygon = [[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 1.8]]
    boundary, labels = project_polygon_to_surface(crop, polygon)
    assert len(boundary) == 4
    assert [point["polygon_index"] for point in boundary] == [0, 1, 2, 3]
    assert all(point["loop"] == 0 for point in boundary)
