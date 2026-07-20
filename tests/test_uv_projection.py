from __future__ import annotations

import igl
import numpy as np

from app.uv import _weighted_harmonic, polygon_surface_labels, uv_points_to_surface


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    vertices = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(n * n)])
    quads = [
        [r * n + c, r * n + c + 1, (r + 1) * n + c, (r + 1) * n + c + 1]
        for r in range(n - 1)
        for c in range(n - 1)
    ]
    quads = np.asarray(quads)
    faces = np.vstack([quads[:, [0, 1, 2]], quads[:, [1, 3, 2]]]).astype(np.int64)
    return vertices, faces


def _uv_areas(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    return np.abs(0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])))


def test_uv_points_to_surface_returns_barycentric_point() -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    original_face_ids = np.array([42], dtype=np.int32)

    points = uv_points_to_surface(np.array([[0.25, 0.25]], dtype=float), vertices, faces, uv, original_face_ids)

    assert points[0]["face_id"] == 42
    assert np.allclose(points[0]["barycentric"], [0.5, 0.25, 0.25])
    assert np.allclose(points[0]["xyz"], [0.25, 0.25, 0.0])


def test_polygon_surface_labels_uses_half_area_threshold() -> None:
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    original_face_ids = np.array([10, 11], dtype=np.int32)
    polygon = np.array([[-0.1, -0.1], [1.1, -0.1], [1.1, 0.49], [-0.1, 0.49]], dtype=float)

    labels = polygon_surface_labels(polygon, uv, faces, original_face_ids, threshold=0.5)

    assert labels == [10]


def test_weighted_harmonic_matches_igl_when_stiffness_is_uniform() -> None:
    vertices, faces = _grid(9)
    boundary = igl.boundary_loop(faces.astype(np.int32)).astype(np.int64)
    boundary_uv = igl.map_vertices_to_circle(vertices, boundary.astype(np.int32))

    reference = igl.harmonic(vertices, faces, boundary, boundary_uv, 1)
    ours = _weighted_harmonic(vertices, faces, boundary, boundary_uv, np.ones(len(faces)))

    assert np.allclose(reference, ours, atol=1e-9)


def test_low_stiffness_region_gains_uv_area() -> None:
    """Soft faces stretch out in UV; that is what magnifies virtual patches."""
    vertices, faces = _grid(15)
    boundary = igl.boundary_loop(faces.astype(np.int32)).astype(np.int64)
    boundary_uv = igl.map_vertices_to_circle(vertices, boundary.astype(np.int32))

    centroids = vertices[faces].mean(axis=1)
    soft = np.linalg.norm(centroids[:, :2] - 0.5, axis=1) < 0.25
    stiffness = np.where(soft, 1.0 / 3.0**2, 1.0)

    base = _weighted_harmonic(vertices, faces, boundary, boundary_uv, np.ones(len(faces)))
    warped = _weighted_harmonic(vertices, faces, boundary, boundary_uv, stiffness)

    base_areas, warped_areas = _uv_areas(base, faces), _uv_areas(warped, faces)
    base_share = base_areas[soft].sum() / base_areas.sum()
    warped_share = warped_areas[soft].sum() / warped_areas.sum()

    assert warped_share > 1.5 * base_share
    # Tutte: positive weights plus a convex boundary means no triangle flips.
    assert (warped_areas > 1e-12).all()


def test_patch_stiffness_skips_patches_that_need_no_magnification() -> None:
    """Gain 1 means 'already big enough' -- those patches must not perturb the map."""
    from app.uv import _patch_stiffness

    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    distance = np.array([0.0, 0.5, 0.5, 1.0])
    fields = [(distance, 1.0)]

    assert _patch_stiffness(faces, fields, np.array([1.0]), falloff=2.5) is None

    sigma = _patch_stiffness(faces, fields, np.array([4.0]), falloff=2.5)
    assert sigma is not None
    assert (sigma > 0).all() and (sigma <= 1.0).all()
    # Nearer the rim means softer, which is what buys the patch its UV area.
    assert sigma[0] < sigma[1]


def test_patch_stiffness_radius_cap_limits_reach() -> None:
    from app.uv import _patch_stiffness

    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    fields = [(np.array([0.0, 1.0, 1.0, 4.0]), 1.0)]

    wide = _patch_stiffness(faces, fields, np.array([8.0]), falloff=2.5)
    capped = _patch_stiffness(faces, fields, np.array([8.0]), falloff=2.5, max_radius=1.5)

    # A capped influence radius leaves distant faces stiffer (closer to 1).
    assert capped[1] > wide[1]
