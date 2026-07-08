from __future__ import annotations

import numpy as np

from app.uv import polygon_surface_labels, uv_points_to_surface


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
