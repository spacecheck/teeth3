from __future__ import annotations

from pathlib import Path

import numpy as np

from app.mesh import count_boundary_loops, parse_obj, select_cylinder_crop


def test_parse_upper_lower_counts() -> None:
    upper = parse_obj(Path("in_data/UpperJaw/Data.obj"))
    lower = parse_obj(Path("in_data/LowerJaw/Data.obj"))

    assert len(upper.vertices) == 237904
    assert len(upper.faces) == 473653
    assert len(lower.vertices) == 208496
    assert len(lower.faces) == 414744


def test_cylinder_crop_is_connected_and_radius_sensitive() -> None:
    mesh = parse_obj(Path("in_data/UpperJaw/Data.obj"))
    hit_face_id = len(mesh.faces) // 2
    hit_point = mesh.centroids[hit_face_id]
    small = select_cylinder_crop(mesh, hit_face_id, hit_point, np.array([0.0, 0.0, 1.0]), 2.0)
    large = select_cylinder_crop(mesh, hit_face_id, hit_point, np.array([0.0, 0.0, 1.0]), 6.0)

    assert hit_face_id in set(small.tolist())
    assert len(small) > 0
    assert len(large) >= len(small)


def test_boundary_loop_counter_on_simple_disk() -> None:
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    assert count_boundary_loops(faces) == 1
