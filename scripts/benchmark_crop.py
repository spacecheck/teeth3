"""Timings for the two things the annotator waits on: making a crop, solving regions.

Crop build is measured on the real scan. The region solve is measured on a flat grid
sized like a crop, because the cost of the arrangement is driven by how many faces the
curve cuts, not by what the surface looks like -- so a grid with a stroke of a known
length is both realistic and reproducible.

    .venv/bin/python -u scripts/benchmark_crop.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.crop import build_crop, face_neighbors  # noqa: E402
from app.mesh import parse_obj, select_cylinder_crop  # noqa: E402
from app.regions import solve_regions  # noqa: E402
from tests.test_regions import grid_mesh, trace  # noqa: E402

CASE = Path("in_data/LowerJaw/Data.obj")
CROP_RADIUS_MM = 7.0
# Picked once by hand: a molar with a neighbouring tooth glued to it, i.e. the case the
# old pipeline had to cut a handle out of.
HIT_FACE = 207372


def timed(label: str, work) -> object:
    start = time.perf_counter()
    result = work()
    print(f"{label:<28} {(time.perf_counter() - start) * 1000:7.1f} ms")
    return result


def main() -> None:
    mesh = timed("parse Data.obj", lambda: parse_obj(CASE))
    hit_face = min(HIT_FACE, len(mesh.faces) - 1)
    hit_point = mesh.centroids[hit_face]
    direction = np.array([0.0, 0.0, 1.0])

    face_ids = timed("select_cylinder_crop", lambda: select_cylinder_crop(mesh, hit_face, hit_point, direction, CROP_RADIUS_MM))
    print(f"{'':<28} {len(face_ids):7d} faces")
    crop = timed("build_crop (curvature)", lambda: build_crop(mesh, face_ids))
    print(f"{'':<28} {len(crop.local_vertices):7d} vertices")

    print()
    size = int(np.sqrt(len(face_ids) / 2))
    print(f"region solve on a {size}x{size} grid ({size * size * 2} faces)")
    vertices, faces = grid_mesh(size)
    neighbors = timed("face_neighbors", lambda: face_neighbors(faces, len(vertices)))

    middle = size / 2
    half = size / 4
    loop = [
        (middle - half, middle - half),
        (middle + half, middle - half),
        (middle + half, middle + half),
        (middle - half, middle + half),
        (middle - half, middle - half),
    ]
    stroke = timed("trace closed loop", lambda: trace(vertices, faces, loop, step=0.3))
    solution = timed("solve_regions", lambda: solve_regions(vertices, faces, neighbors, [stroke]))
    print(f"{'':<28} {len(solution.cut_faces):7d} cut faces, {solution.component_count} regions")


if __name__ == "__main__":
    main()
