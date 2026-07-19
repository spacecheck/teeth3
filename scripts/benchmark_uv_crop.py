"""Benchmark the crop -> UV pipeline on real case data.

Usage:
    .venv/bin/python -u scripts/benchmark_uv_crop.py [case_dir] [--profile]

Finds one disk-topology crop and one handle crop by deterministic random sampling,
then reports wall-clock timings for every pipeline stage. With --profile it also
prints a cProfile breakdown (note: cProfile inflates pure-Python code ~2-3x relative
to numpy/igl calls, so use the wall-clock numbers for before/after comparisons and
the profile only to locate hotspots).

Run this before and after touching app/mesh.py, app/topology.py, or app/uv.py.
Reference numbers are tracked in PERFORMANCE.md.
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.mesh import compact_submesh, count_boundary_loops, parse_obj, select_cylinder_crop
from app.topology import make_disk, surface_genus
from app.uv import build_uv_crop

RADIUS_MM = 7.0
AXIS = np.array([0.0, 0.0, 1.0])
MIN_FACES = 5000


def find_crops(mesh) -> dict[str, tuple[int, np.ndarray]]:
    """Deterministically sample hit faces until we have a disk crop and a handle crop."""
    rng = np.random.default_rng(7)
    found: dict[str, tuple[int, np.ndarray]] = {}
    for _ in range(200):
        if len(found) == 2:
            break
        fid = int(rng.integers(0, len(mesh.faces)))
        hit = mesh.centroids[fid]
        try:
            sel = select_cylinder_crop(mesh, fid, hit, AXIS, RADIUS_MM)
            if len(sel) < MIN_FACES:
                continue
            _lv, lf, _ids = compact_submesh(mesh, sel)
            loops = count_boundary_loops(lf)
            if loops < 1:
                continue
            genus = surface_genus(lf, loops)
        except ValueError:
            continue
        key = "disk" if genus == 0 else "handle"
        if key not in found:
            found[key] = (fid, hit)
            print(f"found {key} crop: face={fid} faces={len(sel)} loops={loops} genus={genus}")
    return found


def bench(mesh, fid: int, hit: np.ndarray, label: str, profile: bool) -> None:
    print(f"\n=== {label} case ===")
    t = time.perf_counter()
    sel = select_cylinder_crop(mesh, fid, hit, AXIS, RADIUS_MM)
    print(f"select_cylinder_crop: {time.perf_counter() - t:.3f}s ({len(sel)} faces)")

    lv, lf, _ids = compact_submesh(mesh, sel)
    t = time.perf_counter()
    disk = make_disk(lv, lf)
    print(f"  make_disk: {time.perf_counter() - t:.3f}s (holes={disk.holes_filled} handles={disk.handles_cut})")
    for patch in disk.virtual_patches:
        print(f"    patch kind={patch['kind']} rim_size={len(patch['rim'])}")

    t = time.perf_counter()
    crop = build_uv_crop(mesh, sel)
    total = time.perf_counter() - t
    print(f"build_uv_crop total: {total:.3f}s (includes a second make_disk)")
    assert np.isfinite(crop.uv).all()

    if profile:
        profiler = cProfile.Profile()
        profiler.enable()
        build_uv_crop(mesh, sel)
        profiler.disable()
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", nargs="?", default="in_data/LowerJaw")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    t = time.perf_counter()
    mesh = parse_obj(Path(args.case_dir) / "Data.obj")
    print(f"parse_obj: {time.perf_counter() - t:.2f}s ({len(mesh.faces)} faces)")
    t = time.perf_counter()
    _ = mesh.face_adjacency_pairs
    print(f"face_adjacency_pairs: {time.perf_counter() - t:.2f}s")

    crops = find_crops(mesh)
    if "disk" not in crops:
        print("WARNING: no disk crop found in 200 samples")
    if "handle" not in crops:
        print("WARNING: no handle crop found in 200 samples")
    for label in ("disk", "handle"):
        if label in crops:
            fid, hit = crops[label]
            bench(mesh, fid, hit, label, args.profile)


if __name__ == "__main__":
    main()
