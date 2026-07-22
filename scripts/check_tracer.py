"""End-to-end check of the seam between the browser tracer and the region solver.

The tracer runs in the browser and the arrangement runs in Python, and the contract
between them -- consecutive points in the same or adjacent faces, every crossing recorded
on both sides of its edge -- is the one thing no single test suite covers. This drives the
real `static/js/surface.js` through node over a flat grid whose answers are known by hand,
then feeds its output to the real `solve_regions`.

    node --version && .venv/bin/python -u scripts/check_tracer.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.crop import face_neighbors  # noqa: E402
from app.mesh import count_boundary_loops  # noqa: E402
from app.regions import solve_regions  # noqa: E402
from tests.test_regions import grid_mesh  # noqa: E402

SIZE = 8
SCALE = 60.0
# Deliberately coarse, like clicks placed by hand: ~12 px apart at 60 px per unit, so most
# segments span several triangles and the walk has to cross them one at a time.
POINTER_STEP = 0.2


def sample(path: list[tuple[float, float]], step: float) -> list[list[float]]:
    points: list[list[float]] = []
    for index in range(len(path) - 1):
        start = np.array(path[index], dtype=np.float64)
        end = np.array(path[index + 1], dtype=np.float64)
        steps = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
        for i in range(steps + 1):
            points.append(list(start + (end - start) * (i / steps)))
    return points


def run_node(script: str, vertices: np.ndarray, faces: np.ndarray, neighbors: np.ndarray, extra: dict) -> dict:
    payload = {
        "local_vertices": vertices.tolist(),
        "local_faces": faces.tolist(),
        "face_neighbors": neighbors.tolist(),
        **extra,
    }
    result = subprocess.run(
        ["node", str(ROOT / "scripts" / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def trace_in_node(
    vertices: np.ndarray,
    faces: np.ndarray,
    neighbors: np.ndarray,
    path: list[list[float]],
    scale: float = SCALE,
    offset: tuple[float, float] = (0.0, 0.0),
    above: float = 1.0,
    close: bool = False,
    run_off: float = 0.0,
) -> dict:
    payload = {
        "close": close,
        "runOff": run_off,
        "local_vertices": vertices.tolist(),
        "local_faces": faces.tolist(),
        "face_neighbors": neighbors.tolist(),
        "path": path,
        "scale": scale,
        "offset": list(offset),
        "above": above,
    }
    result = subprocess.run(
        ["node", str(ROOT / "scripts" / "check_tracer.mjs")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def check_contract(strokes: list[list[dict]], faces: np.ndarray, neighbors: np.ndarray) -> None:
    for run in strokes:
        for index in range(len(run) - 1):
            here = run[index]
            there = run[index + 1]
            if here["face"] == there["face"]:
                continue
            assert there["face"] in neighbors[here["face"]].tolist(), (
                f"points {index}/{index + 1} are in faces {here['face']} and {there['face']}, which do not share an edge"
            )
            for point in (here, there):
                assert min(point["bary"]) >= -1e-12, f"negative barycentric {point['bary']}"
                assert abs(sum(point["bary"]) - 1.0) < 1e-9, f"barycentric does not sum to one: {point['bary']}"
                assert min(point["bary"]) < 1e-12, "a face change must be recorded on the shared edge"


def main() -> None:
    vertices, faces = grid_mesh(SIZE)
    neighbors = face_neighbors(faces, len(vertices))

    # Deliberately off the grid lines. A loop whose sides run exactly along mesh edges is
    # degenerate -- the chords land on triangle boundaries and split nothing -- and it is
    # a measure-zero case on a real scan, so the check should not sit on it.
    low_x, high_x = 2.35, 5.65
    low_y, high_y = 2.15, 5.85
    loop = [(low_x, low_y), (high_x, low_y), (high_x, high_y), (low_x, high_y), (low_x, low_y)]
    path = sample(loop, POINTER_STEP)
    print(f"pointer samples        {len(path)}")

    traced = trace_in_node(vertices, faces, neighbors, path)
    print(f"traced runs            {traced['runs']}")
    print(f"traced points          {traced['points']}")
    print(f"max deviation          {traced['maxDeviationPx']:.3e} px off the drawn line")

    check_contract(traced["strokes"], faces, neighbors)
    print("contract               ok: adjacency and shared-edge crossings hold")

    solution = solve_regions(vertices, faces, neighbors, traced["strokes"])
    inner = int(np.argmin(solution.component_area))
    expected = (high_x - low_x) * (high_y - low_y)
    print(f"regions                {solution.component_count}")
    print(f"enclosed area          {solution.component_area[inner]:.6f}  (expected {expected})")
    print(f"total area             {solution.component_area.sum():.6f}  (expected {SIZE * SIZE})")

    assert solution.component_count == 2, "the loop should cut the grid into inside and outside"
    assert abs(solution.component_area[inner] - expected) < 1e-6, "enclosed area is wrong"
    assert abs(solution.component_area.sum() - SIZE * SIZE) < 1e-6, "coverage does not account for the whole mesh"
    for cut in solution.cut_faces:
        assert abs(sum(part["fraction"] for part in cut["parts"]) - 1.0) < 1e-9, "cut face fractions do not sum to one"
    print("grid check passed")

    check_click_segments(vertices, faces, neighbors, loop, expected)
    check_closing_on_the_start_point(vertices, faces, neighbors, loop, expected)
    check_open_ends_run_off_the_edge(vertices, faces, neighbors)
    check_shared_border()
    check_real_crop()
    print("\nall checks passed")


def check_click_segments(
    vertices: np.ndarray,
    faces: np.ndarray,
    neighbors: np.ndarray,
    loop: list[tuple[float, float]],
    expected: float,
) -> None:
    """The same loop placed by clicking its corners instead of by dragging along it.

    Lines are drawn point by point, so a whole segment arrives as one call and the walk
    has to cross every triangle between the two clicks on its own. This checks that doing
    so lands on exactly the same curve a densely sampled path produced -- if the walk ever
    cut a corner, the region would come out the same shape but the wrong size, which is
    the kind of error nothing else here would notice.
    """
    print("\nclick-placed segments (corners only)")
    traced = trace_in_node(vertices, faces, neighbors, [list(point) for point in loop])
    print(f"clicks                 {len(loop)}")
    print(f"traced runs            {traced['runs']}")
    print(f"traced points          {traced['points']}")
    print(f"max deviation          {traced['maxDeviationPx']:.3e} px off the drawn line")

    check_contract(traced["strokes"], faces, neighbors)
    solution = solve_regions(vertices, faces, neighbors, traced["strokes"])
    inner = int(np.argmin(solution.component_area))
    print(f"regions                {solution.component_count}")
    print(f"enclosed area          {solution.component_area[inner]:.6f}  (expected {expected})")

    assert traced["runs"] == 1, "clicking the corners should still give one unbroken curve"
    assert traced["maxDeviationPx"] < 1e-9, "a segment must lie on the straight line it was drawn as"
    assert solution.component_count == 2, "the clicked loop should enclose a region"
    assert abs(solution.component_area[inner] - expected) < 1e-6, (
        "a clicked segment traced a different curve than the dragged one"
    )
    print("click check passed")


def check_closing_on_the_start_point(
    vertices: np.ndarray,
    faces: np.ndarray,
    neighbors: np.ndarray,
    loop: list[tuple[float, float]],
    expected: float,
) -> None:
    """Closing a loop by clicking the start point, which is how the app does it.

    Landing a fresh click near the start leaves the ring a fraction of a triangle short,
    and a barrier that does not quite meet itself is a barrier the region leaks straight
    through. Clicking the start point instead ends the last segment on the *same surface
    point* the first one began at, so the two chords meet exactly inside one triangle.
    This is also where the chord overshoot could have bitten -- both chords get extended
    past that shared point -- so the enclosed area is checked, not just the region count.
    """
    print("\nclosing on the start point")
    corners = [list(point) for point in loop[:-1]]
    traced = trace_in_node(vertices, faces, neighbors, corners, close=True)
    print(f"clicks                 {len(corners)} then the start point")
    print(f"traced runs            {traced['runs']}")
    print(f"max deviation          {traced['maxDeviationPx']:.3e} px off the drawn line")

    check_contract(traced["strokes"], faces, neighbors)
    solution = solve_regions(vertices, faces, neighbors, traced["strokes"])
    inner = int(np.argmin(solution.component_area))
    print(f"regions                {solution.component_count}")
    print(f"enclosed area          {solution.component_area[inner]:.6f}  (expected {expected})")

    assert traced["runs"] == 1, "closing should not split the line"
    assert solution.component_count == 2, "clicking the start point should close the loop"
    assert abs(solution.component_area[inner] - expected) < 1e-6, "the closed loop encloses the wrong area"
    assert not solution.component_touches_border[inner], "a closed loop should not leak to the crop edge"
    print("closing check passed")


def check_open_ends_run_off_the_edge(vertices: np.ndarray, faces: np.ndarray, neighbors: np.ndarray) -> None:
    """An open line has to reach the edge of the crop to separate anything.

    The last tooth in the arch has no neighbour to meet, so it can only be cut off against
    the edge -- and aiming a click exactly at the boundary is not realistic. Ends stopping
    short is the difference between one region and two, so both are checked.
    """
    print("\nopen line with its ends carried on to the edge")
    # Both ends stop two whole cells short of the boundary.
    line = [(2.0, 2.37), (6.0, 2.37)]

    short = trace_in_node(vertices, faces, neighbors, [list(point) for point in line])
    stopped = solve_regions(vertices, faces, neighbors, short["strokes"])
    print(f"ends left short        {stopped.component_count} region(s)")

    carried = trace_in_node(vertices, faces, neighbors, [list(point) for point in line], run_off=SIZE * 2.0)
    solution = solve_regions(vertices, faces, neighbors, carried["strokes"])
    inner = int(np.argmin(solution.component_area))
    print(f"ends carried on        {solution.component_count} region(s), smaller side {solution.component_area[inner]:.4f}")

    assert stopped.component_count == 1, "a line stopping short of the edge should separate nothing"
    assert solution.component_count == 2, "carrying the ends to the edge should separate the mesh"
    # The line sits at y = 2.37 across the full width once the ends are carried out.
    assert solution.component_area[inner] == pytest.approx(SIZE * 2.37, abs=1e-6)
    print("run-off check passed")


def check_shared_border() -> None:
    """Two adjacent teeth, each its own closed polygon, sharing one border.

    Tooth B borrows A's own points along the contact rather than drawing a second curve
    beside them. The proof is A's area: it must come out exactly the same as if B had
    never been drawn. Anything else means the two outlines disagree, and the difference is
    a sliver belonging to neither tooth.
    """
    print("\ntwo polygons sharing a border")
    size = 10
    vertices, faces = grid_mesh(size)
    neighbors = face_neighbors(faces, len(vertices))
    # Off the grid lines throughout. A is a rectangle; B hangs off its right-hand edge.
    left, right, bottom, top = 1.3, 5.15, 1.2, 7.85
    payload = {
        "polyA": [[left, bottom], [right, bottom], [right, top], [left, top]],
        "polyBfree": [[8.35, 2.4], [8.35, 6.7]],
        "shareStart": [right, 2.4],
        "shareEnd": [right, 6.7],
    }
    traced = run_node("check_shared_border.mjs", vertices, faces, neighbors, payload)
    print(f"tooth A                {traced['pointsA']} points, closed={traced['closedA']}, runs={traced['runsA']}")
    print(f"tooth B                {traced['pointsB']} points, runs={traced['runsB']}, {traced['borrowed']} borrowed from A")

    solution = solve_regions(vertices, faces, neighbors, traced["strokes"])
    areas = sorted(solution.component_area)
    alone = (right - left) * (top - bottom)
    print(f"regions                {solution.component_count}")
    print(f"tooth A area           {areas[1]:.4f}  (drawn on its own it is {alone:.4f})")

    assert traced["closedA"], "tooth A should trace as a closed outline"
    assert traced["runsA"] == 1 and traced["runsB"] == 1, "neither outline should be broken"
    assert traced["borrowed"] > 0, "the shared stretch should come from A's own points"
    assert solution.component_count == 3, "two teeth and the rest"
    assert areas[1] == pytest.approx(alone, abs=1e-6), (
        "tooth A changed area when its neighbour was drawn, so the shared border is two curves"
    )
    assert sum(areas) == pytest.approx(float(size * size), abs=1e-6)
    print("shared border check passed")


def check_real_crop() -> None:
    """The same round trip on an actual tooth crop.

    The grid says the algorithm is right; this says it survives a real scan -- 85k tiny
    triangles, a curved surface, and a circle drawn around a molar. The crop is selected
    along +z and the harness looks straight down it, which is the view the annotator gets
    when they click a tooth, so the projection the tracer solves crossings against is the
    real one.
    """
    from app.crop import build_crop  # noqa: PLC0415
    from app.mesh import parse_obj, select_cylinder_crop  # noqa: PLC0415

    print("\nreal crop (LowerJaw)")
    mesh = parse_obj(ROOT / "in_data" / "LowerJaw" / "Data.obj")
    hit_face = min(207372, len(mesh.faces) - 1)
    face_ids = select_cylinder_crop(mesh, hit_face, mesh.centroids[hit_face], np.array([0.0, 0.0, 1.0]), 7.0)
    crop = build_crop(mesh, face_ids)
    print(f"crop faces             {len(crop.local_faces)}")

    centre = crop.local_vertices[:, :2].mean(axis=0)
    # ~800 px across the crop, i.e. what a maximised viewport gives it.
    extent = float(np.abs(crop.local_vertices[:, :2] - centre).max())
    scale = 400.0 / extent
    above = float(crop.local_vertices[:, 2].max()) + 1.0

    # The largest circle this straight-down harness can trace unbroken. Past it the ray
    # cannot see the molar's flank, which in the app is what rotating the crop is for.
    radius = 1.8
    circle = [
        (centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle))
        for angle in np.linspace(0, 2 * np.pi, 73)
    ]
    path = [list(point) for point in circle[:-1]]
    traced = trace_in_node(
        crop.local_vertices, crop.local_faces, crop.face_neighbors, path, scale, tuple(centre), above, close=True
    )
    print(f"clicks                 {len(path)}")
    print(f"traced runs            {traced['runs']}")
    print(f"traced points          {traced['points']}")
    print(f"max deviation          {traced['maxDeviationPx']:.3e} px off the drawn line")

    check_contract(traced["strokes"], crop.local_faces, crop.face_neighbors)
    print("contract               ok")

    solution = solve_regions(crop.local_vertices, crop.local_faces, crop.face_neighbors, traced["strokes"])
    print(f"regions                {solution.component_count}")
    print(f"cut faces              {len(solution.cut_faces)}")

    print(f"crop genus             {genus_of(crop.local_faces, len(crop.local_vertices))}")

    assert traced["maxDeviationPx"] < 1e-9, "a segment must lie on the straight line it was drawn as"
    for cut in solution.cut_faces:
        assert abs(sum(part["fraction"] for part in cut["parts"]) - 1.0) < 1e-9, "cut face fractions do not sum to one"

    # The point of cutting with a plane rather than walking the projection: a molar's
    # fissure walls overhang, and a walk that follows only the surface facing the camera
    # stalls there and leaves the loop open. This circle used to come back as 3 runs.
    assert traced["runs"] == 1, "the loop should close across the folds it crosses"

    # The region count is deliberately *not* asserted here. This crop has genus 2 -- the
    # gaps between glued teeth are tunnels -- and a single loop round a tunnel does not
    # separate the surface however cleanly it closes. That is topology, not a defect, and
    # it is covered by the torus tests in tests/test_regions.py.
    if solution.component_count == 1:
        print("note                   1 region: a single loop cannot separate a crop with tunnels")


def genus_of(faces: np.ndarray, vertex_count: int) -> float:
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges.sort(axis=1)
    edge_count = len(np.unique(edges[:, 0] * (vertex_count + 1) + edges[:, 1]))
    boundary = count_boundary_loops(faces)
    return (2 - boundary - (vertex_count - edge_count + len(faces))) / 2


if __name__ == "__main__":
    main()
