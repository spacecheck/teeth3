from __future__ import annotations

import numpy as np
import pytest

from app.crop import face_neighbors
from app.regions import solve_regions


def grid_mesh(size: int) -> tuple[np.ndarray, np.ndarray]:
    """`size` x `size` quads over [0, size]^2 in the z = 0 plane, split into triangles."""
    span = size + 1
    vertices = np.array([[x, y, 0.0] for y in range(span) for x in range(span)], dtype=np.float64)
    faces = []
    for y in range(size):
        for x in range(size):
            low_left = y * span + x
            low_right = low_left + 1
            high_left = low_left + span
            high_right = high_left + 1
            faces.append([low_left, low_right, high_right])
            faces.append([low_left, high_right, high_left])
    return vertices, np.array(faces, dtype=np.int64)


def barycentric(vertices: np.ndarray, face: np.ndarray, point: np.ndarray) -> np.ndarray | None:
    a, b, c = vertices[face][:, :2]
    denominator = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(denominator) < 1e-15:
        return None
    offset = point - a
    beta = (offset[0] * (c[1] - a[1]) - offset[1] * (c[0] - a[0])) / denominator
    gamma = ((b[0] - a[0]) * offset[1] - (b[1] - a[1]) * offset[0]) / denominator
    bary = np.array([1.0 - beta - gamma, beta, gamma])
    return bary if bary.min() >= -1e-9 else None


def locate(vertices: np.ndarray, faces: np.ndarray, point: np.ndarray, near: int | None = None) -> tuple[int, np.ndarray]:
    order = range(len(faces))
    if near is not None:
        # Consecutive samples are almost always in the same face or next to it, so try
        # there before scanning; without this the helper is quadratic on a large mesh.
        nearby = [near, *(int(n) for n in _neighbors_of(faces, near) if n >= 0)]
        order = [*nearby, *(index for index in range(len(faces)) if index not in set(nearby))]
    for index in order:
        bary = barycentric(vertices, faces[index], point)
        if bary is not None:
            return index, np.clip(bary, 0.0, 1.0)
    raise AssertionError(f"point {point} is off the mesh")


# Keyed by id, but holding the array alongside: an id is only unique among *live* objects,
# so caching by it alone hands one mesh's neighbours to another once the first is collected
# and its address reused. That showed up as a test failing only when run after the others.
_NEIGHBOR_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _neighbors_of(faces: np.ndarray, face: int) -> np.ndarray:
    key = id(faces)
    cached = _NEIGHBOR_CACHE.get(key)
    if cached is None or cached[0] is not faces:
        _NEIGHBOR_CACHE[key] = (faces, face_neighbors(faces, int(faces.max()) + 1))
    return _NEIGHBOR_CACHE[key][1][face]


def edge_bary(face: np.ndarray, low: int, high: int, along: float) -> np.ndarray:
    """Barycentric coordinates of a point on the edge (low, high), `along` from `low`.

    Built from the edge parameter rather than from the 2D position, so the two faces
    sharing the edge produce bit-identical coordinates for the same crossing -- which is
    what lets the solver match their sub-intervals without a tolerance.
    """
    for corner in range(3):
        pair = {int(face[corner]), int(face[(corner + 1) % 3])}
        if pair != {low, high}:
            continue
        bary = np.zeros(3)
        forward = int(face[corner]) == low
        bary[corner] = 1.0 - along if forward else along
        bary[(corner + 1) % 3] = along if forward else 1.0 - along
        return bary
    raise AssertionError("edge is not part of this face")


def trace(vertices: np.ndarray, faces: np.ndarray, polyline: list[tuple[float, float]], step: float = 0.5) -> list[dict]:
    """Walk a 2D polyline over a flat mesh, emitting the stroke format the client sends.

    This is the reference implementation of the tracer contract: consecutive points are
    either in the same face or in edge-adjacent faces, and every face change carries the
    exact crossing twice, once in each face. Samples that land too far apart are bisected
    until they are adjacent, which is what the client does with the pointer path -- a
    coarse sampling costs nothing where the curve stays inside one triangle and refines
    itself only where it crosses.
    """
    points: list[dict] = []
    state: dict[str, object] = {"face": None, "point": None}

    def advance(point: np.ndarray, depth: int = 0) -> None:
        previous_face = state["face"]
        face, bary = locate(vertices, faces, point, near=previous_face)
        if previous_face is not None and face != previous_face:
            shared = sorted(set(faces[previous_face].tolist()) & set(faces[face].tolist()))
            if len(shared) != 2:
                assert depth < 24, "tracer failed to bisect down to adjacent faces"
                advance((np.asarray(state["point"]) + point) * 0.5, depth + 1)
                advance(point, depth + 1)
                return
            low, high = shared
            along = _edge_intersection(vertices, low, high, np.asarray(state["point"]), point)
            points.append({"face": previous_face, "bary": edge_bary(faces[previous_face], low, high, along).tolist()})
            points.append({"face": face, "bary": edge_bary(faces[face], low, high, along).tolist()})
        points.append({"face": face, "bary": bary.tolist()})
        state["face"] = face
        state["point"] = point

    for index in range(len(polyline) - 1):
        start = np.array(polyline[index], dtype=np.float64)
        end = np.array(polyline[index + 1], dtype=np.float64)
        steps = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
        for sample in range(steps + 1):
            advance(start + (end - start) * (sample / steps))
    return points


def _edge_intersection(vertices: np.ndarray, low: int, high: int, start: np.ndarray, end: np.ndarray) -> float:
    a = vertices[low][:2]
    b = vertices[high][:2]
    edge = b - a
    segment = end - start
    denominator = edge[0] * segment[1] - edge[1] * segment[0]
    assert abs(denominator) > 1e-15, "segment is parallel to the edge it crosses"
    offset = start - a
    return float(np.clip((offset[0] * segment[1] - offset[1] * segment[0]) / denominator, 0.0, 1.0))


def solve(vertices: np.ndarray, faces: np.ndarray, strokes: list[list[dict]]):
    return solve_regions(vertices, faces, face_neighbors(faces, len(vertices)), strokes)


def coverage(solution, component: int, faces: np.ndarray, vertices: np.ndarray) -> float:
    """Real area assigned to a component, whole faces plus fractions of cut ones."""
    points = vertices[faces]
    areas = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    total = float(areas[solution.face_component == component].sum())
    for cut in solution.cut_faces:
        for part in cut["parts"]:
            if part["component"] == component:
                total += areas[cut["face"]] * part["fraction"]
    return total


def test_stroke_across_the_mesh_splits_it_in_two() -> None:
    vertices, faces = grid_mesh(4)
    stroke = trace(vertices, faces, [(0.0, 2.5), (4.0, 2.5)])

    solution = solve(vertices, faces, [stroke])

    assert solution.component_count == 2
    below, above = sorted(solution.component_area)
    assert above == pytest.approx(10.0, abs=1e-6)
    assert below == pytest.approx(6.0, abs=1e-6)


def test_cut_face_fractions_account_for_the_whole_triangle() -> None:
    vertices, faces = grid_mesh(4)
    stroke = trace(vertices, faces, [(0.0, 2.5), (4.0, 2.5)])

    solution = solve(vertices, faces, [stroke])

    assert solution.cut_faces
    for cut in solution.cut_faces:
        assert sum(part["fraction"] for part in cut["parts"]) == pytest.approx(1.0, abs=1e-9)
    assert sum(solution.component_area) == pytest.approx(16.0, abs=1e-6)


def test_stroke_that_stops_short_separates_nothing() -> None:
    vertices, faces = grid_mesh(4)
    stroke = trace(vertices, faces, [(0.0, 2.5), (2.5, 2.5)])

    solution = solve(vertices, faces, [stroke])

    assert solution.component_count == 1


def test_closed_loop_encloses_its_own_area() -> None:
    vertices, faces = grid_mesh(4)
    loop = [(1.3, 1.2), (2.8, 1.2), (2.8, 2.7), (1.3, 2.7), (1.3, 1.2)]
    stroke = trace(vertices, faces, [loop[i] for i in range(len(loop))])

    solution = solve(vertices, faces, [stroke])

    assert solution.component_count == 2
    inner = int(np.argmin(solution.component_area))
    assert coverage(solution, inner, faces, vertices) == pytest.approx(1.5 * 1.5, abs=1e-6)
    assert not solution.component_touches_border[inner]
    assert solution.component_touches_border[1 - inner]


def test_two_strokes_enclose_a_band_between_them() -> None:
    vertices, faces = grid_mesh(4)
    lower = trace(vertices, faces, [(0.0, 1.5), (4.0, 1.5)])
    upper = trace(vertices, faces, [(0.0, 2.5), (4.0, 2.5)])

    solution = solve(vertices, faces, [lower, upper])

    assert solution.component_count == 3
    assert sorted(solution.component_area) == pytest.approx([4.0, 6.0, 6.0], abs=1e-6)


def test_crossings_nudged_off_the_edge_still_cut_their_face() -> None:
    """Barycentric coordinates arrive through JSON and land a few ULPs off the edge.

    A chord whose end stops just short of the boundary is a dangle, not a crossing: the
    face reads as uncut, and one uncut face on the curve is a hole the whole region leaks
    through. This is what the chord overshoot exists to absorb, and an exactly-computed
    synthetic stroke never reproduces it on its own.
    """
    vertices, faces = grid_mesh(4)
    # Off the grid lines and off the diagonals, so samples land inside faces and the only
    # on-edge points are the crossings themselves.
    stroke = trace(vertices, faces, [(0.0, 2.37), (4.0, 2.37)], step=0.3)
    nudged = 0
    for point in stroke:
        bary = point["bary"]
        at = int(np.argmin(bary))
        if bary[at] != 0.0:
            continue
        bary[at] = 1e-16
        bary[(at + 1) % 3] -= 1e-16
        nudged += 1

    assert nudged > 0, "the stroke should contain crossings to perturb"
    solution = solve(vertices, faces, [stroke])

    assert solution.component_count == 2
    assert sorted(solution.component_area) == pytest.approx([4 * 1.63, 4 * 2.37], abs=1e-6)


def test_crossing_strokes_enclose_without_sharing_a_vertex() -> None:
    """Two open strokes that only meet by crossing still close a region between them."""
    vertices, faces = grid_mesh(4)
    across = trace(vertices, faces, [(0.0, 2.5), (4.0, 2.5)])
    down = trace(vertices, faces, [(1.7, 0.0), (1.7, 4.0)])

    solution = solve(vertices, faces, [across, down])

    assert solution.component_count == 4
    assert sum(solution.component_area) == pytest.approx(16.0, abs=1e-6)
    quadrants = sorted([1.7 * 1.5, 1.7 * 2.5, 2.3 * 1.5, 2.3 * 2.5])
    assert sorted(solution.component_area) == pytest.approx(quadrants, abs=1e-6)


def torus_mesh(around: int, along: int, big: float = 3.0, small: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """A torus as a closed grid of quads, split into triangles.

    Genus matters here, it is not an exotic case: a 7 mm crop of a molar whose neighbours
    are glued to it has genus 2, because the gaps between the teeth are tunnels through
    the scanned surface.
    """
    vertices = []
    for i in range(around):
        theta = 2 * np.pi * i / around
        for j in range(along):
            phi = 2 * np.pi * j / along
            radius = big + small * np.cos(theta)
            vertices.append([radius * np.cos(phi), radius * np.sin(phi), small * np.sin(theta)])

    def index(i: int, j: int) -> int:
        return (i % around) * along + (j % along)

    faces = []
    for i in range(around):
        for j in range(along):
            faces.append([index(i, j), index(i + 1, j), index(i + 1, j + 1)])
            faces.append([index(i, j), index(i + 1, j + 1), index(i, j + 1)])
    return np.array(vertices, dtype=np.float64), np.array(faces, dtype=np.int64)


def ring_stroke(around: int, along: int, at: int) -> list[dict]:
    """A closed loop running the whole way round the torus at one position across the tube.

    Built by hand rather than traced, so the test is about what the solver does with a
    non-separating loop and not about the tracer. Crossings sit at edge midpoints and are
    emitted on both sides, which is the contract `solve_regions` relies on.
    """
    def index(i: int, j: int) -> int:
        return (i % around) * along + (j % along)

    def quad(j: int) -> tuple[int, int]:
        base = 2 * ((at % around) * along + (j % along))
        return base, base + 1

    faces = []
    for i in range(around):
        for j in range(along):
            faces.append([index(i, j), index(i + 1, j), index(i + 1, j + 1)])
            faces.append([index(i, j), index(i + 1, j + 1), index(i, j + 1)])
    faces = np.array(faces, dtype=np.int64)

    points: list[dict] = []
    for j in range(along):
        lower, upper = quad(j)
        rung = (index(at, j), index(at + 1, j))
        diagonal = (index(at, j), index(at + 1, j + 1))
        next_rung = (index(at, j + 1), index(at + 1, j + 1))
        points.append({"face": lower, "bary": edge_bary(faces[lower], *sorted(rung), 0.5).tolist()})
        points.append({"face": lower, "bary": edge_bary(faces[lower], *sorted(diagonal), 0.5).tolist()})
        points.append({"face": upper, "bary": edge_bary(faces[upper], *sorted(diagonal), 0.5).tolist()})
        points.append({"face": upper, "bary": edge_bary(faces[upper], *sorted(next_rung), 0.5).tolist()})
        following, _ = quad(j + 1)
        points.append({"face": following, "bary": edge_bary(faces[following], *sorted(next_rung), 0.5).tolist()})
    return points


def test_one_loop_round_a_tunnel_does_not_separate() -> None:
    """The reason a perfectly closed loop can still leave one region.

    A crop containing a tunnel has genus, and a loop that goes round the tunnel is
    non-separating -- cutting along it opens the surface out but does not disconnect it.
    Nothing is wrong with the loop; one loop is simply not enough.
    """
    around, along = 12, 24
    vertices, faces = torus_mesh(around, along)

    solution = solve(vertices, faces, [ring_stroke(around, along, 0)])

    assert solution.component_count == 1


def test_two_loops_round_a_tunnel_cut_out_the_band_between_them() -> None:
    """Two loops round the tunnel do separate it, into the band and the rest."""
    around, along = 12, 24
    vertices, faces = torus_mesh(around, along)
    strokes = [ring_stroke(around, along, 0), ring_stroke(around, along, around // 2)]

    solution = solve(vertices, faces, strokes)

    assert solution.component_count == 2
    points = vertices[faces]
    total = float((0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)).sum())
    assert sum(solution.component_area) == pytest.approx(total, rel=1e-9)
    # Both are real bands rather than one band and a sliver. They are not equal: the loops
    # sit half a step off the equators, so one band leans to the outside of the torus where
    # the surface is wider.
    for area in solution.component_area:
        assert area > total * 0.4


def test_a_line_ending_on_another_line_shares_that_border() -> None:
    """Two adjacent teeth, one border.

    The neighbour's outline already cuts, so the second tooth only needs the rest of its
    outline drawn -- but that line has to *end on* the neighbour's, not near it. Ending on
    it makes the two regions meet along one curve; the pocket below is exactly the area
    the second outline and the shared stretch enclose between them.
    """
    vertices, faces = grid_mesh(8)
    border = trace(vertices, faces, [(0.0, 2.37), (8.0, 2.37)])
    # Off the grid lines, and starting and ending at points the border passes through.
    outline = trace(vertices, faces, [(2.15, 2.37), (2.15, 5.13), (6.35, 5.13), (6.35, 2.37)])

    solution = solve(vertices, faces, [border, outline])

    assert solution.component_count == 3
    shared = (6.35 - 2.15) * (5.13 - 2.37)
    below = 8.0 * 2.37
    assert sorted(solution.component_area) == pytest.approx([shared, below, 64.0 - shared - below], abs=1e-6)


def test_a_line_stopping_short_of_another_leaves_a_sliver_not_a_border() -> None:
    """Why the snapping matters: near is not on.

    Ending a hair away from the neighbour's outline leaves the two curves unjoined, so the
    area that should have been the second tooth stays connected to everything past it --
    one region where there should be two, and no shared border at all.
    """
    vertices, faces = grid_mesh(8)
    border = trace(vertices, faces, [(0.0, 2.37), (8.0, 2.37)])
    # A twentieth of a cell short at both ends, which is well under a pixel on screen.
    outline = trace(vertices, faces, [(2.15, 2.42), (2.15, 5.13), (6.35, 5.13), (6.35, 2.42)])

    solution = solve(vertices, faces, [border, outline])

    assert solution.component_count == 2
    assert min(solution.component_area) == pytest.approx(8.0 * 2.37, abs=1e-6)
