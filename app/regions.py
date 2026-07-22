from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

# Barycentric coordinates are compared against this to decide whether a point sits on an
# edge. Stroke points that came from a traced edge crossing carry an exact zero, so the
# tolerance only has to absorb float round-trips through JSON.
ON_EDGE_EPS = 1e-9
# Two crossings closer than this along an edge are the same crossing. Below it the
# sub-interval between them is too thin to locate a piece in reliably.
MERGE_EPS = 1e-7
# How far to step off an edge, into the triangle, when asking which piece owns a
# sub-interval. It has to be small: a chord can pass arbitrarily close to the edge it
# does not cross, and a probe that steps over it answers with the piece on the far side
# and links the two sides of the curve together. One such link merges inside with
# outside, so this is the difference between a region and a leak. A piece too thin to
# hold even this probe is picked up by the distance fallback instead.
PROBE_STEP = 1e-6
# A piece that owns the interval contains its midpoint on its own boundary, so it sits at
# distance ~0 from the probe; anything separated from the midpoint by a chord does not.
PROBE_TOLERANCE = 1e-4
# How far past its own end a chord is extended before the triangle is cut by it. Large
# enough to swamp the round-off that leaves an endpoint just short of the edge, small
# enough that the crossing it produces is the true one to nine digits.
OVERSHOOT = 1e-6

# Face `f`, corner `k`: edge k runs corner k -> corner k+1 and is opposite corner k+2.
# In simplex coordinates (b1, b2) the triangle is (0,0), (1,0), (0,1), which is an affine
# image of the real triangle -- so area *fractions* computed here are exact, and only the
# absolute areas need the real 3D triangle.
SIMPLEX_CORNERS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
SIMPLEX_AREA = 0.5
SIMPLEX_CENTROID = (1.0 / 3.0, 1.0 / 3.0)
# Every face is cut in the same simplex, so the triangle and the tolerance buffer used to
# reject stray pieces are built once. Rebuilding them per face -- worse, per piece -- was
# a third of the solve.
SIMPLEX_TRIANGLE = Polygon(SIMPLEX_CORNERS)
SIMPLEX_BOUNDARY = SIMPLEX_TRIANGLE.boundary
SIMPLEX_OUTSET = SIMPLEX_TRIANGLE.buffer(MERGE_EPS)


@dataclass(frozen=True)
class RegionSolution:
    """The mesh cut by the drawn curves, as regions plus the leftovers on cut faces."""

    face_component: np.ndarray
    component_count: int
    component_area: np.ndarray
    component_touches_border: np.ndarray
    cut_faces: list[dict[str, Any]]

    def to_payload(self) -> dict[str, Any]:
        return {
            "face_component": self.face_component.tolist(),
            "component_count": int(self.component_count),
            "component_area": self.component_area.tolist(),
            "component_touches_border": self.component_touches_border.tolist(),
            "cut_faces": self.cut_faces,
        }


def solve_regions(
    vertices: np.ndarray,
    faces: np.ndarray,
    neighbors: np.ndarray,
    strokes: Sequence[Sequence[dict[str, Any]]],
) -> RegionSolution:
    """Split the crop along the drawn curves and report the regions that result.

    The curves run through triangle interiors, so a face they pass through is not on one
    side or the other -- it is cut into pieces. Flood filling faces would therefore be
    wrong at exactly the places accuracy matters. Instead this builds the arrangement:
    uncut faces and the pieces of cut faces are the nodes, and two nodes are joined when
    they share a stretch of a mesh edge. A mesh edge is divided by the points where a
    curve crosses it, and both faces sharing that edge see the *same* crossing points, so
    the sub-intervals line up exactly from both sides and the join is unambiguous.

    Connected components of that graph are the regions, and the piece areas are the
    per-triangle coverage -- the same numbers at annotation time and at export time.
    """
    faces = np.asarray(faces, dtype=np.int64)
    chords = _chords_by_face(strokes, len(faces))
    pieces = {face: _split_triangle(face_chords) for face, face_chords in chords.items()}
    # A face whose chords failed to separate anything is not really cut: treating it as
    # whole keeps it a single node and avoids a needless piece lookup on every edge.
    pieces = {face: parts for face, parts in pieces.items() if len(parts) > 1}

    node_of_face, node_of_piece, node_count = _number_nodes(len(faces), pieces)
    edges = _piece_adjacency(faces, neighbors, chords, pieces, node_of_face, node_of_piece)
    labels, count = _components(node_count, edges)

    areas = _triangle_areas(vertices, faces)
    return _summarize(faces, neighbors, pieces, node_of_face, node_of_piece, labels, count, areas)


def _chords_by_face(strokes: Sequence[Sequence[dict[str, Any]]], face_count: int) -> dict[int, list[list[tuple[float, float]]]]:
    """Stroke points regrouped into the polylines each face sees inside itself.

    Consecutive points in the same face are a chord of that face. Where a stroke moves
    to the next face the tracer has already emitted the crossing point on both sides, so
    a face change is simply the end of one chord and the start of the next.
    """
    chords: dict[int, list[list[tuple[float, float]]]] = defaultdict(list)
    for stroke in strokes:
        run: list[tuple[float, float]] = []
        run_face: int | None = None
        for point in stroke:
            face = int(point["face"])
            if face < 0 or face >= face_count:
                face = -1
            bary = [float(value) for value in point["bary"]]
            if face != run_face:
                if run_face is not None and len(run) >= 2:
                    chords[run_face].append(run)
                run = []
                run_face = face if face >= 0 else None
                if run_face is None:
                    continue
            run.append((bary[1], bary[2]))
        if run_face is not None and len(run) >= 2:
            chords[run_face].append(run)
    return dict(chords)


def _split_triangle(face_chords: list[list[tuple[float, float]]]) -> list[Polygon]:
    """The simplex triangle cut by its chords, as pieces.

    Dangling chord ends -- where the annotator lifted the pointer mid-triangle -- take
    part in no ring, so `polygonize` drops them and the triangle stays whole. That is the
    right answer: a curve that stops short of the far side separates nothing.
    """
    lines = [LineString(_overshoot(chord)) for chord in face_chords if len(chord) >= 2]
    if not lines:
        return [SIMPLEX_TRIANGLE]
    try:
        network = unary_union([SIMPLEX_BOUNDARY, *lines])
        parts = [piece for piece in polygonize(network) if piece.area > 0]
    except Exception:
        return [SIMPLEX_TRIANGLE]
    if len(parts) < 2:
        return parts or [SIMPLEX_TRIANGLE]
    # polygonize works on the union, which can round a vertex off the triangle; anything
    # outside is discarded rather than allowed to distort the coverage fractions.
    parts = [piece for piece in parts if SIMPLEX_OUTSET.contains(piece.representative_point())]
    return parts or [SIMPLEX_TRIANGLE]


def _overshoot(chord: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Push both ends of a chord a hair past where they stop.

    A chord that leaves the triangle ends *on* the edge in exact arithmetic, but the
    barycentric coordinates arrive through JSON and land a few ULPs inside it. GEOS then
    sees a dangle instead of a crossing, forms no ring, and the face silently reads as
    uncut -- one such face is a hole in the barrier and the whole region leaks. Extending
    along the chord's own direction makes the crossing unambiguous; the clip against the
    triangle boundary puts the endpoint back where it belongs, to within the overshoot.

    An end that really is dangling in the interior stays dangling: it moves by 1e-6 of a
    triangle and still reaches nothing.
    """
    head = _step_out(_inward_of(chord, 0, 1), chord[0])
    tail = _step_out(_inward_of(chord, len(chord) - 1, -1), chord[-1])
    return [head, *chord, tail]


def _inward_of(chord: list[tuple[float, float]], at: int, step: int) -> tuple[float, float] | None:
    """The nearest point along the chord that is not the end point itself.

    A stroke can repeat a point -- the pointer sat still, or a sample landed exactly on
    the crossing already emitted -- and taking the immediate neighbour then gives a
    zero-length direction and no overshoot at all. That leaves one endpoint short of its
    edge, and one face that fails to split is a hole the region leaks through.
    """
    end = chord[at]
    index = at + step
    while 0 <= index < len(chord):
        if chord[index] != end:
            return chord[index]
        index += step
    return None


def _step_out(inner: tuple[float, float] | None, end: tuple[float, float]) -> tuple[float, float]:
    if inner is None:
        return end
    dx = end[0] - inner[0]
    dy = end[1] - inner[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-15:
        return end
    return (end[0] + dx / length * OVERSHOOT, end[1] + dy / length * OVERSHOOT)


def _number_nodes(
    face_count: int,
    pieces: dict[int, list[Polygon]],
) -> tuple[np.ndarray, dict[int, list[int]], int]:
    node_of_face = np.full(face_count, -1, dtype=np.int64)
    node_of_piece: dict[int, list[int]] = {}
    next_node = 0
    for face in range(face_count):
        if face in pieces:
            node_of_piece[face] = list(range(next_node, next_node + len(pieces[face])))
            next_node += len(pieces[face])
        else:
            node_of_face[face] = next_node
            next_node += 1
    return node_of_face, node_of_piece, next_node


def _piece_adjacency(
    faces: np.ndarray,
    neighbors: np.ndarray,
    chords: dict[int, list[list[tuple[float, float]]]],
    pieces: dict[int, list[Polygon]],
    node_of_face: np.ndarray,
    node_of_piece: dict[int, list[int]],
) -> list[tuple[int, int]]:
    crossings = _crossings_by_edge(faces, chords)
    face_index, corner_index, other_index = _shared_edges(neighbors)

    # Almost every edge has an uncut face on both sides and joins two whole faces. Those
    # are resolved in bulk; only edges touching a cut face need the piece lookup, and
    # there are a few hundred of those against a few hundred thousand edges.
    cut = np.zeros(len(faces), dtype=bool)
    if pieces:
        cut[np.fromiter(pieces.keys(), dtype=np.int64, count=len(pieces))] = True
    plain = ~cut[face_index] & ~cut[other_index]
    edges: list[tuple[int, int]] = list(
        zip(node_of_face[face_index[plain]].tolist(), node_of_face[other_index[plain]].tolist())
    )

    for position in np.flatnonzero(~plain):
        face = int(face_index[position])
        corner = int(corner_index[position])
        other = int(other_index[position])
        other_corner = _matching_corner(faces, other, faces[face, corner], faces[face, (corner + 1) % 3])
        if other_corner is None:
            continue
        key = _edge_key(int(faces[face, corner]), int(faces[face, (corner + 1) % 3]))
        for low, high in _intervals(crossings.get(key, ())):
            middle = (low + high) * 0.5
            span = high - low
            left = _piece_at(face, corner, faces, pieces, node_of_face, node_of_piece, middle, span)
            right = _piece_at(other, other_corner, faces, pieces, node_of_face, node_of_piece, middle, span)
            if left is not None and right is not None:
                edges.append((left, right))
    return edges


def _shared_edges(neighbors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every interior edge once, as (face, corner, face across it), taken from the lower id."""
    faces_axis, corners_axis = np.nonzero(neighbors >= 0)
    others = neighbors[faces_axis, corners_axis].astype(np.int64)
    keep = others > faces_axis
    return faces_axis[keep].astype(np.int64), corners_axis[keep].astype(np.int64), others[keep]


def _crossings_by_edge(
    faces: np.ndarray,
    chords: dict[int, list[list[tuple[float, float]]]],
) -> dict[tuple[int, int], list[float]]:
    """Where each curve meets each mesh edge, as a parameter along the edge.

    The parameter runs from the lower vertex id to the higher one, so the two faces
    sharing the edge produce the same number for the same crossing and their pieces line
    up without any tolerance-based matching.
    """
    crossings: dict[tuple[int, int], list[float]] = defaultdict(list)
    for face, face_chords in chords.items():
        for chord in face_chords:
            for point in (chord[0], chord[-1]):
                bary = (1.0 - point[0] - point[1], point[0], point[1])
                for corner in range(3):
                    if abs(bary[(corner + 2) % 3]) > ON_EDGE_EPS:
                        continue
                    start = int(faces[face, corner])
                    end = int(faces[face, (corner + 1) % 3])
                    along = bary[(corner + 1) % 3]
                    crossings[_edge_key(start, end)].append(along if start < end else 1.0 - along)
    return crossings


def _intervals(crossings: Iterable[float]) -> list[tuple[float, float]]:
    cuts = [0.0]
    for value in sorted(float(v) for v in crossings):
        if MERGE_EPS < value < 1.0 - MERGE_EPS and value - cuts[-1] > MERGE_EPS:
            cuts.append(value)
    cuts.append(1.0)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > MERGE_EPS]


def _piece_at(
    face: int,
    corner: int,
    faces: np.ndarray,
    pieces: dict[int, list[Polygon]],
    node_of_face: np.ndarray,
    node_of_piece: dict[int, list[int]],
    middle: float,
    span: float,
) -> int | None:
    if face not in pieces:
        return int(node_of_face[face])
    start = int(faces[face, corner])
    end = int(faces[face, (corner + 1) % 3])
    along = middle if start < end else 1.0 - middle
    point = _simplex_point(corner, along)
    # Step off the edge into the triangle: on the edge itself the point belongs to a
    # piece boundary, which several pieces can share, but just inside it belongs to one.
    step = min(PROBE_STEP, span * 0.25)
    probe = Point(
        point[0] + (SIMPLEX_CENTROID[0] - point[0]) * step,
        point[1] + (SIMPLEX_CENTROID[1] - point[1]) * step,
    )
    nodes = node_of_piece[face]
    inside = [index for index, piece in enumerate(pieces[face]) if piece.contains(probe)]
    if len(inside) == 1:
        return nodes[inside[0]]
    # The probe missed every piece (a sliver thinner than the step) or, with a chord
    # running along the edge, landed in more than one. Either way the piece that owns the
    # interval is the one touching its midpoint.
    distances = [piece.distance(probe) for piece in pieces[face]]
    best = int(np.argmin(distances))
    return nodes[best] if distances[best] < PROBE_TOLERANCE else None


def _simplex_point(corner: int, along: float) -> tuple[float, float]:
    start = SIMPLEX_CORNERS[corner]
    end = SIMPLEX_CORNERS[(corner + 1) % 3]
    return (start[0] + (end[0] - start[0]) * along, start[1] + (end[1] - start[1]) * along)


def _matching_corner(faces: np.ndarray, face: int, start: int, end: int) -> int | None:
    for corner in range(3):
        a = int(faces[face, corner])
        b = int(faces[face, (corner + 1) % 3])
        if {a, b} == {int(start), int(end)}:
            return corner
    return None


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _components(node_count: int, edges: list[tuple[int, int]]) -> tuple[np.ndarray, int]:
    if not edges:
        return np.arange(node_count, dtype=np.int64), node_count
    rows = np.array([edge[0] for edge in edges], dtype=np.int64)
    cols = np.array([edge[1] for edge in edges], dtype=np.int64)
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(node_count, node_count))
    count, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64), int(count)


def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    points = np.asarray(vertices, dtype=np.float64)[faces]
    return 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)


def _summarize(
    faces: np.ndarray,
    neighbors: np.ndarray,
    pieces: dict[int, list[Polygon]],
    node_of_face: np.ndarray,
    node_of_piece: dict[int, list[int]],
    labels: np.ndarray,
    count: int,
    areas: np.ndarray,
) -> RegionSolution:
    face_component = np.where(node_of_face >= 0, labels[np.maximum(node_of_face, 0)], -1).astype(np.int32)
    component_area = np.zeros(count, dtype=np.float64)
    touches_border = np.zeros(count, dtype=bool)

    whole = node_of_face >= 0
    np.add.at(component_area, face_component[whole], areas[whole])
    border_faces = np.flatnonzero(whole & (neighbors < 0).any(axis=1))
    touches_border[face_component[border_faces]] = True

    cut_faces: list[dict[str, Any]] = []
    for face, parts in pieces.items():
        nodes = node_of_piece[face]
        by_component: dict[int, float] = defaultdict(float)
        for piece, node in zip(parts, nodes):
            by_component[int(labels[node])] += piece.area / SIMPLEX_AREA
        for component, fraction in by_component.items():
            component_area[component] += areas[face] * fraction
        if (neighbors[face] < 0).any():
            for component in by_component:
                touches_border[component] = True
        cut_faces.append(
            {
                "face": int(face),
                "parts": [
                    {"component": int(component), "fraction": float(min(1.0, fraction))}
                    for component, fraction in sorted(by_component.items())
                ],
            }
        )

    return RegionSolution(
        face_component=face_component,
        component_count=count,
        component_area=component_area,
        component_touches_border=touches_border,
        cut_faces=cut_faces,
    )
