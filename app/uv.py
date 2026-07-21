from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import igl
import numpy as np
import scipy.sparse as sp
import shapely
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from shapely.geometry import Point, Polygon

from .mesh import ObjMesh, compact_submesh, count_boundary_loops
from .topology import make_disk


@dataclass(frozen=True)
class UVCrop:
    local_vertices: np.ndarray
    local_faces: np.ndarray
    original_vertex_ids: np.ndarray
    original_face_ids: np.ndarray
    uv: np.ndarray
    curvature: np.ndarray
    boundary_loop_count: int
    virtual_faces: np.ndarray
    virtual_patches: list[dict[str, Any]]
    holes_filled: int
    handles_cut: int


# A handle rim needs ~28px of radius to annotate against on a 2600px-wide UV image,
# i.e. 28/1300 of the map radius. Holes are left alone: they are large enough already.
PATCH_TARGET_RADIUS = 28.0 / 1300.0
PATCH_FALLOFF = 2.5
# Measured ceiling: raising the cap past 30 moves the hardest patches by <1px (noise),
# because a rim that small stops responding to sigma at all. See PATCH_MIN_PROGRESS.
PATCH_MAX_MAGNIFICATION = 30.0
PATCH_MAX_RADIUS_FRACTION = 0.4
PATCH_PASSES = 4
# Give up on a pass that improved the worst patch by less than this fraction: the
# degenerate rims plateau, and further passes only cost solves.
PATCH_MIN_PROGRESS = 0.02
# Achieved linear gain grows slower than the sigma gain g, so overshoot when solving for
# the g that hits the target and let the passes converge (see _solve_patch_gains).
PATCH_GAIN_EXPONENT = 0.76


def build_uv_crop(
    mesh: ObjMesh,
    original_face_ids: np.ndarray,
    patch_target_radius: float = PATCH_TARGET_RADIUS,
    patch_falloff: float = PATCH_FALLOFF,
    patch_max_magnification: float = PATCH_MAX_MAGNIFICATION,
) -> UVCrop:
    local_vertices, local_faces, local_vertex_ids = compact_submesh(mesh, original_face_ids)
    boundary_loop_count = count_boundary_loops(local_faces)
    if boundary_loop_count < 1:
        raise ValueError("Crop must have at least one open boundary loop")

    disk = make_disk(local_vertices, local_faces)

    try:
        base_curvature = _multiscale_curvature(local_vertices, local_faces.astype(np.int64))
    except Exception:
        base_curvature = np.zeros(len(local_vertices), dtype=np.float64)

    combined = np.vstack([disk.faces, disk.virtual_faces])
    boundary = igl.boundary_loop(combined.astype(np.int32)).astype(np.int64)
    if len(boundary) < 3:
        raise ValueError("Crop boundary is too small for harmonic mapping")
    boundary_uv = igl.map_vertices_to_circle(disk.vertices, boundary.astype(np.int32))
    uv, baseline_uv, gains = _solve_patch_gains(
        disk,
        combined.astype(np.int64),
        boundary,
        boundary_uv,
        patch_target_radius,
        patch_falloff,
        patch_max_magnification,
    )

    if os.environ.get("TEETH3_UV_DEBUG") and disk.virtual_patches:
        _print_patch_report(disk, baseline_uv, uv, gains, patch_target_radius, patch_falloff)

    source = disk.vertex_source
    real_mask = source >= 0
    curvature = np.zeros(len(disk.vertices), dtype=np.float64)
    curvature[real_mask] = np.asarray(base_curvature, dtype=np.float64)[source[real_mask]]
    expanded_vertex_ids = np.full(len(disk.vertices), -1, dtype=np.int64)
    expanded_vertex_ids[real_mask] = local_vertex_ids[source[real_mask]]

    return UVCrop(
        local_vertices=disk.vertices,
        local_faces=disk.faces.astype(np.int32),
        original_vertex_ids=expanded_vertex_ids,
        original_face_ids=original_face_ids.astype(np.int32),
        uv=np.asarray(uv, dtype=np.float64),
        curvature=curvature,
        boundary_loop_count=boundary_loop_count,
        virtual_faces=disk.virtual_faces.astype(np.int32),
        virtual_patches=disk.virtual_patches,
        holes_filled=disk.holes_filled,
        handles_cut=disk.handles_cut,
    )


def _patch_fans(virtual_faces: np.ndarray, patches: list[dict[str, Any]]) -> list[np.ndarray]:
    """Indices into virtual_faces of the fill fan belonging to each patch."""
    return [np.where((virtual_faces == int(patch["centroid"])).any(axis=1))[0] for patch in patches]


def _patch_uv_radii(uv: np.ndarray, virtual_faces: np.ndarray, fans: list[np.ndarray]) -> np.ndarray:
    """Radius of an area-equivalent disk per patch, as a fraction of the UV map radius.

    The boundary is mapped to the unit circle, so the map radius is 1 and this is directly
    comparable to a target expressed in pixels / (image width / 2).
    """
    areas = _triangle_areas(uv, virtual_faces)
    return np.asarray([np.sqrt(areas[fan].sum() / np.pi) for fan in fans], dtype=np.float64)


def _solve_patch_gains(
    disk,
    faces: np.ndarray,
    boundary: np.ndarray,
    boundary_uv: np.ndarray,
    target_radius: float,
    falloff: float,
    max_magnification: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Magnify each handle patch just enough to reach `target_radius`, and no more.

    A patch's UV size cannot be predicted from its 3D size -- the same rim lands at wildly
    different scales depending on the crop -- so the target is chased by measurement: solve,
    measure, correct the per-patch gain, repeat. Patches already at or above target keep
    gain 1 and are left untouched, which is what stops the roomy ones from ballooning.
    """
    patches = disk.virtual_patches
    baseline = _weighted_harmonic(disk.vertices, faces, boundary, boundary_uv, None)
    if not patches or target_radius <= 0.0:
        return baseline, baseline, np.ones(len(patches))

    virtual = disk.virtual_faces.astype(np.int64)
    fans = _patch_fans(virtual, patches)
    # Holes are already large enough to annotate on; only handle cuts get magnified.
    eligible = np.asarray([patch["kind"] == "handle" for patch in patches])
    distances = _patch_distance_fields(disk.vertices, faces, patches)

    centre = disk.vertices.mean(axis=0)
    max_radius = PATCH_MAX_RADIUS_FRACTION * float(np.linalg.norm(disk.vertices - centre, axis=1).max())

    uv = baseline
    gains = np.ones(len(patches))
    best_uv, best_gains, best_error = baseline, gains, np.inf
    previous_radii: np.ndarray | None = None
    for _ in range(PATCH_PASSES):
        radii = _patch_uv_radii(uv, virtual, fans)
        shortfall = np.where(radii > 0.0, target_radius / np.maximum(radii, 1e-12), 1.0)
        # Only ever grow a patch: overshooting one is harmless, shrinking one is not.
        needed = np.where(eligible, np.maximum(shortfall, 1.0) ** (1.0 / PATCH_GAIN_EXPONENT), 1.0)

        # Patches compete for the same UV budget, so the passes can oscillate rather than
        # converge; keep the assignment that left the fewest patches short of target.
        error = float(np.sum(np.maximum(target_radius - radii[eligible], 0.0) ** 2)) if eligible.any() else 0.0
        if error < best_error:
            best_uv, best_gains, best_error = uv, gains, error
        if np.all(needed <= 1.01):
            break

        # Stop once no patch that is still short of target is responding any more. Keyed
        # on the best improvement, not the worst patch: a degenerate rim plateaus early
        # and would otherwise cut the passes short for its healthier neighbours.
        short = eligible & (radii < target_radius)
        if previous_radii is not None and short.any():
            progress = (radii[short] - previous_radii[short]) / np.maximum(previous_radii[short], 1e-12)
            if progress.max() < PATCH_MIN_PROGRESS:
                break
        previous_radii = radii

        gains = np.clip(gains * needed, 1.0, max_magnification)
        stiffness = _patch_stiffness(faces, distances, gains, falloff, max_radius)
        uv = _weighted_harmonic(disk.vertices, faces, boundary, boundary_uv, stiffness)

    radii = _patch_uv_radii(uv, virtual, fans)
    error = float(np.sum(np.maximum(target_radius - radii[eligible], 0.0) ** 2)) if eligible.any() else 0.0
    if error < best_error:
        best_uv, best_gains = uv, gains
    return best_uv, baseline, best_gains


def _triangle_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    u, v = b - a, c - a
    if points.shape[1] == 2:
        return 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    return 0.5 * np.linalg.norm(np.cross(u, v), axis=1)


DEBUG_IMAGE_SIZE = 2600.0


def _print_patch_report(disk, baseline_uv, final_uv, gains, target_radius, falloff) -> None:
    """Per-patch UV real estate, before and after magnification (TEETH3_UV_DEBUG=1).

    Sizes are reported as pixel radii on a DEBUG_IMAGE_SIZE-wide render of the UV map,
    since that is the unit the target is specified in.
    """
    virtual = disk.virtual_faces.astype(np.int64)
    patches = disk.virtual_patches
    fans = _patch_fans(virtual, patches)
    scale = DEBUG_IMAGE_SIZE / 2.0

    base_radii = _patch_uv_radii(baseline_uv, virtual, fans) * scale
    final_radii = _patch_uv_radii(final_uv, virtual, fans) * scale
    mesh_areas = _triangle_areas(disk.vertices, virtual)
    target_px = target_radius * scale

    print(
        f"[uv] patch report  target={target_px:.0f}px radius on {DEBUG_IMAGE_SIZE:.0f}px"
        f"  falloff={falloff}  patches={len(patches)}"
    )
    print(f"[uv] {'kind':>7} {'rim':>5} {'3d area':>9} {'radius px':>20} {'gain':>7} {'sigma g':>8} {'hit':>4}")
    for i, patch in enumerate(patches):
        gain = final_radii[i] / base_radii[i] if base_radii[i] > 0 else 0.0
        wanted = patch["kind"] == "handle"
        hit = "-" if not wanted else ("ok" if final_radii[i] >= 0.95 * target_px else "LOW")
        print(
            f"[uv] {patch['kind']:>7} {len(patch['rim']):>5} {mesh_areas[fans[i]].sum():>8.3f}m"
            f" {base_radii[i]:>8.1f} ->{final_radii[i]:>8.1f} {gain:>6.2f}x {gains[i]:>8.1f} {hit:>4}"
        )


def _patch_distance_fields(
    vertices: np.ndarray,
    faces: np.ndarray,
    patches: list[dict[str, Any]],
) -> list[tuple[np.ndarray, float]]:
    """Per patch: geodesic distance from its rim, and the rim's own radius.

    Computed once and reused across passes -- only the gains change between solves.
    """
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    count = len(vertices)
    graph = sp.coo_matrix((lengths, (edges[:, 0], edges[:, 1])), shape=(count, count)).tocsr()

    fields = []
    for patch in patches:
        rim = np.asarray([int(v) for v in patch["rim"]], dtype=np.int64)
        if not len(rim):
            fields.append((np.full(count, np.inf), 0.0))
            continue
        radius = float(np.linalg.norm(vertices[rim] - vertices[rim].mean(axis=0), axis=1).max())
        fields.append((dijkstra(graph, directed=False, indices=rim, min_only=True), radius))
    return fields


def _patch_stiffness(
    faces: np.ndarray,
    distances: list[tuple[np.ndarray, float]],
    gains: np.ndarray,
    falloff: float,
    max_radius: float = np.inf,
) -> np.ndarray | None:
    """Per-face conformal factor giving each patch its own magnification.

    Dirichlet energy weighted by sigma means low sigma = soft = stretches out in UV, so
    each patch's neighbourhood gets sigma = 1 / gain**2 with a smoothstep ramp back to 1
    over `falloff` rim radii. Overlapping neighbourhoods take the minimum, so the more
    aggressive patch wins where two are close. Returns None if nothing needs magnifying.
    """
    if falloff <= 0.0 or not len(gains) or np.all(gains <= 1.0):
        return None

    sigma = None
    for (distance, rim_radius), gain in zip(distances, gains):
        if gain <= 1.0 or rim_radius <= 0.0:
            continue
        # The influence radius has to scale with the gain: a patch can at most take over
        # the soft region around it, so a fixed radius caps the gain at roughly `falloff`
        # no matter how small sigma gets. Measured: gain saturated at 2.5x with falloff
        # 2.5 even at sigma g=80, and rose to ~13x once the radius grew with it.
        # Capped, though: a radius spanning the whole crop makes sigma nearly uniform,
        # which has no effect at all and swamps the other patches' fields.
        radius = min(falloff * rim_radius * gain, max_radius)
        t = np.clip(np.nan_to_num(distance, nan=radius, posinf=radius) / radius, 0.0, 1.0)
        ramp = t * t * (3.0 - 2.0 * t)
        floor = 1.0 / (gain * gain)
        patch_sigma = floor + (1.0 - floor) * ramp
        sigma = patch_sigma if sigma is None else np.minimum(sigma, patch_sigma)

    return None if sigma is None else sigma[faces].mean(axis=1)


def _weighted_harmonic(
    vertices: np.ndarray,
    faces: np.ndarray,
    boundary: np.ndarray,
    boundary_uv: np.ndarray,
    stiffness: np.ndarray | None,
) -> np.ndarray:
    """Harmonic map to the disk, optionally with a per-face conformal factor.

    Scaling positive cotan weights keeps Tutte's injectivity guarantee intact (convex
    boundary, positive weights), so magnification introduces no new triangle flips.
    """
    if stiffness is None:
        return igl.harmonic(vertices, faces, boundary, boundary_uv, 1)

    cotangents = igl.cotmatrix_entries(vertices, faces) * stiffness[:, None]
    i = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    w = 0.5 * np.concatenate([cotangents[:, 0], cotangents[:, 1], cotangents[:, 2]])
    count = len(vertices)
    laplacian = sp.coo_matrix(
        (
            np.concatenate([w, w, -w, -w]),
            (np.concatenate([i, j, i, j]), np.concatenate([j, i, i, j])),
        ),
        shape=(count, count),
    ).tocsr()

    interior = np.setdiff1d(np.arange(count), boundary)
    if not len(interior):
        uv = np.zeros((count, 2), dtype=np.float64)
        uv[boundary] = boundary_uv
        return uv

    rhs = -laplacian[interior][:, boundary] @ np.asarray(boundary_uv, dtype=np.float64)
    solution = spsolve(laplacian[interior][:, interior].tocsc(), rhs)
    uv = np.zeros((count, 2), dtype=np.float64)
    uv[boundary] = boundary_uv
    uv[interior] = np.asarray(solution, dtype=np.float64).reshape(len(interior), 2)
    return uv


# Curvature is a second derivative, so it only responds where the surface actually
# bends. That makes it excellent at a tight tooth-to-tooth contact or the gingival
# margin, but it goes to zero in the middle of a gap that is wide enough to have a
# flat floor -- exactly the case the annotator gets no help with. The two maps below
# attack that from different directions.

CURVATURE_SCALES_MM = (0.15, 0.45, 1.0)
GAP_SIGMA_MM = 1.5


def _multiscale_curvature(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Signed mean curvature combined across several smoothing scales.

    Mean curvature from the cotangent Laplacian matches 0.5 * (k1 + k2) from quadric
    fitting closely at a fraction of the cost. It is then diffused implicitly at a few
    scales (t = r^2, r in mm): the fine scale keeps fissures and a tight contact point
    crisp, the coarse scales let the walls of a wider gap bleed into its floor so the
    centre still reads as concave. Each scale is normalized against its own robust
    range before combining, since the response of the operator shrinks as it is
    diffused; the scale with the strongest signed response wins each vertex.

    Returns values already normalized to [-1, 1] (negative = concave).
    """
    laplacian = igl.cotmatrix(vertices, faces)
    mass = igl.massmatrix(vertices, faces, igl.MASSMATRIX_TYPE_VORONOI)
    mass_diagonal = np.maximum(mass.diagonal(), 1e-16)
    curvature_normal = -0.5 * (laplacian @ vertices) / mass_diagonal[:, None]
    normals = igl.per_vertex_normals(vertices, faces)
    curvature = np.einsum("ij,ij->i", curvature_normal, normals)

    combined = np.zeros(len(vertices), dtype=np.float64)
    for radius in CURVATURE_SCALES_MM:
        diffused = spsolve((mass - (radius * radius) * laplacian).tocsc(), mass @ curvature)
        diffused = _robust_normalize(np.nan_to_num(np.asarray(diffused, dtype=np.float64)))
        stronger = np.abs(diffused) > np.abs(combined)
        combined[stronger] = diffused[stronger]
    return np.clip(combined, -1.0, 1.0)


def _robust_normalize(values: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    scale = float(np.percentile(np.abs(values), percentile))
    return values / max(scale, 1e-9)


def texture_uvs_for_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> list[list[list[float | None]]]:
    ids = np.asarray(original_face_ids, dtype=np.int64)
    tex_ids = mesh.face_texcoords[ids]
    valid = (tex_ids >= 0) & (tex_ids < len(mesh.texcoords))
    uvs = np.zeros((len(ids), 3, 2), dtype=np.float64)
    if mesh.texcoords.size:
        uvs[valid] = mesh.texcoords[tex_ids[valid]]
    result = uvs.tolist()
    for i, j in np.argwhere(~valid):
        result[i][j] = [None, None]
    return result


def face_materials_for_crop(mesh: ObjMesh, original_face_ids: np.ndarray) -> list[str | None]:
    return [mesh.face_materials[int(face_id)] for face_id in original_face_ids]


def project_polygon_to_surface(crop: dict[str, Any], polygon_uv: list[list[float]]) -> tuple[list[dict[str, Any]], list[int]]:
    uv = np.asarray(crop["uv"], dtype=np.float64)
    vertices = np.asarray(crop["local_vertices"], dtype=np.float64)
    faces = np.asarray(crop["local_faces"], dtype=np.int32)
    original_face_ids = np.asarray(crop["original_face_ids"], dtype=np.int32)
    polygon = np.asarray(polygon_uv, dtype=np.float64)
    if len(polygon) < 3:
        return [], []

    patches = crop.get("virtual_patches") or []
    anchor_loops = _merge_polygon_with_patches(polygon, uv, vertices, patches)
    exact_boundary = _resolve_anchor_loops(anchor_loops, polygon, vertices, faces, uv, original_face_ids)
    surface_labels = polygon_surface_labels(polygon, uv, faces, original_face_ids, threshold=0.5)
    return exact_boundary, surface_labels


def _merge_polygon_with_patches(
    polygon: np.ndarray,
    uv: np.ndarray,
    vertices: np.ndarray,
    patches: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Split the drawn UV polygon against virtual patches (filled tunnel openings and cut rims).

    Where the polygon crosses a virtual patch, the crossing sub-path is replaced by the
    shorter arc along the patch rim (real mesh geometry). A patch fully enclosed by the
    polygon contributes its whole rim as an extra closed boundary loop.
    """
    plain = [[{"kind": "polygon", "index": i} for i in range(len(polygon))]]
    if not patches:
        return plain

    patch_regions = []
    for patch in patches:
        rim = [int(v) for v in patch["rim"]]
        region = Polygon(uv[rim])
        if not region.is_valid:
            region = region.buffer(0)
        patch_regions.append((rim, region))

    count = len(polygon)
    vertex_patch = [None] * count
    for i in range(count):
        for k, (_rim, region) in enumerate(patch_regions):
            if not region.is_empty and region.covers(_shapely_point(polygon[i])):
                vertex_patch[i] = k
                break

    # Crossing events between polygon edges and rim segments, ordered around the polygon.
    events: list[tuple[int, float, int, int, float]] = []  # (edge, t_edge, patch, rim_seg, t_rim)
    for i in range(count):
        a, b = polygon[i], polygon[(i + 1) % count]
        for k, (rim, _region) in enumerate(patch_regions):
            for j in range(len(rim)):
                hit = _segment_intersection(a, b, uv[rim[j]], uv[rim[(j + 1) % len(rim)]])
                if hit is not None:
                    events.append((i, hit[0], k, j, hit[1]))
    events.sort(key=lambda item: (item[0], item[1]))

    crossed_patches = {event[2] for event in events}
    start = next((i for i in range(count) if vertex_patch[i] is None), None)
    if start is None:
        return plain if not events else plain  # degenerate: polygon lives inside patches

    sequence: list[tuple[str, Any]] = []
    for offset in range(count):
        i = (start + offset) % count
        sequence.append(("vertex", i))
        sequence.extend(("cross", event) for event in events if event[0] == i)

    main: list[dict[str, Any]] = []
    current_patch: int | None = None
    entry: tuple[int, int, float] | None = None
    for kind, item in sequence:
        if kind == "vertex":
            if current_patch is None and vertex_patch[item] is None:
                main.append({"kind": "polygon", "index": item})
            continue
        _edge, _t, patch_index, rim_segment, rim_t = item
        if current_patch is None:
            current_patch = patch_index
            entry = (patch_index, rim_segment, rim_t)
        elif current_patch == patch_index and entry is not None:
            rim = patch_regions[patch_index][0]
            main.extend(_rim_arc_anchors(rim, vertices, entry[1], entry[2], rim_segment, rim_t))
            current_patch = None
            entry = None
    if current_patch is not None:
        return plain  # unbalanced crossings: fall back to the raw polygon

    loops = [main]
    drawn = Polygon(polygon)
    if not drawn.is_valid:
        drawn = drawn.buffer(0)
    for k, (rim, _region) in enumerate(patch_regions):
        if k in crossed_patches or drawn.is_empty:
            continue
        if all(drawn.covers(_shapely_point(uv[v])) for v in rim):
            loops.append([{"kind": "rim_vertex", "vertex": int(v)} for v in rim])
    return loops


def _rim_arc_anchors(
    rim: list[int],
    vertices: np.ndarray,
    segment_in: int,
    t_in: float,
    segment_out: int,
    t_out: float,
) -> list[dict[str, Any]]:
    """Anchors along the shorter 3D arc of the rim between two crossing points."""
    size = len(rim)

    def edge_anchor(segment: int, t: float) -> dict[str, Any]:
        return {"kind": "rim_edge", "a": rim[segment], "b": rim[(segment + 1) % size], "t": float(t)}

    def arc(vertices_between: list[int]) -> list[dict[str, Any]]:
        anchors = [edge_anchor(segment_in, t_in)]
        anchors.extend({"kind": "rim_vertex", "vertex": v} for v in vertices_between)
        anchors.append(edge_anchor(segment_out, t_out))
        return anchors

    forward = []
    j = (segment_in + 1) % size
    while True:
        forward.append(rim[j])
        if j == segment_out:
            break
        j = (j + 1) % size
    if segment_out == segment_in:
        forward = [] if t_out >= t_in else forward

    backward = []
    j = segment_in
    while True:
        backward.append(rim[j])
        if j == (segment_out + 1) % size:
            break
        j = (j - 1) % size
    if segment_out == segment_in:
        backward = [] if t_out < t_in else backward

    def arc_length(between: list[int]) -> float:
        points = [_rim_point(vertices, rim, segment_in, t_in)]
        points.extend(vertices[v] for v in between)
        points.append(_rim_point(vertices, rim, segment_out, t_out))
        return float(sum(np.linalg.norm(points[i + 1] - points[i]) for i in range(len(points) - 1)))

    return arc(forward) if arc_length(forward) <= arc_length(backward) else arc(backward)


def _rim_point(vertices: np.ndarray, rim: list[int], segment: int, t: float) -> np.ndarray:
    a = vertices[rim[segment]]
    b = vertices[rim[(segment + 1) % len(rim)]]
    return a + (b - a) * t


def _segment_intersection(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[float, float] | None:
    r = b - a
    s = d - c
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-14:
        return None
    qp = c - a
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return (float(np.clip(t, 0.0, 1.0)), float(np.clip(u, 0.0, 1.0)))
    return None


def _shapely_point(uv_point: np.ndarray) -> Point:
    return Point(float(uv_point[0]), float(uv_point[1]))


def _resolve_anchor_loops(
    anchor_loops: list[list[dict[str, Any]]],
    polygon: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    original_face_ids: np.ndarray,
) -> list[dict[str, Any]]:
    vertex_face: dict[int, tuple[int, int]] = {}
    edge_face: dict[tuple[int, int], tuple[int, int, int]] = {}
    for local_face, tri in enumerate(faces):
        for corner in range(3):
            a, b = int(tri[corner]), int(tri[(corner + 1) % 3])
            vertex_face.setdefault(a, (local_face, corner))
            key = (a, b) if a < b else (b, a)
            edge_face.setdefault(key, (local_face, corner, (corner + 1) % 3))

    polygon_indices = [anchor["index"] for loop in anchor_loops for anchor in loop if anchor["kind"] == "polygon"]
    projected: dict[int, dict[str, Any]] = {}
    if polygon_indices:
        points = uv_points_to_surface(polygon[polygon_indices], vertices, faces, uv, original_face_ids)
        projected = dict(zip(polygon_indices, points))

    result: list[dict[str, Any]] = []
    for loop_id, loop in enumerate(anchor_loops):
        for anchor in loop:
            if anchor["kind"] == "polygon":
                point = dict(projected[anchor["index"]])
                point["polygon_index"] = anchor["index"]
            elif anchor["kind"] == "rim_vertex":
                point = _vertex_boundary_point(anchor["vertex"], vertex_face, faces, vertices, original_face_ids)
            else:
                point = _edge_boundary_point(anchor, edge_face, faces, vertices, original_face_ids)
            point["loop"] = loop_id
            point.setdefault("polygon_index", None)
            result.append(point)
    return result


def _vertex_boundary_point(
    vertex: int,
    vertex_face: dict[int, tuple[int, int]],
    faces: np.ndarray,
    vertices: np.ndarray,
    original_face_ids: np.ndarray,
) -> dict[str, Any]:
    entry = vertex_face.get(int(vertex))
    if entry is None:
        return {"face_id": -1, "barycentric": [None, None, None], "xyz": [None, None, None]}
    local_face, corner = entry
    barycentric = [0.0, 0.0, 0.0]
    barycentric[corner] = 1.0
    return {
        "face_id": int(original_face_ids[local_face]),
        "barycentric": barycentric,
        "xyz": [float(x) for x in vertices[int(vertex)]],
    }


def _edge_boundary_point(
    anchor: dict[str, Any],
    edge_face: dict[tuple[int, int], tuple[int, int, int]],
    faces: np.ndarray,
    vertices: np.ndarray,
    original_face_ids: np.ndarray,
) -> dict[str, Any]:
    a, b, t = int(anchor["a"]), int(anchor["b"]), float(anchor["t"])
    key = (a, b) if a < b else (b, a)
    entry = edge_face.get(key)
    if entry is None:
        return {"face_id": -1, "barycentric": [None, None, None], "xyz": [None, None, None]}
    local_face, corner_first, corner_second = entry
    tri = faces[local_face]
    weights = {int(tri[corner_first]): 0.0, int(tri[corner_second]): 0.0}
    weights[a] = weights.get(a, 0.0) + (1.0 - t)
    weights[b] = weights.get(b, 0.0) + t
    barycentric = [float(weights.get(int(tri[i]), 0.0)) for i in range(3)]
    xyz = vertices[a] * (1.0 - t) + vertices[b] * t
    return {
        "face_id": int(original_face_ids[local_face]),
        "barycentric": barycentric,
        "xyz": [float(x) for x in xyz],
    }


def uv_points_to_surface(
    query_uv: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    original_face_ids: np.ndarray,
    eps: float = 1e-8,
) -> list[dict[str, Any]]:
    p0 = uv[faces[:, 0]]
    p1 = uv[faces[:, 1]]
    p2 = uv[faces[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    d00 = np.einsum("ij,ij->i", e1, e1)
    d01 = np.einsum("ij,ij->i", e1, e2)
    d11 = np.einsum("ij,ij->i", e2, e2)
    denom = d00 * d11 - d01 * d01

    points: list[dict[str, Any]] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for q in query_uv:
            vq = q - p0
            d20 = np.einsum("ij,ij->i", vq, e1)
            d21 = np.einsum("ij,ij->i", vq, e2)
            b1 = (d11 * d20 - d01 * d21) / denom
            b2 = (d00 * d21 - d01 * d20) / denom
            b0 = 1.0 - b1 - b2
            candidates = np.where((b0 >= -eps) & (b1 >= -eps) & (b2 >= -eps))[0]
            if not len(candidates):
                points.append({"face_id": -1, "barycentric": [None, None, None], "xyz": [None, None, None]})
                continue
            local_face = int(candidates[0])
            bary = np.asarray([b0[local_face], b1[local_face], b2[local_face]], dtype=np.float64)
            xyz = (
                bary[0] * vertices[faces[local_face, 0]]
                + bary[1] * vertices[faces[local_face, 1]]
                + bary[2] * vertices[faces[local_face, 2]]
            )
            points.append(
                {
                    "face_id": int(original_face_ids[local_face]),
                    "barycentric": [float(x) for x in bary],
                    "xyz": [float(x) for x in xyz],
                }
            )
    return points


def polygon_surface_labels(
    polygon_uv: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    original_face_ids: np.ndarray,
    threshold: float,
) -> list[int]:
    poly = Polygon(polygon_uv)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return []

    triangles = shapely.polygons(uv[faces])
    tree = shapely.STRtree(triangles)
    candidate_ids = np.sort(tree.query(poly))
    if not len(candidate_ids):
        return []
    candidates = triangles[candidate_ids]
    areas = shapely.area(candidates)
    overlap = shapely.area(shapely.intersection(candidates, poly))
    keep = (areas > 1e-14) & (overlap >= threshold * areas)
    return [int(x) for x in original_face_ids[candidate_ids[keep]]]


def reusable_boundaries(annotation: dict[str, Any], crop: UVCrop) -> list[dict[str, Any]]:
    local_by_original = {int(face): i for i, face in enumerate(crop.original_face_ids)}
    result: list[dict[str, Any]] = []
    for instance in annotation.get("instances", []):
        runs: list[dict[str, Any]] = []
        current: list[list[float]] = []
        current_indices: list[int] = []
        current_start: int | None = None
        boundary = instance.get("exact_boundary", [])

        def flush_run(end_index: int) -> None:
            nonlocal current, current_indices, current_start
            if len(current) >= 2 and current_start is not None:
                runs.append({"start": current_start, "end": end_index, "samples": current, "source_indices": current_indices})
            current = []
            current_indices = []
            current_start = None

        previous_loop: int | None = None
        for index, point in enumerate(boundary):
            face_id = point.get("face_id")
            bary = point.get("barycentric")
            point_loop = point.get("loop", 0) or 0
            if previous_loop is not None and point_loop != previous_loop:
                flush_run(index - 1)
            previous_loop = point_loop
            if face_id not in local_by_original or not bary or any(v is None for v in bary):
                flush_run(index - 1)
                continue
            local_face = local_by_original[int(face_id)]
            tri = crop.local_faces[local_face]
            uv_point = (
                float(bary[0]) * crop.uv[tri[0]]
                + float(bary[1]) * crop.uv[tri[1]]
                + float(bary[2]) * crop.uv[tri[2]]
            )
            if current_start is None:
                current_start = index
            current.append([float(uv_point[0]), float(uv_point[1])])
            current_indices.append(index)
        flush_run(len(boundary) - 1)

        same_loop_ends = bool(boundary) and (boundary[0].get("loop", 0) or 0) == (boundary[-1].get("loop", 0) or 0)
        if same_loop_ends and len(runs) > 1 and runs[0]["start"] == 0 and runs[-1]["end"] == len(boundary) - 1:
            merged = {
                "start": runs[-1]["start"],
                "end": runs[0]["end"],
                "samples": runs[-1]["samples"] + runs[0]["samples"],
                "source_indices": runs[-1]["source_indices"] + runs[0]["source_indices"],
            }
            runs = [merged] + runs[1:-1]

        for run_index, run in enumerate(runs):
            result.append(
                {
                    "instance_id": instance.get("id"),
                    "reference_id": f"{instance.get('id')}:{run_index}:{run['start']}",
                    "source_start_index": run["start"],
                    "source_indices": run["source_indices"],
                    "samples": run["samples"],
                }
            )
    return result
