from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass

import igl
import numpy as np


@dataclass(frozen=True)
class DiskTopology:
    """A crop repaired to disk topology.

    vertices: expanded vertex array (input vertices, cut duplicates, virtual centroids).
    faces: the real input faces, reindexed into the expanded vertices (same order as input).
    virtual_faces: fill triangles that close holes and cut rims (not part of the real surface).
    vertex_source: for each expanded vertex the index of its source vertex in the input
        submesh, or -1 for virtual centroid vertices.
    virtual_patches: one entry per filled region: {"rim": ordered expanded vertex ids,
        "centroid": expanded vertex id, "kind": "hole" | "handle"}.
    """

    vertices: np.ndarray
    faces: np.ndarray
    virtual_faces: np.ndarray
    vertex_source: np.ndarray
    virtual_patches: list[dict]
    holes_filled: int
    handles_cut: int


def ordered_boundary_loops(faces: np.ndarray) -> list[list[int]]:
    faces = np.asarray(faces, dtype=np.int64)
    if not len(faces):
        return []
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    base = int(faces.max()) + 1
    codes = np.unique(directed[:, 0] * base + directed[:, 1])
    reverse_codes = (codes % base) * base + codes // base
    boundary_codes = codes[~np.isin(reverse_codes, codes)]
    successor: dict[int, list[int]] = defaultdict(list)
    for a, b in zip((boundary_codes // base).tolist(), (boundary_codes % base).tolist()):
        successor[a].append(b)

    loops: list[list[int]] = []
    visited: set[tuple[int, int]] = set()
    for start_a in sorted(successor):
        for start_b in successor[start_a]:
            if (start_a, start_b) in visited:
                continue
            loop = [start_a]
            a, b = start_a, start_b
            while (a, b) not in visited:
                visited.add((a, b))
                loop.append(b)
                candidates = [c for c in successor.get(b, []) if (b, c) not in visited]
                if not candidates:
                    break
                a, b = b, candidates[0]
            if loop[0] == loop[-1]:
                loop.pop()
            loops.append(loop)
    return loops


def _edge_codes(faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges.sort(axis=1)
    return edges[:, 0] * (int(faces.max()) + 1) + edges[:, 1]


def surface_genus(faces: np.ndarray, boundary_loop_count: int) -> int:
    if not len(faces):
        return 0
    vertex_count = len(np.unique(np.asarray(faces).reshape(-1)))
    edge_count = len(np.unique(_edge_codes(faces)))
    chi = vertex_count - edge_count + len(faces)
    return max(0, (2 - boundary_loop_count - chi) // 2)


def _loop_length(vertices: np.ndarray, loop: list[int]) -> float:
    pts = vertices[loop]
    return float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())


def _fill_loop(vertices: list[np.ndarray], loop: list[int]) -> tuple[int, list[list[int]]]:
    centroid = np.mean([vertices[v] for v in loop], axis=0)
    vertices.append(centroid)
    centroid_id = len(vertices) - 1
    # Boundary loops are traversed along the directed boundary edges (a, b); the fill
    # triangles (b, a, c) keep the surface orientation consistent.
    fill = [[loop[(i + 1) % len(loop)], loop[i], centroid_id] for i in range(len(loop))]
    return centroid_id, fill


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _build_edge_faces(faces: np.ndarray) -> dict[tuple[int, int], list[int]]:
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_id, tri in enumerate(faces):
        for i in range(3):
            edge_faces[_edge_key(int(tri[i]), int(tri[(i + 1) % 3]))].append(face_id)
    return edge_faces


def _cycle_separates(all_faces: np.ndarray, edge_faces: dict[tuple[int, int], list[int]], cycle_edges: set[tuple[int, int]]) -> bool:
    """True if cutting along the cycle disconnects the surface.

    Flood-fills faces from both sides of a cycle edge in alternation, never crossing
    cycle edges. If the floods meet, the cycle is non-separating. As soon as either
    side exhausts without meeting the other, its whole component is explored and the
    cycle separates — so contractible cycles cost only their small disk side.
    """
    start_edge = next((edge for edge in cycle_edges if len(edge_faces.get(edge, [])) == 2), None)
    if start_edge is None:
        return True  # cycle runs along the boundary; cutting it does nothing useful
    face_a, face_b = edge_faces[start_edge][:2]

    label = {face_a: 0, face_b: 1}
    stacks: tuple[list[int], list[int]] = ([face_a], [face_b])
    side = 0
    while True:
        if not stacks[side]:
            return True  # this side's component is fully explored and never met the other
        face = stacks[side].pop()
        tri = all_faces[face]
        for i in range(3):
            edge = _edge_key(int(tri[i]), int(tri[(i + 1) % 3]))
            if edge in cycle_edges:
                continue
            for other in edge_faces[edge]:
                other_label = label.get(other)
                if other_label is None:
                    label[other] = side
                    stacks[side].append(other)
                elif other_label != side:
                    return False  # floods met: cutting keeps the surface connected
        side = 1 - side


def _fundamental_cycles(
    adjacency: dict[int, list[tuple[int, float]]],
    all_faces: np.ndarray,
    edge_faces: dict[tuple[int, int], list[int]],
) -> list[list[int]]:
    """Tree-cotree decomposition: simple fundamental cycles through the leftover edges.

    The primal spanning forest only uses the allowed graph (real edges avoiding forbidden
    vertices); cycles are trimmed at the lowest common ancestor so they are always simple.
    """
    parent: dict[int, int | None] = {}
    depth: dict[int, int] = {}
    tree_edges: set[tuple[int, int]] = set()
    for root in adjacency:
        if root in parent:
            continue
        parent[root] = None
        depth[root] = 0
        stack = [root]
        while stack:
            node = stack.pop()
            for neighbor, _w in adjacency[node]:
                if neighbor in parent:
                    continue
                parent[neighbor] = node
                depth[neighbor] = depth[node] + 1
                tree_edges.add(_edge_key(node, neighbor))
                stack.append(neighbor)

    allowed_edges = {
        _edge_key(a, b)
        for a, items in adjacency.items()
        for b, _w in items
    }

    # Dual spanning forest over faces (Kruskal), crossing only edges not in the primal
    # tree. Non-allowed edges (boundary collar, virtual fans) are crossed first so the
    # leftover cycles land on allowed interior edges.
    face_parent = list(range(len(all_faces)))

    def find(x: int) -> int:
        while face_parent[x] != x:
            face_parent[x] = face_parent[face_parent[x]]
            x = face_parent[x]
        return x

    crossed: set[tuple[int, int]] = set()

    def try_cross(edge: tuple[int, int]) -> None:
        items = edge_faces[edge]
        if len(items) < 2:
            return
        root_a, root_b = find(items[0]), find(items[1])
        if root_a != root_b:
            face_parent[root_b] = root_a
            crossed.add(edge)

    non_tree = [edge for edge in edge_faces if edge not in tree_edges]
    for edge in non_tree:
        if edge not in allowed_edges:
            try_cross(edge)
    for edge in non_tree:
        if edge in allowed_edges:
            try_cross(edge)

    cycles: list[list[int]] = []
    for edge in allowed_edges:
        if edge in tree_edges or edge in crossed:
            continue
        a, b = edge
        if depth.get(a) is None or depth.get(b) is None:
            continue
        path_a, path_b = [a], [b]
        while depth[path_a[-1]] > depth[path_b[-1]]:
            path_a.append(parent[path_a[-1]])  # type: ignore[arg-type]
        while depth[path_b[-1]] > depth[path_a[-1]]:
            path_b.append(parent[path_b[-1]])  # type: ignore[arg-type]
        while path_a[-1] != path_b[-1]:
            if parent[path_a[-1]] is None or parent[path_b[-1]] is None:
                break
            path_a.append(parent[path_a[-1]])  # type: ignore[arg-type]
            path_b.append(parent[path_b[-1]])  # type: ignore[arg-type]
        if path_a[-1] != path_b[-1]:
            continue  # different components: not a cycle
        cycle = path_a[:-1] + path_b[::-1]
        if len(set(cycle)) == len(cycle) and len(cycle) >= 3:
            cycles.append(cycle)
    return cycles


def _boundary_loop_ids(edge_faces: dict[tuple[int, int], list[int]]) -> dict[tuple[int, int], int]:
    """Map each boundary edge to a boundary-loop id via union-find on shared vertices."""
    boundary_edges = [edge for edge, items in edge_faces.items() if len(items) < 2]
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in boundary_edges:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[find(a)] = find(b)
    roots = {find(a) for a, _b in boundary_edges}
    root_ids = {root: i for i, root in enumerate(sorted(roots))}
    return {edge: root_ids[find(edge[0])] for edge in boundary_edges}


def _homology_edge_signatures(
    all_faces: np.ndarray,
    edge_faces: dict[tuple[int, int], list[int]],
) -> dict[tuple[int, int], int]:
    """Z2 homology signature per edge (tree-cotree construction on the capped surface).

    Builds a primal spanning forest and a dual spanning forest; every leftover interior
    edge e_i closes a dual cycle D_i (e_i plus the dual-forest path between its two
    faces) and gets bit i. A cycle whose edge-signature XOR is nonzero has odd crossing
    number with some D_i and therefore cannot bound: it is guaranteed non-separating.
    Only edges with a nonzero signature appear in the returned map.

    Each boundary loop is capped with a virtual dual node so the dual forest can cross
    boundary edges. Without the caps the leftover count depends on traversal order: the
    dual forest fragments along the boundary and handle generators can be absorbed into
    it instead of becoming leftover edges, silently emptying the signature map (seen as
    monster handle cuts on real crops). On the capped surface leftover is always 2g.
    """
    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in edge_faces:
        adjacency[a].append(b)
        adjacency[b].append(a)
    tree_edges: set[tuple[int, int]] = set()
    seen: set[int] = set()
    for root in adjacency:
        if root in seen:
            continue
        seen.add(root)
        stack = [root]
        while stack:
            node = stack.pop()
            for neighbor in adjacency[node]:
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                tree_edges.add(_edge_key(node, neighbor))
                stack.append(neighbor)

    boundary_loop_ids = _boundary_loop_ids(edge_faces)
    face_count = len(all_faces)
    node_count = face_count + len(set(boundary_loop_ids.values()))
    uf = list(range(node_count))

    def find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    dual_adjacency: list[list[tuple[int, tuple[int, int]]]] = [[] for _ in range(node_count)]
    leftover: list[tuple[tuple[int, int], int, int]] = []
    for edge, items in edge_faces.items():
        if edge in tree_edges:
            continue
        face_a = items[0]
        face_b = items[1] if len(items) >= 2 else face_count + boundary_loop_ids[edge]
        root_a, root_b = find(face_a), find(face_b)
        if root_a != root_b:
            uf[root_a] = root_b
            dual_adjacency[face_a].append((face_b, edge))
            dual_adjacency[face_b].append((face_a, edge))
        else:
            leftover.append((edge, face_a, face_b))
    if not leftover:
        return {}

    # Euler tour of the dual forest: subtree of a face is the interval [tin, tout).
    tin = np.zeros(node_count, dtype=np.int64)
    tout = np.zeros(node_count, dtype=np.int64)
    visited = np.zeros(node_count, dtype=bool)
    child_faces: list[int] = []
    crossing_edges: list[tuple[int, int]] = []
    timer = 0
    for root in range(node_count):
        if visited[root]:
            continue
        visited[root] = True
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                tout[node] = timer
                continue
            tin[node] = timer
            timer += 1
            stack.append((node, True))
            for neighbor, edge in dual_adjacency[node]:
                if visited[neighbor]:
                    continue
                visited[neighbor] = True
                child_faces.append(neighbor)
                crossing_edges.append(edge)
                stack.append((neighbor, False))

    signatures: dict[tuple[int, int], int] = {}
    child_array = np.asarray(child_faces, dtype=np.int64)
    tin_child = tin[child_array]
    tout_child = tout[child_array]
    for bit, (edge, face_a, face_b) in enumerate(leftover):
        mask = 1 << bit
        signatures[edge] = signatures.get(edge, 0) ^ mask
        # A dual-forest edge lies on the path face_a -> face_b iff exactly one endpoint
        # is inside its child subtree.
        in_a = (tin_child <= tin[face_a]) & (tin[face_a] < tout_child)
        in_b = (tin_child <= tin[face_b]) & (tin[face_b] < tout_child)
        for k in np.flatnonzero(in_a != in_b):
            crossing = crossing_edges[int(k)]
            signatures[crossing] = signatures.get(crossing, 0) ^ mask
    return {edge: value for edge, value in signatures.items() if value}


def shortest_nonseparating_cycle(
    vertices: np.ndarray,
    real_faces: np.ndarray,
    all_faces: np.ndarray,
    forbidden: set[int],
    max_rounds: int = 8,
    sources_per_round: int = 48,
    pop_cap: int = 12000,
) -> list[int] | None:
    """Short cycle along real mesh edges that does not separate the (filled) surface.

    Phase 1 finds a guaranteed non-separating cycle from the tree-cotree fundamental
    cycles. Phase 2 tightens it: pruned Dijkstra searches from vertices on the current
    best cycle look for shorter non-separating cycles until no improvement is found.
    The tunnel waist between glued teeth is a strong attractor of this descent.

    Candidate cycles are prefiltered by their Z2 homology signature (nonzero signature
    proves non-separating); the flood-fill separation test only runs as a final
    confirmation on the few candidates that pass.
    """
    edge_faces_all = _build_edge_faces(all_faces)
    signatures = _homology_edge_signatures(all_faces, edge_faces_all)

    faces64 = np.asarray(real_faces, dtype=np.int64)
    edge_pairs = np.concatenate([faces64[:, [0, 1]], faces64[:, [1, 2]], faces64[:, [2, 0]]])
    edge_pairs.sort(axis=1)
    pair_base = int(faces64.max()) + 1
    pair_codes = np.unique(edge_pairs[:, 0] * pair_base + edge_pairs[:, 1])
    edge_pairs = np.stack([pair_codes // pair_base, pair_codes % pair_base], axis=1)
    if forbidden:
        forbidden_array = np.fromiter(forbidden, dtype=np.int64)
        keep = ~(np.isin(edge_pairs[:, 0], forbidden_array) | np.isin(edge_pairs[:, 1], forbidden_array))
        edge_pairs = edge_pairs[keep]
    weights = np.linalg.norm(vertices[edge_pairs[:, 0]] - vertices[edge_pairs[:, 1]], axis=1)
    adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (a, b), weight in zip(edge_pairs.tolist(), weights.tolist()):
        adjacency[a].append((b, weight))
        adjacency[b].append((a, weight))

    def cycle_length(cycle: list[int]) -> float:
        pts = vertices[cycle]
        return float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())

    def cycle_edge_set(cycle: list[int]) -> set[tuple[int, int]]:
        return {_edge_key(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))}

    def cycle_signature(cycle: list[int]) -> int:
        value = 0
        for i in range(len(cycle)):
            value ^= signatures.get(_edge_key(cycle[i], cycle[(i + 1) % len(cycle)]), 0)
        return value

    best: list[int] | None = None
    best_length = np.inf
    fundamentals = sorted(_fundamental_cycles(adjacency, all_faces, edge_faces_all), key=cycle_length)
    for cycle in fundamentals[:200]:
        if signatures and cycle_signature(cycle) == 0:
            continue
        if not _cycle_separates(all_faces, edge_faces_all, cycle_edge_set(cycle)):
            best = cycle
            best_length = cycle_length(cycle)
            break
    if best is None:
        return None
    if not signatures:
        return best  # no homology basis found; skip tightening rather than flood-fill everything

    # Tunnel waists are physically small, so probe with small artificial bounds first:
    # the Dijkstra radius and candidate lists stay tiny, the waist ranks at the top,
    # and failed probes cost almost nothing. Sources come from the fundamental cycles,
    # which always pass through every handle.
    median_edge = float(np.median(weights)) if len(weights) else 0.0
    all_cycle_vertices = sorted(
        {v for cycle in fundamentals[:24] for v in cycle if v in adjacency}
    )

    def subsample(items: list[int], cap: int) -> list[int]:
        if len(items) <= cap:
            return items
        step = len(items) / cap
        return [items[int(i * step)] for i in range(cap)]

    for scale, source_cap, probe_pops in ((24, 240, 1500), (72, 120, 5000), (216, 60, 12000)):
        guess = scale * median_edge
        if best_length <= guess:
            break  # already have a cycle at this scale; the descent below tightens it
        for source in subsample(all_cycle_vertices, source_cap):
            found = _best_cycle_through(
                source,
                adjacency,
                all_faces,
                edge_faces_all,
                signatures,
                min(guess, best_length),
                probe_pops,
            )
            if found is not None:
                best, best_length = found
        if best_length < guess:
            break

    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        sources = best
        if len(sources) > sources_per_round:
            step = len(sources) / sources_per_round
            sources = [sources[int(i * step)] for i in range(sources_per_round)]
        round_start_length = best_length
        for source in sources:
            found = _best_cycle_through(
                source,
                adjacency,
                all_faces,
                edge_faces_all,
                signatures,
                best_length,
                pop_cap,
            )
            if found is not None:
                best, best_length = found
                if best_length < 0.75 * round_start_length:
                    break  # large improvement: resample sources from the new cycle
        if best_length > 0.99 * round_start_length:
            break  # converged (or nearly): stop refining
    return best


def _best_cycle_through(
    source: int,
    adjacency: dict[int, list[tuple[int, float]]],
    all_faces: np.ndarray,
    edge_faces: dict[tuple[int, int], list[int]],
    signatures: dict[tuple[int, int], int],
    bound: float,
    pop_cap: int,
) -> tuple[list[int], float] | None:
    """Shortest simple non-separating cycle through source that is shorter than bound."""
    radius = bound / 2.0
    dist: dict[int, float] = {source: 0.0}
    parent: dict[int, int | None] = {source: None}
    path_sig: dict[int, int] = {source: 0}
    heap: list[tuple[float, int]] = [(0.0, source)]
    reached: list[int] = []
    pops = 0
    while heap and pops < pop_cap:
        d, node = heapq.heappop(heap)
        if d > dist.get(node, np.inf):
            continue
        pops += 1
        reached.append(node)
        node_sig = path_sig[node]
        for neighbor, weight in adjacency[node]:
            nd = d + weight
            if nd >= radius or nd >= dist.get(neighbor, np.inf):
                continue
            dist[neighbor] = nd
            parent[neighbor] = node
            path_sig[neighbor] = node_sig ^ signatures.get(_edge_key(node, neighbor), 0)
            heapq.heappush(heap, (nd, neighbor))

    # Only candidates whose tree-path cycle has a nonzero homology signature survive;
    # everything contractible (the overwhelming majority) is dropped in O(1).
    candidates: list[tuple[float, int, int]] = []
    for a in reached:
        da = dist[a]
        sig_a = path_sig[a]
        for b, weight in adjacency[a]:
            if b < a or b not in dist:
                continue
            if parent.get(a) == b or parent.get(b) == a:
                continue
            total = da + dist[b] + weight
            if total >= bound - 1e-12:
                continue
            if not sig_a ^ path_sig[b] ^ signatures.get(_edge_key(a, b), 0):
                continue
            candidates.append((total, a, b))
    candidates.sort()

    for total, a, b in candidates:
        path_a = _path_to_root(parent, a)
        path_b = _path_to_root(parent, b)
        if path_a is None or path_b is None:
            continue
        if set(path_a[:-1]) & set(path_b[:-1]):
            continue  # not a simple cycle through the source
        cycle = path_a[::-1] + path_b[:-1]
        cycle_set = frozenset(cycle)
        if len(cycle_set) != len(cycle) or len(cycle) < 3:
            continue
        cycle_edges = {_edge_key(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))}
        if not _cycle_separates(all_faces, edge_faces, cycle_edges):
            return cycle, total
    return None


def _path_to_root(parent: dict[int, int | None], node: int) -> list[int] | None:
    path = [node]
    seen = {node}
    while parent.get(node) is not None:
        node = parent[node]  # type: ignore[assignment]
        if node in seen:
            return None
        seen.add(node)
        path.append(node)
    return path


def make_disk(vertices: np.ndarray, faces: np.ndarray, max_handles: int = 4) -> DiskTopology:
    """Repair a connected cropped submesh to disk topology.

    Extra boundary loops (tunnel openings sliced by the crop) are filled with virtual
    centroid fans. Handles (tunnels fully inside the crop) are cut along their shortest
    non-separating loop and both rims are filled with virtual fans.
    """
    _codes, counts = np.unique(_edge_codes(faces), return_counts=True)
    if counts.max(initial=0) > 2:
        raise ValueError("Crop contains non-manifold edges; adjust the crop radius.")

    loops = ordered_boundary_loops(faces)
    if not loops:
        raise ValueError("Crop is a closed surface; it cannot be flattened.")

    vertex_list = [np.asarray(v, dtype=np.float64) for v in vertices]
    outer_index = int(np.argmax([_loop_length(vertices, loop) for loop in loops]))
    outer_sources = {int(v) for v in loops[outer_index]}

    real_faces = faces.astype(np.int64).copy()
    virtual_faces: list[list[int]] = []
    patches: list[dict] = []
    vertex_source = list(range(len(vertices)))
    virtual_vertex_ids: set[int] = set()

    for i, loop in enumerate(loops):
        if i == outer_index:
            continue
        centroid_id, fill = _fill_loop(vertex_list, loop)
        vertex_source.append(-1)
        virtual_vertex_ids.add(centroid_id)
        virtual_faces.extend(fill)
        patches.append({"rim": [int(v) for v in loop], "centroid": centroid_id, "kind": "hole"})
    holes_filled = len(loops) - 1

    handles_cut = 0
    while True:
        all_faces = np.vstack([real_faces, np.asarray(virtual_faces, dtype=np.int64).reshape(-1, 3)])
        genus = surface_genus(all_faces, 1)
        if genus == 0:
            break
        if handles_cut >= max_handles:
            raise ValueError(f"Crop still has {genus} handle(s) after cutting {handles_cut}; adjust the crop.")

        stacked = np.asarray(vertex_list, dtype=np.float64)
        current_outer = {v for v, source in enumerate(vertex_source) if source in outer_sources and source >= 0}
        # Rim vertices of existing patches are protected: cutting along a filled rim
        # would leave vertices attached only to virtual faces.
        patch_rims = {int(v) for patch in patches for v in patch["rim"]}
        forbidden = current_outer | virtual_vertex_ids | patch_rims
        cycle = shortest_nonseparating_cycle(stacked, real_faces, all_faces, forbidden)
        if cycle is None:
            raise ValueError("Could not find a handle loop to cut; adjust the crop radius slightly.")

        boundary_before = {frozenset(loop) for loop in ordered_boundary_loops(all_faces)}
        new_vertices, new_all_faces, new_to_old = igl.cut_mesh(
            stacked,
            all_faces,
            _cut_mask(all_faces, cycle),
        )
        vertex_list = [np.asarray(v, dtype=np.float64) for v in new_vertices]
        vertex_source = [vertex_source[int(old)] for old in new_to_old]
        virtual_vertex_ids = {v for v, source in enumerate(vertex_source) if source == -1}
        real_faces = new_all_faces[: len(real_faces)].astype(np.int64)
        virtual_list = new_all_faces[len(real_faces):].astype(np.int64)
        virtual_faces = [list(map(int, tri)) for tri in virtual_list]
        old_to_new: dict[int, int] = {}
        for new_id, old_id in enumerate(new_to_old):
            old_to_new.setdefault(int(old_id), new_id)
        for patch in patches:
            # Centroids are never on the cut cycle, so their mapping is unique; rims may
            # contain duplicated cut vertices, so rebuild them from the fan faces.
            patch["centroid"] = old_to_new[patch["centroid"]]
            patch["rim"] = _rim_from_fan(virtual_faces, patch["centroid"])

        combined = np.vstack([real_faces, np.asarray(virtual_faces, dtype=np.int64).reshape(-1, 3)])
        for loop in ordered_boundary_loops(combined):
            source_set = frozenset(int(new_to_old[v]) for v in loop)
            if source_set in boundary_before:
                continue  # the outer boundary, unchanged by the cut
            centroid_id, fill = _fill_loop(vertex_list, loop)
            vertex_source.append(-1)
            virtual_vertex_ids.add(centroid_id)
            virtual_faces.extend(fill)
            patches.append({"rim": [int(v) for v in loop], "centroid": centroid_id, "kind": "handle"})
        handles_cut += 1

    return DiskTopology(
        vertices=np.asarray(vertex_list, dtype=np.float64),
        faces=real_faces,
        virtual_faces=np.asarray(virtual_faces, dtype=np.int64).reshape(-1, 3),
        vertex_source=np.asarray(vertex_source, dtype=np.int64),
        virtual_patches=patches,
        holes_filled=holes_filled,
        handles_cut=handles_cut,
    )


def _rim_from_fan(virtual_faces: list[list[int]], centroid: int) -> list[int]:
    successor: dict[int, int] = {}
    for tri in virtual_faces:
        if centroid not in tri:
            continue
        i = tri.index(centroid)
        successor[tri[(i + 1) % 3]] = tri[(i + 2) % 3]
    start = next(iter(successor))
    loop = [start]
    node = successor[start]
    while node != start:
        loop.append(node)
        node = successor[node]
    return loop


def _cut_mask(all_faces: np.ndarray, cycle: list[int]) -> np.ndarray:
    faces = np.asarray(all_faces, dtype=np.int64)
    base = int(faces.max()) + 1
    cycle_array = np.asarray(cycle, dtype=np.int64)
    lo = np.minimum(cycle_array, np.roll(cycle_array, -1))
    hi = np.maximum(cycle_array, np.roll(cycle_array, -1))
    cycle_codes = lo * base + hi
    cuts = np.zeros(faces.shape, dtype=bool)
    for i in range(3):
        a, b = faces[:, i], faces[:, (i + 1) % 3]
        codes = np.minimum(a, b) * base + np.maximum(a, b)
        cuts[:, i] = np.isin(codes, cycle_codes)
    return cuts
