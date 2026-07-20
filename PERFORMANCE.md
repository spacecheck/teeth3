# Crop → UV pipeline performance

How the crop / UV-map generation was made fast (2026-07-19), explained so the
reasoning can be reapplied when adding features. Read this before touching
`app/mesh.py`, `app/topology.py`, `app/uv.py`, or the big endpoints in
`app/main.py`.

All numbers: `in_data/LowerJaw` (414k faces), 7 mm crops of 55–67k faces,
single-threaded CPython 3.13.

## TL;DR / reference numbers

| Stage | Before | After |
| --- | --- | --- |
| `build_uv_crop`, disk crop (55k faces) | 1.25 s | **0.45 s** |
| `build_uv_crop`, handle crop (67k faces, genus 1) | 6.4 s | **1.9 s** (3.0 s since patch magnification, see below) |
| Endpoint serialization of the 12 MB uv-crop response | 1.6 s | 0.3 s |
| `POST /uv-crop` end-to-end (disk / handle) | ~3 s / ~8 s | 1.0 s / 2.7 s |
| One-time `mesh.face_adjacency_pairs` (was `adjacency`) | 2.25 s | 0.13 s |

Three independent cost centers added up: the non-separating-cycle search
(handle crops only), FastAPI serialization, and `igl.principal_curvature`.
Notably **not** slow: `igl.harmonic` (0.08 s) — the actual UV solve was never
the problem, so no library needed replacing.

**Since 2026-07-20**, handle crops also run the patch-magnification passes
(README → "Handle patch magnification"): the UV map is solved repeatedly until
each handle patch reaches a minimum on-screen size, costing up to
`PATCH_PASSES` extra solves and taking the handle case from ~2.0 s to ~3.0 s.
Disk crops are untouched (0.45 s, bit-identical output). Because the UV solve
was cheap to begin with, this was an acceptable trade for annotatable patches —
but it does mean the solve is no longer free, so `PATCH_PASSES` and the early
stop (`PATCH_MIN_PROGRESS`) are the knobs if handle crops ever feel slow.

## How to measure

```bash
.venv/bin/python -u scripts/benchmark_uv_crop.py               # wall-clock per stage
.venv/bin/python -u scripts/benchmark_uv_crop.py --profile     # + cProfile hotspots
```

The script deterministically samples one disk crop and one handle crop and
times every stage; compare its output against the table above after changes.
Two things to know:

- **cProfile lies about ratios.** It inflates pure-Python code 2–3× relative to
  numpy/igl C calls (the handle case showed 16 s under cProfile vs 6.4 s wall).
  Use cProfile to *locate* hotspots, wall-clock to *decide* and to compare
  before/after.
- Python stdout is block-buffered when redirected — run with `python -u` or
  long benchmarks appear to hang.
- Serialization cost is invisible in `build_uv_crop` benchmarks; it lives in the
  endpoint. When in doubt, time the HTTP request itself (start the server, then
  `curl`/`urllib` with a real payload) — that's how the 1.3 s
  `jsonable_encoder` surprise was found.

## Cost center 1: the handle search (was ~5 s, now ~0.1 s of its 1.9 s total)

**Symptom.** Crops where a tunnel between glued teeth is fully inside the crop
have genus ≥ 1. `make_disk` must find a shortest *non-separating* cycle to cut.
Profiling showed ~27,000 calls to the flood-fill separation test
(`_cycle_separates`) plus 350k calls to `_path_to_root` — the search generated
huge numbers of candidate cycles and proved each one (non-)separating by
flooding faces across the mesh.

**Insight.** Whether a cycle separates is a *homological* property, and homology
over Z2 can be precomputed once per surface into per-edge bitmasks, making the
per-candidate test O(1) instead of O(mesh).

**Construction** (`_homology_edge_signatures` in `app/topology.py`, classic
tree-cotree decomposition):

1. Build a spanning forest of the vertex graph (primal tree).
2. Build a spanning forest of the face-adjacency graph (dual forest), only
   crossing edges *not* in the primal tree. Each boundary loop is capped with a
   virtual dual node (`_boundary_loop_ids`) so boundary edges are crossable —
   this makes the construction run on the *closed* surface.
3. Every edge in neither forest is a "leftover" edge `e_i`; on the capped
   surface of genus g there are exactly 2g of them, independent of traversal
   order. Each closes a dual cycle `D_i` = `e_i` + the dual-forest path between
   its two faces.
4. Give every edge a bitmask: bit `i` set iff the edge lies on `D_i`. Computed
   vectorized via Euler-tour subtree intervals (a dual-forest edge lies on the
   path `f→h` iff exactly one of `f`, `h` is in its child subtree). Only ~1.4k
   of ~200k edges end up nonzero, so the map stays a small dict.

**Use.** A cycle's homology class is the XOR of its edges' masks. During each
Dijkstra, `path_sig[v]` (XOR along the tree path from the source) is maintained
incrementally, so a candidate cycle through edge `(a,b)` is classified with
`path_sig[a] ^ path_sig[b] ^ sig(a,b)` — three dict lookups. Zero ⇒ the cycle
bounds ⇒ skip it before building paths, checking simplicity, or flooding.

**Why nonzero ⇒ non-separating is rigorous:** if a cycle C separates the
surface, any closed curve must cross C an even number of times (it must return
to the side it started on). `D_i` is a closed curve; a nonzero bit means odd
crossing count with some `D_i` — contradiction.

**Caveats — read before modifying:**

- **Zero signature does NOT prove separating** (the parity test is one-sided),
  and the parity argument assumes the cycle contains no *boundary* edges (a
  validation run found boundary-hugging cycles with nonzero signature that
  still separate). Both caveats are neutralized in production because (a) the
  flood-fill (`_cycle_separates`, the exact oracle) still runs **once per
  accepted candidate** as final confirmation before a cut, and (b) `make_disk`
  puts all outer-boundary vertices in `forbidden`, so search cycles never touch
  boundary edges. Keep both properties intact.
- **Do not remove the boundary caps** (the virtual dual nodes from
  `_boundary_loop_ids`). Without them the leftover count depends on the DFS
  enumeration order of the primal tree: the dual forest fragments along the
  boundary, and for many real crops (reproduced around the LowerJaw mesh-hole
  tooth at various radii/tilts) the handle generators were absorbed into the
  dual forest, leaving the signature map empty or missing a basis vector. The
  prefilter then rejected every candidate — including the true waist — and
  `shortest_nonseparating_cycle` returned the untightened fundamental cycle:
  496–1038-vertex handle rims (large hatched patches in the UV) instead of the
  34-vertex waist. Regression test:
  `test_homology_signatures_complete_under_relabeling`.
- The old contractibility screens (`face_set`, `_is_vertex_link`,
  `_is_edge_diamond`) were deleted deliberately: contractible cycles have
  signature 0 and are now filtered earlier and more cheaply. Don't reintroduce
  them.
- Pre-existing lesson that still holds: **never cap the sorted candidate list**
  in `_best_cycle_through`. The tightening descent relies on candidates just
  below the current bound, which sort last; a cap of 500 once silently degraded
  cuts from 34-vertex waists to 892+-vertex monsters (visible as large hatched
  areas in the UV view). Cut quality check: the benchmark prints handle rim
  sizes — waist cuts on these scans should be a few dozen vertices, not
  hundreds.
- The flood test itself must stay **two-sided/alternating** (either side
  exhausting ⇒ separating); a one-sided flood explores the whole mesh for tiny
  cycles.

**What's still slow here:** ~300 pruned Python Dijkstras (~1 s). See ideas below.

## Cost center 2: serialization (was 1.6 s, now 0.3 s)

**Symptom.** `build_uv_crop` returned in 0.5 s but the browser waited ~2 s.

**Cause.** Returning a pydantic model with `response_model=UVCropResponse` makes
FastAPI validate the model, then run `jsonable_encoder` — a recursive pure-Python
walk over every one of the ~4M numbers in the 12 MB response (1.3 s), then
`json.dumps` (0.27 s).

**Fix** (`app/main.py`): `/uv-crop` and `/crop-preview` build a plain-Python
dict (numpy `.tolist()`, which is a fast C conversion) and return
`Response(json.dumps(body), media_type="application/json")` with
`response_model=None`. Request validation is untouched; we only skip re-encoding
our own output.

**Rule for new endpoints:** anything returning per-face or per-vertex arrays
must bypass `jsonable_encoder` the same way. Pydantic response models are fine
for small payloads only. Also prefer `.tolist()` over
`[int(x) for x in array]` — the comprehension boxes every element in Python.

## Cost center 3: curvature (was 0.79 s, now 0.20 s)

The UV view only displays mean curvature, and `0.5*(pv1+pv2)` from
`igl.principal_curvature` (quadric fitting over a 5-ring) *is* mean curvature —
computed very expensively. `_smoothed_mean_curvature` in `app/uv.py` instead
uses the cotangent Laplacian (`H = -0.5·(M⁻¹L·x)·n`, all sparse C ops), plus one
implicit smoothing step `(M − t·L)·H_s = M·H` with `t = mean_edge²` because the
raw discrete operator is noisy per-vertex on scan data (correlation with the old
field: 0.65 raw → 0.89 smoothed).

**If the curvature visualization ever feels off** after this change, the
middle-ground fallback is `igl.principal_curvature(v, f, radius=3)`:
0.6 s, correlation 0.93 with the old radius-5 field. Increase the smoothing `t`
before doing that, though — it's nearly free.

## Cost center 4: pure-Python mesh loops (was ~1 s + 2.25 s one-time, now ~0.2 s)

`ordered_boundary_loops`, `count_boundary_loops`, `ObjMesh.adjacency`,
`select_cylinder_crop`'s BFS and `_cut_mask` all iterated Python-level over
every face. At 400k faces (full mesh) / 60k faces (crop), any per-face Python
loop costs 0.2–2 s.

**The edge-code idiom** — used everywhere now, reuse it for new code:

```python
edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
edges.sort(axis=1)                       # undirected: low vertex first
codes = edges[:, 0] * base + edges[:, 1] # one int64 per edge, base > max vertex id
# then np.unique(codes, return_counts=True), np.isin(...), argsort-and-group, ...
# decode with divmod(code, base)
```

- Boundary edges: `counts == 1`. Directed boundary edges: encode directed codes
  and keep those whose reverse code is absent (`~np.isin(rev, codes)`).
- Face adjacency (`ObjMesh.face_adjacency_pairs`): argsort the codes with face
  ids alongside; equal consecutive codes ⇒ the two faces share that edge.
- **Never `np.unique(arr, axis=0)` on edge rows** — row-wise unique is ~10×
  slower than unique on encoded codes (it cost 0.8 s inside the handle search
  before being replaced).
- Only the boundary-loop *walking* stays in Python — it touches a few hundred
  boundary edges, not 200k faces.
- Graph reachability (crop selection): build the candidate subgraph as a
  `scipy.sparse.csr_matrix` and use `csgraph.connected_components` instead of a
  Python BFS. Same result (the component containing the hit face), C speed.
- `polygon_surface_labels` uses shapely 2.x vectorized APIs
  (`shapely.polygons(uv[faces])`, `STRtree.query`, array `intersection`/`area`)
  instead of 55k Python `Polygon` objects. Same pattern applies to any new
  geometry-vs-mesh queries.

## Rules of thumb when adding features

1. No per-face/per-vertex Python loops on crop- or mesh-sized data; use the
   edge-code idiom, `csgraph`, or shapely's array APIs.
2. Big responses: plain dict + `json.dumps` + `Response`; never a huge pydantic
   response model. Convert numpy with `.tolist()`.
3. Handle-search changes: keep the flood confirmation, keep boundary vertices
   forbidden, never cap the candidate list, and check rim sizes in the
   benchmark output afterwards.
4. Measure with `scripts/benchmark_uv_crop.py` (wall-clock) before/after, and
   time the HTTP endpoint too if the payload shape changed.

## Improvement ideas not (yet) implemented

- **Cache the crop server-side.** `/project-polygon` re-uploads and re-validates
  the entire 12 MB crop on every polygon (~1 s round trip). An LRU of recent
  crops keyed by a crop id returned from `/uv-crop` would make it near-instant
  and shrink stored annotations (they embed the whole crop JSON today).
- **Batch the Dijkstras** — the remaining ~1 s of the handle case. Use
  `scipy.sparse.csgraph.dijkstra(graph, indices=sources, limit=radius,
  return_predecessors=True)` and vectorize candidate enumeration over the edge
  array; keep the signature XOR by walking reached nodes in distance order.
- **Binary transport.** ~12 MB of JSON numbers per crop. Base64
  `Float32Array`/`Uint32Array` buffers (or msgpack) would cut encode + download
  + parse several-fold; three.js consumes typed arrays directly.
- **Trim the payload.** `selected_face_ids` duplicates `original_face_ids`.
- **Faster OBJ load.** `parse_obj` is a Python line loop, 3.5 s per jaw, and the
  first request parses *both* jaws via `_scan_cases` (~8 s cold start). Cache
  parsed arrays as `.npz` next to `Data.obj` and invalidate on mtime.
- **`orjson`** (new dependency) would replace `.tolist()` + `json.dumps`
  (~0.3 s) with `OPT_SERIALIZE_NUMPY` (~30 ms).
- **Multiprocessing: deliberately rejected.** Remaining costs are sparse linear
  algebra already in C or a sequential graph search; IPC would serialize
  multi-MB arrays for little gain.
