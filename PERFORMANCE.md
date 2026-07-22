# Crop and region pipeline performance

How the two things the annotator waits on are kept fast, explained so the reasoning can be
reapplied when adding features. Read this before touching `app/mesh.py`, `app/crop.py`,
`app/regions.py`, or the big endpoints in `app/main.py`.

All numbers: `in_data/LowerJaw` (414k faces), 7 mm crops of ~85k faces, single-threaded
CPython 3.13.

## TL;DR / reference numbers

| Stage | Cost |
| --- | --- |
| `parse_obj`, one jaw | 3.6 s (one-time, cached) |
| `select_cylinder_crop` | 0.32 s |
| `build_crop` (dominated by curvature) | 0.95 s |
| `face_neighbors` on a crop | 8 ms |
| `solve_regions`, closed loop cutting 816 faces | 0.26 s |

Two waits, and they are different in kind. **Cropping** happens once per tooth and is
~1.3 s. **Solving regions** happens on every completed line, so it has to stay well under
half a second — and it does not scale with the crop, it scales with how many faces the
curve cuts.

Hover highlighting costs nothing: `/regions` returns a per-face component label array, and
the client looks up the face under the pointer. Only adding or removing a line re-solves.

## How to measure

```bash
.venv/bin/python -u scripts/benchmark_crop.py
```

Crop build is measured on the real scan. The region solve is measured on a flat grid sized
like a crop, because the cost of the arrangement is driven by the number of cut faces, not
by what the surface looks like — so a grid with a stroke of known length is both realistic
and reproducible.

## What the UV pipeline used to cost

The harmonic-UV approach this replaced (`app/uv.py`, `app/topology.py`, deleted) ran 1.0 s
for a disk crop and 2.7–3.0 s for a crop containing a handle, most of it in a
shortest-non-separating-cycle search that existed only to make the crop flattenable.
Drawing on the mesh directly removed that entire class of work: genus is irrelevant when
the curve just runs over the surface.

It also removed the biggest outstanding cost in this file's old "not yet implemented"
list — `/project-polygon` re-uploaded and re-validated the whole 12 MB crop on every
polygon. `CropCache` now keys recent crops by a token and the client sends a few hundred
stroke points instead.

## Cost center: the arrangement (`solve_regions`)

Started at 0.60 s for 816 cut faces, now 0.26 s. Two fixes, both worth remembering:

- **Do not loop in Python over every edge.** `_piece_adjacency` walked all 252k
  (face, corner) pairs to join whole faces to each other. Almost every edge has an uncut
  face on both sides, so those are resolved in one vectorized pass (`_shared_edges` plus a
  boolean mask) and only edges touching a cut face — a few hundred against a few hundred
  thousand — take the piece-lookup path. 0.60 s → 0.36 s.
- **Hoist the shapely constants.** Every face is cut in the same simplex, so the triangle,
  its boundary and the tolerance buffer are module-level. `triangle.buffer(MERGE_EPS)` was
  being rebuilt inside a per-*piece* comprehension. 0.36 s → 0.26 s.

What is left is GEOS: `unary_union` + `polygonize` per cut face, which is the actual work.
If it ever needs to be faster, cut faces are independent — but see the note on
multiprocessing below before reaching for it.

## Cost center: curvature

`build_crop` is ~0.95 s and nearly all of it is `multiscale_curvature`: three implicit
diffusion solves (`(M − r²L) x = M·H`) on top of the cotangent Laplacian. That is the
price of the reading aid that makes the gingival margin visible, and it is paid once per
crop.

Mean curvature from the cotangent Laplacian matches `0.5*(k1+k2)` from
`igl.principal_curvature` (quadric fitting over a 5-ring) at a fraction of the cost;
correlation 0.89. **If the curvature shading ever feels off**, the middle-ground fallback
is `igl.principal_curvature(v, f, radius=3)` — 0.6 s, correlation 0.93.

## Cost center: serialization

Returning a pydantic model with a `response_model` makes FastAPI validate it and then run
`jsonable_encoder` — a recursive pure-Python walk over every one of the millions of numbers
in a crop response (1.3 s), before `json.dumps` (0.27 s).

`/crop`, `/crop-preview`, `/regions` and `/instance` therefore build a plain dict (numpy
`.tolist()`, a fast C conversion) and return `Response(json.dumps(body))` with
`response_model=None`. Request validation is untouched; only re-encoding our own output is
skipped.

**Rule for new endpoints:** anything returning per-face or per-vertex arrays must bypass
`jsonable_encoder` the same way. Prefer `.tolist()` over `[int(x) for x in array]` — the
comprehension boxes every element in Python.

## Cost center: pure-Python mesh loops

At 400k faces (full mesh) or 85k faces (crop), any per-face Python loop costs 0.2–2 s.

**The edge-code idiom** — used in `face_neighbors`, `select_cylinder_crop` and
`count_boundary_loops`; reuse it for new code:

```python
edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
edges.sort(axis=1)                       # undirected: low vertex first
codes = edges[:, 0] * base + edges[:, 1] # one int64 per edge, base > max vertex id
# then np.unique(codes, return_counts=True), np.isin(...), argsort-and-group, ...
```

- Boundary edges: `counts == 1`.
- Face adjacency: argsort the codes with face ids alongside; equal consecutive codes ⇒ the
  two faces share that edge. This is exactly `face_neighbors`, at 8 ms per crop.
- **Never `np.unique(arr, axis=0)` on edge rows** — row-wise unique is ~10× slower than
  unique on encoded codes.
- Graph reachability (crop selection): build the subgraph as a `scipy.sparse.csr_matrix`
  and use `csgraph.connected_components` rather than a Python BFS.
- Only boundary-loop *walking* stays in Python — a few hundred edges, not 200k faces.

## Cost center: the browser, per pointer move

The preview re-traces the pending segment every time the pointer moves, so anything on that
path is on a ~10 ms budget. Measured on an 85k-face crop:

| Per pointer move | Cost |
| --- | --- |
| Tracing one segment (both directions of the cut) | 0.6 ms |
| Snap search over 10k / 40k points on existing lines | 2.9 ms / 4.0 ms |

The one hang so far came from measuring a walk's length by re-walking the points pushed so
far — O(n²) per segment — while the wrong way round the tooth ran unbounded toward the
100k-face cap. Roughly 5e9 operations for one mouse move. Two rules follow:

1. **Nothing per-step in a walk may be O(n).** Accumulate as you go.
2. **Bound any walk that might not arrive.** On a crop with tunnels the cut can wander
   most of the mesh before it happens to reach the target.

Snap candidates drop the duplicate copy of each crossing (the same position is recorded in
both faces sharing the edge), which halves that list for nothing.

## Rules of thumb when adding features

1. No per-face/per-vertex Python loops on crop- or mesh-sized data; use the edge-code
   idiom, `csgraph`, or shapely's array APIs.
2. Big responses: plain dict + `json.dumps` + `Response`; never a huge pydantic response
   model.
3. Anything on the per-line path (`/regions`) has a budget of a few hundred ms. Anything
   on the per-pointer-move path belongs in the browser, not on the server — that is why
   the tracer lives in `static/js/surface.js`.
4. Correctness before speed in `app/regions.py`. Every optimization there is one step away
   from a leak; run `scripts/check_tracer.py` after touching it, not just the unit tests.
   The synthetic grid tests passed while real crops leaked on every single stroke.

## Improvement ideas not (yet) implemented

- **Faster OBJ load.** `parse_obj` is a Python line loop, 3.6 s per jaw, and the first
  request parses *both* jaws via `_scan_cases` (~8 s cold start). Cache parsed arrays as
  `.npz` next to `Data.obj` and invalidate on mtime. This is now the single largest wait
  in the app.
- **Binary transport.** Several MB of JSON numbers per crop. Base64 `Float32Array` /
  `Uint32Array` buffers (or msgpack) would cut encode + download + parse several-fold;
  three.js consumes typed arrays directly.
- **`orjson`** (new dependency) would replace `.tolist()` + `json.dumps` with
  `OPT_SERIALIZE_NUMPY`.
- **Incremental region solves.** Adding a line only changes the arrangement near that
  line, but the whole crop is re-solved. Worth it only if strokes get much longer.
- **Multiprocessing: deliberately rejected.** Remaining costs are sparse linear algebra
  already in C, or GEOS calls; IPC would serialize multi-MB arrays for little gain.
