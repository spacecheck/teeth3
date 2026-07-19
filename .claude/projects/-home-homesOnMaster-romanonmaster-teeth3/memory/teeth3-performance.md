---
name: teeth3-performance
description: Crop→UV performance work 2026-07-19 — what was optimized, current timings, remaining ideas
metadata:
  type: project
---

Performance pass 2026-07-19 (full findings in repo `PERFORMANCE.md`; the user considers that doc the key artifact — keep it updated and explanatory when touching performance-relevant code). Repeatable benchmark: `.venv/bin/python -u scripts/benchmark_uv_crop.py [--profile]` (deterministic disk + handle crops, stage timings, rim-size cut-quality check).

- Measured on LowerJaw 7mm crops (55-67k faces): disk `build_uv_crop` 1.25s→0.45s, handle 6.4s→1.9s, endpoint serialization ~1.6s→0.3s, `mesh.adjacency` 2.25s→0.13s (`face_adjacency_pairs` + csgraph connected components).
- Three separate cost centers, none was `igl.harmonic` (0.08s): `igl.principal_curvature` (0.8s → replaced by smoothed cotan mean curvature, corr 0.89 — if the user says curvature viz looks off, fallback is `principal_curvature(v, f, radius=3)` at 0.6s/corr 0.93); FastAPI `jsonable_encoder` on the 12MB response (1.3s → bypassed with `json.dumps` + `Response`, `response_model=None`); pure-Python edge loops (vectorized via int64 edge codes; NEVER `np.unique(axis=0)` on edge rows — ~10x slower than unique on encoded codes).
- E2E after: disk uv-crop 1.0s, handle 2.7s over HTTP. Cold first request ~8.5s because `_scan_cases` parses BOTH jaw OBJs (3.5s each, Python line loop) — caching parsed arrays as .npz is a known idea.
- Remaining ideas (in PERFORMANCE.md): server-side crop cache for `/project-polygon` (client re-uploads 12MB crop per polygon), batched scipy csgraph Dijkstra for the remaining ~1s of handle search, binary/typed-array transport, orjson, faster OBJ parse. Multiprocessing deliberately rejected (IPC cost, work is C-sparse-algebra or sequential graph search).

See [[teeth3-topology-repair]] for the homology-signature prefilter design and its boundary-edge caveat.
