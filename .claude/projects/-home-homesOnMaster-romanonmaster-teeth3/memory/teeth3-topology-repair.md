---
name: teeth3-topology-repair
description: Design of the handle/tunnel repair pipeline (app/topology.py) added 2026-07-18
metadata:
  type: project
---

Design for non-disk crops (gaps between glued teeth), implemented 2026-07-18:

- `app/topology.py::make_disk`: fill extra boundary loops with virtual centroid fans ("hole" patches); while genus > 0, find shortest non-separating cycle on real edges (avoiding outer boundary + virtual vertices), cut with `igl.cut_mesh`, fill both rims ("handle" patches). Virtual faces/vertices are tracked via `vertex_source == -1`.
- Cycle search: phase 1 = tree-cotree fundamental cycles (LCA-trimmed; dual forest built Kruskal-style crossing non-allowed edges first, otherwise boundary collar eats the leftover edges). Phase 1.5 = multi-scale waist probes: Dijkstras from fundamental-cycle vertices with small artificial bounds (24/72/216 × median edge) — waists are physically small so candidate lists stay tiny. Phase 2 = iterative tightening descent from vertices on the current best cycle. Separation test = TWO-SIDED alternating flood (either side exhausting ⇒ separating) — one-sided flood explores the whole mesh for tiny cycles and cost minutes.
- CRITICAL lesson (2026-07-18): never cap the sorted candidate list in `_best_cycle_through` — the descent relies on candidates just *below* the bound (slightly-shorter versions of the current cycle) which sort last; a cap of 500 silently degraded cuts from 34-vertex waists to 892+/4143-vertex monsters (user saw mostly hatched UV). With the two-sided flood, uncapped iteration is affordable (~6s per handle crop, 0.1-0.3% hatched UV area).
- Rim vertices of existing fill patches must be in the forbidden set for later cuts, or a second cut slices through fan faces and leaves rim vertices attached only to virtual faces (nulls in projection).
- `project_polygon_to_surface` merges the UV polygon with virtual patches: crossings are rerouted along the shorter 3D rim arc; fully-enclosed patches contribute their rim as an extra closed loop. exact_boundary points carry `loop` (int) and `polygon_index` (int|null) fields; the flat list format is kept so shared-boundary reuse indexing still works. Frontend groups by `loop` when drawing 3D boundaries and splits neighbor-boundary runs on loop changes.
- UV view renders virtual faces hatched (`drawVirtualFaces`), rims dashed (orange=handle cut, gray=filled hole), same rims drawn on the 3D mesh (`renderCropRims3d`).

**Why:** the tooth boundary genuinely passes through the tunnel waist, so cutting at the shortest loop puts the seam exactly where annotations need to meet.
**How to apply:** synthetic tests in `tests/test_topology.py` (torus, grids with holes). See [[teeth3-project-overview]].
