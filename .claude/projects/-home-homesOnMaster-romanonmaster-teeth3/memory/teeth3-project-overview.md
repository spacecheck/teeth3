---
name: teeth3-project-overview
description: What the teeth3 tool is, the annotation workflow, and key data facts
metadata:
  type: project
---

teeth3 is a FastAPI + vanilla-JS (three.js) prototype for annotating individual teeth on intra-oral scan meshes (`in_data/LowerJaw`, `in_data/UpperJaw`, ~400-470k faces each). Workflow: user clicks a tooth in 3D → cylinder crop → harmonic UV flattening (libigl) → user draws a polygon on the flat UV view (curvature visualization is important) → polygon is projected back to exact_boundary points (face_id + barycentric) and surface_labels (face ids). Annotations stored as JSON per case in `annotations/`.

Key facts learned 2026-07-18:
- Crops at 7 mm radius contain ~45-90k faces; mesh resolution is very high.
- Teeth are usually glued together in the scan (crop = disk), but gaps between glued teeth create tunnels: extra boundary loops when the crop cylinder slices the tunnel, or genus ≥ 1 handles when the tunnel is inside the crop. Random sampling showed these are common, genus up to 2-3.
- Server runs on port 8080 (user changed from 8000).
- App venv is `.venv` (python 3.13, igl, shapely, numpy); run tests with `.venv/bin/python -m pytest tests/ -q`.
- Python stdout is block-buffered when redirected — use `python -u` for background profiling runs.

See [[teeth3-topology-repair]] for the handle/hole repair design.
