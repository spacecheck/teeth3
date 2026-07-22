---
name: teeth3-project-overview
description: What the teeth3 tool is, the annotation workflow, and key data facts
metadata:
  type: project
---

teeth3 is a FastAPI + vanilla-JS (three.js) prototype for annotating individual teeth on
intra-oral scan meshes (`in_data/LowerJaw`, `in_data/UpperJaw`, ~400-470k faces each).

Workflow (rebuilt 2026-07-21): user clicks a tooth in 3D → cylinder crop → user drags
directly on the 3D crop to draw curves on the surface → the curves cut the crop into
regions → user clicks the region that is the tooth → saved. Curvature shading is important
(it marks the gingival margin and interdental contacts). Annotations are JSON per case in
`annotations/`.

Key facts:
- Crops at 7 mm radius contain ~85k faces; mesh resolution is very high (~0.1 mm edges).
- Server runs on port 8080 (user changed from 8000).
- App venv is `.venv` (python 3.13, igl, shapely, numpy); run tests with
  `.venv/bin/python -m pytest tests/ -q`.
- Python stdout is block-buffered when redirected — use `python -u` for background runs.
- **The sandbox cannot bind ports**: binding fails with EADDRINUSE on every port tried,
  and a plain `curl localhost:<port>` is answered by an interceptor rather than by the
  app, which looks confusingly like a running server. Verify the API in-process (FastAPI
  `TestClient`) instead. A real server answering on 8080 is the *user's* own, running
  whatever code it was started with — check `/openapi.json` before believing it.

See [[teeth3-mesh-annotation]] for how drawing on the mesh works and the leak modes it is
built around.
