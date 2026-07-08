# Tooth Segmentation UV Prototype

Prototype for annotating individual teeth by selecting a rough 3D crop,
flattening it with harmonic UV mapping, drawing a 2D polygon, and projecting
the exact boundary back to the original intraoral scan mesh.

## Run

```bash
uv sync
uv run teeth3
```

Open `http://127.0.0.1:8000`.

Input cases are discovered from `in_data/<case-id>/Data.obj`. Annotations are
saved under `annotations/<case-id>.json`.
