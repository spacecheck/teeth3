from __future__ import annotations

import json
import socket
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from .crop import (
    Crop,
    CropCache,
    build_crop,
    face_materials_for_crop,
    neighbor_strokes,
    texture_uvs_for_crop,
)
from .mesh import ObjMesh, compact_submesh, parse_obj, select_cylinder_crop
from .models import (
    AnnotationInstance,
    AnnotationPayload,
    CaseInfo,
    CropPreview,
    CropRequest,
    InstanceRequest,
    MeshMeta,
    RegionRequest,
)
from .regions import RegionSolution, solve_regions

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "in_data"
ANNOTATION_DIR = ROOT / "annotations"
STATIC_DIR = ROOT / "static"

app = FastAPI(title="Tooth Segmentation Prototype")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_crops = CropCache()
# Saving re-solves the same strokes the client just previewed, so the last solution is
# kept around; the arrangement is the expensive part of the round trip.
_last_solution: dict[str, Any] = {}


def _case_dir(case_id: str) -> Path:
    if "/" in case_id or "\\" in case_id or case_id in {"", ".", ".."}:
        raise HTTPException(status_code=404, detail="Case not found")
    case_dir = DATA_DIR / case_id
    if not case_dir.is_dir():
        raise HTTPException(status_code=404, detail="Case not found")
    return case_dir


def _annotation_path(case_id: str) -> Path:
    return ANNOTATION_DIR / f"{case_id}.json"


def _infer_jaw(case_id: str) -> str:
    lowered = case_id.lower()
    if "upper" in lowered:
        return "upper"
    if "lower" in lowered:
        return "lower"
    return "unknown"


@lru_cache(maxsize=16)
def _load_mesh(case_id: str) -> ObjMesh:
    return parse_obj(_case_dir(case_id) / "Data.obj")


def _scan_cases() -> list[CaseInfo]:
    if not DATA_DIR.exists():
        return []
    cases: list[CaseInfo] = []
    for folder in sorted(path for path in DATA_DIR.iterdir() if path.is_dir()):
        obj = folder / "Data.obj"
        if not obj.exists():
            continue
        mesh = _load_mesh(folder.name)
        mtl_files = sorted(folder.glob("*.mtl"))
        textures = sorted(
            file.name
            for pattern in ("*.jpg", "*.jpeg", "*.png")
            for file in folder.glob(pattern)
        )
        case_id = folder.name
        cases.append(
            CaseInfo(
                id=case_id,
                jaw=_infer_jaw(case_id),
                name=case_id,
                folder=str(folder.relative_to(ROOT)),
                obj_url=f"/assets/{case_id}/Data.obj",
                mtl_url=f"/assets/{case_id}/{mtl_files[0].name}" if mtl_files else None,
                texture_urls=[f"/assets/{case_id}/{name}" for name in textures],
                face_count=int(len(mesh.faces)),
                vertex_count=int(len(mesh.vertices)),
                has_annotation=_annotation_path(case_id).exists(),
            )
        )
    return cases


def _get_case(case_id: str) -> CaseInfo:
    for case in _scan_cases():
        if case.id == case_id:
            return case
    raise HTTPException(status_code=404, detail="Case not found")


def _read_annotation(case_id: str) -> AnnotationPayload:
    case = _get_case(case_id)
    path = _annotation_path(case_id)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload.setdefault("version", 3)
        payload.setdefault("instances", [])
        payload["case_id"] = case.id
        payload["jaw"] = case.jaw
        return AnnotationPayload(**payload)
    return AnnotationPayload(case_id=case.id, jaw=case.jaw, instances=[])


def _mesh_meta(case_id: str) -> MeshMeta:
    case = _get_case(case_id)
    mesh = _load_mesh(case_id)
    bounds_min = mesh.vertices.min(axis=0)
    bounds_max = mesh.vertices.max(axis=0)
    center = (bounds_min + bounds_max) * 0.5
    radius = float(np.linalg.norm(bounds_max - bounds_min) * 0.5)
    direction = np.array([0.0, 0.0, 1.0 if case.jaw == "lower" else -1.0])
    return MeshMeta(
        case_id=case.id,
        jaw=case.jaw,
        face_count=int(len(mesh.faces)),
        vertex_count=int(len(mesh.vertices)),
        bounds_min=[float(x) for x in bounds_min],
        bounds_max=[float(x) for x in bounds_max],
        center=[float(x) for x in center],
        radius=radius,
        occlusal_direction=[float(x) for x in direction],
        up=[0.0, 1.0, 0.0],
        materials={name: (f"/assets/{case_id}/{texture}" if texture else None) for name, texture in mesh.materials.items()},
    )


def _make_preview(mesh: ObjMesh, original_face_ids: np.ndarray) -> CropPreview:
    vertex_count = 0
    if len(original_face_ids):
        local_vertices, _local_faces, _ids = compact_submesh(mesh, original_face_ids)
        vertex_count = len(local_vertices)
    ok = len(original_face_ids) >= 4
    return CropPreview(
        selected_face_ids=np.asarray(original_face_ids).tolist(),
        face_count=int(len(original_face_ids)),
        vertex_count=int(vertex_count),
        ok=ok,
        message=None if ok else "Crop is too small; increase the radius.",
    )


def _select_crop(case_id: str, payload: CropRequest) -> np.ndarray:
    mesh = _load_mesh(case_id)
    try:
        return select_cylinder_crop(
            mesh,
            payload.hit_face_id,
            np.asarray(payload.hit_point, dtype=np.float64),
            np.asarray(payload.view_direction, dtype=np.float64),
            payload.radius_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _require_crop(token: str) -> Crop:
    crop = _crops.get(token)
    if crop is None:
        raise HTTPException(status_code=404, detail="Crop expired; re-click the tooth to make a new one")
    return crop


def _solution_for(payload: RegionRequest) -> tuple[Crop, RegionSolution]:
    crop = _require_crop(payload.crop_token)
    strokes = [[point.model_dump() for point in stroke] for stroke in payload.strokes]
    key = json.dumps([payload.crop_token, strokes], separators=(",", ":"))
    if _last_solution.get("key") == key:
        return crop, _last_solution["solution"]
    # The neighbour's boundary cuts as well, so a tooth against an annotated one needs no
    # line drawn along the contact -- and cannot be given one that disagrees with it.
    cutting = strokes + [item["points"] for item in crop.neighbor_strokes]
    solution = solve_regions(crop.local_vertices, crop.local_faces, crop.face_neighbors, cutting)
    _last_solution.clear()
    _last_solution.update({"key": key, "solution": solution})
    return crop, solution


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/cases", response_model=list[CaseInfo])
def list_cases() -> list[CaseInfo]:
    return _scan_cases()


@app.get("/api/cases/{case_id}/mesh-meta", response_model=MeshMeta)
def get_mesh_meta(case_id: str) -> MeshMeta:
    return _mesh_meta(case_id)


@app.post("/api/cases/{case_id}/crop-preview", response_model=None)
def crop_preview(case_id: str, payload: CropRequest) -> Response:
    _get_case(case_id)
    mesh = _load_mesh(case_id)
    preview = _make_preview(mesh, _select_crop(case_id, payload))
    # Serialized directly: FastAPI's jsonable_encoder is slower than the crop itself
    # on payloads with tens of thousands of face ids.
    return Response(json.dumps(preview.model_dump()), media_type="application/json")


@app.post("/api/cases/{case_id}/crop", response_model=None)
def make_crop(case_id: str, payload: CropRequest) -> Response:
    _get_case(case_id)
    mesh = _load_mesh(case_id)
    original_face_ids = _select_crop(case_id, payload)
    preview = _make_preview(mesh, original_face_ids)
    if not preview.ok:
        raise HTTPException(status_code=400, detail=preview.message)
    annotation = {"instances": payload.instances} if payload.instances else _read_annotation(case_id).model_dump()
    try:
        crop = build_crop(mesh, original_face_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Kept on the crop rather than only sent to the client, because every later solve
    # against this token has to cut on them too.
    crop = _crops.put(replace(crop, neighbor_strokes=neighbor_strokes(annotation, crop)))
    body = {
        "token": crop.token,
        "face_count": int(len(crop.local_faces)),
        "vertex_count": int(len(crop.local_vertices)),
        "local_vertices": crop.local_vertices.tolist(),
        "local_faces": crop.local_faces.tolist(),
        "face_neighbors": crop.face_neighbors.tolist(),
        "original_vertex_ids": crop.original_vertex_ids.tolist(),
        "original_face_ids": crop.original_face_ids.tolist(),
        "curvature": crop.curvature.tolist(),
        "texture_uvs": texture_uvs_for_crop(mesh, crop.original_face_ids),
        "face_materials": face_materials_for_crop(mesh, crop.original_face_ids),
        "neighbor_strokes": crop.neighbor_strokes,
    }
    return Response(json.dumps(body), media_type="application/json")


@app.post("/api/cases/{case_id}/regions", response_model=None)
def regions(case_id: str, payload: RegionRequest) -> Response:
    _get_case(case_id)
    _crop, solution = _solution_for(payload)
    return Response(json.dumps(solution.to_payload()), media_type="application/json")


@app.post("/api/cases/{case_id}/instance", response_model=None)
def build_instance(case_id: str, payload: InstanceRequest) -> Response:
    _get_case(case_id)
    crop, solution = _solution_for(payload)
    if not 0 <= payload.component < solution.component_count:
        raise HTTPException(status_code=400, detail="No such region")
    return Response(json.dumps(_instance_body(crop, solution, payload)), media_type="application/json")


def _instance_body(crop: Crop, solution: RegionSolution, payload: InstanceRequest) -> dict[str, Any]:
    component = payload.component
    whole = np.flatnonzero(solution.face_component == component)
    partial = [
        {"face_id": int(crop.original_face_ids[cut["face"]]), "fraction": part["fraction"]}
        for cut in solution.cut_faces
        for part in cut["parts"]
        if part["component"] == component and part["fraction"] > 0.0
    ]
    return {
        "strokes": [{"points": _stroke_points(crop, stroke)} for stroke in payload.strokes],
        "surface_labels": crop.original_face_ids[whole].tolist(),
        "partial_faces": partial,
        "area_mm2": float(solution.component_area[component]),
        "touches_crop_border": bool(solution.component_touches_border[component]),
    }


def _stroke_points(crop: Crop, stroke: list[Any]) -> list[dict[str, Any]]:
    """Local (face, barycentric) -> the same point on the original scan, plus its xyz.

    The barycentric pair is what survives a re-crop; xyz is carried alongside so the scan
    view can draw a saved outline without rebuilding the crop it came from.
    """
    points: list[dict[str, Any]] = []
    for point in stroke:
        face = int(point.face)
        if not 0 <= face < len(crop.local_faces):
            continue
        bary = np.asarray(point.bary, dtype=np.float64)
        corners = crop.local_vertices[crop.local_faces[face]]
        points.append(
            {
                "face_id": int(crop.original_face_ids[face]),
                "barycentric": [float(value) for value in bary],
                "xyz": [float(value) for value in bary @ corners],
            }
        )
    return points


@app.get("/api/cases/{case_id}/annotation", response_model=AnnotationPayload)
def get_annotation(case_id: str) -> AnnotationPayload:
    return _read_annotation(case_id)


@app.post("/api/cases/{case_id}/annotation", response_model=AnnotationPayload)
def save_annotation(case_id: str, payload: AnnotationPayload) -> AnnotationPayload:
    case = _get_case(case_id)
    if payload.case_id != case.id:
        raise HTTPException(status_code=400, detail="Annotation case_id does not match URL")
    payload.version = 3
    payload.jaw = case.jaw
    payload.updated_at = datetime.now(timezone.utc).isoformat()
    payload.instances = [AnnotationInstance(**item.model_dump()) for item in payload.instances]

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    destination = _annotation_path(case_id)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=ANNOTATION_DIR,
        prefix=f".{case_id}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload.model_dump(), handle, separators=(",", ":"))
        temp_name = handle.name
    Path(temp_name).replace(destination)
    return payload


@app.get("/assets/{case_id}/{asset_name:path}")
def get_asset(case_id: str, asset_name: str) -> FileResponse:
    case_dir = _case_dir(case_id)
    asset_path = (case_dir / asset_name).resolve()
    try:
        asset_path.relative_to(case_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Asset not found") from exc
    if not asset_path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(asset_path)


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def run() -> None:
    import uvicorn

    print("Serving Tooth Segmentation Prototype")
    print("Local: http://127.0.0.1:8080")
    print(f"LAN:   http://{_lan_ip()}:8080")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    run()
