from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CaseInfo(BaseModel):
    id: str
    jaw: str
    name: str
    folder: str
    obj_url: str
    mtl_url: str | None
    texture_urls: list[str]
    face_count: int
    vertex_count: int
    has_annotation: bool


class MeshMeta(BaseModel):
    case_id: str
    jaw: str
    face_count: int
    vertex_count: int
    bounds_min: list[float]
    bounds_max: list[float]
    center: list[float]
    radius: float
    occlusal_direction: list[float]
    up: list[float]
    materials: dict[str, str | None]


class CropRequest(BaseModel):
    hit_face_id: int
    hit_point: list[float] = Field(min_length=3, max_length=3)
    view_direction: list[float] = Field(min_length=3, max_length=3)
    radius_mm: float = Field(gt=0)
    # Instances the client is holding, which is not the same as the instances on disk:
    # recording a tooth keeps it in the browser until the annotation is saved. The
    # neighbouring boundaries a crop has to cut on come from here when it is supplied, so
    # the tooth next door counts the moment it is drawn rather than the moment it is saved.
    instances: list[dict[str, Any]] = Field(default_factory=list)


class CropPreview(BaseModel):
    selected_face_ids: list[int]
    face_count: int
    vertex_count: int
    ok: bool
    message: str | None = None


class StrokePoint(BaseModel):
    """One point of a drawn curve, on the crop's local indices.

    Points that sit exactly on an edge carry a zero barycentric coordinate; the tracer
    emits those twice, once per adjoining face, so the region solver can match the two
    sides of the edge without a tolerance.
    """

    face: int
    bary: list[float] = Field(min_length=3, max_length=3)


class RegionRequest(BaseModel):
    crop_token: str
    strokes: list[list[StrokePoint]] = Field(default_factory=list)


class InstanceRequest(RegionRequest):
    component: int


class AnnotationInstance(BaseModel):
    """A saved tooth.

    `strokes` is the record of what was actually drawn -- exact points on the original
    scan -- and is the source of truth. `surface_labels` and `partial_faces` are the
    discretisation of that curve onto triangles: whole faces, then the fraction of each
    cut face that falls inside. Keeping both means an export can be regenerated at any
    resolution without asking the annotator to draw again.
    """

    id: str
    created_at: str
    crop: dict[str, Any]
    strokes: list[dict[str, Any]] = Field(default_factory=list)
    surface_labels: list[int] = Field(default_factory=list)
    partial_faces: list[dict[str, Any]] = Field(default_factory=list)
    area_mm2: float = 0.0
    touches_crop_border: bool = False


class AnnotationPayload(BaseModel):
    version: int = 3
    case_id: str
    jaw: str
    instances: list[AnnotationInstance] = Field(default_factory=list)
    updated_at: str | None = None
