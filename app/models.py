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


class CropPreview(BaseModel):
    selected_face_ids: list[int]
    face_count: int
    vertex_count: int
    boundary_loop_count: int
    handle_count: int = 0
    hole_count: int = 0
    ok_for_uv: bool
    message: str | None = None


class UVCropResponse(CropPreview):
    local_vertices: list[list[float]]
    local_faces: list[list[int]]
    original_vertex_ids: list[int]
    original_face_ids: list[int]
    uv: list[list[float]]
    texture_uvs: list[list[list[float | None]]]
    face_materials: list[str | None]
    curvature: list[float]
    virtual_faces: list[list[int]] = Field(default_factory=list)
    virtual_patches: list[dict[str, Any]] = Field(default_factory=list)
    holes_filled: int = 0
    handles_cut: int = 0
    neighbor_boundaries: list[dict[str, Any]] = Field(default_factory=list)


class AnnotationInstance(BaseModel):
    id: str
    created_at: str
    crop: dict[str, Any]
    uv_polygon: list[list[float]]
    exact_boundary: list[dict[str, Any]]
    surface_labels: list[int]
    reused_segments: list[dict[str, Any]] = Field(default_factory=list)


class AnnotationPayload(BaseModel):
    version: int = 2
    case_id: str
    jaw: str
    instances: list[AnnotationInstance] = Field(default_factory=list)
    updated_at: str | None = None


class ProjectPolygonRequest(BaseModel):
    crop: UVCropResponse
    uv_polygon: list[list[float]]
    reused_segments: list[dict[str, Any]] = Field(default_factory=list)
