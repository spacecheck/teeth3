from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi import HTTPException

from app import main
from app.main import _load_mesh, build_instance, crop_preview, make_crop, regions, save_annotation
from app.models import AnnotationInstance, AnnotationPayload, CropRequest, InstanceRequest, RegionRequest

# The endpoints are called directly rather than over HTTP: starlette's TestClient needs an
# extra dependency, and everything worth testing here -- request models, the crop cache,
# the arrangement, the id mapping -- is on this side of the routing layer.
CASE = "LowerJaw"


def _body(response) -> dict:
    return json.loads(response.body)


def crop_request() -> CropRequest:
    mesh = _load_mesh(CASE)
    face = len(mesh.faces) // 2
    return CropRequest(
        hit_face_id=face,
        # A real point on that face, so the crop cylinder actually contains it.
        hit_point=[float(value) for value in mesh.centroids[face]],
        view_direction=[0.0, 0.0, 1.0],
        radius_mm=3.0,
    )


@pytest.fixture(scope="module")
def crop() -> dict:
    request = crop_request()
    preview = _body(crop_preview(CASE, request))
    assert preview["ok"], preview
    return _body(make_crop(CASE, request))


def vertex_link_stroke(crop: dict) -> tuple[list[dict], list[int]]:
    """A closed curve through the midpoints of every edge radiating from one vertex.

    Walking the fan of faces around an interior vertex gives a loop whose enclosed area is
    known exactly: the chord across each incident face cuts off the corner at the vertex,
    which is a quarter of that face. That makes it a real end-to-end check of the coverage
    arithmetic on actual scan geometry, not just of the plumbing.
    """
    faces = crop["local_faces"]
    neighbors = crop["face_neighbors"]

    incident: dict[int, list[int]] = {}
    for index, face in enumerate(faces):
        for vertex in face:
            incident.setdefault(vertex, []).append(index)

    for vertex, fan in incident.items():
        if len(fan) < 4:
            continue
        walk = _walk_fan(faces, neighbors, vertex, fan[0])
        if walk is None or len(walk) != len(fan):
            continue
        points: list[dict] = []
        for face in walk:
            corner = faces[face].index(vertex)
            points.append({"face": face, "bary": _edge_midpoint((corner + 2) % 3)})
            points.append({"face": face, "bary": _edge_midpoint(corner)})
        return points, walk
    raise AssertionError("no closed vertex fan found in the crop")


def _walk_fan(faces: list, neighbors: list, vertex: int, start: int) -> list[int] | None:
    walk = [start]
    face = start
    while True:
        corner = faces[face].index(vertex)
        nxt = neighbors[face][corner]
        if nxt < 0 or vertex not in faces[nxt]:
            return None
        if nxt == start:
            return walk
        if len(walk) > 64:
            return None
        walk.append(nxt)
        face = nxt


def _edge_midpoint(edge: int) -> list[float]:
    bary = [0.0, 0.0, 0.0]
    bary[edge] = 0.5
    bary[(edge + 1) % 3] = 0.5
    return bary


def test_crop_payload_is_self_consistent(crop: dict) -> None:
    assert crop["token"]
    assert crop["face_count"] == len(crop["local_faces"]) == len(crop["original_face_ids"])
    assert crop["vertex_count"] == len(crop["local_vertices"]) == len(crop["curvature"])
    assert len(crop["face_neighbors"]) == crop["face_count"]
    assert len(crop["texture_uvs"]) == crop["face_count"]
    assert -1.0 <= min(crop["curvature"]) and max(crop["curvature"]) <= 1.0


def test_no_strokes_leaves_one_region(crop: dict) -> None:
    body = _body(regions(CASE, RegionRequest(crop_token=crop["token"], strokes=[])))
    assert body["component_count"] == 1
    assert body["cut_faces"] == []


def test_vertex_link_encloses_a_quarter_of_each_incident_face(crop: dict) -> None:
    stroke, fan = vertex_link_stroke(crop)
    body = _body(regions(CASE, RegionRequest(crop_token=crop["token"], strokes=[stroke])))

    assert body["component_count"] == 2
    enclosed = int(np.argmin(body["component_area"]))
    vertices = np.asarray(crop["local_vertices"])
    corners = vertices[np.asarray(crop["local_faces"])[fan]]
    areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    assert body["component_area"][enclosed] == pytest.approx(areas.sum() / 4, rel=1e-6)

    # The loop lies wholly inside the incident faces, so it cuts exactly those and nothing
    # is left over whole on the inside.
    assert {cut["face"] for cut in body["cut_faces"]} == set(fan)
    for cut in body["cut_faces"]:
        assert sum(part["fraction"] for part in cut["parts"]) == pytest.approx(1.0, abs=1e-9)


def test_instance_carries_original_ids_and_partial_coverage(crop: dict) -> None:
    stroke, _fan = vertex_link_stroke(crop)
    solved = _body(regions(CASE, RegionRequest(crop_token=crop["token"], strokes=[stroke])))
    enclosed = int(np.argmin(solved["component_area"]))

    instance = _body(build_instance(
        CASE,
        InstanceRequest(crop_token=crop["token"], strokes=[stroke], component=enclosed),
    ))

    assert instance["partial_faces"], "the enclosing loop cuts faces, so there must be partial coverage"
    assert instance["area_mm2"] > 0
    original = set(crop["original_face_ids"])
    assert all(item["face_id"] in original for item in instance["partial_faces"])
    assert all(0 < item["fraction"] <= 1 for item in instance["partial_faces"])
    for point in instance["strokes"][0]["points"]:
        assert point["face_id"] in original
        assert len(point["barycentric"]) == 3
        assert len(point["xyz"]) == 3


def test_expired_crop_token_is_reported() -> None:
    with pytest.raises(HTTPException) as raised:
        regions(CASE, RegionRequest(crop_token="deadbeef", strokes=[]))
    assert raised.value.status_code == 404
    assert "re-click" in raised.value.detail


def test_an_unsaved_instance_still_bounds_the_next_crop(crop: dict) -> None:
    """A tooth recorded a minute ago has to bound the next one, saved to disk or not.

    Recording an instance keeps it in the browser; the annotation file is only written when
    the whole annotation is saved. Deriving the neighbouring boundaries from the file alone
    means that between recording a tooth and saving, the tooth next door has nothing to
    share a border with -- no cutting, and nothing to snap to. The client therefore sends
    what it is holding, and that is what the crop uses.
    """
    stroke, _fan = vertex_link_stroke(crop)
    solved = _body(regions(CASE, RegionRequest(crop_token=crop["token"], strokes=[stroke])))
    enclosed = int(np.argmin(solved["component_area"]))
    built = _body(build_instance(
        CASE,
        InstanceRequest(crop_token=crop["token"], strokes=[stroke], component=enclosed),
    ))

    # Nothing is written anywhere: this is the browser handing back what it holds.
    request = crop_request()
    request.instances = [{"id": "unsaved", "strokes": built["strokes"]}]
    fresh = _body(make_crop(CASE, request))

    assert fresh["neighbor_strokes"], "an unsaved instance should still reach the next crop"
    body = _body(regions(CASE, RegionRequest(crop_token=fresh["token"], strokes=[])))
    assert body["component_count"] == 2, "and it should cut, not merely be drawn"


def test_a_saved_neighbour_boundary_cuts_the_next_crop(crop: dict, tmp_path, monkeypatch) -> None:
    """Teeth touch, so the tooth next door is bounded by the one already annotated.

    The neighbour's outline is stored as points on the original scan, so it reappears in
    any later crop that covers it -- and it has to *cut* there, not merely be drawn. This
    saves one instance and then re-crops the same spot: with no lines drawn at all, the
    saved boundary alone should already split the crop in two.
    """
    stroke, _fan = vertex_link_stroke(crop)
    solved = _body(regions(CASE, RegionRequest(crop_token=crop["token"], strokes=[stroke])))
    enclosed = int(np.argmin(solved["component_area"]))
    built = _body(build_instance(
        CASE,
        InstanceRequest(crop_token=crop["token"], strokes=[stroke], component=enclosed),
    ))

    monkeypatch.setattr(main, "ANNOTATION_DIR", tmp_path)
    save_annotation(CASE, AnnotationPayload(
        case_id=CASE,
        jaw="lower",
        instances=[AnnotationInstance(id="neighbour", created_at="2026-07-21T00:00:00Z", crop={}, **built)],
    ))

    fresh = _body(make_crop(CASE, crop_request()))
    assert fresh["neighbor_strokes"], "the saved outline should reappear in a crop that covers it"

    body = _body(regions(CASE, RegionRequest(crop_token=fresh["token"], strokes=[])))
    assert body["component_count"] == 2, "the neighbour's boundary should cut the crop on its own"
    assert body["cut_faces"], "and it should cut faces, not just be carried along"
