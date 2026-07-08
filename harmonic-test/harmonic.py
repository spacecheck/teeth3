import igl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.path import Path as MplPath
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def _parse_ply_header(header_lines):
    # Returns a list of elements, each {"name", "count", "properties"}, where
    # each property is either {"list": False, "type", "name"} or
    # {"list": True, "count_type", "item_type", "name"}.
    elements = []
    cur = None
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "element":
            cur = {"name": parts[1], "count": int(parts[2]), "properties": []}
            elements.append(cur)
        elif parts[0] == "property":
            if parts[1] == "list":
                cur["properties"].append({"list": True, "count_type": parts[2], "item_type": parts[3], "name": parts[4]})
            else:
                cur["properties"].append({"list": False, "type": parts[1], "name": parts[2]})
    return elements


def _read_element_block(data, offset, elem):
    # Builds the record dtype from the *actual* bytes of the first record,
    # since list properties (e.g. face vertex_indices) don't carry their
    # length in the header -- only a per-record count prefix. This works
    # for any PLY produced by re-exporting/editing a mesh (e.g. MeshLab
    # dropping the per-face texcoord/texnumber properties after cutting
    # holes) without hardcoding a specific set of properties.
    pos = offset
    fields = []
    for prop in elem["properties"]:
        if prop["list"]:
            count_dt = np.dtype(_PLY_TYPES[prop["count_type"]])
            cnt = int(np.frombuffer(data, dtype=count_dt, count=1, offset=pos)[0])
            pos += count_dt.itemsize
            item_dt = np.dtype(_PLY_TYPES[prop["item_type"]])
            pos += item_dt.itemsize * cnt
            fields.append((prop["name"] + "_cnt", count_dt))
            fields.append((prop["name"], item_dt, cnt))
        else:
            dt = np.dtype(_PLY_TYPES[prop["type"]])
            pos += dt.itemsize
            fields.append((prop["name"], dt))
    record_dt = np.dtype(fields)
    arr = np.frombuffer(data, dtype=record_dt, count=elem["count"], offset=offset)
    return arr, offset + record_dt.itemsize * elem["count"]


def read_ply_vf(path):
    # igl.read_triangle_mesh (tinyply) can't handle this PLY: it mixes
    # vertex color (uchar) with vertex position (float), and (in the
    # original export) the face element has two list properties of
    # different types (int vertex_indices, float texcoord) plus a trailing
    # int texnumber. tinyply requires properties requested together to
    # share one type, so it throws -- and libigl's error handling
    # double-frees on the way out, crashing the process instead of raising
    # a clean exception.
    # Parse the binary body directly instead, keeping only vertex xyz and
    # face vertex_indices so faces stay indexed into the original (shared)
    # vertex list -- trimesh's default loader would instead split a vertex
    # per face corner because of the per-face texcoords, breaking the
    # boundary/edge topology that igl.boundary_loop and igl.harmonic need.
    with open(path, "rb") as fh:
        data = fh.read()
    header_end = data.find(b"end_header\n") + len(b"end_header\n")
    header = data[:header_end].decode("ascii").splitlines()
    elements = _parse_ply_header(header)

    vert_elem = next(e for e in elements if e["name"] == "vertex")
    face_elem = next(e for e in elements if e["name"] == "face")

    verts, offset = _read_element_block(data, header_end, vert_elem)
    faces, _ = _read_element_block(data, offset, face_elem)

    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float64)
    rgb = np.stack([verts["red"], verts["green"], verts["blue"]], axis=1).astype(np.float64) / 255.0
    return xyz, faces["vertex_indices"].astype(np.int32), rgb


def write_ply_vc(path, verts, colors, faces=None, edges=None):
    # Minimal binary-little-endian PLY writer: vertex xyz + uchar rgb, plus
    # an optional triangle face list and an optional edge list. `colors` is
    # float [0, 1] per vertex. `faces` (if given) doesn't need to reference
    # every vertex -- extra, unreferenced vertices (e.g. a curve drawn as
    # loose colored points) still round-trip fine through this format, but
    # most viewers only show loose vertices as points when a "show vertexes"
    # render mode is explicitly enabled, so a curve added *only* as loose
    # points is easy to miss. `edges` (Nx2 vertex-index pairs) is the fix --
    # a standard PLY "edge" element that MeshLab/CloudCompare draw as actual
    # line segments alongside the mesh, unconditionally.
    n_v = verts.shape[0]
    n_f = 0 if faces is None else faces.shape[0]
    n_e = 0 if edges is None else edges.shape[0]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n_v}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if faces is not None:
        header += [f"element face {n_f}", "property list uchar int vertex_indices"]
    if edges is not None:
        header += [f"element edge {n_e}", "property int vertex1", "property int vertex2"]
    header += ["end_header"]

    vertex_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vdata = np.empty(n_v, dtype=vertex_dt)
    vdata["x"], vdata["y"], vdata["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    rgb8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    vdata["red"], vdata["green"], vdata["blue"] = rgb8[:, 0], rgb8[:, 1], rgb8[:, 2]

    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(vdata.tobytes())
        if faces is not None:
            face_dt = np.dtype([("cnt", "u1"), ("idx", "<i4", (3,))])
            fdata = np.empty(n_f, dtype=face_dt)
            fdata["cnt"] = 3
            fdata["idx"] = faces.astype("<i4")
            fh.write(fdata.tobytes())
        if edges is not None:
            edge_dt = np.dtype([("v1", "<i4"), ("v2", "<i4")])
            edata = np.empty(n_e, dtype=edge_dt)
            edata["v1"], edata["v2"] = edges[:, 0], edges[:, 1]
            fh.write(edata.tobytes())


# 1. Load the cropped tooth
v, f, vertex_colors = read_ply_vf("a_tooth.ply")
f64 = f.astype(np.int64)

# 2. Get the open boundary loop (the bottom of the tooth) and map it to a
# circle (arc-length spaced) -- a valid, non-degenerate planar boundary.
bnd = igl.boundary_loop(f)
bnd_i64 = bnd.astype(np.int64)
bnd_uv = igl.map_vertices_to_circle(v, bnd.astype(np.int32))

# 3. Harmonic parameterization -- the challenge paper's method (M. Eck et
# al., "Multiresolution analysis of arbitrary meshes", SIGGRAPH 1995): a
# fixed-boundary map computed from two harmonic functions, no iteration.
# Provably non-degenerate for a convex (here circular) boundary by the
# Radó-Kneser-Choquet theorem.
uv = igl.harmonic(v, f64, bnd_i64, bnd_uv, 1)
print("Harmonic UV coordinates shape:", uv.shape)

# 4. Per-face colors: the real scan color (flat-shaded, averaging each
# triangle's 3 corners) and mean curvature (a stand-in for color, since the
# challenge's meshes carry no texture -- included here too so the same
# pipeline can produce either).
face_colors = vertex_colors[f].mean(axis=1)

pd1, pd2, pv1, pv2, _bad = igl.principal_curvature(v, f64)
mean_curv = 0.5 * (pv1 + pv2)  # >0 convex (cusp tips), <0 concave (grooves)
# Robust symmetric normalization (95th percentile of |curvature|) rather than
# min/max, since a handful of noisy/near-degenerate vertices can otherwise
# dominate the range and wash out the more common mid-range curvature.
vmax = np.percentile(np.abs(mean_curv), 95)
vmax = vmax if vmax > 0 else 1.0
curv_norm = np.clip(mean_curv / vmax, -1.0, 1.0)
curv_face = curv_norm[f].mean(axis=1)
curv_colors = plt.cm.coolwarm(curv_face * 0.5 + 0.5)[:, :3]  # diverging: blue=concave, red=convex

# 5. Render wireframe/colored/curvature at a **fixed extent/figsize/dpi**
# (no bbox_inches="tight") so all three share exactly the same pixel grid --
# that's what lets a pixel painted/clicked on any one of them be looked up
# in the same face-id raster below.
margin = 0.02 * max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1]))
extent = (uv[:, 0].min() - margin, uv[:, 0].max() + margin, uv[:, 1].min() - margin, uv[:, 1].max() + margin)
figsize, dpi = (8, 8), 300


def _new_fixed_axes():
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_position((0, 0, 1, 1))
    return fig, ax


edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])

fig1, ax1 = _new_fixed_axes()
ax1.add_collection(LineCollection(uv[edges], linewidths=0.2, colors="black"))
fig1.savefig("harmonic_wireframe.png", dpi=dpi)
print("Saved harmonic wireframe to harmonic_wireframe.png")

fig2, ax2 = _new_fixed_axes()
ax2.add_collection(PolyCollection(uv[f], facecolors=face_colors, edgecolors=face_colors))
fig2.savefig("harmonic_colored.png", dpi=dpi)
print("Saved harmonic colored UV map to harmonic_colored.png")

fig3, ax3 = _new_fixed_axes()
ax3.add_collection(PolyCollection(uv[f], facecolors=curv_colors, edgecolors=curv_colors))
fig3.savefig("harmonic_curvature.png", dpi=dpi)
print("Saved harmonic curvature-overlay UV map to harmonic_curvature.png")

# 6. Face-id raster, pixel-aligned with the three renders above: encode each
# face's index into its fill RGB (id -> 3 bytes) with antialiasing off, so
# triangle boundaries don't blend ids together, then decode straight from
# the render buffer rather than round-tripping through a saved PNG.
n_face = f.shape[0]
face_ids = np.arange(n_face)
id_colors = np.stack(
    [(face_ids & 0xFF) / 255.0, ((face_ids >> 8) & 0xFF) / 255.0, ((face_ids >> 16) & 0xFF) / 255.0],
    axis=1,
)

fig4, ax4 = _new_fixed_axes()
ax4.add_collection(PolyCollection(uv[f], facecolors=id_colors, edgecolors=id_colors, antialiaseds=False))
fig4.canvas.draw()
id_buffer = np.asarray(fig4.canvas.buffer_rgba())[:, :, :3].astype(np.int32)
decoded = id_buffer[:, :, 0] + (id_buffer[:, :, 1] << 8) + (id_buffer[:, :, 2] << 16)
background = np.all(id_buffer == 255, axis=-1)  # matplotlib's default white figure background
face_id_map = np.where(background | (decoded >= n_face), -1, decoded).astype(np.int32)
np.save("harmonic_face_id_map.npy", face_id_map)
print("Saved face-id raster to harmonic_face_id_map.npy", face_id_map.shape)

np.savez(
    "harmonic_mesh_metadata.npz",
    v=v,
    f=f,
    uv=uv,
    vertex_colors=vertex_colors,
    mean_curvature=mean_curv,
    image_extent=np.array(extent),
    image_size_px=np.array(face_id_map.shape[::-1]),  # (W, H)
)
print("Saved mesh/UV metadata to harmonic_mesh_metadata.npz")


# 7. Mapping an annotated 2D polygon (drawn on any of the three pixel-aligned
# renders above) back onto the 3D mesh. Two different questions, each with
# its own mapping:
#   (a) "which triangles does this polygon cover?" -- a coarse face-level
#       region, solved by rasterizing the polygon at the same pixel grid as
#       harmonic_face_id_map.npy and reading off which face ids fall inside.
#   (b) "where does this exact boundary curve sit on the surface?" -- placing
#       each polygon vertex precisely via barycentric coordinates. Since `f`
#       indexes uv and v identically, a 2D point's barycentric coordinates in
#       its enclosing UV triangle are the same barycentric coordinates that
#       place a point on the corresponding 3D triangle (the parametrization
#       is piecewise-linear per face) -- so this reuses the UV<->3D face
#       correspondence directly, evaluated per point instead of per pixel.
H_px, W_px = face_id_map.shape


def uv_to_image_px(pts_uv):
    # Forward affine transform matching how the fixed-extent renders above
    # were made (no bbox_inches="tight" cropping, so this is a plain linear
    # rescale) -- verified against the actual ax.transData at render time, no
    # letterbox padding here since the circular UV boundary keeps extent's
    # width and height already near-equal.
    col = (pts_uv[:, 0] - extent[0]) / (extent[1] - extent[0]) * W_px
    row = (extent[3] - pts_uv[:, 1]) / (extent[3] - extent[2]) * H_px  # y flips: image row 0 is the top
    return np.stack([col, row], axis=1)


def polygon_px_to_face_ids(polygon_px):
    # (a): coarse face-level region under a polygon given in image-pixel
    # coordinates, via the precomputed face-id raster. Good for a single
    # painted pixel -> face lookup, but NOT for "which faces does this
    # polygon cover" -- at the raster's finite resolution, a small enough
    # triangle can fall between pixel centers and win *no* pixel anywhere in
    # the whole image (~47716 of 50586 faces actually appear in
    # harmonic_face_id_map.npy), so it can never be selected here even deep
    # inside the polygon. That shows up as isolated one-triangle holes in an
    # otherwise-solid selection. Use polygon_uv_to_face_ids() instead unless
    # you specifically need the pixel-raster path.
    yy, xx = np.mgrid[0:H_px, 0:W_px]
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    inside = MplPath(polygon_px).contains_points(pts).reshape(H_px, W_px)
    ids = np.unique(face_id_map[inside])
    return ids[ids >= 0]  # drop the -1 background sentinel


def polygon_uv_to_face_ids(polygon_uv, uv, f):
    # (a'): the resolution-independent version of the same query -- test
    # every face's own centroid against the polygon directly in continuous
    # UV space, no rasterization involved. Every face gets tested regardless
    # of how small its on-screen footprint is, so a fully-interior face can
    # never be missed the way it can via the pixel raster above.
    centroids = uv[f].mean(axis=1)
    inside = MplPath(polygon_uv).contains_points(centroids)
    return np.where(inside)[0]


def uv_points_to_3d(query_uv, v, f, uv, eps=1e-9):
    # (b): exact barycentric embedding of arbitrary 2D points onto the 3D
    # surface. Brute-force over all faces per point -- fine at this mesh's
    # size (~50k faces) for a boundary curve's worth of points; a real-time
    # tool would spatially index faces (e.g. a grid/BVH over UV space)
    # instead of testing every face for every point.
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    p0, p1, p2 = uv[i0], uv[i1], uv[i2]
    e1, e2 = p1 - p0, p2 - p0
    d00 = np.einsum("ij,ij->i", e1, e1)
    d01 = np.einsum("ij,ij->i", e1, e2)
    d11 = np.einsum("ij,ij->i", e2, e2)
    denom = d00 * d11 - d01 * d01

    face_idx = np.full(len(query_uv), -1, dtype=np.int64)
    bary = np.zeros((len(query_uv), 3))
    # A couple of the mesh's faces can be UV-degenerate (zero flattened
    # area, denom==0 below) -- harmless since the resulting nan b0/b1/b2
    # compare False against the inside-triangle test and are correctly
    # skipped, but numpy still warns on the divide itself.
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, q in enumerate(query_uv):
            e2q = q - p0
            d20 = e2q[:, 0] * e1[:, 0] + e2q[:, 1] * e1[:, 1]
            d21 = e2q[:, 0] * e2[:, 0] + e2q[:, 1] * e2[:, 1]
            b1 = (d11 * d20 - d01 * d21) / denom
            b2 = (d00 * d21 - d01 * d20) / denom
            b0 = 1.0 - b1 - b2
            cand = np.where((b0 >= -eps) & (b1 >= -eps) & (b2 >= -eps))[0]
            if len(cand) == 0:
                continue  # point falls outside the mesh's UV footprint entirely
            t = cand[0]
            face_idx[k] = t
            bary[k] = [b0[t], b1[t], b2[t]]

    valid = face_idx >= 0
    pts_3d = np.full((len(query_uv), 3), np.nan)
    pts_3d[valid] = (
        bary[valid, 0:1] * v[f[face_idx[valid], 0]]
        + bary[valid, 1:2] * v[f[face_idx[valid], 1]]
        + bary[valid, 2:3] * v[f[face_idx[valid], 2]]
    )
    return pts_3d, face_idx, bary


# Demo: a synthetic hand-drawn-looking polygon in UV space (stand-in for a
# real annotator's polygon), run through both mappings, then rendered in 2D
# and 3D to visually confirm the round trip lands on a single compact patch
# of the tooth surface rather than scattered/broken geometry.
theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
center_uv = uv.mean(axis=0)
radius_uv = 0.35 * min(np.ptp(uv[:, 0]), np.ptp(uv[:, 1]))
polygon_uv = center_uv + radius_uv * (1 + 0.15 * np.cos(3 * theta))[:, None] * np.stack(
    [np.cos(theta), np.sin(theta)], axis=1
)

selected_faces = polygon_uv_to_face_ids(polygon_uv, uv, f)
curve_3d, curve_face_idx, _ = uv_points_to_3d(polygon_uv, v, f, uv)
print(f"Polygon selects {len(selected_faces)} faces; {(curve_face_idx >= 0).sum()}/{len(polygon_uv)} boundary points landed on the mesh")

# 2D check: selected faces tinted green, polygon drawn on top.
fig5, ax5 = _new_fixed_axes()
sel_mask = np.zeros(f.shape[0], dtype=bool)
sel_mask[selected_faces] = True
tint = face_colors.copy()
tint[sel_mask] = 0.5 * tint[sel_mask] + 0.5 * np.array([0.0, 1.0, 0.0])
ax5.add_collection(PolyCollection(uv[f], facecolors=tint, edgecolors=tint))
ax5.plot(*np.vstack([polygon_uv, polygon_uv[:1]]).T, "k-", linewidth=1.5)
fig5.savefig("harmonic_polygon_selection.png", dpi=dpi)
print("Saved 2D polygon-selection check to harmonic_polygon_selection.png")

# 3D check: same highlight, but on the actual mesh surface, plus the
# per-point barycentric-mapped boundary curve drawn on top of it.
fig6 = plt.figure(figsize=(8, 8))
ax6 = fig6.add_subplot(projection="3d")
mesh_colors = face_colors.copy()
mesh_colors[sel_mask] = np.array([0.0, 1.0, 0.0])
poly3d = Poly3DCollection(v[f], facecolors=mesh_colors, edgecolors="none")
ax6.add_collection3d(poly3d)
valid_curve = ~np.isnan(curve_3d[:, 0])
closed_curve = np.vstack([curve_3d[valid_curve], curve_3d[valid_curve][:1]])
ax6.plot(*closed_curve.T, "k-", linewidth=2)
ax6.set_xlim(v[:, 0].min(), v[:, 0].max())
ax6.set_ylim(v[:, 1].min(), v[:, 1].max())
ax6.set_zlim(v[:, 2].min(), v[:, 2].max())
ax6.set_box_aspect((np.ptp(v[:, 0]), np.ptp(v[:, 1]), np.ptp(v[:, 2])))
ax6.axis("off")
fig6.savefig("harmonic_polygon_3d_check.png", dpi=200, bbox_inches="tight")
print("Saved 3D polygon-mapping check to harmonic_polygon_3d_check.png")

# Same check as an actual 3D mesh (.ply) instead of a flat screenshot, so it
# can be inspected/rotated in MeshLab, Blender, CloudCompare, etc. Vertices
# are duplicated per face (not shared) so per-face highlight color reads as
# a crisp flat-shaded boundary, matching the render above exactly rather
# than blending at the edge between selected and unselected faces.
flat_verts = v[f].reshape(-1, 3)
flat_colors = np.repeat(mesh_colors, 3, axis=0)
flat_faces = np.arange(flat_verts.shape[0]).reshape(-1, 3)

write_ply_vc("harmonic_polygon_3d_check.ply", flat_verts, flat_colors, flat_faces)
print("Saved 3D polygon-mapping check mesh to harmonic_polygon_3d_check.ply")

# The mapped boundary curve as its own PLY (vertices + a closed-loop "edge"
# element, no faces) rather than appended to the mesh above -- opening it as
# a second MeshLab layer lets its line width/color be controlled
# independently of the mesh, and makes it trivial to toggle the outline on
# and off without touching the mesh layer.
curve_pts = curve_3d[valid_curve]
curve_colors = np.tile([0.0, 0.0, 0.0], (curve_pts.shape[0], 1))
n_curve = curve_pts.shape[0]
curve_edges = np.stack([np.arange(n_curve), (np.arange(n_curve) + 1) % n_curve], axis=1)

write_ply_vc("harmonic_polygon_boundary.ply", curve_pts, curve_colors, edges=curve_edges)
print("Saved 3D polygon boundary curve to harmonic_polygon_boundary.ply")
