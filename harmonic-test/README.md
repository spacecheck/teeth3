# Tooth harmonic UV flattening (POC)

`harmonic.py` loads a cropped tooth scan, flattens it to 2D via fixed-boundary
harmonic parameterization, and produces wireframe/color/curvature renders
plus everything needed to map an annotated 2D region (pixel, or polygon)
back to the 3D mesh.

## Parametrization

Boundary vertices are mapped to a circle (`igl.map_vertices_to_circle`),
then the interior is solved from two harmonic functions (`igl.harmonic`) --
a single sparse linear solve, no iteration. This is the method described by
the 3D Tooth Segmentation challenge paper's Step 3 (M. Eck et al.,
"Multiresolution analysis of arbitrary meshes", SIGGRAPH 1995): fixed
boundary, harmonic interior, provably non-degenerate for a convex (here
circular) boundary curve by the Radó-Kneser-Choquet theorem.

Since the challenge's meshes carry no RGB texture, the paper overlays 3D
curvature instead of color so annotators can still see cusps/grooves (where
tooth boundaries run) in the flattened 2D view. `harmonic.py` produces both:
the curvature overlay (as the paper does) and the real scan color (since we
have it, unlike the challenge).

## Outputs

| File | What it is |
|---|---|
| `harmonic_wireframe.png` | Flattened mesh, black wireframe on white. |
| `harmonic_colored.png` | Flattened mesh, flat-shaded per triangle with the real scan color. |
| `harmonic_curvature.png` | Same flattening, colored by mean curvature instead (`igl.principal_curvature`, robust-normalized at the 95th percentile, diverging colormap: red = convex cusp tips, blue = concave grooves) -- the challenge paper's color substitute. |
| `harmonic_face_id_map.npy` | `(H, W)` int32 array, pixel-aligned with all three renders above (same fixed extent/figsize/dpi, no `bbox_inches="tight"` cropping). Value at each pixel is the face index, or `-1` for background. |
| `harmonic_mesh_metadata.npz` | `v`, `f`, `uv`, `vertex_colors`, `mean_curvature`, `image_extent`, `image_size_px` -- everything needed to go from a painted pixel back to a 3D triangle. |
| `harmonic_polygon_selection.png` | Demo: a synthetic annotator polygon (black outline) and the faces it selects (green), in 2D. |
| `harmonic_polygon_3d_check.png` | Same selection, rendered on the actual 3D mesh, to visually confirm the polygon maps back to a single compact surface patch. |
| `harmonic_polygon_3d_check.ply` | Same check as an actual mesh (not a screenshot) -- open it in MeshLab/Blender/CloudCompare to inspect from any angle. Vertices are duplicated per face (flat-shaded, crisp selection boundary). |
| `harmonic_polygon_boundary.ply` | The mapped boundary curve alone -- vertices plus a closed-loop PLY `edge` element (no faces). Open alongside `harmonic_polygon_3d_check.ply` as a second MeshLab layer: edges render as real line segments regardless of point/vertex display settings, and the layer's line width/color/visibility can be controlled independently of the mesh. |

## Why a custom PLY reader (and writer)

`a_tooth.ply` mixes vertex properties of different types (float xyz +
uchar rgba) and has two face list properties of different types (int
`vertex_indices`, float `texcoord`) plus a trailing int `texnumber`.
`igl.read_triangle_mesh` (tinyply) requires properties requested together
to share one type, so it throws -- and libigl's error handling double-frees
on the way out, crashing the process. `read_ply_vf()` parses the binary
body directly instead, keeping only vertex xyz/rgb and face
`vertex_indices`, preserving the original shared-vertex topology (a naive
`trimesh` load would split a vertex per face corner because of the
per-face texcoords, breaking the boundary/edge topology `igl.boundary_loop`
and `igl.harmonic` need).

`write_ply_vc()` is a minimal counterpart (binary vertex xyz + uchar rgb,
optional triangle face list) used to export `harmonic_polygon_3d_check.ply`
-- kept intentionally simple rather than pulling in a mesh I/O library for
one file.

## 2D <-> 3D triangle correspondence

The face index array `f` indexes both the 3D vertices `v` and the
flattened 2D vertices `uv` identically -- `uv` is just `igl.harmonic(...)`,
so vertex `i` in `v` and vertex `i` in `uv` are the same vertex. That means
triangle `t` in the 2D image and triangle `t` in the 3D mesh are the same
row, `f[t]`. No separate mapping needs to be computed; the only thing
needed is a way to go from a pixel/polygon to that index `t`, which is what
`harmonic_face_id_map.npy` and the helper functions below are for.

## Mapping an annotated 2D polygon back to the mesh

An annotator's polygon (drawn on any of the three pixel-aligned renders
above) raises two different questions, each with its own mapping:

1. **"Which triangles does this polygon cover?"** -- a coarse, face-level
   region, e.g. to export/color the corresponding 3D surface patch.
   `polygon_uv_to_face_ids()` tests each face's own centroid against the
   polygon directly in UV space -- resolution-independent, so every face
   gets a correct answer regardless of its on-screen size. There's also a
   `polygon_px_to_face_ids()` that answers the same question via the
   `harmonic_face_id_map.npy` raster (reusing the lookup table built for
   painting); avoid it for whole-polygon selection though -- at the raster's
   finite resolution a small enough triangle can win *no* pixel anywhere in
   the image and so can never be selected, even deep inside the polygon,
   which shows up as isolated one-triangle holes in an otherwise-solid
   selection. The raster path is still the right tool for a single painted
   pixel -> face lookup (case 1 in the snippet below).
2. **"Where does this exact boundary curve sit on the surface?"** -- placing
   each polygon vertex precisely, not just picking a face.
   `uv_points_to_3d()` finds each point's enclosing UV triangle and computes
   its **barycentric coordinates** there. Since the face index array `f`
   indexes both `uv` and `v` identically, those same barycentric weights
   applied to the corresponding 3D triangle's vertices give the exact 3D
   surface point -- the parametrization is piecewise-linear per face, so
   this is a direct inversion, not an approximation.

```python
import numpy as np

meta = np.load("harmonic_mesh_metadata.npz")
v, f, uv = meta["v"], meta["f"], meta["uv"]
face_id_map = np.load("harmonic_face_id_map.npy")

# (1) single painted pixel -> 3D triangle
px, py = 1200, 1200
face = face_id_map[py, px]   # -1 if background
if face != -1:
    triangle_3d = v[f[face]]  # the 3 vertex positions of that 3D triangle

# (2) a polygon -> faces it covers, and its exact 3D boundary curve:
# see polygon_uv_to_face_ids() / uv_points_to_3d() in harmonic.py.
```

Use (1) for a single-pixel lookup. Use (2) for a whole annotated polygon --
`polygon_uv_to_face_ids()` for the face-level region, `uv_points_to_3d()`
when you need the exact boundary curve embedded on the surface (e.g. to cut
the mesh precisely along it, rather than just selecting whole triangles).

### Notes / limits

- `harmonic_face_id_map.npy` is built by encoding each face index into its
  fill RGB and rendering with antialiasing off (so triangle borders don't
  blend IDs together), then decoding straight from the render buffer -- not
  by re-reading a saved PNG.
- At the current render resolution (2400x2400), very small triangles can
  fall between pixel centers and get no pixel at all in the raster (about
  3050 of 50586 faces on `a_tooth.ply`). Raise `figsize`/`dpi` if every
  triangle needs to be individually addressable via
  `polygon_px_to_face_ids()`/`harmonic_face_id_map.npy` -- or just use
  `polygon_uv_to_face_ids()`, which sidesteps the issue entirely since it
  never rasterizes.
- `uv_points_to_3d()` brute-forces over all faces per query point (fine at
  this mesh's size, ~50k faces, for a boundary curve's worth of points); a
  real-time tool with much larger meshes should spatially index faces (e.g.
  a grid/BVH over UV space) instead.
- A couple of the mesh's faces are UV-degenerate (zero flattened area) even
  under plain harmonic parameterization; `uv_points_to_3d()` handles this
  safely (the resulting NaN barycentric weights fail the inside-triangle
  test and are skipped), but it does mean a query landing exactly on one of
  those faces won't resolve.
- `uv_to_image_px()`/pixel<->UV conversion assumes a plain affine transform
  (no letterboxing from matplotlib's equal-aspect box shrinking) -- true here
  because the circular UV boundary keeps the rendered extent's width and
  height already near-equal; verify against the actual `ax.transData` if you
  change the boundary shape or margin logic.
