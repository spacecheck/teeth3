from __future__ import annotations

import igl
import numpy as np
from scipy.sparse.linalg import spsolve

# Curvature is a second derivative, so it only responds where the surface actually
# bends. That makes it excellent at a tight tooth-to-tooth contact or the gingival
# margin, but it goes to zero in the middle of a gap that is wide enough to have a
# flat floor -- exactly the case the annotator gets no help with. Diffusing over
# several scales is what recovers the wide gaps.
CURVATURE_SCALES_MM = (0.15, 0.45, 1.0)


def multiscale_curvature(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Signed mean curvature combined across several smoothing scales.

    Mean curvature from the cotangent Laplacian matches 0.5 * (k1 + k2) from quadric
    fitting closely at a fraction of the cost. It is then diffused implicitly at a few
    scales (t = r^2, r in mm): the fine scale keeps fissures and a tight contact point
    crisp, the coarse scales let the walls of a wider gap bleed into its floor so the
    centre still reads as concave. Each scale is normalized against its own robust
    range before combining, since the response of the operator shrinks as it is
    diffused; the scale with the strongest signed response wins each vertex.

    Returns values already normalized to [-1, 1] (negative = concave).
    """
    faces = np.asarray(faces, dtype=np.int64)
    laplacian = igl.cotmatrix(vertices, faces)
    mass = igl.massmatrix(vertices, faces, igl.MASSMATRIX_TYPE_VORONOI)
    mass_diagonal = np.maximum(mass.diagonal(), 1e-16)
    curvature_normal = -0.5 * (laplacian @ vertices) / mass_diagonal[:, None]
    normals = igl.per_vertex_normals(vertices, faces)
    curvature = np.einsum("ij,ij->i", curvature_normal, normals)

    combined = np.zeros(len(vertices), dtype=np.float64)
    for radius in CURVATURE_SCALES_MM:
        diffused = spsolve((mass - (radius * radius) * laplacian).tocsc(), mass @ curvature)
        diffused = _robust_normalize(np.nan_to_num(np.asarray(diffused, dtype=np.float64)))
        stronger = np.abs(diffused) > np.abs(combined)
        combined[stronger] = diffused[stronger]
    return np.clip(combined, -1.0, 1.0)


def _robust_normalize(values: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    scale = float(np.percentile(np.abs(values), percentile))
    return values / max(scale, 1e-9)
