// Geometry for drawing on the crop: picking a point under the pointer, and turning a
// clicked line segment into a curve that lies exactly on the surface.
//
// Both work in the crop's own local indices, so a `face` here is a `local_faces` index
// and travels to the server unchanged.

const LEAF_SIZE = 8;
// A segment can cross a lot of triangles on an 85k-face crop, and a cut that dives into a
// fissure crosses more; this only has to stop a walk that is going nowhere.
const MAX_WALK = 100000;
// A crossing is kept this far from either end of its edge. Landing exactly on a vertex
// makes the chord run along an edge instead of through the triangle, which splits it
// into nothing -- a hole in the barrier, and the region leaks through it. A thousandth
// of an edge is a few nanometres here and costs no accuracy worth having.
const EDGE_MARGIN = 1e-3;
// A segment is abandoned once it has run this many times the straight distance between its
// two points. The cut dips into fissures and round overhangs, so the real path is a good
// deal longer than the chord -- but not this much longer.
const LONG_WAY_FACTOR = 12;

/**
 * Bounding volume hierarchy over the crop triangles.
 *
 * The crop runs to ~85k faces and the tracer casts several rays per pointer move, so the
 * brute-force scan three.js does over a mesh this size is too slow to bisect against.
 * Median split on the longest axis, stored in flat typed arrays.
 */
export class SurfaceIndex {
  constructor(vertices, faces) {
    const count = faces.length;
    this.count = count;
    this.positions = new Float64Array(count * 9);
    const centroids = new Float64Array(count * 3);

    for (let t = 0; t < count; t += 1) {
      for (let corner = 0; corner < 3; corner += 1) {
        const vertex = vertices[faces[t][corner]];
        const at = t * 9 + corner * 3;
        this.positions[at] = vertex[0];
        this.positions[at + 1] = vertex[1];
        this.positions[at + 2] = vertex[2];
        centroids[t * 3] += vertex[0] / 3;
        centroids[t * 3 + 1] += vertex[1] / 3;
        centroids[t * 3 + 2] += vertex[2] / 3;
      }
    }

    this.order = new Int32Array(count);
    for (let t = 0; t < count; t += 1) this.order[t] = t;

    const maxNodes = Math.max(1, count * 2);
    this.min = new Float64Array(maxNodes * 3);
    this.max = new Float64Array(maxNodes * 3);
    this.start = new Int32Array(maxNodes);
    this.size = new Int32Array(maxNodes);
    this.right = new Int32Array(maxNodes).fill(-1);
    this.nodes = 0;
    this.centroids = centroids;
    if (count) this.build(0, count);
    this.centroids = null;
  }

  build(start, size) {
    const node = this.nodes;
    this.nodes += 1;
    this.start[node] = start;
    this.size[node] = size;

    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let i = start; i < start + size; i += 1) {
      const t = this.order[i];
      for (let corner = 0; corner < 3; corner += 1) {
        for (let axis = 0; axis < 3; axis += 1) {
          const value = this.positions[t * 9 + corner * 3 + axis];
          if (value < min[axis]) min[axis] = value;
          if (value > max[axis]) max[axis] = value;
        }
      }
    }
    for (let axis = 0; axis < 3; axis += 1) {
      this.min[node * 3 + axis] = min[axis];
      this.max[node * 3 + axis] = max[axis];
    }
    if (size <= LEAF_SIZE) return node;

    let axis = 0;
    let widest = -Infinity;
    for (let candidate = 0; candidate < 3; candidate += 1) {
      const extent = max[candidate] - min[candidate];
      if (extent > widest) {
        widest = extent;
        axis = candidate;
      }
    }
    const slice = Array.from(this.order.subarray(start, start + size));
    slice.sort((a, b) => this.centroids[a * 3 + axis] - this.centroids[b * 3 + axis]);
    this.order.set(slice, start);

    const half = size >> 1;
    this.size[node] = 0; // interior nodes are marked by an empty span
    this.build(start, half);
    this.right[node] = this.build(start + half, size - half);
    return node;
  }

  /** Nearest triangle along the ray, as `{ face, bary, point, distance }`. */
  raycast(origin, direction) {
    if (!this.count) return null;
    const inverse = [1 / direction[0], 1 / direction[1], 1 / direction[2]];
    let best = null;
    let bestDistance = Infinity;
    const stack = [0];

    while (stack.length) {
      const node = stack.pop();
      if (!this.hitsBox(node, origin, inverse, bestDistance)) continue;
      if (this.size[node] > 0) {
        const start = this.start[node];
        for (let i = start; i < start + this.size[node]; i += 1) {
          const hit = this.hitsTriangle(this.order[i], origin, direction);
          if (hit && hit.distance < bestDistance) {
            bestDistance = hit.distance;
            best = hit;
          }
        }
        continue;
      }
      stack.push(node + 1, this.right[node]);
    }
    return best;
  }

  hitsBox(node, origin, inverse, limit) {
    let near = 0;
    let far = limit;
    for (let axis = 0; axis < 3; axis += 1) {
      const low = (this.min[node * 3 + axis] - origin[axis]) * inverse[axis];
      const high = (this.max[node * 3 + axis] - origin[axis]) * inverse[axis];
      near = Math.max(near, Math.min(low, high));
      far = Math.min(far, Math.max(low, high));
      if (far < near) return false;
    }
    return true;
  }

  /** Moller-Trumbore, double sided: a crop is a thin shell and can be looked at from
   *  either side without the annotator having to think about winding. */
  hitsTriangle(face, origin, direction) {
    const at = face * 9;
    const p = this.positions;
    const e1x = p[at + 3] - p[at];
    const e1y = p[at + 4] - p[at + 1];
    const e1z = p[at + 5] - p[at + 2];
    const e2x = p[at + 6] - p[at];
    const e2y = p[at + 7] - p[at + 1];
    const e2z = p[at + 8] - p[at + 2];

    const hx = direction[1] * e2z - direction[2] * e2y;
    const hy = direction[2] * e2x - direction[0] * e2z;
    const hz = direction[0] * e2y - direction[1] * e2x;
    const determinant = e1x * hx + e1y * hy + e1z * hz;
    if (Math.abs(determinant) < 1e-16) return null;

    const inverse = 1 / determinant;
    const sx = origin[0] - p[at];
    const sy = origin[1] - p[at + 1];
    const sz = origin[2] - p[at + 2];
    const u = (sx * hx + sy * hy + sz * hz) * inverse;
    if (u < 0 || u > 1) return null;

    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v = (direction[0] * qx + direction[1] * qy + direction[2] * qz) * inverse;
    if (v < 0 || u + v > 1) return null;

    const distance = (e2x * qx + e2y * qy + e2z * qz) * inverse;
    if (distance <= 0) return null;
    return {
      face,
      bary: [1 - u - v, u, v],
      distance,
      point: [
        origin[0] + direction[0] * distance,
        origin[1] + direction[1] * distance,
        origin[2] + direction[2] * distance,
      ],
    };
  }
}

/**
 * A line placed point by point, turned into a curve on the surface.
 *
 * A segment is the straight line between two clicked points *as drawn on screen*. The
 * surface points that project onto that screen line are exactly the mesh's intersection
 * with the plane through the eye and the two points, so a segment is traced by cutting
 * the mesh with that plane and walking the cut from one point to the other. Straightness
 * is then automatic rather than something to check for: every point of the plane lies on
 * the line where the plane meets the image.
 *
 * Cutting by a plane also has no notion of front and back, which is the whole reason for
 * doing it this way. Walking the *projection* triangle by triangle stalls wherever the
 * surface folds -- a molar's fissure walls overhang, and under the drawn line the surface
 * stops being the surface facing the camera -- and a line that stalls leaves a gap that
 * the region leaks through. The plane cut simply carries on into the fold and out again,
 * which is where the curve genuinely goes.
 *
 * What the region solver needs is unchanged: consecutive points are in the same face or in
 * edge-adjacent faces, and every face change carries the exact crossing twice, once in
 * each of the two faces. Here that comes for free -- a crossing is interpolated from the
 * two vertex distances, so both faces compute the identical number.
 */
export class StrokeTracer {
  constructor(crop) {
    this.faces = crop.local_faces;
    this.neighbors = crop.face_neighbors;
    this.vertices = crop.local_vertices;
    this.reset();
  }

  reset() {
    this.runs = [];
    this.current = [];
    this.previous = null;
  }

  get points() {
    return this.current.length >= 2 ? [...this.runs, this.current] : [...this.runs];
  }

  /** True once the line holds enough to be worth solving. */
  get usable() {
    return this.points.some((run) => run.length >= 2);
  }

  /** Copy of the curve so far. Cheap: a line is a few hundred points.
   *
   *  Used for both the rubber-band preview (walk to the cursor, draw it, roll back) and
   *  for undoing a point, which is the same operation one click later. */
  snapshot() {
    return {
      runs: this.runs.map((run) => run.slice()),
      current: this.current.slice(),
      previous: this.previous ? { ...this.previous } : null,
    };
  }

  restore(state) {
    this.runs = state.runs.map((run) => run.slice());
    this.current = state.current.slice();
    this.previous = state.previous ? { ...state.previous } : null;
  }

  /**
   * Take a stretch of an existing line verbatim.
   *
   * Adjacent teeth share a border, and sharing it means the same curve, not a second one
   * drawn alongside. The points come from a line already on the crop, so they already
   * satisfy the contract -- copying them keeps the two outlines identical along the
   * contact instead of leaving a sliver between them that belongs to neither tooth.
   */
  follow(points) {
    for (const point of points) this.push(point.face, point.bary);
    return points.length ? { face: this.previous.face, bary: this.previous.bary } : null;
  }

  /**
   * Extend the line to a point on the surface, along the straight screen segment.
   *
   * @param target `{ face, bary }`, normally a raycast hit under the click
   * @param view   `{ eye }` for a perspective camera, `{ direction }` for orthographic --
   *               what, together with the two points, fixes the cutting plane
   */
  lineTo(target, view) {
    if (!target) return null;
    if (!this.previous) {
      this.push(target.face, target.bary);
      return target;
    }
    const from = this.previous.position;
    const to = this.position(target.face, target.bary);
    const normal = cuttingPlane(from, to, view);
    if (!normal) {
      this.push(target.face, target.bary);
      return target;
    }

    const cache = new Map();
    const height = (vertex) => {
      let value = cache.get(vertex);
      if (value === undefined) {
        const point = this.vertices[vertex];
        value = normal[0] * (point[0] - from[0]) + normal[1] * (point[1] - from[1]) + normal[2] * (point[2] - from[2]);
        cache.set(vertex, value);
      }
      return value;
    };
    const ahead = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];

    const startFace = this.previous.face;
    if (startFace === target.face) {
      this.push(target.face, target.bary);
      return target;
    }
    const crossed = this.crossedEdges(startFace, height);
    if (crossed.length === 2) {
      // The plane cuts the whole mesh, so the cut leaves the start triangle two ways: one
      // across the near side to the far point, one the long way round the back. Both can
      // reach it. Whichever test picks a direction up front is local and on a curved tooth
      // can point round the back, so both are walked and the shorter is kept -- a line
      // that took the long way is the one that looks like it went through the tooth.
      const saved = this.snapshot();
      // The way round the back is not just wrong, it is long, so it is abandoned once it
      // has run well past what the near side could possibly cost. Without a bound it walks
      // until it happens to arrive, which on a crop with tunnels is most of the mesh.
      const limit = distance(from, to) * LONG_WAY_FACTOR;
      let best = null;
      for (const first of crossed) {
        if (this.walk(startFace, first, target, height, limit)) {
          if (!best || this.walked < best.length) best = { length: this.walked, state: this.snapshot() };
        }
        this.restore(saved);
      }
      if (best) {
        this.restore(best.state);
        return target;
      }
    }

    // Ran off the crop boundary both ways, or never arrived: no stretch of surface joins
    // the two points under this segment, so the run ends here.
    this.breakRun();
    this.push(target.face, target.bary);
    return target;
  }

  /** Follow the plane cut from one face to the target, emitting every crossing.
   *
   *  A triangle cut by a plane has exactly two crossed edges, so once the walk knows the
   *  edge it came in through the way out is forced -- no direction to choose, and nothing
   *  for a fold to confuse. */
  walk(startFace, startCorner, target, height, limit = Infinity) {
    let face = startFace;
    let exit = startCorner;
    // Accumulated as we go. Measuring it by re-walking the points pushed so far turned
    // every segment into O(n^2), and since the way round the back of a tooth can run for
    // thousands of faces before it gets anywhere, that was enough to hang the browser on
    // a single pointer move.
    let travelled = 0;
    let last = this.previous ? this.previous.position : null;
    this.walked = 0;
    for (let step = 0; step < MAX_WALK; step += 1) {
      const next = this.neighbors[face][exit];
      const tri = this.faces[face];
      const start = tri[exit];
      const end = tri[(exit + 1) % 3];
      const along = clampInside(height(start) / (height(start) - height(end)));
      // Running off the crop is failure when making for a point, and the whole purpose
      // when running an open end out to the edge. In that case the crossing on the
      // boundary edge itself still has to be recorded: stopping at the last interior
      // crossing leaves the final triangle uncut, which is a gap in the barrier at exactly
      // the place the end was carried out to seal.
      if (next < 0) {
        if (target !== null) return false;
        this.push(face, edgeBary(tri, start, end, along));
        this.walked = travelled;
        return true;
      }
      this.push(face, edgeBary(tri, start, end, along));
      if (last) travelled += distance(last, this.previous.position);
      last = this.previous.position;
      if (travelled > limit) return false;
      this.push(next, edgeBary(this.faces[next], start, end, along));

      face = next;
      if (target && face === target.face) {
        this.push(target.face, target.bary);
        this.walked = travelled + distance(last, this.previous.position);
        return true;
      }
      const entry = cornerOf(this.faces[face], start, end);
      if (entry < 0) return false;
      const crossed = this.crossedEdges(face, height);
      if (crossed.length !== 2) return false;
      exit = crossed[0] === entry ? crossed[1] : crossed[0];
    }
    return false;
  }

  /** Corners whose edge has the plane passing through it. */
  crossedEdges(face, height) {
    const tri = this.faces[face];
    const out = [];
    for (let corner = 0; corner < 3; corner += 1) {
      const above = height(tri[corner]) >= 0;
      if (above !== (height(tri[(corner + 1) % 3]) >= 0)) out.push(corner);
    }
    return out;
  }

  /** Which way to set off along the cut: the crossing that lies towards the far point.
   *
   *  The plane cuts the whole mesh, so the start triangle offers a way forward and a way
   *  back; only the sign of the step along the segment tells them apart. */
  firstStep(face, crossed, height, from, ahead) {
    let best = crossed[0];
    let bestProgress = -Infinity;
    for (const corner of crossed) {
      const tri = this.faces[face];
      const start = this.vertices[tri[corner]];
      const end = this.vertices[tri[(corner + 1) % 3]];
      const along = height(tri[corner]) / (height(tri[corner]) - height(tri[(corner + 1) % 3]));
      let progress = 0;
      for (let axis = 0; axis < 3; axis += 1) {
        progress += (start[axis] + (end[axis] - start[axis]) * along - from[axis]) * ahead[axis];
      }
      if (progress > bestProgress) {
        bestProgress = progress;
        best = corner;
      }
    }
    return best;
  }

  /**
   * Carry on past a free end of a line, along the same cut, until it leaves the mesh.
   *
   * An open line only seals against the edge of the crop if it actually reaches it, and
   * the last tooth in the arch has to be cut off against that edge -- there is no
   * neighbour to meet. Clicking exactly on the boundary is not something anyone can do,
   * so the end is run out to it along the direction it was already going.
   *
   * @param start    `{ face, bary }`, the end to carry on from
   * @param behind   `{ face, bary }`, the point before it -- fixes the plane and the way out
   * @param view     `{ eye }` or `{ direction }`
   * @param limit    give up past this surface length, so a cut that wraps round the tooth
   *                 does not come back as a stray line across it
   */
  runOff(start, behind, view, limit) {
    this.reset();
    this.push(start.face, start.bary);
    const from = this.position(start.face, start.bary);
    const back = this.position(behind.face, behind.bary);
    const normal = cuttingPlane(from, back, view);
    if (!normal) return false;

    const cache = new Map();
    const height = (vertex) => {
      let value = cache.get(vertex);
      if (value === undefined) {
        const point = this.vertices[vertex];
        value = normal[0] * (point[0] - from[0]) + normal[1] * (point[1] - from[1]) + normal[2] * (point[2] - from[2]);
        cache.set(vertex, value);
      }
      return value;
    };
    const away = [from[0] - back[0], from[1] - back[1], from[2] - back[2]];
    const crossed = this.crossedEdges(start.face, height);
    if (crossed.length !== 2) return false;
    return this.walk(start.face, this.firstStep(start.face, crossed, height, from, away), null, height, limit);
  }

  push(face, bary) {
    this.current.push({ face, bary });
    this.previous = { face, bary, position: this.position(face, bary) };
  }

  position(face, bary) {
    const tri = this.faces[face];
    const out = [0, 0, 0];
    for (let corner = 0; corner < 3; corner += 1) {
      const vertex = this.vertices[tri[corner]];
      out[0] += bary[corner] * vertex[0];
      out[1] += bary[corner] * vertex[1];
      out[2] += bary[corner] * vertex[2];
    }
    return out;
  }

  breakRun() {
    if (this.current.length >= 2) this.runs.push(this.current);
    this.current = [];
    this.previous = null;
  }
}

function distance(a, b) {
  return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
}

/** Unit normal of the plane through both points and the viewer. */
function cuttingPlane(from, to, view) {
  const along = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
  const towards = view.eye
    ? [view.eye[0] - from[0], view.eye[1] - from[1], view.eye[2] - from[2]]
    : view.direction;
  const normal = [
    along[1] * towards[2] - along[2] * towards[1],
    along[2] * towards[0] - along[0] * towards[2],
    along[0] * towards[1] - along[1] * towards[0],
  ];
  const length = Math.hypot(normal[0], normal[1], normal[2]);
  return length < 1e-20 ? null : [normal[0] / length, normal[1] / length, normal[2] / length];
}

/** Corner index of the edge joining two vertices, or -1. */
function cornerOf(face, a, b) {
  for (let corner = 0; corner < 3; corner += 1) {
    const next = (corner + 1) % 3;
    if ((face[corner] === a && face[next] === b) || (face[corner] === b && face[next] === a)) return corner;
  }
  return -1;
}

/** Barycentric coordinates of the point `along` the edge from vertex `from` to `to`. */
export function edgeBary(face, from, to, along) {
  const bary = [0, 0, 0];
  for (let corner = 0; corner < 3; corner += 1) {
    const next = (corner + 1) % 3;
    if (face[corner] === from && face[next] === to) {
      bary[corner] = 1 - along;
      bary[next] = along;
      return bary;
    }
    if (face[corner] === to && face[next] === from) {
      bary[corner] = along;
      bary[next] = 1 - along;
      return bary;
    }
  }
  return [1, 0, 0];
}

/** 3D positions along a stroke run, lifted clear of the surface so it stays visible. */
export function runPositions(crop, run, lift, normals) {
  const out = new Float32Array(run.length * 3);
  for (let i = 0; i < run.length; i += 1) {
    const tri = crop.local_faces[run[i].face];
    const bary = run[i].bary;
    for (let corner = 0; corner < 3; corner += 1) {
      const index = tri[corner];
      const vertex = crop.local_vertices[index];
      const weight = bary[corner];
      out[i * 3] += weight * (vertex[0] + normals[index * 3] * lift);
      out[i * 3 + 1] += weight * (vertex[1] + normals[index * 3 + 1] * lift);
      out[i * 3 + 2] += weight * (vertex[2] + normals[index * 3 + 2] * lift);
    }
  }
  return out;
}

/** Keep a crossing strictly inside its edge, never on either vertex. */
function clampInside(value) {
  if (!(value > EDGE_MARGIN)) return EDGE_MARGIN;
  return value < 1 - EDGE_MARGIN ? value : 1 - EDGE_MARGIN;
}
