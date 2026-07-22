// Runs the browser tracer outside the browser, so the contract it has with the region
// solver can be checked without clicking through the app.
//
// Reads {local_vertices, local_faces, face_neighbors, path, scale} on stdin and writes
// the stroke points the client would send -- the path is treated as clicked points, one
// lineTo each. Driven by scripts/check_tracer.py.
//
// The mesh is flat and the "camera" is orthographic looking down -z, so screen pixels
// and world units differ only by `scale`. That keeps the harness trivial while still
// exercising the real BVH raycast, the real segment walk, and the real crossing solve.

import { SurfaceIndex, StrokeTracer } from '../static/js/surface.js';

const input = JSON.parse(await new Promise((resolve) => {
  let text = '';
  process.stdin.on('data', (chunk) => { text += chunk; });
  process.stdin.on('end', () => resolve(text));
}));

const crop = {
  local_vertices: input.local_vertices,
  local_faces: input.local_faces,
  face_neighbors: input.face_neighbors,
};
const index = new SurfaceIndex(crop.local_vertices, crop.local_faces);
const scale = input.scale;
const offset = input.offset ?? [0, 0];
const above = input.above ?? 1;

const cast = (screen) => index.raycast([screen.x / scale + offset[0], screen.y / scale + offset[1], above], [0, 0, -1]);
// Orthographic harness looking down -z, so that is the direction fixing the cut plane.
const view = { direction: [0, 0, -1] };

const toScreen = (position) => [(position[0] - offset[0]) * scale, (position[1] - offset[1]) * scale];
const positionOf = (point) => {
  const tri = crop.local_faces[point.face];
  const out = [0, 0, 0];
  for (let corner = 0; corner < 3; corner += 1) {
    const vertex = crop.local_vertices[tri[corner]];
    for (let axis = 0; axis < 3; axis += 1) out[axis] += point.bary[corner] * vertex[axis];
  }
  return out;
};

// How far each segment's traced points stray from the straight screen line between the
// two clicks. This is the property the whole walk exists for, so it is measured rather
// than assumed: the sampling-and-bisection tracer this replaced bulged 11 px off a 223 px
// segment, which is what a drawn line wandering across triangle edges looks like.
const tracer = new StrokeTracer(crop);
const anchors = [];
let deviation = 0;
let first = null;
for (const [x, y] of input.path) {
  const before = tracer.previous ? positionOf(tracer.previous) : null;
  const mark = tracer.points.reduce((total, run) => total + run.length, 0);
  const hit = tracer.lineTo(cast({ x: (x - offset[0]) * scale, y: (y - offset[1]) * scale }), view);
  if (!first && tracer.previous) first = { face: tracer.current[0].face, bary: tracer.current[0].bary };
  if (tracer.previous) anchors.push({ face: tracer.previous.face, bary: tracer.previous.bary });
  if (!before || !hit) continue;
  const a = toScreen(before);
  const b = toScreen(positionOf(hit));
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const length = Math.hypot(dx, dy);
  if (length < 1e-9) continue;
  for (const point of tracer.points.flat().slice(mark)) {
    const s = toScreen(positionOf(point));
    deviation = Math.max(deviation, Math.abs((s[0] - a[0]) * dy - (s[1] - a[1]) * dx) / length);
  }
}

// Closing the loop the way the app does: the last segment ends on the *stored start
// point*, not on a fresh click near it, so the ring meets itself exactly.
if (input.close && first) tracer.lineTo(first, view);

const strokes = [...tracer.points];
// Both free ends carried on to the edge of the mesh, the way finishing an open line does.
if (input.runOff && anchors.length >= 2) {
  for (const [end, behind] of [[anchors.at(-1), anchors.at(-2)], [anchors[0], anchors[1]]]) {
    const extra = new StrokeTracer(crop);
    if (!extra.runOff(end, behind, view, input.runOff)) continue;
    strokes.push(...extra.points.filter((run) => run.length >= 2));
  }
}

const runs = strokes;
process.stdout.write(JSON.stringify({
  runs: runs.length,
  points: runs.reduce((total, run) => total + run.length, 0),
  maxDeviationPx: deviation,
  strokes: runs,
}));
