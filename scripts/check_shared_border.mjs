// Two adjacent teeth, each drawn as its own simple closed polygon, sharing one border.
//
// Reproduces what the app does: tooth A is a closed outline; tooth B starts by snapping to
// a point of A, runs free round the outside, snaps back onto A, and closes by *following*
// A's own points along the contact. Sharing a border means the same curve, so the number
// that matters is A's area being unchanged by B having been drawn -- a second curve
// alongside A's would shave a sliver off it.
//
// Driven by scripts/check_tracer.py.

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
const view = { direction: [0, 0, -1] };
const cast = (point) => index.raycast([point[0], point[1], 10], [0, 0, -1]);
const positionOf = (point) => {
  const tri = crop.local_faces[point.face];
  const out = [0, 0, 0];
  for (let corner = 0; corner < 3; corner += 1) {
    const vertex = crop.local_vertices[tri[corner]];
    for (let axis = 0; axis < 3; axis += 1) out[axis] += point.bary[corner] * vertex[axis];
  }
  return out;
};

// Tooth A: one simple closed polygon, closed on its own start point.
const a = new StrokeTracer(crop);
let first = null;
for (const point of input.polyA) {
  a.lineTo(cast(point), view);
  if (!first) first = { face: a.current[0].face, bary: a.current[0].bary };
}
a.lineTo(first, view);
const runA = a.points.flat();
const closedA = (() => {
  const head = positionOf(runA[0]);
  const tail = positionOf(runA[runA.length - 1]);
  return head[0] === tail[0] && head[1] === tail[1] && head[2] === tail[2];
})();

// The app's snapTarget, carrying the index along the run.
const snap = (target) => {
  let best = -1;
  let bestDistance = Infinity;
  for (let i = 0; i < runA.length; i += 1) {
    const q = positionOf(runA[i]);
    const distance = Math.hypot(q[0] - target[0], q[1] - target[1]);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return { face: runA[best].face, bary: runA[best].bary, index: best };
};

// The app's sharedPath: the shorter way round a closed run.
const walk = (from, to, count, closed, step) => {
  const out = [];
  let i = from;
  while (i !== to) {
    const next = i + step;
    if (next < 0 || next >= count) {
      if (!closed) return null;
      i = (next + count) % count;
    } else {
      i = next;
    }
    out.push(i);
    if (out.length > count) return null;
  }
  return out;
};
const sharedPath = (from, to) => {
  const count = closedA ? runA.length - 1 : runA.length;
  const forward = walk(from, to, count, closedA, 1);
  const backward = walk(from, to, count, closedA, -1);
  const chosen = backward && (!forward || backward.length < forward.length) ? backward : forward;
  return chosen.map((i) => runA[i]);
};

// Tooth B: also one simple closed polygon, sharing A's border along the contact.
const b = new StrokeTracer(crop);
const startSnap = snap(input.shareStart);
b.lineTo(startSnap, view);
for (const point of input.polyBfree) b.lineTo(cast(point), view);
const endSnap = snap(input.shareEnd);
b.lineTo(endSnap, view);
const borrowed = sharedPath(endSnap.index, startSnap.index);
b.follow(borrowed);

process.stdout.write(JSON.stringify({
  runsA: a.points.length,
  pointsA: runA.length,
  closedA,
  runsB: b.points.length,
  pointsB: b.points.flat().length,
  borrowed: borrowed.length,
  strokes: [...a.points, ...b.points],
}));
