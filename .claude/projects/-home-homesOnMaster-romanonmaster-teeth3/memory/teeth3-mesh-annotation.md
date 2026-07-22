---
name: teeth3-mesh-annotation
description: Design of drawing-on-the-mesh annotation (2026-07-21) and the leak modes it must not regress
metadata:
  type: project
---

2026-07-21: the harmonic-UV pipeline was deleted (`app/uv.py`, `app/topology.py`, the UV
canvas, ~1500 lines) and replaced by drawing directly on the 3D crop. Full write-up in the
repo `README.md` and `PERFORMANCE.md`; keep both current when touching this code, the user
treats them as the artifact.

**User's spec:** free-form curves, not livewire snapped to mesh edges. Save the drawn
points exactly ("maximum information"); the export is those points *plus* a triangle
discretisation weighted by how much of each triangle falls inside the line. That forced
the arrangement design below — face flood-fill cannot express partial coverage.

**Interaction:** the user asked for press-and-drag first, then corrected it to *click a
point at a time* (line segments, like a polygon tool) — that is the model to keep. Draw and
Pick are separate tools (`D`/`P`) since a click cannot mean both "place a point" and
"select a region".

**Closing a loop = clicking the start point** (user asked for this, 2026-07-21: closing was
too hard by eye). Within `CLOSE_RADIUS` (14 px) the start anchor grows/turns yellow, the
preview snaps to it, and the closing segment ends on that anchor's *stored* `face`+`bary` —
not on a fresh raycast near it, which would land a fraction of a triangle off and leak.
Anchors therefore store `{face, bary, position}`, not just a position.

**Lines must be STRAIGHT point to point** (user, 2026-07-21). The first tracer cast rays
along the segment, bisected to reach face-adjacency, and fell back to a shortest *face
path* when that failed — the fallback follows the mesh, not the drawn line, and bulged
11 px off a 223 px segment on a real crop. The user spotted it as lines "partially across
edges". Never bridge a gap along the mesh instead of along the line.

The fix that stuck is the **plane cut**: the surface points projecting onto a straight
screen line are exactly the mesh's intersection with the plane through the eye and the two
clicked points, so `lineTo` cuts by that plane and walks the cut. Straightness is then
automatic (deviation ~1e-14 px), and — the reason for the change — a plane has no front or
back, so it walks straight through the folds where the projection walk stalled. Real-crop
circle went 3 runs -> 1. `lineTo` also retries from the other direction along the cut,
since the initial "which way is forward" test is local and can point wrong on a fold.

**Crops have GENUS** (measured: 7 mm molar crop = genus 2, 5 mm = genus 2, from the tunnels
between glued teeth). A loop round a tunnel is non-separating: it leaves one region however
cleanly it closes, and picking selects the whole crop. Two loops round the tunnel separate
it into the band and the rest. The user hit exactly this ("think a segment of a donut") and
it is NOT a solver bug — `test_one_loop_round_a_tunnel_does_not_separate` and
`test_two_loops_round_a_tunnel_cut_out_the_band_between_them` pin it on a torus. The app
says so in the status line when a solve yields one region.

**Two fixes the user asked for, 2026-07-21:**
- *"Line goes through the mesh instead of around it"* — the plane cut reaches the far point
  both across the near side and the long way round the back, and both walks succeed. Any
  up-front direction test is local and on a curved tooth points round the back. `lineTo`
  now walks BOTH directions and keeps the shorter (`lengthSince`). Do not go back to
  picking one direction.
- *"Back teeth aren't adjacent to anything, I'd have to click infinitely close to the
  edge"* — finishing an open line now carries both free ends out to the crop boundary along
  the cut they were following (`StrokeTracer.runOff`, `runEndsOffTheCrop`, capped at
  `RUN_OFF_LIMIT` x crop radius). Extensions are pushed as their own strokes sharing the
  end point exactly; the solver needs nothing more. GOTCHA found here: `walk` returning at
  `next < 0` without pushing the crossing on the boundary edge leaves the last triangle
  uncut — the gap sits exactly where the seal was wanted (0.63 of a cell on the grid).

**Borrowing a stretch of the neighbour's line** (user, 2026-07-21, after clarifying it was
NOT the genus case): each tooth should be its own simple closed polygon, and adjacent
polygons must share the contact curve *identically*. Two consecutive clicks on the same line
now copy that line's points between them (`sharedPath` + `StrokeTracer.follow`) instead of
cutting a fresh curve. Snap points carry `runKey`+`index`; `state.snapRuns` keeps the
UNTHINNED run because slicing the thinned copy breaks the both-faces-record-a-crossing
contract. Closed runs are walked the shorter way round. Alt suppresses it and cuts straight
across — needed because a two-click line with both ends on the neighbour is exactly the
multi-line workflow the user asked me not to break. Verified by
`scripts/check_shared_border.mjs`: tooth A's area is bit-identical (25.6025) whether or not
B is drawn, which is the only test that actually distinguishes a shared border from two
curves side by side.

**Snapping must be 3D, not screen-space** (2026-07-21): `snapTarget` compared screen
distance only, over every point of every line including those on the far side of the tooth,
which projects into the same pixels on a curved surface. Candidates now also have to lie
within `SNAP_DEPTH` (0.08 x crop radius) of the raycast hit under the cursor. NOTE: this was
found by reasoning, not measured — the user's shared-border complaint was not reproduced.
What *was* verified: on the real genus-2 crop, a saved loop plus an arc with both ends on
that loop's exact points does give the expected region (7.77 mm2), so the arrangement and
the snap mechanism are sound. If the complaint persists, the next suspect is topology (the
theta graph formed by loop + arc need not separate a genus-2 crop), and the status line now
reports how many ends actually snapped so the two can be told apart.

**GOTCHA in the test helpers**: `tests/test_regions.py` caches face neighbours keyed by
`id(faces)`. An id is unique only among *live* objects, so the entry must hold the array
too and re-check `is` -- otherwise a collected mesh's address is reused and one mesh gets
another's neighbours. Symptom was a test that passed alone and failed after the others.

**PROCESS: scripted edits to JS have shipped broken code twice** (2026-07-21). A
`str.replace` that does not match fails silently; once it mass-replaced every call site
(no count arg), once it half-applied a rename and left `if (!placed)` where `placed` was
never declared, which broke loop-closing and back-tooth annotation together. `node --check`
does NOT catch this -- it parses fine. ALWAYS assert each replacement actually applied
(compare counts before/after), and run `scripts/check_js_scopes.py`, which flags
identifiers a function uses but never declares (verified to catch exactly that bug, and
clean with no false positives on the current files).

**PERF TRAP that froze the browser** (2026-07-21): the rubber-band preview re-traces the
pending segment on every pointer move, so nothing on that path may be O(n) per step. `walk`
measured its length by re-walking the points pushed so far (O(n^2)) while the wrong-way
direction ran with `limit = Infinity` toward MAX_WALK=100000 — ~5e9 ops for one mouse move.
Fixed: accumulate length incrementally (`this.walked`), and bound each direction at
`LONG_WAY_FACTOR` (12) x chord. Now ~0.6 ms per preview segment on an 85k-face crop; snap
search is 3-4 ms at 10-40k candidates. Measure this path if anything is added to it.

**Sharing a border with the tooth next door** (user, 2026-07-21). Two adjacent teeth, each
one closed polyline, must share the contact curve. The neighbour's line already cuts, so
the second tooth only needs the rest drawn — but its ends must land *on* the neighbour's
line, not near it. `snapTarget` (12 px) snaps a click to the nearest point of any line on
the crop (neighbour outlines + lines finished here) and reuses that point's exact
`face`+`bary`, so the two curves meet at one surface point. `rebuildSnapPoints` caches
positions; snapped ends are skipped by the run-off (carrying them on would cross the
neighbour's line and split its region). Pinned by
`test_a_line_ending_on_another_line_shares_that_border` and its near-miss twin, which
shows the sliver you get without it.

**Neighbour boundaries come from the CLIENT, not the annotation file** (2026-07-21). "Save
instance" only pushes into `state.annotation.instances` in the browser; the file is written
only by "Save annotations". Deriving `neighbor_strokes` from `_read_annotation` meant that
between recording a tooth and saving, the next crop had NO neighbour at all -- which is why
the user reported border-sharing "not working" in every variant, before any of the follow
logic even ran. `CropRequest.instances` now carries what the browser holds and `make_crop`
prefers it. Pinned by `test_an_unsaved_instance_still_bounds_the_next_crop`.

**Adjacent teeth share a boundary** (user, 2026-07-21). Saved instances' strokes are points
on the *original* scan, so any later crop covering them maps them to local faces
(`neighbor_strokes`) and `_solution_for` feeds them to `solve_regions` alongside the drawn
lines — they cut, they are not just drawn. Consequences: a crop with an annotated neighbour
has regions *before* anything is drawn (the client must solve on crop load, and
`solveRegions` must not short-circuit on zero user strokes); and an instance stores only
its own drawn lines, so the shared boundary has a single owner.

Design:
- Stroke = ordered surface points (`face` + barycentric), with the exact crossing inserted
  on **both** sides whenever the curve passes into the next triangle. That contract is
  what the solver depends on.
- `app/regions.py` builds the arrangement: nodes = uncut faces + pieces of cut faces; a
  mesh edge is divided by the crossings on it, and both faces see the *same* crossings so
  sub-intervals match exactly from both sides. Connected components = regions; piece areas
  = per-triangle coverage.
- Tracing is client-side (`static/js/surface.js`: own BVH for picking, plane cut for
  segments — needs the camera and pointer latency); the arrangement is server-side
  (testable, and `CropCache` keys crops by token so drawing sends a few hundred points,
  not a 12 MB re-upload).
- No *repair* step is needed for tunnels — that is what let the handle-cut/hole-fill
  machinery go — but genus still shows up in what the annotator has to draw; see above.

**The four leak modes.** Every one merges inside with outside, turning the crop into one
region. All four passed the synthetic grid tests and failed on real crops:
1. A crossing clamped to exactly 0 or 1 lands on a triangle *vertex*; the chord then runs
   along an edge and splits nothing (`EDGE_MARGIN` in surface.js).
2. Barycentrics round-trip through JSON a few ULPs *inside* the edge, so GEOS sees a dangle
   not a crossing (`_overshoot`).
3. ...and the overshoot silently does nothing when the stroke repeats a point (pointer
   still, or a sample coinciding with an emitted crossing) because the immediate neighbour
   gives a zero-length direction (`_inward_of` scans for the nearest *distinct* point).
4. `_piece_at` deciding piece ownership by stepping 25% toward the centroid crosses a curve
   that passes near the edge and answers with the far side (`PROBE_STEP` = 1e-6, tiny).

**How they were found — reuse this.** `scripts/check_tracer.py` drives the real
`static/js/surface.js` through node and feeds its output to the real `solve_regions`: first
a flat grid with hand-known answers, then a circle around a molar on the real LowerJaw.
Nothing else caught any of the four. Diagnostic that isolates trace-vs-solver: block whole
cut faces in the face-adjacency graph and count components — if that gives 2 but the solver
gives 1, the bug is in the piece graph, not the trace.

Gotchas in the harness itself: a loop whose sides run exactly along grid lines is
degenerate (chords land on triangle boundaries, split nothing) — use off-grid coordinates.
And do not assert a region count on the real crop: it is genus 2, so the count is a
topology question, pinned separately on the torus.

Rendering (user, 2026-07-21): curves and anchor points are depth-tested only — no
always-visible ghost layer — because the plane cut genuinely dives into fissures and round
overhangs and reads as a tangle otherwise. Line in progress is blue, finished lines teal,
anchors small round sprites (a point sprite is a square; `discTexture` + alphaTest rounds
it).

See [[teeth3-project-overview]].
