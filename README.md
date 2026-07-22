# Tooth Segmentation Prototype

Prototype for annotating individual teeth on an intraoral scan. Click a tooth to crop it,
draw lines directly on the 3D crop, and the lines cut the surface into regions; pick the
one that is the tooth.

## Run

```bash
uv sync
uv run teeth3
```

Open `http://127.0.0.1:8080`.

Input cases are discovered from `in_data/<case-id>/Data.obj`. Annotations are saved under
`annotations/<case-id>.json`.

## Workflow

1. **Crop.** Hover a tooth on the full scan, size the crop with the mouse wheel, click.
   The crop is a cylinder selection around the click, kept in the scan's own coordinates.
2. **Draw** (`D`). Click along the tooth outline, point by point; a rubber band shows
   where the next segment will land before you commit it. Right-drag turns the tooth,
   middle-drag pans — and you can turn it mid-line, the next segment is measured against
   wherever the anchor is now.

   **To close a loop, click the start point.** Once the line has three points the start
   point becomes a target: come within 14 px and it grows and turns yellow, the preview
   snaps to it, and clicking ends the line exactly where it began. Double-click or `Enter`
   instead to leave the line open.

   Several open lines are fine too. They only have to cross each other (or reach the edge
   of the crop) to close a region between them. Overshoot rather than stopping short:
   crossing is what makes a barrier, meeting is not.

   Finishing an *open* line **carries both its free ends on to the edge of the crop**,
   along the direction each was already going. That is what makes the last tooth in the
   arch annotatable: it has no neighbour to meet, so it can only be cut off against the
   edge, and aiming a click exactly at the boundary is not realistic.
   **The tooth next door counts as a line.** Teeth touch, so once a neighbour is
   annotated its boundary is already this tooth's boundary along the contact. Recorded
   outlines reappear in any later crop that covers them, drawn in orange, and they *cut* —
   so you only draw the rest of the outline, and the shared stretch cannot end up
   disagreeing between the two teeth. A crop with an annotated neighbour therefore has
   regions before you draw anything.

   To use that shared border, **click on theirs**: clicks within 12 px of any line already
   on the crop — a neighbour's outline or one you just finished — snap onto it and take its
   exact surface point. Near is not on. A line stopping a twentieth of a triangle short
   leaves the two curves unjoined. A snapped end is also left alone by the run-off, since it
   already meets a barrier.

   **Two clicks running on the same line borrow that stretch of it**, point for point,
   instead of cutting a fresh curve across. That is what lets each tooth be its own simple
   closed polygon while the pair still share one border: outline the second tooth, click
   back onto the neighbour's line, and close along it. Sharing a border means the *same*
   curve — `check_tracer.py` asserts the first tooth's area is unchanged to 1e-6 by the
   second being drawn, which a curve merely drawn alongside would not manage.

   Hold **Alt** to cut straight across instead. That keeps the other workflow intact: a
   line run from one side of a contact to the other, meeting the neighbour at both ends
   without following it.
3. **Pick** (`P`). Hovering lights up whichever region is under the pointer. Click to
   select it, then **Save instance**.

`C` toggles texture/curvature shading, `V` swaps crop and full scan, `Ctrl-Z` peels back
the last point (then the last line), `Esc` discards the line in progress, `Ctrl-S` saves.

Curvature is the reading aid that used to justify the UV map: it goes dark exactly at the
gingival margin and at a tight interdental contact.

## How a drawn line becomes a region

A line is a curve *on* the surface, not a chain of mesh edges. Each clicked segment is the
straight screen line between its two points, pulled back onto the surface, and it is
*walked* rather than sampled: in the current triangle, project the three corners, find
where the segment leaves it, cross into the neighbour, repeat. Every recorded point
therefore lies on the drawn line by construction — `check_tracer.py` measures the
deviation and it is ~1e-14 px.

It is stored as an ordered list of exact surface points — `face_id` plus barycentric
coordinates — with the exact crossing inserted wherever it passes from one triangle into
the next. That record is the source of truth, and it is what gets exported. Because those
points are on the *original scan*, a saved outline needs no reprojection to be reused: a
later crop looks up which of its faces they fall in and feeds them to the solver alongside
the lines being drawn (`Crop.neighbor_strokes`).

A saved instance stores only the lines actually drawn for it, not the neighbour's — the
shared boundary has one owner, and the region's face coverage is complete either way.

Those neighbouring outlines come from **what the client is holding**, sent with the crop
request, not from the annotation file. Recording an instance keeps it in the browser until
the whole annotation is saved, so reading the file instead means a tooth drawn a minute ago
does not bound the next one — no cutting, and nothing to snap to. That is a workflow bug
with no visible cause, which is why `test_an_unsaved_instance_still_bounds_the_next_crop`
exists.

Because the curve runs through triangle *interiors*, a face it passes through is not
inside or outside — it is cut in two. Flood filling faces would therefore be wrong exactly
where accuracy matters most, along the boundary. So `app/regions.py` builds the
arrangement of the curve on the mesh instead:

- **Nodes** are the uncut faces (whole) and the pieces each cut face is split into.
- A **mesh edge** is divided into intervals by the points where a curve crosses it. Both
  faces sharing that edge see the *same* crossing points, so the intervals line up exactly
  from both sides and each one joins one piece on the left to one on the right.
- **Connected components** of that graph are the regions, and the piece areas are the
  per-triangle coverage.

So coverage is `1.0` for a whole face and `area(piece) / area(triangle)` for a cut one —
the partial triangles are visible in the app as a softer band along each line, and they
are what a discretised export writes out.

The pipeline needs no repair step for tunnels, but **the annotator does have to know they
are there**. A 7 mm crop of a molar with its neighbours glued to it has **genus 2**: the
gaps between the teeth are tunnels through the scanned surface. A loop that goes round a
tunnel is *non-separating* — cutting along it opens the surface out without disconnecting
it — so it leaves one region no matter how cleanly it closes, and picking gets the whole
crop. Two loops round the tunnel do separate it, into the band between them and the rest.
That is topology, not a defect; `tests/test_regions.py` pins both cases on a torus.

### Where the work runs

Tracing is client-side (`static/js/surface.js`) because it needs the camera and has to
keep up with the pointer. The arrangement is server-side because it is the part worth
testing, and because the crop is already there — `CropCache` keeps recent crops keyed by a
token, so drawing sends a few hundred points instead of re-uploading a 12 MB crop.

## Things that will bite you

These are all leaks, and a leak is not subtle: one bad face merges inside with outside and
the whole crop becomes a single region.

- **A crossing must never land on a triangle vertex.** Clamping an edge parameter to
  exactly `0` or `1` makes the chord run *along* an edge, which splits the triangle into
  nothing. `EDGE_MARGIN` in `surface.js` keeps crossings strictly inside their edge.
- **Chord ends must overshoot their edge.** Barycentric coordinates arrive through JSON
  and land a few ULPs inside the boundary; GEOS then sees a dangle rather than a crossing
  and the face reads as uncut. `_overshoot` extends both ends by `OVERSHOOT`.
- **...including when the stroke repeats a point.** The pointer sits still, or a sample
  lands on a crossing already emitted, and the immediate neighbour gives a zero-length
  direction — so the overshoot silently does nothing. `_inward_of` scans for the nearest
  *distinct* point.
- **The piece probe has to hug its edge.** To decide which piece owns a stretch of an
  edge, `_piece_at` steps off it into the triangle by `PROBE_STEP` — and it must be tiny.
  A curve can pass arbitrarily close to an edge it never crosses, and a probe that steps
  over it answers with the piece on the far side. Probing 25% of the way to the centroid
  leaked on every real crop while passing every synthetic grid test.
- **Never bridge a gap along the mesh instead of along the line.** The first tracer cast
  rays along the segment, bisected until consecutive samples were in adjacent faces, and
  where that failed walked the shortest *face path* between them. That path follows the
  mesh, not the drawn line: it bulged 11 px off a 223 px segment on a real crop, which is
  what a line wandering across triangle edges looks like. The walk replaced it.
- **A segment is one `lineTo` call**, so the walk has to reconstruct the whole curve from
  two endpoints. `check_tracer.py` pins this: clicking the four corners of a rectangle
  encloses the same area to 1e-6 as sampling 76 points around it.
- **Close on the stored start point, not on a click near it.** A fresh click lands a
  fraction of a triangle away, and a ring that does not quite meet itself is a ring the
  region leaks through. The closing segment ends on the first point's own `face` and
  barycentric, so the two chords meet exactly inside one triangle. Both get extended by
  the chord overshoot at that shared point, which is why the closing check asserts the
  enclosed *area* and not just the region count.
- **Do not trace by walking the projection.** Following the drawn line triangle by
  triangle across the *screen* stalls wherever the surface folds — a molar's fissure walls
  overhang, so under the line the surface stops being the surface facing the camera, and
  the walk dead-ends on a back-facing sub-pixel triangle. That left the loop open and the
  region leaking. Cutting with the plane instead has no notion of front and back and
  carries straight on into the fold: the same circle went from 3 runs to 1.
- **The cut runs both ways, and both can arrive.** The plane cuts the whole mesh, so from
  the first point the cut runs across the near side to the second point *and* the long way
  round the back. Any up-front test for which is which is local, and on a curved tooth it
  can point round the back — a line that took the long way is the one that looks like it
  went through the tooth rather than around it. So `lineTo` walks both and keeps the
  shorter.
- **Nothing per-step may be O(n).** The preview re-traces the pending segment on every
  pointer move, and the walk's length was being measured by re-walking the points pushed
  so far — O(n²) per segment. Combined with an unbounded wrong-way walk (which runs for
  thousands of faces on a crop with tunnels) that reached ~5e9 operations on one pointer
  move and hung the browser. The length is accumulated as the walk goes, and a direction is
  abandoned once it passes `LONG_WAY_FACTOR` times the straight distance. A preview segment
  on an 85k-face crop now costs ~0.6 ms.
- **A walk that stops at the boundary must still record the crossing on it.** Returning as
  soon as the next face is off the mesh leaves the last triangle uncut, i.e. a gap at
  exactly the edge an end was carried out to seal. It cost 0.63 of a cell on the check
  grid, and one uncut triangle is a leak.

## Checking it

```bash
.venv/bin/python -m pytest tests/ -q
```

The seam between the browser tracer and the Python solver is the one thing no single suite
covers, so it has its own check — it drives the real `static/js/surface.js` through node,
first over a flat grid whose answers are known by hand, then around a molar on the real
LowerJaw scan:

```bash
.venv/bin/python -u scripts/check_tracer.py
```

The browser code has no test runner, and `node --check` only parses — it accepts
`if (!placed)` when nothing called `placed` exists, and the ReferenceError only appears
when a user clicks the right thing. Twice in one afternoon a scripted edit failed to match,
left half a rename behind, and shipped. So there is a crude scope check:

```bash
.venv/bin/python -u scripts/check_js_scopes.py
```

Every leak listed above was found by that script and by nothing else. Timings:

```bash
.venv/bin/python -u scripts/benchmark_crop.py
```
