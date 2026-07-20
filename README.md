# Tooth Segmentation UV Prototype

Prototype for annotating individual teeth by selecting a rough 3D crop,
flattening it with harmonic UV mapping, drawing a 2D polygon, and projecting
the exact boundary back to the original intraoral scan mesh.

## Run

```bash
uv sync
uv run teeth3
```

Open `http://127.0.0.1:8000`.

Input cases are discovered from `in_data/<case-id>/Data.obj`. Annotations are
saved under `annotations/<case-id>.json`.

## Handle patch magnification

Crops that contain a tunnel between glued teeth have genus ≥ 1. `make_disk`
cuts them at the shortest non-separating cycle and fills both rims with virtual
fan patches, which show up hatched on the UV map. Those cut waists are
physically tiny, and a plain harmonic map is roughly conformal, so it compresses
them further — patches routinely landed at 1–4 px radius, far too small to
annotate against even though accuracy matters most right there.

`build_uv_crop` therefore solves a *weighted* harmonic map. Each face gets a
conformal factor σ; the Dirichlet energy is `Σ σ_f · Σ cotθ |u_i − u_j|²`, so a
low σ means soft, and soft regions stretch out in UV. σ dips near handle rims
and ramps smoothly back to 1 further away, which gives the patch *and its
surroundings* more room.

The magnification is not a fixed factor — it targets a minimum on-screen size:

| Constant (`app/uv.py`) | Default | Meaning |
| --- | --- | --- |
| `PATCH_TARGET_RADIUS` | 28/1300 | Wanted patch radius, as a fraction of the UV map radius (= 28 px on a 2600 px image) |
| `PATCH_FALLOFF` | 2.5 | Influence radius in rim radii, before gain scaling |
| `PATCH_MAX_MAGNIFICATION` | 30 | Cap on σ gain |
| `PATCH_MAX_RADIUS_FRACTION` | 0.4 | Cap on influence radius, as a fraction of crop extent |
| `PATCH_PASSES` | 4 | Max measure-and-correct iterations |

A patch's UV size cannot be predicted from its 3D size — the same rim lands at
wildly different scales depending on the crop — so `_solve_patch_gains` chases
the target by measurement: solve, measure each patch, raise the gains that are
short, re-solve. Gains only ever grow, and patches already at or above target
keep gain 1, which is what stops roomy patches from ballooning. Holes are never
magnified; only `kind == "handle"` patches are eligible. Crops with no patches
take the plain `igl.harmonic` path and are bit-identical to before.

**Things that will bite you if you tune this:**

- **Achievable gain is bounded by the influence *radius*, not by σ.** A patch
  can at most take over the soft region around it, so with a fixed falloff of
  2.5 rim radii the gain saturated at 2.5× even at σ gain 80. The radius has to
  scale with the gain.
- **But the radius must stay capped.** Uncapped, a large gain produced a 66 mm
  influence radius on a 7 mm crop; σ went nearly uniform, which has *no effect
  at all*, and swamped the other patches' fields — it shrank a hole from 83→61 px
  and drove a healthy 23 px patch down to 21 px.
- **Report per patch, never aggregated.** Averaging all virtual faces together
  hides the problem completely: the total is dominated by the one large hole
  patch and looks healthy while the handles stay at ~1 px.
- The most degenerate rims (~0.33 mm rim radius) plateau around 11–13 px and
  cannot reach target by this method at all; raising σ past ~30 does nothing.
  Local mesh refinement around tiny rims would be the fix if that ever matters.
- σ only rescales positive cotan weights, so Tutte's injectivity guarantee is
  unaffected (convex circle boundary + positive weights ⇒ no flips). Disk crops
  show 0 flipped triangles; the ~35 on handle crops are pre-existing
  obtuse-triangle negative cotans and don't grow with the gain.

Nothing downstream needs to change when tuning: everything reads `crop.uv` as
data, and stored annotations are `face_id` + barycentric, so existing
`exact_boundary` records re-project correctly through a new parameterization.

### Debugging patch sizes

```bash
TEETH3_UV_DEBUG=1 uv run teeth3
```

Any non-empty value enables it. On every crop that has virtual patches,
`build_uv_crop` prints one line per patch to the server's stdout:

```
[uv] patch report  target=28px radius on 2600px  falloff=2.5  patches=3
[uv]    kind   rim   3d area            radius px    gain  sigma g  hit
[uv]    hole   176   17.251m     83.3 ->    78.1   0.94x      1.0    -
[uv]  handle    28    0.202m      1.4 ->    11.7   8.68x     30.0  LOW
[uv]  handle    28    0.202m      3.6 ->    26.8   7.41x     23.8   ok
```

Columns: patch kind and rim vertex count, 3D area, UV radius **before → after**
magnification, achieved gain, the σ gain the solver settled on, and whether the
patch reached target. `LOW` marks one that didn't — watch those to judge how
often the degenerate case actually comes up.

Two caveats: the report costs an **extra harmonic solve** (~0.5–1 s per handle
crop) because the before/after needs the unmagnified map, which is why it is
env-gated rather than always on. And `DEBUG_IMAGE_SIZE` (2600) is only a display
unit — the UV map is the unit disk and nothing in the solver depends on it. If
you render the UV at a different resolution, change it *and*
`PATCH_TARGET_RADIUS` together, since 28/1300 assumes the same 2600 px.
