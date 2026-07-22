import * as THREE from '../vendor/three.module.js';
import { SurfaceIndex, StrokeTracer, runPositions } from './surface.js';

// The crop mesh sits in the same coordinate frame as the full scan (compact_submesh
// keeps original vertex positions), so it can be swapped in at identity transform and
// lines up exactly with the instance outlines already in the scene.
//
// Everything the annotator does happens here: the curves are drawn on this mesh, and the
// regions they cut it into are shown by tinting it.

const UNTEXTURED = 0xd8d8d2;
const STROKE_COLOR = 0x4fc3b1;
const PENDING_COLOR = 0x5a9dff;
const NEIGHBOR_COLOR = 0xf0a05c;
const ANCHOR_COLOR = 0xf3f5ee;
const ANCHOR_TARGET_COLOR = 0xf0c95a;
const SNAP_TARGET_COLOR = 0xf0a05c;
// Anchor dot diameter as a fraction of the crop's bounding radius, and the larger one
// used for the start point when clicking it would close the loop.
const ANCHOR_SIZE = 0.013;
const ANCHOR_TARGET_SIZE = 0.03;
const REGION_TINT = 0x4fc3b1;
const MARKER_ACCENT = 0x4fc3b1;
// Marker size as a fraction of the crop's bounding radius, then the ring band and centre
// dot as fractions of that.
const MARKER_SCALE = 0.026;
const MARKER_RING_INNER = 0.84;
const MARKER_DOT = 0.13;
// Lift, in bounding radii, that keeps a drawn curve from z-fighting the surface it lies
// on without visibly floating above it.
const STROKE_LIFT = 0.0025;

export class CropView {
  constructor(scene, renderer) {
    this.renderer = renderer;
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);
    this.mesh = null;
    this.crop = null;
    this.index = null;
    this.textures = new Map();
    this.center = new THREE.Vector3();
    this.radius = 1;
    this.shading = 'texture';
    this.regions = null;
    this.highlight = null;
    this.strokeGroup = new THREE.Group();
    this.group.add(this.strokeGroup);
    this.anchorGroup = new THREE.Group();
    this.group.add(this.anchorGroup);
    this.marker = makeMarker();
    this.marker.visible = false;
    this.group.add(this.marker);
  }

  setCrop(crop, images) {
    this.clear();
    this.crop = crop;
    const built = buildCropGeometry(crop);
    this.triIndices = built.triIndices;
    this.triLocalFace = built.triLocalFace;
    this.faceTriangle = built.faceTriangle;
    this.vertexNormals = built.vertexNormals;
    this.materials = built.groups.map((group) => this.materialFor(group, images));
    this.mesh = new THREE.Mesh(built.geometry, this.materials);
    this.group.add(this.mesh);
    this.index = new SurfaceIndex(crop.local_vertices, crop.local_faces);

    built.geometry.computeBoundingSphere();
    this.center.copy(built.geometry.boundingSphere.center);
    this.radius = Math.max(built.geometry.boundingSphere.radius, 1e-3);
    this.marker.scale.setScalar(this.radius * MARKER_SCALE);
    this.applyColors();
  }

  materialFor(group, images) {
    const map = this.textureFor(group.material, images);
    const material = new THREE.MeshStandardMaterial({
      map,
      color: map ? 0xffffff : UNTEXTURED,
      roughness: 0.78,
      metalness: 0.02,
      vertexColors: true,
      side: THREE.DoubleSide,
    });
    // Kept so curvature shading can drop the texture and put it back unchanged.
    material.userData.map = map;
    return material;
  }

  textureFor(name, images) {
    const image = images?.get(name);
    if (!image) return null;
    if (!this.textures.has(name)) {
      const texture = new THREE.Texture(image);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = this.renderer?.capabilities.getMaxAnisotropy() ?? 1;
      texture.needsUpdate = true;
      this.textures.set(name, texture);
    }
    return this.textures.get(name);
  }

  setVisible(visible) {
    this.group.visible = visible;
    if (!visible) this.hideMarker();
  }

  get visible() {
    return this.group.visible;
  }

  clear() {
    this.clearStrokes();
    if (this.mesh) {
      this.group.remove(this.mesh);
      this.mesh.geometry.dispose();
      for (const material of this.materials ?? []) material.dispose();
      this.mesh = null;
    }
    for (const texture of this.textures.values()) texture.dispose();
    this.textures.clear();
    this.materials = null;
    this.crop = null;
    this.index = null;
    this.regions = null;
    this.highlight = null;
    this.hideMarker();
  }

  /** Texture is what the tooth looks like; curvature is where its edges are. Both keep
   *  the region tint on top, so switching never loses track of what is selected. */
  setShading(mode) {
    this.shading = mode;
    for (const material of this.materials ?? []) {
      const map = material.userData.map ?? null;
      material.map = mode === 'curvature' ? null : map;
      // In curvature mode the vertex colours carry the reading, so the base has to be
      // white and let them through untouched.
      material.color.setHex(mode === 'curvature' || map ? 0xffffff : UNTEXTURED);
      material.needsUpdate = true;
    }
    this.applyColors();
  }

  setRegions(regions) {
    this.regions = regions;
    this.highlight = null;
    this.applyColors();
  }

  /** Which region a face belongs to. A cut face straddles the curve, so it answers with
   *  whichever side holds most of it -- that is the one the pointer is over. */
  componentAt(face) {
    if (!this.regions) return null;
    const whole = this.regions.face_component[face];
    if (whole >= 0) return whole;
    const cut = this.regions.cutByFace.get(face);
    if (!cut?.parts?.length) return null;
    return cut.parts.reduce((best, part) => (part.fraction > best.fraction ? part : best)).component;
  }

  setHighlight(component) {
    if (component === this.highlight) return false;
    this.highlight = component;
    this.applyColors();
    return true;
  }

  /** Base shading times the region tint, written straight into the colour attribute.
   *  A cut face is tinted by its coverage fraction, so the partial triangles along a
   *  curve are visible as a softer band -- that band is exactly what gets exported. */
  applyColors() {
    if (!this.mesh || !this.crop) return;
    const attribute = this.mesh.geometry.attributes.color;
    const array = attribute.array;
    const curvature = this.shading === 'curvature' ? this.crop.curvature : null;
    const tint = new THREE.Color(REGION_TINT);
    const faceCount = this.crop.local_faces.length;

    for (let face = 0; face < faceCount; face += 1) {
      const triangle = this.faceTriangle[face];
      if (triangle < 0) continue;
      const strength = this.tintStrength(face);
      for (let corner = 0; corner < 3; corner += 1) {
        const index = this.triIndices[triangle * 3 + corner];
        let r = 1;
        let g = 1;
        let b = 1;
        if (curvature) {
          const color = curvatureColor(curvature[index]);
          r = color[0];
          g = color[1];
          b = color[2];
        }
        if (strength > 0) {
          r += (tint.r - r) * strength;
          g += (tint.g - g) * strength;
          b += (tint.b - b) * strength;
        }
        const at = (triangle * 3 + corner) * 3;
        array[at] = r;
        array[at + 1] = g;
        array[at + 2] = b;
      }
    }
    attribute.needsUpdate = true;
  }

  tintStrength(face) {
    if (this.highlight === null || !this.regions) return 0;
    if (this.regions.face_component[face] === this.highlight) return 0.62;
    const cut = this.regions.cutByFace.get(face);
    if (!cut) return 0;
    const part = cut.parts.find((item) => item.component === this.highlight);
    return part ? 0.62 * part.fraction : 0;
  }

  // -- drawing -------------------------------------------------------------------

  makeTracer() {
    return new StrokeTracer(this.crop);
  }

  /** Ray for a canvas point, then the nearest triangle along it, via the BVH. */
  caster(camera, rect) {
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    return (screen) => {
      if (!this.index) return null;
      pointer.x = (screen.x / rect.width) * 2 - 1;
      pointer.y = -((screen.y / rect.height) * 2 - 1);
      raycaster.setFromCamera(pointer, camera);
      const { origin, direction } = raycaster.ray;
      return this.index.raycast([origin.x, origin.y, origin.z], [direction.x, direction.y, direction.z]);
    };
  }

  /** Where a `{ face, bary }` surface point actually is. */
  positionOf(point) {
    const tri = this.crop.local_faces[point.face];
    const out = [0, 0, 0];
    for (let corner = 0; corner < 3; corner += 1) {
      const vertex = this.crop.local_vertices[tri[corner]];
      out[0] += point.bary[corner] * vertex[0];
      out[1] += point.bary[corner] * vertex[1];
      out[2] += point.bary[corner] * vertex[2];
    }
    return out;
  }

  /** What fixes the cutting plane a drawn segment is traced along: the eye for a
   *  perspective camera, the view direction for an orthographic one. The crop sits at
   *  identity, so world coordinates are already the crop's own. */
  viewer(camera) {
    camera.updateMatrixWorld();
    if (camera.isOrthographicCamera) {
      const direction = camera.getWorldDirection(new THREE.Vector3());
      return { direction: [direction.x, direction.y, direction.z] };
    }
    const eye = camera.getWorldPosition(new THREE.Vector3());
    return { eye: [eye.x, eye.y, eye.z] };
  }

  /** Any position in the crop -> `[x, y, w]`. */
  pointProjector(camera, rect) {
    camera.updateMatrixWorld();
    const point = new THREE.Vector4();
    return (position) => {
      point.set(position[0], position[1], position[2], 1)
        .applyMatrix4(camera.matrixWorldInverse)
        .applyMatrix4(camera.projectionMatrix);
      const w = Math.abs(point.w) < 1e-12 ? 1e-12 : point.w;
      return [((point.x / w) * 0.5 + 0.5) * rect.width, (-(point.y / w) * 0.5 + 0.5) * rect.height, w];
    };
  }

  /** A line is drawn as one polyline through all of its points, even where the tracer
   *  split it into runs.
   *
   *  A run ends where the drawn segment passes over a fold and the surface under it is no
   *  longer the surface in front of the camera. Every point still lies on the straight
   *  screen line, so joining across the break reads as the straight line it was drawn as;
   *  the split is kept in the data, where it means something, rather than shown as a gap. */
  setStrokes(strokes, pending, neighbors) {
    this.clearStrokes();
    for (const stroke of strokes ?? []) this.addRun(stroke.flat(), STROKE_COLOR);
    if (pending?.length) this.addRun(pending.flat(), PENDING_COLOR);
    for (const neighbor of neighbors ?? []) this.addRun(neighbor, NEIGHBOR_COLOR);
  }

  /** Depth-tested only, so a curve on the far side of the tooth is hidden rather than
   *  drawn through it. The plane cut a segment is traced along genuinely dives into
   *  fissures and round overhangs, so without this the line reads as a tangle. */
  addRun(run, color) {
    if (!run || run.length < 2 || !this.crop) return;
    const positions = runPositions(this.crop, run, this.radius * STROKE_LIFT, this.vertexNormals);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, depthTest: true }));
    line.renderOrder = 50;
    this.strokeGroup.add(line);
  }

  clearStrokes() {
    const geometries = new Set();
    for (const line of this.strokeGroup.children) {
      geometries.add(line.geometry);
      line.material.dispose();
    }
    for (const geometry of geometries) geometry.dispose();
    this.strokeGroup.clear();
    this.setAnchors([]);
  }

  /** The points the annotator actually clicked, so the line reads as something placed
   *  rather than something that just appeared. Drawn without depth test: an anchor on the
   *  far side of the tooth still shows where the line is pinned.
   *
   *  `highlight` is the index of the anchor the next click would land on -- the start
   *  point when the line is close enough to be closed -- drawn larger and in the accent
   *  colour so closing a loop is aiming at a target rather than guessing. */
  setAnchors(positions, highlight = -1) {
    for (const item of this.anchorGroup.children) {
      item.geometry.dispose();
      item.material.dispose();
    }
    this.anchorGroup.clear();
    if (!positions?.length) return;
    this.addAnchorPoints(positions, ANCHOR_COLOR, ANCHOR_SIZE);
    if (highlight >= 0 && positions[highlight]) {
      this.addAnchorPoints([positions[highlight]], ANCHOR_TARGET_COLOR, ANCHOR_TARGET_SIZE);
    }
  }

  /** The point on an existing line that the next click would land on, if any. */
  setSnapTarget(position) {
    if (position) this.addAnchorPoints([position], SNAP_TARGET_COLOR, ANCHOR_TARGET_SIZE);
  }

  addAnchorPoints(positions, color, size) {
    const array = new Float32Array(positions.length * 3);
    for (const [index, position] of positions.entries()) array.set(position, index * 3);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(array, 3));
    const points = new THREE.Points(
      geometry,
      new THREE.PointsMaterial({
        color,
        size: this.radius * size,
        sizeAttenuation: true,
        // Depth-tested like the curves: a point behind the tooth should be behind it.
        depthTest: true,
        // A point sprite is a square; the disc texture is what makes it read as a dot,
        // and alphaTest keeps it from needing to be sorted against the mesh.
        map: discTexture(),
        alphaTest: 0.5,
        transparent: true,
      })
    );
    points.renderOrder = 55;
    this.anchorGroup.add(points);
  }

  // -- pointer feedback ----------------------------------------------------------

  hitDetails(hit) {
    if (!hit || !this.crop) return null;
    const normal = new THREE.Vector3();
    const tri = this.crop.local_faces[hit.face];
    for (let corner = 0; corner < 3; corner += 1) {
      const index = tri[corner];
      normal.x += hit.bary[corner] * this.vertexNormals[index * 3];
      normal.y += hit.bary[corner] * this.vertexNormals[index * 3 + 1];
      normal.z += hit.bary[corner] * this.vertexNormals[index * 3 + 2];
    }
    if (normal.lengthSq() < 1e-20) normal.set(0, 0, 1);
    normal.normalize();
    return {
      ...hit,
      position: new THREE.Vector3(hit.point[0], hit.point[1], hit.point[2]),
      normal,
      originalFace: this.crop.original_face_ids[hit.face],
    };
  }

  showMarker(hit) {
    if (!hit) {
      this.hideMarker();
      return;
    }
    this.marker.position.copy(hit.position).addScaledVector(hit.normal, this.radius * 0.005);
    this.marker.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), hit.normal);
    this.marker.visible = true;
  }

  hideMarker() {
    if (this.marker) this.marker.visible = false;
  }
}

/**
 * Two coincident copies of the marker. The faint one ignores depth and so is always
 * drawn; the solid one is depth-tested and drawn after, covering the faint one exactly
 * wherever the spot is really in view. What is left showing faint is precisely the part
 * the surface is hiding -- per pixel, so a marker on a silhouette reads correctly too.
 */
function makeMarker() {
  const group = new THREE.Group();
  const shapes = {
    ring: new THREE.RingGeometry(MARKER_RING_INNER, 1, 48),
    dot: new THREE.CircleGeometry(MARKER_DOT, 20),
  };
  const hidden = markerLayer(shapes, { opacity: 0.34, depthTest: false, order: 60 });
  const visible = markerLayer(shapes, { opacity: 0.95, depthTest: true, order: 61 });
  group.add(hidden.ring, hidden.dot, visible.ring, visible.dot);
  return group;
}

let disc = null;

/** A soft-edged white disc, generated once, used to round off the anchor sprites. */
function discTexture() {
  if (disc) return disc;
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext('2d');
  context.fillStyle = '#fff';
  context.beginPath();
  context.arc(size / 2, size / 2, size / 2 - 2, 0, Math.PI * 2);
  context.fill();
  disc = new THREE.CanvasTexture(canvas);
  disc.needsUpdate = true;
  return disc;
}

function markerLayer(shapes, { opacity, depthTest, order }) {
  // The marker lies tangent to the surface it sits on, so the depth-tested copy needs
  // the offset to keep it from fighting with the triangle underneath it.
  const common = {
    transparent: true,
    opacity,
    depthTest,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
  };
  const ringMesh = new THREE.Mesh(shapes.ring, new THREE.MeshBasicMaterial({ ...common, color: MARKER_ACCENT }));
  const dotMesh = new THREE.Mesh(shapes.dot, new THREE.MeshBasicMaterial({ ...common, color: 0xf3f5ee }));
  ringMesh.renderOrder = order;
  dotMesh.renderOrder = order;
  return { ring: ringMesh, dot: dotMesh };
}

/** Blue where the surface is concave, red where it is convex -- the gingival margin and
 *  the interdental contact both read as a dark line. */
export function curvatureColor(value) {
  const t = Math.max(-1, Math.min(1, value ?? 0));
  if (t < 0) {
    const a = -t;
    return [(0.86 * (1 - a) + 0.33 * a), (0.88 * (1 - a) + 0.56 * a), (0.9 * (1 - a) + 1.0 * a)];
  }
  return [(0.86 * (1 - t) + 0.94 * t), (0.88 * (1 - t) + 0.42 * t), (0.9 * (1 - t) + 0.39 * t)];
}

/**
 * One non-indexed geometry for the whole crop, triangles sorted into groups so each
 * material gets its own draw range. Non-indexed because texture coordinates come from
 * the OBJ per face corner, not per vertex.
 */
function buildCropGeometry(crop) {
  const entries = crop.local_faces.map((tri, localFace) => ({
    tri,
    localFace,
    material: crop.face_materials?.[localFace] ?? null,
  }));
  // Stable, so faces keep their relative order inside a material group.
  entries.sort((a, b) => String(a.material).localeCompare(String(b.material)));

  const vertexNormals = computeVertexNormals(crop.local_vertices, crop.local_faces);
  const count = entries.length;
  const positions = new Float32Array(count * 9);
  const normals = new Float32Array(count * 9);
  const uvs = new Float32Array(count * 6);
  const colors = new Float32Array(count * 9).fill(1);
  const triIndices = new Int32Array(count * 3);
  const triLocalFace = new Int32Array(count);
  const faceTriangle = new Int32Array(crop.local_faces.length).fill(-1);

  const groups = [];
  let currentKey = null;
  for (let t = 0; t < count; t += 1) {
    const entry = entries[t];
    const key = String(entry.material);
    if (key !== currentKey) {
      currentKey = key;
      groups.push({ material: entry.material, start: t * 3, count: 0 });
    }
    groups[groups.length - 1].count += 3;
    triLocalFace[t] = entry.localFace;
    faceTriangle[entry.localFace] = t;

    for (let corner = 0; corner < 3; corner += 1) {
      const index = entry.tri[corner];
      triIndices[t * 3 + corner] = index;
      const at = (t * 3 + corner) * 3;
      const vertex = crop.local_vertices[index];
      positions[at] = vertex[0];
      positions[at + 1] = vertex[1];
      positions[at + 2] = vertex[2];
      normals[at] = vertexNormals[index * 3];
      normals[at + 1] = vertexNormals[index * 3 + 1];
      normals[at + 2] = vertexNormals[index * 3 + 2];

      const texture = crop.texture_uvs?.[entry.localFace]?.[corner];
      if (texture && texture[0] !== null && texture[1] !== null) {
        uvs[(t * 3 + corner) * 2] = texture[0];
        uvs[(t * 3 + corner) * 2 + 1] = texture[1];
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  for (const [index, group] of groups.entries()) geometry.addGroup(group.start, group.count, index);
  return { geometry, groups, triIndices, triLocalFace, faceTriangle, vertexNormals };
}

/** Area-weighted vertex normals. */
function computeVertexNormals(vertices, faces) {
  const normals = new Float32Array(vertices.length * 3);
  for (const tri of faces) {
    const a = vertices[tri[0]];
    const b = vertices[tri[1]];
    const c = vertices[tri[2]];
    const ux = b[0] - a[0];
    const uy = b[1] - a[1];
    const uz = b[2] - a[2];
    const vx = c[0] - a[0];
    const vy = c[1] - a[1];
    const vz = c[2] - a[2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const index of tri) {
      normals[index * 3] += nx;
      normals[index * 3 + 1] += ny;
      normals[index * 3 + 2] += nz;
    }
  }
  for (let v = 0; v < vertices.length; v += 1) {
    const x = normals[v * 3];
    const y = normals[v * 3 + 1];
    const z = normals[v * 3 + 2];
    const length = Math.hypot(x, y, z);
    if (length < 1e-20) continue;
    normals[v * 3] = x / length;
    normals[v * 3 + 1] = y / length;
    normals[v * 3 + 2] = z / length;
  }
  return normals;
}
