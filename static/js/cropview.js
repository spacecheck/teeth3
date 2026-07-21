import * as THREE from '../vendor/three.module.js';

// The crop mesh sits in the same coordinate frame as the full scan (compact_submesh
// keeps original vertex positions), so it can be swapped in at identity transform and
// lines up exactly with the instance boundaries and rims already in the scene.
//
// It is always textured: curvature is a reading aid for the flattened map, and the
// mesh is what you cross-check it against, so it keeps the colours of the real scan.

const UNTEXTURED = 0xd8d8d2;
const HANDLE_FILL = 0xe8845c;
const HOLE_FILL = 0x8a93a8;
const MARKER_ACCENT = 0x4fc3b1;
const MARKER_VIRTUAL = 0xe8845c;
// Marker size as a fraction of the crop's bounding radius, then the ring band and centre
// dot as fractions of that. Both marker layers share these, so the only thing separating
// a visible spot from a hidden one is how solid it looks.
const MARKER_SCALE = 0.026;
const MARKER_RING_INNER = 0.84;
const MARKER_DOT = 0.13;
// A polygon edge is straight in UV but curves over the surface, so edges are walked in
// UV steps and lifted sample by sample. The UV map is the unit disk, so the step is an
// absolute size; the cap bounds the cost of a polygon with a very long perimeter.
const POLYGON_COLOR = 0x4fc3b1;
const POLYGON_UV_STEP = 0.005;
const POLYGON_MAX_SAMPLES = 900;

export class CropView {
  constructor(scene, renderer) {
    this.renderer = renderer;
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);
    this.mesh = null;
    this.crop = null;
    this.locator = null;
    this.textures = new Map();
    this.center = new THREE.Vector3();
    this.radius = 1;
    this.polygonGroup = new THREE.Group();
    this.group.add(this.polygonGroup);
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
    this.vertexNormals = built.vertexNormals;
    this.materials = built.groups.map((group) => this.materialFor(group, images));
    this.mesh = new THREE.Mesh(built.geometry, this.materials);
    this.group.add(this.mesh);
    this.locator = new UvLocator(crop.uv, built.triIndices);

    built.geometry.computeBoundingSphere();
    this.center.copy(built.geometry.boundingSphere.center);
    this.radius = Math.max(built.geometry.boundingSphere.radius, 1e-3);
    this.marker.scale.setScalar(this.radius * MARKER_SCALE);
  }

  materialFor(group, images) {
    if (group.kind === 'virtual') {
      return new THREE.MeshStandardMaterial({
        color: group.patchKind === 'handle' ? HANDLE_FILL : HOLE_FILL,
        roughness: 0.9,
        metalness: 0,
        transparent: true,
        opacity: 0.55,
        side: THREE.DoubleSide,
      });
    }
    const map = this.textureFor(group.material, images);
    return new THREE.MeshStandardMaterial({
      map,
      color: map ? 0xffffff : UNTEXTURED,
      roughness: 0.78,
      metalness: 0.02,
      side: THREE.DoubleSide,
    });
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
    this.clearPolygon();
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
    this.locator = null;
    this.hideMarker();
  }

  /** The polygon being drawn in UV, laid onto the surface it will be projected to. */
  setPolygon(points, closed) {
    this.clearPolygon();
    if (!this.locator || !points || points.length < 2) return;
    for (const run of this.liftPath(points, closed)) this.addPolygonRun(run);
  }

  /** Sampled 3D positions along the polygon, split into runs wherever the path leaves
   *  the mapped region -- joining across a gap would draw a line that is not on the
   *  surface at all. */
  liftPath(points, closed) {
    const count = points.length;
    const limit = closed ? count : count - 1;
    let perimeter = 0;
    for (let i = 0; i < limit; i += 1) perimeter += uvDistance(points[i], points[(i + 1) % count]);
    const step = Math.max(POLYGON_UV_STEP, perimeter / POLYGON_MAX_SAMPLES);
    const lift = this.radius * 0.004;

    const runs = [];
    let run = [];
    const sample = (u, v) => {
      const hit = this.locateUv([u, v]);
      if (!hit) {
        if (run.length >= 6) runs.push(run);
        run = [];
        return;
      }
      run.push(
        hit.position.x + hit.normal.x * lift,
        hit.position.y + hit.normal.y * lift,
        hit.position.z + hit.normal.z * lift
      );
    };

    for (let i = 0; i < limit; i += 1) {
      const a = points[i];
      const b = points[(i + 1) % count];
      const steps = Math.max(1, Math.ceil(uvDistance(a, b) / step));
      for (let k = 0; k < steps; k += 1) {
        const t = k / steps;
        sample(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
      }
    }
    const last = closed ? points[0] : points[count - 1];
    sample(last[0], last[1]);
    if (run.length >= 6) runs.push(run);
    return runs;
  }

  addPolygonRun(run) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(run), 3));
    // Same two-pass treatment as the marker: solid where the line is really in view,
    // faint where the tooth is in front of it.
    for (const layer of [{ depthTest: false, opacity: 0.35, order: 50 }, { depthTest: true, opacity: 1, order: 51 }]) {
      const line = new THREE.Line(
        geometry,
        new THREE.LineBasicMaterial({
          color: POLYGON_COLOR,
          transparent: true,
          opacity: layer.opacity,
          depthTest: layer.depthTest,
          depthWrite: false,
        })
      );
      line.renderOrder = layer.order;
      this.polygonGroup.add(line);
    }
  }

  clearPolygon() {
    const geometries = new Set();
    for (const line of this.polygonGroup.children) {
      geometries.add(line.geometry);
      line.material.dispose();
    }
    for (const geometry of geometries) geometry.dispose();
    this.polygonGroup.clear();
  }

  /** UV point -> the exact spot on the crop surface it came from. */
  locateUv(point) {
    if (!this.locator || !this.crop) return null;
    const found = this.locator.locate(point[0], point[1]);
    if (!found) return null;
    return this.hitFromTriangle(found.triangle, found.bary);
  }

  /** Pointer ray -> the spot on the crop surface, reported back in UV coordinates. */
  raycast(raycaster) {
    if (!this.mesh) return null;
    const hits = raycaster.intersectObject(this.mesh, false);
    if (!hits.length) return null;
    const hit = hits[0];
    const triangle = hit.faceIndex;
    const [ia, ib, ic] = this.triangleVertices(triangle);
    const bary = THREE.Triangle.getBarycoord(
      hit.point,
      vector(this.crop.local_vertices[ia]),
      vector(this.crop.local_vertices[ib]),
      vector(this.crop.local_vertices[ic]),
      new THREE.Vector3()
    );
    if (!bary) return null;
    return this.hitFromTriangle(triangle, [bary.x, bary.y, bary.z]);
  }

  triangleVertices(triangle) {
    const t = triangle * 3;
    return [this.triIndices[t], this.triIndices[t + 1], this.triIndices[t + 2]];
  }

  hitFromTriangle(triangle, bary) {
    const [ia, ib, ic] = this.triangleVertices(triangle);
    const vertices = this.crop.local_vertices;
    const uv = this.crop.uv;
    const localFace = this.triLocalFace[triangle];
    const position = new THREE.Vector3();
    const normal = new THREE.Vector3();
    for (const [weight, index] of [[bary[0], ia], [bary[1], ib], [bary[2], ic]]) {
      position.x += weight * vertices[index][0];
      position.y += weight * vertices[index][1];
      position.z += weight * vertices[index][2];
      normal.x += weight * this.vertexNormals[index * 3];
      normal.y += weight * this.vertexNormals[index * 3 + 1];
      normal.z += weight * this.vertexNormals[index * 3 + 2];
    }
    if (normal.lengthSq() < 1e-20) normal.set(0, 0, 1);
    normal.normalize();
    return {
      triangle,
      localFace,
      virtual: localFace < 0,
      originalFace: localFace >= 0 ? this.crop.original_face_ids[localFace] : null,
      position,
      normal,
      uv: [
        bary[0] * uv[ia][0] + bary[1] * uv[ib][0] + bary[2] * uv[ic][0],
        bary[0] * uv[ia][1] + bary[1] * uv[ib][1] + bary[2] * uv[ic][1],
      ],
    };
  }

  showMarker(hit) {
    if (!hit) {
      this.hideMarker();
      return;
    }
    this.marker.position.copy(hit.position).addScaledVector(hit.normal, this.radius * 0.005);
    this.marker.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), hit.normal);
    const color = hit.virtual ? MARKER_VIRTUAL : MARKER_ACCENT;
    for (const ring of this.marker.userData.rings) ring.material.color.setHex(color);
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
 * They share geometry, so the solid copy covers the faint one exactly by construction.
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
  group.userData.rings = [hidden.ring, visible.ring];
  return group;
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

function vector(point) {
  return new THREE.Vector3(point[0], point[1], point[2]);
}

function uvDistance(a, b) {
  return Math.hypot(b[0] - a[0], b[1] - a[1]);
}

/**
 * One non-indexed geometry for the whole crop, triangles sorted into groups so each
 * material (and the virtual fill patches) gets its own draw range. Non-indexed because
 * texture coordinates come from the OBJ per face corner, not per vertex.
 */
function buildCropGeometry(crop) {
  const patchKinds = new Map();
  for (const patch of crop.virtual_patches ?? []) patchKinds.set(patch.centroid, patch.kind);

  const entries = [];
  for (let i = 0; i < crop.local_faces.length; i += 1) {
    const material = crop.face_materials?.[i] ?? null;
    entries.push({ tri: crop.local_faces[i], localFace: i, kind: 'material', material, key: `m:${material ?? ''}` });
  }
  for (const tri of crop.virtual_faces ?? []) {
    const patchKind = tri.map((v) => patchKinds.get(v)).find(Boolean) ?? 'hole';
    entries.push({ tri, localFace: -1, kind: 'virtual', patchKind, key: `v:${patchKind}` });
  }
  // Stable, so faces keep their relative order inside a material group.
  entries.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

  const vertexNormals = computeVertexNormals(crop.local_vertices, crop.local_faces, crop.virtual_faces ?? []);

  const count = entries.length;
  const positions = new Float32Array(count * 9);
  const normals = new Float32Array(count * 9);
  const uvs = new Float32Array(count * 6);
  const triIndices = new Int32Array(count * 3);
  const triLocalFace = new Int32Array(count);

  const groups = [];
  let currentKey = null;
  for (let t = 0; t < count; t += 1) {
    const entry = entries[t];
    if (entry.key !== currentKey) {
      currentKey = entry.key;
      groups.push({ kind: entry.kind, material: entry.material ?? null, patchKind: entry.patchKind, start: t * 3, count: 0 });
    }
    groups[groups.length - 1].count += 3;
    triLocalFace[t] = entry.localFace;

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

      const texture = entry.localFace >= 0 ? crop.texture_uvs?.[entry.localFace]?.[corner] : null;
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
  for (const [index, group] of groups.entries()) geometry.addGroup(group.start, group.count, index);
  return { geometry, groups, triIndices, triLocalFace, vertexNormals };
}

/** Area-weighted vertex normals. Virtual faces only contribute where nothing else does,
 *  so the fill caps do not tilt the normals of the real rim vertices they share. */
function computeVertexNormals(vertices, realFaces, virtualFaces) {
  const normals = new Float32Array(vertices.length * 3);
  accumulateNormals(normals, vertices, realFaces);
  const orphans = [];
  for (let v = 0; v < vertices.length; v += 1) {
    if (normals[v * 3] === 0 && normals[v * 3 + 1] === 0 && normals[v * 3 + 2] === 0) orphans.push(v);
  }
  if (orphans.length && virtualFaces.length) {
    const fallback = new Float32Array(vertices.length * 3);
    accumulateNormals(fallback, vertices, virtualFaces);
    for (const v of orphans) {
      normals[v * 3] = fallback[v * 3];
      normals[v * 3 + 1] = fallback[v * 3 + 1];
      normals[v * 3 + 2] = fallback[v * 3 + 2];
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

function accumulateNormals(normals, vertices, faces) {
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
}

/**
 * Uniform grid over the UV triangles, in CSR layout, for point location on every
 * pointer move. A point inside a triangle is always inside that triangle's bounding
 * box, so looking only at the point's own cell never misses a hit.
 */
class UvLocator {
  constructor(uv, triIndices) {
    this.uv = uv;
    this.triIndices = triIndices;
    const count = triIndices.length / 3;

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < triIndices.length; i += 1) {
      const point = uv[triIndices[i]];
      if (point[0] < minX) minX = point[0];
      if (point[0] > maxX) maxX = point[0];
      if (point[1] < minY) minY = point[1];
      if (point[1] > maxY) maxY = point[1];
    }
    this.minX = minX;
    this.minY = minY;
    this.cells = Math.max(1, Math.min(256, Math.round(Math.sqrt(count / 2))));
    this.stepX = (maxX - minX) / this.cells || 1;
    this.stepY = (maxY - minY) / this.cells || 1;

    const cellCount = this.cells * this.cells;
    const starts = new Int32Array(cellCount + 1);
    const bounds = new Int32Array(count * 4);
    for (let t = 0; t < count; t += 1) {
      const box = this.triangleCells(t);
      bounds.set(box, t * 4);
      for (let cy = box[1]; cy <= box[3]; cy += 1) {
        for (let cx = box[0]; cx <= box[2]; cx += 1) starts[cy * this.cells + cx + 1] += 1;
      }
    }
    for (let i = 0; i < cellCount; i += 1) starts[i + 1] += starts[i];
    const items = new Int32Array(starts[cellCount]);
    const cursor = starts.slice(0, cellCount);
    for (let t = 0; t < count; t += 1) {
      for (let cy = bounds[t * 4 + 1]; cy <= bounds[t * 4 + 3]; cy += 1) {
        for (let cx = bounds[t * 4]; cx <= bounds[t * 4 + 2]; cx += 1) {
          const cell = cy * this.cells + cx;
          items[cursor[cell]] = t;
          cursor[cell] += 1;
        }
      }
    }
    this.starts = starts;
    this.items = items;
  }

  triangleCells(triangle) {
    const t = triangle * 3;
    const a = this.uv[this.triIndices[t]];
    const b = this.uv[this.triIndices[t + 1]];
    const c = this.uv[this.triIndices[t + 2]];
    return [
      this.cellX(Math.min(a[0], b[0], c[0])),
      this.cellY(Math.min(a[1], b[1], c[1])),
      this.cellX(Math.max(a[0], b[0], c[0])),
      this.cellY(Math.max(a[1], b[1], c[1])),
    ];
  }

  cellX(x) {
    return Math.max(0, Math.min(this.cells - 1, Math.floor((x - this.minX) / this.stepX)));
  }

  cellY(y) {
    return Math.max(0, Math.min(this.cells - 1, Math.floor((y - this.minY) / this.stepY)));
  }

  locate(x, y) {
    const cell = this.cellY(y) * this.cells + this.cellX(x);
    for (let i = this.starts[cell]; i < this.starts[cell + 1]; i += 1) {
      const triangle = this.items[i];
      const bary = this.barycentric(triangle, x, y);
      if (bary) return { triangle, bary };
    }
    return null;
  }

  barycentric(triangle, x, y) {
    const t = triangle * 3;
    const a = this.uv[this.triIndices[t]];
    const b = this.uv[this.triIndices[t + 1]];
    const c = this.uv[this.triIndices[t + 2]];
    const e1x = b[0] - a[0];
    const e1y = b[1] - a[1];
    const e2x = c[0] - a[0];
    const e2y = c[1] - a[1];
    const denom = e1x * e2y - e1y * e2x;
    if (Math.abs(denom) < 1e-18) return null;
    const px = x - a[0];
    const py = y - a[1];
    const b1 = (px * e2y - py * e2x) / denom;
    const b2 = (e1x * py - e1y * px) / denom;
    const b0 = 1 - b1 - b2;
    const eps = -1e-9;
    return b0 >= eps && b1 >= eps && b2 >= eps ? [b0, b1, b2] : null;
  }
}
