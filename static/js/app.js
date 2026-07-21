import * as THREE from '../vendor/three.module.js';
import { TrackballControls } from '../vendor/TrackballControls.js';
import { MTLLoader } from '../vendor/MTLLoader.js';
import { OBJLoader } from '../vendor/OBJLoader.js';
import { CropView } from './cropview.js';

const els = {
  host: document.querySelector('#canvasHost'),
  uvCanvas: document.querySelector('#uvCanvas'),
  caseSelect: document.querySelector('#caseSelect'),
  caseMeta: document.querySelector('#caseMeta'),
  radiusSlider: document.querySelector('#radiusSlider'),
  radiusValue: document.querySelector('#radiusValue'),
  flipViewButton: document.querySelector('#flipViewButton'),
  resetViewButton: document.querySelector('#resetViewButton'),
  scanViewButton: document.querySelector('#scanViewButton'),
  cropViewButton: document.querySelector('#cropViewButton'),
  cropStatus: document.querySelector('#cropStatus'),
  textureButton: document.querySelector('#textureButton'),
  curvatureButton: document.querySelector('#curvatureButton'),
  undoButton: document.querySelector('#undoButton'),
  clearButton: document.querySelector('#clearButton'),
  saveInstanceButton: document.querySelector('#saveInstanceButton'),
  uvStatus: document.querySelector('#uvStatus'),
  instanceList: document.querySelector('#instanceList'),
  saveAllButton: document.querySelector('#saveAllButton'),
  saveStatus: document.querySelector('#saveStatus'),
  toolStatus: document.querySelector('#toolStatus'),
  faceStatus: document.querySelector('#faceStatus'),
};

const colors = ['#4fc3b1', '#f0c95a', '#72a6ff', '#ef6c63', '#a88cff', '#7bd66f', '#ff9d5c', '#e879c7'];
const state = {
  cases: [],
  caseInfo: null,
  meshMeta: null,
  annotation: null,
  meshObject: null,
  meshes: [],
  faceRecords: [],
  raycaster: new THREE.Raycaster(),
  pointer: new THREE.Vector2(),
  hoverHit: null,
  cropPreview: null,
  cropRequest: null,
  currentCrop: null,
  uvMode: 'texture',
  uvTransform: null,
  polygon: [],
  polygonRefs: [],
  polygonClosed: false,
  polygonHistory: [],
  cropBoundaryBaseline: null,
  draggingVertex: null,
  pendingCloseStart: null,
  hoverUv: null,
  hoverVertex: null,
  hoverSegment: null,
  hoverReference: null,
  draggingReference: null,
  dirty: false,
  textureImages: new Map(),
  texturePixels: new Map(),
  uvBackgrounds: new Map(),
  uvFaceColors: null,
  uvCurvatureColors: null,
  uvViewScale: 1,
  uvViewOffsetX: 0,
  uvViewOffsetY: 0,
  uvPanning: null,
  previewDebounce: null,
  renderFrame: null,
  viewMode: 'scan',
  scanCamera: null,
  uvFromMesh: null,
  polygon3dKey: null,
};

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x151715);

const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
camera.up.set(0, 1, 0);
camera.position.set(0, -90, 45);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(els.host.clientWidth, els.host.clientHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
els.host.appendChild(renderer.domElement);

const controls = new TrackballControls(camera, renderer.domElement);
controls.staticMoving = true;
controls.rotateSpeed = 2.0;
controls.panSpeed = 0.55;
controls.zoomSpeed = 1.05;
controls.noZoom = true;
controls.mouseButtonActions = {
  0: 0, // left: rotate
  1: 2, // middle: pan
  2: 0, // right: rotate
};
controls.keys = [];

scene.add(new THREE.HemisphereLight(0xffffff, 0x454a40, 2.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.1);
keyLight.position.set(50, -70, 90);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xc8fff6, 0.7);
fillLight.position.set(-60, 40, 60);
scene.add(fillLight);

const cropDisk = new THREE.Mesh(
  new THREE.CircleGeometry(1, 96),
  new THREE.MeshBasicMaterial({ color: 0x4fc3b1, transparent: true, opacity: 0.25, depthTest: false, side: THREE.DoubleSide })
);
cropDisk.renderOrder = 20;
cropDisk.visible = false;
scene.add(cropDisk);

const cropOutline = new THREE.LineLoop(
  new THREE.BufferGeometry(),
  new THREE.LineBasicMaterial({ color: 0x4fc3b1, transparent: true, opacity: 0.95, depthTest: false })
);
cropOutline.renderOrder = 21;
cropOutline.visible = false;
scene.add(cropOutline);

const boundaryGroup = new THREE.Group();
boundaryGroup.renderOrder = 30;
scene.add(boundaryGroup);

const cropRimGroup = new THREE.Group();
cropRimGroup.renderOrder = 35;
scene.add(cropRimGroup);

const cropView = new CropView(scene, renderer);

init();

async function init() {
  bindUi();
  resize();
  await loadCases();
  requestRender();
}

function bindUi() {
  els.caseSelect.addEventListener('change', () => loadCase(els.caseSelect.value));
  els.radiusSlider.addEventListener('input', () => {
    els.radiusValue.textContent = `${Number(els.radiusSlider.value).toFixed(1)} mm`;
    if (state.hoverHit) state.cropRequest = makeCropRequest(state.hoverHit);
    els.cropStatus.textContent = `Radius ${Number(els.radiusSlider.value).toFixed(1)} mm. Click to generate UV.`;
    updateCropDisk();
  });
  els.flipViewButton.addEventListener('click', () => resetView(true));
  els.resetViewButton.addEventListener('click', () => resetView(false));
  els.scanViewButton.addEventListener('click', () => setViewMode('scan'));
  els.cropViewButton.addEventListener('click', () => setViewMode('crop'));
  els.textureButton.addEventListener('click', () => setUvMode('texture'));
  els.curvatureButton.addEventListener('click', () => setUvMode('curvature'));
  els.undoButton.addEventListener('click', undoPolygon);
  els.clearButton.addEventListener('click', clearPolygon);
  els.saveInstanceButton.addEventListener('click', saveCurrentInstance);
  els.saveAllButton.addEventListener('click', saveAnnotations);
  renderer.domElement.addEventListener('pointermove', onPointerMove3d);
  renderer.domElement.addEventListener('pointerdown', onPointerDown3d);
  renderer.domElement.addEventListener('wheel', onWheel3d, { passive: false, capture: true });
  renderer.domElement.addEventListener('contextmenu', (event) => event.preventDefault());
  renderer.domElement.addEventListener('pointerleave', () => {
    if (state.viewMode !== 'crop') return;
    state.uvFromMesh = null;
    cropView.hideMarker();
    els.faceStatus.textContent = '';
    drawUv();
    requestRender();
  });
  els.uvCanvas.addEventListener('wheel', onUvWheel, { passive: false });
  els.uvCanvas.addEventListener('pointerdown', onUvPointerDown);
  els.uvCanvas.addEventListener('pointermove', onUvPointerMove);
  els.uvCanvas.addEventListener('pointerup', onUvPointerUp);
  els.uvCanvas.addEventListener('pointerleave', () => {
    state.draggingVertex = null;
    state.uvPanning = null;
    state.hoverUv = null;
    state.hoverVertex = null;
    state.hoverSegment = null;
    state.hoverReference = null;
    state.draggingReference = null;
    cropView.hideMarker();
    requestRender();
    drawUv();
  });
  els.uvCanvas.addEventListener('contextmenu', (event) => event.preventDefault());
  window.addEventListener('resize', resize);
  window.addEventListener('keydown', onKeyDown);
  controls.addEventListener('change', requestRender);
}

async function loadCases() {
  const response = await fetch('/api/cases');
  state.cases = await response.json();
  els.caseSelect.innerHTML = '';
  for (const item of state.cases) {
    const option = document.createElement('option');
    option.value = item.id;
    option.textContent = `${item.name} (${item.face_count.toLocaleString()} faces)`;
    els.caseSelect.append(option);
  }
  if (!state.cases.length) {
    els.caseMeta.textContent = 'No cases found in in_data.';
    return;
  }
  await loadCase(state.cases[0].id);
}

async function loadCase(caseId) {
  clearScene();
  setStatus(`Loading ${caseId}...`);
  state.caseInfo = state.cases.find((item) => item.id === caseId);
  const [meta, annotation] = await Promise.all([
    fetch(`/api/cases/${caseId}/mesh-meta`).then((res) => res.json()),
    fetch(`/api/cases/${caseId}/annotation`).then((res) => res.json()),
    loadMesh(state.caseInfo),
  ]);
  state.meshMeta = meta;
  state.annotation = annotation;
  state.textureImages.clear();
  state.texturePixels.clear();
  await preloadMaterialImages();
  resetView(false);
  updateInstanceList();
  renderSavedInstances();
  els.caseMeta.textContent = `${meta.jaw} jaw, ${meta.vertex_count.toLocaleString()} vertices, ${meta.face_count.toLocaleString()} faces`;
  els.saveStatus.textContent = annotation.updated_at ? `Saved ${new Date(annotation.updated_at).toLocaleString()}` : 'No saved annotation yet.';
  setStatus('Hover a tooth, use the mouse wheel to size the crop, then click to generate UV.');
  drawUv();
  requestRender();
}

async function loadMesh(caseInfo) {
  const object = await new Promise((resolve, reject) => {
    const objLoader = new OBJLoader();
    objLoader.setPath(`/assets/${caseInfo.id}/`);
    if (!caseInfo.mtl_url) {
      objLoader.load('Data.obj', resolve, undefined, reject);
      return;
    }
    const mtlLoader = new MTLLoader();
    mtlLoader.setPath(`/assets/${caseInfo.id}/`);
    mtlLoader.setResourcePath(`/assets/${caseInfo.id}/`);
    mtlLoader.load(caseInfo.mtl_url.split('/').pop(), (materials) => {
      materials.preload();
      objLoader.setMaterials(materials);
      objLoader.load('Data.obj', resolve, undefined, reject);
    }, undefined, reject);
  });

  state.meshObject = object;
  scene.add(object);
  let offset = 0;
  object.traverse((child) => {
    if (!child.isMesh) return;
    if (child.geometry.index) child.geometry = child.geometry.toNonIndexed();
    child.geometry.computeVertexNormals();
    ensureColorAttribute(child.geometry);
    const source = Array.isArray(child.material) ? child.material[0] : child.material;
    const material = new THREE.MeshStandardMaterial({
      map: source?.map ?? null,
      color: 0xffffff,
      roughness: 0.78,
      metalness: 0.02,
      vertexColors: true,
      side: THREE.DoubleSide,
    });
    if (material.map) {
      material.map.colorSpace = THREE.SRGBColorSpace;
      material.map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    }
    child.material = material;
    child.userData.faceOffset = offset;
    child.userData.localFaceCount = child.geometry.attributes.position.count / 3;
    state.meshes.push(child);
    for (let localFace = 0; localFace < child.userData.localFaceCount; localFace += 1) {
      state.faceRecords[offset + localFace] = { mesh: child, localFace };
    }
    offset += child.userData.localFaceCount;
  });
}

function resetView(flip) {
  if (!state.meshMeta) return;
  if (state.viewMode === 'crop') setViewMode('scan');
  resize();
  const center = new THREE.Vector3(...state.meshMeta.center);
  const radius = Math.max(state.meshMeta.radius, 1);
  const baseDirection = new THREE.Vector3(...state.meshMeta.occlusal_direction).normalize();
  if (flip) baseDirection.multiplyScalar(-1);
  const verticalFov = THREE.MathUtils.degToRad(camera.fov);
  const distance = radius / Math.sin(verticalFov / 2) * 0.95;
  camera.near = Math.max(0.001, radius / 1000);
  camera.far = distance + radius * 8;
  camera.position.copy(center).addScaledVector(baseDirection, distance);
  camera.up.set(...state.meshMeta.up);
  camera.updateProjectionMatrix();
  controls.target.copy(center);
  controls.minDistance = radius * 0.05;
  controls.maxDistance = radius * 8;
  controls.update();
  requestRender();
}

/** Swap between the whole scan (where crops are picked) and the current crop on its own.
 *  Both live in the same coordinate frame, so this is a visibility + camera change. */
function setViewMode(mode) {
  const target = mode === 'crop' && state.currentCrop ? 'crop' : 'scan';
  if (target === state.viewMode) {
    if (target === 'crop') frameCrop();
    updateViewModeControls();
    return;
  }
  // Set first: restoreCamera can fall back to resetView, which re-enters here.
  state.viewMode = target;
  if (target === 'crop') {
    state.scanCamera = captureCamera();
    if (state.meshObject) state.meshObject.visible = false;
    cropView.setVisible(true);
    frameCrop();
    setStatus('Crop view. Hover the UV map to find the matching spot here, or press V for the full scan.');
  } else {
    cropView.setVisible(false);
    if (state.meshObject) state.meshObject.visible = true;
    restoreCamera(state.scanCamera);
    setStatus('Full scan. Hover a tooth, use the mouse wheel to size the crop, then click to generate UV.');
  }
  state.hoverHit = null;
  state.uvFromMesh = null;
  cropDisk.visible = false;
  cropOutline.visible = false;
  els.faceStatus.textContent = '';
  updateViewModeControls();
  drawUv();
  requestRender();
}

function updateViewModeControls() {
  els.cropViewButton.disabled = !state.currentCrop;
  els.scanViewButton.classList.toggle('active', state.viewMode === 'scan');
  els.cropViewButton.classList.toggle('active', state.viewMode === 'crop');
}

function frameCrop() {
  if (!state.currentCrop) return;
  resize();
  // Look at the crop from where the annotator was looking when they clicked it.
  const request = state.cropRequest;
  const direction = request ? new THREE.Vector3(...request.view_direction).normalize() : camera.getWorldDirection(new THREE.Vector3());
  const radius = Math.max(cropView.radius, 1e-3);
  const distance = (radius / Math.sin(THREE.MathUtils.degToRad(camera.fov) / 2)) * 1.25;
  camera.near = Math.max(0.001, radius / 500);
  camera.far = distance + radius * 12;
  camera.position.copy(cropView.center).addScaledVector(direction, -distance);
  camera.updateProjectionMatrix();
  controls.target.copy(cropView.center);
  controls.minDistance = radius * 0.05;
  controls.maxDistance = radius * 20;
  controls.update();
  requestRender();
}

function captureCamera() {
  return {
    position: camera.position.clone(),
    up: camera.up.clone(),
    target: controls.target.clone(),
    near: camera.near,
    far: camera.far,
    minDistance: controls.minDistance,
    maxDistance: controls.maxDistance,
  };
}

function restoreCamera(saved) {
  if (!saved) {
    resetView(false);
    return;
  }
  camera.position.copy(saved.position);
  camera.up.copy(saved.up);
  camera.near = saved.near;
  camera.far = saved.far;
  camera.updateProjectionMatrix();
  controls.target.copy(saved.target);
  controls.minDistance = saved.minDistance;
  controls.maxDistance = saved.maxDistance;
  controls.update();
  requestRender();
}

/** UV cursor -> ring on the crop surface. */
function markCropFromUv(uvPoint) {
  if (state.viewMode !== 'crop') return;
  const hit = uvPoint ? cropView.locateUv(uvPoint) : null;
  cropView.showMarker(hit);
  els.faceStatus.textContent = correspondenceLabel(hit);
  requestRender();
}

/** Crop surface under the pointer -> crosshair on the UV map. */
function markUvFromMesh(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  state.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  state.pointer.y = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
  state.raycaster.setFromCamera(state.pointer, camera);
  const hit = cropView.raycast(state.raycaster);
  state.uvFromMesh = hit ? hit.uv : null;
  cropView.showMarker(hit);
  els.faceStatus.textContent = correspondenceLabel(hit);
  drawUv();
  requestRender();
}

function correspondenceLabel(hit) {
  if (!hit) return '';
  return hit.virtual ? 'virtual fill patch (not real surface)' : `face ${hit.originalFace.toLocaleString()}`;
}

function onPointerMove3d(event) {
  if (state.viewMode === 'crop') {
    markUvFromMesh(event);
    return;
  }
  const hit = pick(event);
  state.hoverHit = hit;
  if (!hit) {
    els.faceStatus.textContent = '';
    cropDisk.visible = false;
    cropOutline.visible = false;
    requestRender();
    return;
  }
  els.faceStatus.textContent = `face ${hit.faceId.toLocaleString()}`;
  state.cropRequest = makeCropRequest(hit);
  els.cropStatus.textContent = `Radius ${Number(els.radiusSlider.value).toFixed(1)} mm. Click to generate UV.`;
  updateCropDisk();
}

function onPointerDown3d(event) {
  if (state.viewMode === 'crop') return;
  if (event.button !== 0 || !state.hoverHit) return;
  event.preventDefault();
  state.cropRequest = makeCropRequest(state.hoverHit);
  generateUvCrop(state.cropRequest);
}

function onWheel3d(event) {
  event.preventDefault();
  event.stopImmediatePropagation();
  if (state.viewMode === 'crop') {
    dollyCamera(event.deltaY);
    return;
  }
  if (!state.hoverHit) {
    dollyCamera(event.deltaY);
    els.cropStatus.textContent = 'Scrolled empty viewport: moved camera. Scroll over the scan to resize crop.';
    return;
  }
  const input = els.radiusSlider;
  const step = Number(input.step || 0.5);
  const direction = event.deltaY > 0 ? -1 : 1;
  const next = Math.max(Number(input.min), Math.min(Number(input.max), Number(input.value) + direction * step));
  if (next === Number(input.value)) return;
  input.value = String(next);
  els.radiusValue.textContent = `${next.toFixed(1)} mm`;
  if (state.hoverHit) state.cropRequest = makeCropRequest(state.hoverHit);
  els.cropStatus.textContent = `Radius ${next.toFixed(1)} mm. Click to generate UV.`;
  updateCropDisk();
}

function dollyCamera(deltaY) {
  const target = controls.target.clone();
  const offset = camera.position.clone().sub(target);
  const distance = offset.length();
  if (distance <= 0) return;
  const factor = Math.exp(deltaY * 0.001);
  const minDistance = controls.minDistance || 0.001;
  const maxDistance = controls.maxDistance || Infinity;
  const nextDistance = Math.max(minDistance, Math.min(maxDistance, distance * factor));
  camera.position.copy(target).addScaledVector(offset.normalize(), nextDistance);
  camera.updateProjectionMatrix();
  controls.update();
  requestRender();
}

function pick(event) {
  if (!state.meshes.length) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  state.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  state.pointer.y = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
  state.raycaster.setFromCamera(state.pointer, camera);
  const hits = state.raycaster.intersectObjects(state.meshes, false);
  if (!hits.length) return null;
  const hit = hits[0];
  return {
    point: hit.point.clone(),
    faceId: hit.object.userData.faceOffset + hit.faceIndex,
    normal: hit.face.normal.clone().transformDirection(hit.object.matrixWorld),
  };
}

function makeCropRequest(hit) {
  const direction = controls.target.clone().sub(camera.position).normalize();
  return {
    hit_face_id: hit.faceId,
    hit_point: [hit.point.x, hit.point.y, hit.point.z],
    view_direction: [direction.x, direction.y, direction.z],
    radius_mm: Number(els.radiusSlider.value),
  };
}

function updateCropDisk() {
  if (!state.hoverHit) return;
  const radius = Number(els.radiusSlider.value);
  cropDisk.position.copy(state.hoverHit.point);
  const direction = controls.target.clone().sub(camera.position).normalize();
  cropDisk.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), direction);
  cropDisk.scale.setScalar(radius);
  cropDisk.visible = true;

  const positions = [];
  const basisA = new THREE.Vector3(1, 0, 0);
  if (Math.abs(basisA.dot(direction)) > 0.9) basisA.set(0, 1, 0);
  basisA.cross(direction).normalize();
  const basisB = direction.clone().cross(basisA).normalize();
  for (let i = 0; i < 128; i += 1) {
    const angle = (i / 128) * Math.PI * 2;
    const p = state.hoverHit.point.clone()
      .addScaledVector(basisA, Math.cos(angle) * radius)
      .addScaledVector(basisB, Math.sin(angle) * radius);
    positions.push(p.x, p.y, p.z);
  }
  cropOutline.geometry.dispose();
  cropOutline.geometry = new THREE.BufferGeometry();
  cropOutline.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
  cropOutline.visible = true;
  requestRender();
}

function scheduleCropPreview(force = false) {
  if (!state.hoverHit && !state.cropRequest) return;
  const request = state.cropRequest ?? makeCropRequest(state.hoverHit);
  request.radius_mm = Number(els.radiusSlider.value);
  if (state.previewDebounce) clearTimeout(state.previewDebounce);
  state.previewDebounce = setTimeout(() => requestCropPreview(request), force ? 0 : 220);
}

async function requestCropPreview(request) {
  if (!state.caseInfo) return;
  try {
    const response = await fetch(`/api/cases/${state.caseInfo.id}/crop-preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) throw new Error(await response.text());
    state.cropPreview = await response.json();
    state.cropRequest = request;
    const preview = state.cropPreview;
    let text = `${preview.face_count.toLocaleString()} faces, ${preview.boundary_loop_count} boundary loop${preview.boundary_loop_count === 1 ? '' : 's'}.`;
    if (preview.message) text += ` ${preview.message}`;
    els.cropStatus.textContent = text;
    tintCropPreview(preview.selected_face_ids);
  } catch (error) {
    els.cropStatus.textContent = String(error.message ?? error);
  }
}

async function generateUvCrop(requestOverride = null) {
  if (!state.caseInfo || (!state.cropRequest && !requestOverride)) return;
  const request = requestOverride ?? state.cropRequest;
  state.cropRequest = request;
  els.uvStatus.textContent = 'Generating harmonic UV crop...';
  els.cropStatus.textContent = 'Generating UV crop from clicked tooth...';
  try {
    const response = await fetch(`/api/cases/${state.caseInfo.id}/uv-crop`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) throw new Error(await response.text());
    state.currentCrop = await response.json();
    mergeLocalNeighborBoundaries();
    state.cropBoundaryBaseline = captureSharedBoundaryState();
    state.polygon = [];
    state.polygonRefs = [];
    state.polygonClosed = false;
    state.polygonHistory = [];
    state.uvBackgrounds.clear();
    state.uvFaceColors = null;
    state.uvCurvatureColors = null;
    state.uvViewScale = 1;
    state.uvViewOffsetX = 0;
    state.uvViewOffsetY = 0;
    computeUvTransform();
    const crop = state.currentCrop;
    const repairs = [];
    if (crop.holes_filled) repairs.push(`${crop.holes_filled} tunnel opening${crop.holes_filled === 1 ? '' : 's'} filled`);
    if (crop.handles_cut) repairs.push(`${crop.handles_cut} handle${crop.handles_cut === 1 ? '' : 's'} cut`);
    const repairText = repairs.length ? ` Repaired: ${repairs.join(', ')} (hatched areas are not real surface).` : '';
    els.cropStatus.textContent = `${crop.face_count.toLocaleString()} crop faces, ${crop.boundary_loop_count} boundary loop${crop.boundary_loop_count === 1 ? '' : 's'}.${repairText}`;
    els.uvStatus.textContent = `${crop.face_count.toLocaleString()} crop faces.${repairText}`;
    renderCropRims3d();
    cropView.setCrop(crop, state.textureImages);
    state.polygon3dKey = null; // new locator: whatever was drawn has to be lifted again
    setViewMode('crop');
    drawUv();
    updatePolygonControls();
    window.setTimeout(warmUvBackgrounds, 0);
  } catch (error) {
    els.uvStatus.textContent = String(error.message ?? error);
    els.cropStatus.textContent = 'Crop could not be flattened. Adjust the radius with the mouse wheel and click again.';
  } finally {
  }
}

function setUvMode(mode) {
  state.uvMode = mode;
  els.textureButton.classList.toggle('active', mode === 'texture');
  els.curvatureButton.classList.toggle('active', mode === 'curvature');
  drawUv();
}

function computeUvTransform() {
  if (!state.currentCrop) return;
  const uv = state.currentCrop.uv;
  const xs = uv.map((p) => p[0]);
  const ys = uv.map((p) => p[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const rect = els.uvCanvas.getBoundingClientRect();
  const pad = 24;
  const baseScale = Math.min((rect.width - pad * 2) / (maxX - minX || 1), (rect.height - pad * 2) / (maxY - minY || 1));
  const scale = baseScale * state.uvViewScale;
  state.uvTransform = {
    minX,
    maxY,
    scale,
    padX: (rect.width - (maxX - minX) * scale) * 0.5 + state.uvViewOffsetX,
    padY: (rect.height - (maxY - minY) * scale) * 0.5 + state.uvViewOffsetY,
  };
}

function uvToCanvas(point) {
  const t = state.uvTransform;
  return [(point[0] - t.minX) * t.scale + t.padX, (t.maxY - point[1]) * t.scale + t.padY];
}

function canvasToUv(x, y) {
  const t = state.uvTransform;
  return [(x - t.padX) / t.scale + t.minX, t.maxY - (y - t.padY) / t.scale];
}

function drawUv() {
  const canvas = els.uvCanvas;
  const ctx = canvas.getContext('2d');
  const dpr = Math.min(window.devicePixelRatio, 2);
  const rect = canvas.getBoundingClientRect();
  const pixelWidth = Math.max(1, Math.floor(rect.width * dpr));
  const pixelHeight = Math.max(1, Math.floor(rect.height * dpr));
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
    state.uvBackgrounds.clear();
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.fillStyle = '#101210';
  ctx.fillRect(0, 0, rect.width, rect.height);
  if (!state.currentCrop) {
    ctx.fillStyle = '#aeb8aa';
    ctx.fillText('Generate a UV crop to annotate.', 18, 28);
    return;
  }
  computeUvTransform();
  drawUvBackground(ctx, rect, dpr);
  drawVirtualRims(ctx);
  drawNeighborBoundaries(ctx);
  drawPolygon(ctx);
  drawNeighborBoundaryHandles(ctx);
  drawMeshCorrespondence(ctx);
}

/** Mirror of the 3D marker: where the point hovered on the crop mesh lands in UV. */
function drawMeshCorrespondence(ctx) {
  if (!state.uvFromMesh) return;
  const [x, y] = uvToCanvas(state.uvFromMesh);
  ctx.save();
  ctx.strokeStyle = '#4fc3b1';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(x, y, 9, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x - 15, y);
  ctx.lineTo(x - 4, y);
  ctx.moveTo(x + 4, y);
  ctx.lineTo(x + 15, y);
  ctx.moveTo(x, y - 15);
  ctx.lineTo(x, y - 4);
  ctx.moveTo(x, y + 4);
  ctx.lineTo(x, y + 15);
  ctx.stroke();
  ctx.restore();
}

function drawUvBackground(ctx, rect, dpr) {
  const cropKey = `${state.currentCrop.original_face_ids[0] ?? 'empty'}:${state.currentCrop.original_face_ids.length}`;
  const key = `${cropKey}:${state.uvMode}`;
  if (!state.uvBackgrounds.has(key)) {
    state.uvBackgrounds.set(key, buildUvBackground(key, state.uvMode));
  }
  const bg = state.uvBackgrounds.get(key);
  const t = state.uvTransform;
  const uvLeft = bg.minX - bg.padX / bg.scale;
  const uvTop = bg.maxY + bg.padY / bg.scale;
  const uvRight = bg.minX + (bg.canvas.width - bg.padX) / bg.scale;
  const uvBottom = bg.maxY - (bg.canvas.height - bg.padY) / bg.scale;
  const destX = (uvLeft - t.minX) * t.scale + t.padX;
  const destY = (t.maxY - uvTop) * t.scale + t.padY;
  const destW = (uvRight - uvLeft) * t.scale;
  const destH = (uvTop - uvBottom) * t.scale;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(bg.canvas, destX, destY, destW, destH);
}

function buildUvBackground(key, mode) {
  const crop = state.currentCrop;
  const xs = crop.uv.map((p) => p[0]);
  const ys = crop.uv.map((p) => p[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const width = 2600;
  const height = 2600;
  const pad = 36;
  const scale = Math.min((width - pad * 2) / (maxX - minX || 1), (height - pad * 2) / (maxY - minY || 1));
  const map = (point) => [(point[0] - minX) * scale + pad, (maxY - point[1]) * scale + pad];

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const bgCtx = canvas.getContext('2d');
  bgCtx.fillStyle = '#101210';
  bgCtx.fillRect(0, 0, width, height);
  if (mode === 'texture') drawTexturedUv(bgCtx, map, true);
  else drawCurvatureUv(bgCtx, map, true);
  drawVirtualFaces(bgCtx, map);
  return { key, canvas, minX, maxY, scale, padX: pad, padY: pad };
}

let hatchPattern = null;

function getHatchPattern(ctx) {
  if (hatchPattern) return hatchPattern;
  const tile = document.createElement('canvas');
  tile.width = 12;
  tile.height = 12;
  const tileCtx = tile.getContext('2d');
  tileCtx.fillStyle = '#1b1d1b';
  tileCtx.fillRect(0, 0, 12, 12);
  tileCtx.strokeStyle = '#3d4a44';
  tileCtx.lineWidth = 2;
  tileCtx.beginPath();
  tileCtx.moveTo(-3, 15);
  tileCtx.lineTo(15, -3);
  tileCtx.moveTo(-3, 3);
  tileCtx.lineTo(3, -3);
  tileCtx.moveTo(9, 15);
  tileCtx.lineTo(15, 9);
  tileCtx.stroke();
  hatchPattern = ctx.createPattern(tile, 'repeat');
  return hatchPattern;
}

function drawVirtualFaces(ctx, mapPoint = uvToCanvas) {
  const crop = state.currentCrop;
  if (!crop?.virtual_faces?.length) return;
  const pattern = getHatchPattern(ctx);
  for (const tri of crop.virtual_faces) {
    fillTri(ctx, tri.map((idx) => mapPoint(crop.uv[idx])), pattern, true);
  }
}

function drawVirtualRims(ctx) {
  const crop = state.currentCrop;
  if (!crop?.virtual_patches?.length) return;
  ctx.save();
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  for (const patch of crop.virtual_patches) {
    ctx.strokeStyle = patch.kind === 'handle' ? '#e8845c' : '#8a93a8';
    const pts = patch.rim.map((idx) => uvToCanvas(crop.uv[idx]));
    if (pts.length < 3) continue;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]);
    ctx.closePath();
    ctx.stroke();
  }
  ctx.restore();
}

function warmUvBackgrounds() {
  if (!state.currentCrop) return;
  const cropKey = `${state.currentCrop.original_face_ids[0] ?? 'empty'}:${state.currentCrop.original_face_ids.length}`;
  for (const mode of ['texture', 'curvature']) {
    const key = `${cropKey}:${mode}`;
    if (!state.uvBackgrounds.has(key)) {
      state.uvBackgrounds.set(key, buildUvBackground(key, mode));
    }
  }
}

function drawTexturedUv(ctx, mapPoint = uvToCanvas, closeGaps = false) {
  const crop = state.currentCrop;
  const colors = textureFaceColors();
  for (let i = 0; i < crop.local_faces.length; i += 1) {
    const tri = crop.local_faces[i].map((idx) => mapPoint(crop.uv[idx]));
    fillTri(ctx, tri, colors[i], closeGaps);
  }
}

function textureFaceColors() {
  if (state.uvFaceColors) return state.uvFaceColors;
  const crop = state.currentCrop;
  state.uvFaceColors = crop.local_faces.map((_face, i) => faceTextureColor(crop.face_materials[i], crop.texture_uvs[i]));
  return state.uvFaceColors;
}

function faceTextureColor(material, tex) {
  const pixels = state.texturePixels.get(material);
  if (!pixels || !tex.every((p) => p[0] !== null && p[1] !== null)) return '#d8d8d2';
  let r = 0;
  let g = 0;
  let b = 0;
  for (const [u, v] of tex) {
    const x = Math.max(0, Math.min(pixels.width - 1, Math.round(u * (pixels.width - 1))));
    const y = Math.max(0, Math.min(pixels.height - 1, Math.round((1 - v) * (pixels.height - 1))));
    const offset = (y * pixels.width + x) * 4;
    r += pixels.data[offset];
    g += pixels.data[offset + 1];
    b += pixels.data[offset + 2];
  }
  return `rgb(${Math.round(r / 3)},${Math.round(g / 3)},${Math.round(b / 3)})`;
}

function drawCurvatureUv(ctx, mapPoint = uvToCanvas, closeGaps = false) {
  const crop = state.currentCrop;
  const colors = curvatureFaceColors();
  for (let i = 0; i < crop.local_faces.length; i += 1) {
    const tri = crop.local_faces[i];
    fillTri(ctx, tri.map((idx) => mapPoint(crop.uv[idx])), colors[i], closeGaps);
  }
}

function curvatureFaceColors() {
  if (state.uvCurvatureColors) return state.uvCurvatureColors;
  const crop = state.currentCrop;
  const maxAbs = Math.max(1e-9, percentile(crop.curvature.map(Math.abs), 95));
  state.uvCurvatureColors = crop.local_faces.map((tri) => {
    const value = tri.reduce((sum, idx) => sum + crop.curvature[idx], 0) / 3;
    return curvatureColor(value / maxAbs);
  });
  return state.uvCurvatureColors;
}

function strokeMesh(ctx, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 0.4;
  for (const face of state.currentCrop.local_faces) {
    const pts = face.map((idx) => uvToCanvas(state.currentCrop.uv[idx]));
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    ctx.lineTo(pts[1][0], pts[1][1]);
    ctx.lineTo(pts[2][0], pts[2][1]);
    ctx.closePath();
    ctx.stroke();
  }
}

function drawNeighborBoundaries(ctx) {
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#f0c95a';
  ctx.setLineDash([]);
  for (const boundary of normalizedNeighborBoundaries()) {
    const pts = boundary.samples.map(uvToCanvas);
    if (pts.length < 2) continue;
    ctx.globalAlpha = 0.95;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
}

function drawNeighborBoundaryHandles(ctx) {
  for (const boundary of normalizedNeighborBoundaries()) {
    const pts = boundary.samples.map(uvToCanvas);
    for (let i = 0; i < pts.length; i += 1) {
      const p = pts[i];
      const hot = isReferenceHandleHot(boundary, i);
      ctx.beginPath();
      ctx.arc(p[0], p[1], hot ? 6 : 4, 0, Math.PI * 2);
      ctx.fillStyle = hot ? '#fff3a6' : '#f0c95a';
      ctx.fill();
      ctx.strokeStyle = '#1c1605';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
}

function isReferenceHandleHot(boundary, sampleIndex) {
  if (hoverReferenceId() === boundary.reference_id && state.hoverReference?.sampleIndex === sampleIndex) return true;
  if (state.draggingVertex !== null) {
    const ref = state.polygonRefs[state.draggingVertex];
    return ref?.referenceId === boundary.reference_id && ref.sampleIndex === sampleIndex;
  }
  if (state.hoverVertex !== null) {
    const ref = state.polygonRefs[state.hoverVertex];
    return ref?.referenceId === boundary.reference_id && ref.sampleIndex === sampleIndex;
  }
  return false;
}

function hoverReferenceId() {
  return state.hoverReference?.referenceId ?? state.hoverReference?.boundary?.reference_id ?? null;
}

function mergeLocalNeighborBoundaries() {
  if (!state.currentCrop || !state.annotation?.instances?.length) return;
  ensureNeighborBoundaryMetadata();
  const existingIds = new Set(state.currentCrop.neighbor_boundaries.map((item) => item.reference_id));
  const localByOriginal = new Map();
  for (let i = 0; i < state.currentCrop.original_face_ids.length; i += 1) {
    localByOriginal.set(state.currentCrop.original_face_ids[i], i);
  }

  const additions = [];
  for (const instance of state.annotation.instances) {
    const runs = [];
    let current = [];
    let currentIndices = [];
    let currentStart = null;
    const boundary = instance.exact_boundary ?? [];
    const flushRun = (endIndex) => {
      if (current.length >= 2 && currentStart !== null) {
        runs.push({ start: currentStart, end: endIndex, samples: current, sourceIndices: currentIndices });
      }
      current = [];
      currentIndices = [];
      currentStart = null;
    };

    let previousLoop = null;
    for (let index = 0; index < boundary.length; index += 1) {
      const point = boundary[index];
      const pointLoop = point.loop ?? 0;
      if (previousLoop !== null && pointLoop !== previousLoop) flushRun(index - 1);
      previousLoop = pointLoop;
      const localFace = localByOriginal.get(point.face_id);
      const bary = point.barycentric;
      if (localFace === undefined || !bary || bary.some((value) => value === null)) {
        flushRun(index - 1);
        continue;
      }
      const tri = state.currentCrop.local_faces[localFace];
      const uv = [
        bary[0] * state.currentCrop.uv[tri[0]][0] + bary[1] * state.currentCrop.uv[tri[1]][0] + bary[2] * state.currentCrop.uv[tri[2]][0],
        bary[0] * state.currentCrop.uv[tri[0]][1] + bary[1] * state.currentCrop.uv[tri[1]][1] + bary[2] * state.currentCrop.uv[tri[2]][1],
      ];
      if (currentStart === null) currentStart = index;
      current.push(uv);
      currentIndices.push(index);
    }
    flushRun(boundary.length - 1);
    const sameLoopEnds = boundary.length > 0 && (boundary[0].loop ?? 0) === (boundary[boundary.length - 1].loop ?? 0);
    if (sameLoopEnds && runs.length > 1 && runs[0].start === 0 && runs[runs.length - 1].end === boundary.length - 1) {
      const first = runs.shift();
      const last = runs.pop();
      runs.unshift({
        start: last.start,
        end: first.end,
        samples: [...last.samples, ...first.samples],
        sourceIndices: [...last.sourceIndices, ...first.sourceIndices],
      });
    }
    for (let runIndex = 0; runIndex < runs.length; runIndex += 1) {
      const run = runs[runIndex];
      const referenceId = `${instance.id}:${runIndex}:${run.start}`;
      if (existingIds.has(referenceId)) continue;
      additions.push({
        instance_id: instance.id,
        reference_id: referenceId,
        source_start_index: run.start,
        source_indices: run.sourceIndices,
        samples: run.samples,
      });
      existingIds.add(referenceId);
    }
  }
  state.currentCrop.neighbor_boundaries = [...(state.currentCrop.neighbor_boundaries ?? []), ...additions];
  ensureNeighborBoundaryMetadata();
}

function normalizedNeighborBoundaries() {
  ensureNeighborBoundaryMetadata();
  return (state.currentCrop?.neighbor_boundaries ?? []).filter((boundary) => boundary.samples?.length >= 2);
}

function ensureNeighborBoundaryMetadata() {
  if (!state.currentCrop) return;
  for (const [index, boundary] of (state.currentCrop.neighbor_boundaries ?? []).entries()) {
    boundary.reference_id = boundary.reference_id ?? `${boundary.instance_id ?? 'boundary'}:${index}`;
    if (!boundary.source_indices) {
      boundary.source_indices = boundary.samples.map((_sample, sampleIndex) => (boundary.source_start_index ?? 0) + sampleIndex);
    }
  }
}

function drawPolygon(ctx) {
  if (!state.polygon.length) return;
  const pts = state.polygon.map(uvToCanvas);
  if (state.hoverSegment !== null) {
    const a = pts[state.hoverSegment];
    const b = pts[(state.hoverSegment + 1) % pts.length];
    if (a && b) {
      ctx.strokeStyle = '#f0c95a';
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
  }
  ctx.strokeStyle = '#111';
  ctx.lineWidth = 5;
  drawPolyline(ctx, pts, state.polygonClosed);
  ctx.strokeStyle = '#4fc3b1';
  ctx.lineWidth = 2.5;
  drawPolyline(ctx, pts, state.polygonClosed);
  drawSharedPolygonSegments(ctx, pts);
  for (const [i, p] of pts.entries()) {
    ctx.beginPath();
    const isHot = i === state.draggingVertex || i === state.hoverVertex;
    const isStart = i === 0 && state.polygon.length >= 3 && !state.polygonClosed;
    ctx.arc(p[0], p[1], isHot || isStart ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = isStart ? '#f0c95a' : '#f3f5ee';
    ctx.fill();
    ctx.strokeStyle = '#071312';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function drawSharedPolygonSegments(ctx, pts) {
  if (pts.length < 2) return;
  ctx.save();
  ctx.lineWidth = 4;
  ctx.strokeStyle = '#f0c95a';
  ctx.setLineDash([8, 5]);
  const limit = state.polygonClosed ? pts.length : pts.length - 1;
  for (let i = 0; i < limit; i += 1) {
    const aRef = state.polygonRefs[i];
    const bRef = state.polygonRefs[(i + 1) % pts.length];
    if (!aRef || !bRef || aRef.referenceId !== bRef.referenceId) continue;
    ctx.beginPath();
    ctx.moveTo(pts[i][0], pts[i][1]);
    ctx.lineTo(pts[(i + 1) % pts.length][0], pts[(i + 1) % pts.length][1]);
    ctx.stroke();
  }
  ctx.restore();
}

function drawPolyline(ctx, pts, closed) {
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]);
  if (closed) ctx.closePath();
  ctx.stroke();
}

function fillTri(ctx, pts, color, closeGaps = false) {
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  ctx.lineTo(pts[1][0], pts[1][1]);
  ctx.lineTo(pts[2][0], pts[2][1]);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  if (closeGaps) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }
}

function onUvPointerDown(event) {
  if (!state.currentCrop) return;
  const p = pointerCanvasPoint(event, els.uvCanvas);
  if (event.button === 2) {
    event.preventDefault();
    state.uvPanning = {
      x: event.clientX,
      y: event.clientY,
      offsetX: state.uvViewOffsetX,
      offsetY: state.uvViewOffsetY,
    };
    els.uvCanvas.setPointerCapture?.(event.pointerId);
    return;
  }
  const nearest = nearestPolygonVertex(p.x, p.y);
  if (event.altKey && nearest !== null) {
    pushPolygonHistory();
    state.polygon.splice(nearest, 1);
    state.polygonRefs.splice(nearest, 1);
    if (state.polygon.length < 3) state.polygonClosed = false;
    drawUv();
    updatePolygonControls();
    return;
  }
  const nearestRef = nearestReferenceTarget(p.x, p.y);
  if (nearest !== null) {
    pushPolygonHistory();
    state.draggingVertex = nearest;
    state.pendingCloseStart = nearest === 0 && state.polygon.length >= 3 && !state.polygonClosed
      ? { x: p.x, y: p.y }
      : null;
    return;
  }
  if (nearestRef?.kind === 'point') {
    pushPolygonHistory();
    const item = referenceSampleItem(nearestRef.boundary, nearestRef.sampleIndex);
    if (shouldCloseViaReference(item.ref)) {
      appendPolygonPoint(item.uv, item.ref);
      appendClosingReferenceSamples();
      state.polygonClosed = true;
      els.uvStatus.textContent = 'Polygon closed through shared boundary.';
    } else {
      appendPolygonPoint(item.uv, item.ref);
      state.draggingReference = item.ref;
      state.draggingVertex = state.polygon.length - 1;
      els.uvStatus.textContent = 'Shared boundary point added. Drag to edit both teeth.';
    }
    drawUv();
    updatePolygonControls();
    return;
  }
  if (nearestRef?.kind === 'segment') {
    pushPolygonHistory();
    const snapped = insertReferenceSample(nearestRef.boundary, nearestRef.segmentIndex, nearestRef.uv);
    if (shouldCloseViaReference(snapped.ref)) {
      appendPolygonPoint(snapped.uv, snapped.ref);
      appendClosingReferenceSamples();
      state.polygonClosed = true;
      els.uvStatus.textContent = 'Polygon closed through shared boundary.';
    } else {
      appendPolygonPoint(snapped.uv, snapped.ref);
      state.draggingVertex = state.polygon.length - 1;
      els.uvStatus.textContent = 'Snapped to shared boundary segment.';
    }
    drawUv();
    updatePolygonControls();
    return;
  }
  const segment = nearestPolygonSegment(p.x, p.y);
  if (segment !== null && state.polygon.length >= 2) {
    pushPolygonHistory();
    const snapped = snapUv(canvasToUv(p.x, p.y));
    const insertAt = segment + 1;
    state.polygon.splice(insertAt, 0, snapped.uv);
    state.polygonRefs.splice(insertAt, 0, snapped.ref);
    state.draggingVertex = insertAt;
    drawUv();
    updatePolygonControls();
    return;
  }
  if (state.polygonClosed) return;
  pushPolygonHistory();
  const snapped = snapUv(canvasToUv(p.x, p.y));
  appendPolygonPoint(snapped.uv, snapped.ref);
  if (snapped.source) {
    els.uvStatus.textContent = `Snapped to boundary from ${snapped.source}.`;
  } else if (state.polygon.length >= 3) {
    els.uvStatus.textContent = 'Click the first point to close; drag points or click segments to refine.';
  }
  drawUv();
  updatePolygonControls();
}

function onUvPointerMove(event) {
  if (!state.currentCrop) return;
  if (state.uvPanning) {
    state.uvViewOffsetX = state.uvPanning.offsetX + event.clientX - state.uvPanning.x;
    state.uvViewOffsetY = state.uvPanning.offsetY + event.clientY - state.uvPanning.y;
    drawUv();
    return;
  }
  const p = pointerCanvasPoint(event, els.uvCanvas);
  state.hoverUv = canvasToUv(p.x, p.y);
  markCropFromUv(state.hoverUv);
  if (state.draggingVertex !== null) {
    if (state.pendingCloseStart && Math.hypot(p.x - state.pendingCloseStart.x, p.y - state.pendingCloseStart.y) > 4) {
      state.pendingCloseStart = null;
    }
    const previousRef = state.polygonRefs[state.draggingVertex];
    if (previousRef?.referenceId) {
      state.polygon[state.draggingVertex] = [...state.hoverUv];
      state.polygonRefs[state.draggingVertex] = previousRef;
    } else {
      const snapped = snapUv(state.hoverUv);
      state.polygon[state.draggingVertex] = snapped.uv;
      state.polygonRefs[state.draggingVertex] = snapped.ref;
    }
    propagateSharedPointMove(state.draggingVertex, state.polygon[state.draggingVertex]);
    drawUv();
    updatePolygonControls();
    return;
  }
  state.hoverVertex = nearestPolygonVertex(p.x, p.y);
  state.hoverReference = nearestReferenceTarget(p.x, p.y);
  if (state.hoverVertex !== null && state.polygonRefs[state.hoverVertex]?.referenceId) {
    const ref = state.polygonRefs[state.hoverVertex];
    state.hoverReference = {
      kind: 'point',
      referenceId: ref.referenceId,
      boundary: referenceBoundary(ref.referenceId),
      sampleIndex: ref.sampleIndex,
    };
  }
  state.hoverSegment = state.hoverVertex === null && !state.hoverReference ? nearestPolygonSegment(p.x, p.y) : null;
  drawUv();
}

function propagateSharedPointMove(vertexIndex, uv) {
  const ref = state.polygonRefs[vertexIndex];
  if (!ref) return;
  updateReferenceSampleFromDrag(ref, uv);
  const key = sharedRefKey(ref);
  if (!key) return;
  for (let i = 0; i < state.polygonRefs.length; i += 1) {
    if (i === vertexIndex) continue;
    if (sharedRefKey(state.polygonRefs[i]) === key) {
      state.polygon[i] = [...uv];
    }
  }
}

function updateReferenceSampleFromDrag(ref, uv) {
  if (!ref?.referenceId || ref.sampleIndex === null) return;
  const boundary = referenceBoundary(ref.referenceId);
  if (!boundary?.samples?.[ref.sampleIndex]) return;
  boundary.samples[ref.sampleIndex] = [...uv];
  if (ref.sourceIndex !== null && ref.sourceIndex !== undefined && ref.instanceId) {
    const instance = state.annotation?.instances?.find((item) => item.id === ref.instanceId);
    if (instance?.exact_boundary?.[ref.sourceIndex]) {
      instance.exact_boundary[ref.sourceIndex] = {
        ...instance.exact_boundary[ref.sourceIndex],
        uv_preview: [...uv],
      };
      state.dirty = true;
      els.saveAllButton.disabled = false;
    }
  }
}

function sharedRefKey(ref) {
  if (!ref?.referenceId) return null;
  if (ref.sourceIndex !== null && ref.sourceIndex !== undefined) return `${ref.instanceId}:${ref.sourceIndex}`;
  if (ref.sampleIndex !== null && ref.sampleIndex !== undefined) return `${ref.referenceId}:sample:${ref.sampleIndex}`;
  return null;
}

function onUvPointerUp(event) {
  if (state.uvPanning) {
    state.uvPanning = null;
    els.uvCanvas.releasePointerCapture?.(event.pointerId);
    return;
  }
  if (state.pendingCloseStart) {
    appendClosingReferenceSamples();
    state.polygonClosed = true;
    els.uvStatus.textContent = 'Polygon closed. Drag points to refine or click a segment to insert a point.';
    drawUv();
    updatePolygonControls();
  }
  state.pendingCloseStart = null;
  state.draggingVertex = null;
  state.draggingReference = null;
}

function appendClosingReferenceSamples() {
  const firstRef = state.polygonRefs[0];
  const lastRef = state.polygonRefs[state.polygonRefs.length - 1];
  if (!firstRef || !lastRef || firstRef.referenceId !== lastRef.referenceId) return;
  const boundary = referenceBoundary(firstRef.referenceId);
  const between = referenceSamplesBetween(boundary, lastRef.segmentIndex, firstRef.segmentIndex);
  for (const item of between) {
    state.polygon.push([...item.uv]);
    state.polygonRefs.push(item.ref);
  }
}

function onUvWheel(event) {
  if (!state.currentCrop || !state.uvTransform) return;
  event.preventDefault();
  const p = pointerCanvasPoint(event, els.uvCanvas);
  const before = canvasToUv(p.x, p.y);
  const factor = Math.exp(-event.deltaY * 0.0012);
  state.uvViewScale = Math.max(0.35, Math.min(18, state.uvViewScale * factor));
  computeUvTransform();
  const after = uvToCanvas(before);
  state.uvViewOffsetX += p.x - after[0];
  state.uvViewOffsetY += p.y - after[1];
  drawUv();
}

function appendPolygonPoint(uv, ref) {
  const previousRef = state.polygonRefs[state.polygonRefs.length - 1];
  if (!state.polygonClosed && previousRef && ref && previousRef.referenceId === ref.referenceId) {
    const boundary = referenceBoundary(ref.referenceId);
    const between = referenceSamplesBetween(boundary, previousRef.segmentIndex, ref.segmentIndex);
    for (const item of between) {
      state.polygon.push([...item.uv]);
      state.polygonRefs.push(item.ref);
    }
  }
  state.polygon.push(uv);
  state.polygonRefs.push(ref);
}

function shouldCloseViaReference(ref) {
  const firstRef = state.polygonRefs[0];
  return Boolean(
    !state.polygonClosed
    && state.polygon.length >= 3
    && firstRef
    && ref
    && firstRef.referenceId === ref.referenceId
  );
}

function referenceBoundary(referenceId) {
  ensureNeighborBoundaryMetadata();
  return (state.currentCrop?.neighbor_boundaries ?? []).find((boundary) => boundary.reference_id === referenceId) ?? null;
}

function referenceSamplesBetween(boundary, fromSegment, toSegment) {
  if (!boundary || fromSegment === null || toSegment === null || fromSegment === toSegment) return [];
  if (fromSegment < toSegment) {
    return boundary.samples.slice(fromSegment + 1, toSegment + 1).map((uv, offset) => referenceSampleItem(boundary, fromSegment + 1 + offset));
  }
  return boundary.samples
    .slice(toSegment + 1, fromSegment + 1)
    .map((uv, offset) => referenceSampleItem(boundary, toSegment + 1 + offset))
    .reverse();
}

function referenceSampleItem(boundary, sampleIndex) {
  return {
    uv: boundary.samples[sampleIndex],
    ref: {
      referenceId: boundary.reference_id,
      instanceId: boundary.instance_id,
      sourceIndex: boundary.source_indices?.[sampleIndex] ?? null,
      sampleIndex,
      segmentIndex: Math.max(0, Math.min(sampleIndex, boundary.samples.length - 2)),
    },
  };
}

function insertReferenceSample(boundary, segmentIndex, uv) {
  const actual = referenceBoundary(boundary.reference_id) ?? boundary;
  const insertAt = Math.max(1, Math.min(segmentIndex + 1, actual.samples.length));
  actual.samples.splice(insertAt, 0, [...uv]);
  const beforeSource = actual.source_indices?.[insertAt - 1];
  const afterSource = actual.source_indices?.[insertAt];
  const insertedSource = insertExactBoundaryPoint(actual.instance_id, beforeSource, afterSource, uv);
  if (!actual.source_indices) actual.source_indices = actual.samples.map(() => null);
  actual.source_indices.splice(insertAt, 0, insertedSource);
  retargetBoundaryRefsAfterInsert(actual.reference_id, insertAt);
  return referenceSampleItem(actual, insertAt);
}

function insertExactBoundaryPoint(instanceId, beforeSource, afterSource, uv) {
  if (!instanceId || beforeSource === null || beforeSource === undefined) return null;
  const instance = state.annotation?.instances?.find((item) => item.id === instanceId);
  if (!instance?.exact_boundary) return null;
  const insertAt = beforeSource + 1;
  const before = instance.exact_boundary[beforeSource];
  const after = afterSource !== null && afterSource !== undefined ? instance.exact_boundary[afterSource] : null;
  const point = interpolateBoundaryPoint(before, after, uv);
  instance.exact_boundary.splice(insertAt, 0, point);
  for (const boundary of state.currentCrop?.neighbor_boundaries ?? []) {
    if (boundary.instance_id !== instanceId || !boundary.source_indices) continue;
    boundary.source_indices = boundary.source_indices.map((sourceIndex) => (
      sourceIndex !== null && sourceIndex !== undefined && sourceIndex >= insertAt ? sourceIndex + 1 : sourceIndex
    ));
  }
  state.dirty = true;
  els.saveAllButton.disabled = false;
  return insertAt;
}

function interpolateBoundaryPoint(before, after, uv) {
  const fallback = { face_id: -1, barycentric: [null, null, null], xyz: [null, null, null] };
  if (!before) return { ...fallback, uv_preview: [...uv] };
  if (!after) return { ...before, uv_preview: [...uv] };
  const xyz = before.xyz?.every((v) => v !== null) && after.xyz?.every((v) => v !== null)
    ? before.xyz.map((value, index) => (value + after.xyz[index]) * 0.5)
    : [null, null, null];
  return {
    face_id: before.face_id,
    barycentric: before.barycentric ?? [null, null, null],
    xyz,
    uv_preview: [...uv],
  };
}

function retargetBoundaryRefsAfterInsert(referenceId, insertAt) {
  for (const ref of state.polygonRefs) {
    if (!ref || ref.referenceId !== referenceId) continue;
    if (ref.sampleIndex !== null && ref.sampleIndex >= insertAt) ref.sampleIndex += 1;
    if (ref.segmentIndex !== null && ref.segmentIndex >= insertAt) ref.segmentIndex += 1;
  }
}

function nearestPolygonVertex(x, y) {
  let best = null;
  let bestDist = 12;
  for (let i = 0; i < state.polygon.length; i += 1) {
    const p = uvToCanvas(state.polygon[i]);
    const dist = Math.hypot(p[0] - x, p[1] - y);
    if (dist < bestDist) {
      best = i;
      bestDist = dist;
    }
  }
  return best;
}

function nearestReferenceTarget(x, y) {
  let best = null;
  let bestDist = 18;
  for (const boundary of normalizedNeighborBoundaries()) {
    const pts = boundary.samples.map(uvToCanvas);
    for (let i = 0; i < pts.length; i += 1) {
      const dist = Math.hypot(pts[i][0] - x, pts[i][1] - y);
      if (dist < bestDist) {
        bestDist = dist;
        best = { kind: 'point', boundary, sampleIndex: i };
      }
    }
  }
  if (best) return best;

  bestDist = 12;
  for (const boundary of normalizedNeighborBoundaries()) {
    const pts = boundary.samples.map(uvToCanvas);
    for (let i = 0; i < pts.length - 1; i += 1) {
      const closest = closestPointOnSegment([x, y], pts[i], pts[i + 1]);
      const dist = Math.hypot(closest[0] - x, closest[1] - y);
      if (dist < bestDist) {
        const uv = closestPointOnSegment(canvasToUv(x, y), boundary.samples[i], boundary.samples[i + 1]);
        bestDist = dist;
        best = { kind: 'segment', boundary, segmentIndex: i, uv };
      }
    }
  }
  return best;
}

function nearestPolygonSegment(x, y) {
  const count = state.polygon.length;
  if (count < 2) return null;
  let best = null;
  let bestDist = 10;
  const limit = state.polygonClosed ? count : count - 1;
  for (let i = 0; i < limit; i += 1) {
    const a = uvToCanvas(state.polygon[i]);
    const b = uvToCanvas(state.polygon[(i + 1) % count]);
    const closest = closestPointOnSegment([x, y], a, b);
    const dist = Math.hypot(closest[0] - x, closest[1] - y);
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
  }
  return best;
}

function snapUv(uv) {
  let best = null;
  let bestDist = 10 / state.uvTransform.scale;
  for (const boundary of normalizedNeighborBoundaries()) {
    const samples = boundary.samples;
    for (let i = 0; i < samples.length; i += 1) {
      const sample = samples[i];
      const dist = Math.hypot(sample[0] - uv[0], sample[1] - uv[1]);
      if (dist < bestDist) {
        bestDist = dist;
        best = {
          uv: [...sample],
          source: boundary.instance_id,
          ref: {
            referenceId: boundary.reference_id,
            instanceId: boundary.instance_id,
            sourceIndex: boundary.source_indices?.[i] ?? null,
            sampleIndex: i,
            segmentIndex: Math.max(0, Math.min(i, samples.length - 2)),
          },
        };
      }
    }
    for (let i = 0; i < samples.length - 1; i += 1) {
      const candidate = closestPointOnSegment(uv, samples[i], samples[i + 1]);
      const dist = Math.hypot(candidate[0] - uv[0], candidate[1] - uv[1]);
      if (dist < bestDist) {
        bestDist = dist;
        best = {
          uv: candidate,
          source: boundary.instance_id,
          ref: {
            referenceId: boundary.reference_id,
            instanceId: boundary.instance_id,
            sourceIndex: null,
            sampleIndex: null,
            segmentIndex: i,
          },
        };
      }
    }
  }
  return best ?? { uv, source: null, ref: null };
}

function closestPointOnSegment(p, a, b) {
  const ab = [b[0] - a[0], b[1] - a[1]];
  const denom = ab[0] * ab[0] + ab[1] * ab[1];
  if (denom <= 1e-12) return [...a];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / denom));
  return [a[0] + ab[0] * t, a[1] + ab[1] * t];
}

async function saveCurrentInstance() {
  if (!state.currentCrop || state.polygon.length < 3 || !state.polygonClosed) return;
  els.saveInstanceButton.disabled = true;
  els.uvStatus.textContent = 'Projecting polygon to original mesh...';
  const response = await fetch(`/api/cases/${state.caseInfo.id}/project-polygon`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      crop: state.currentCrop,
      uv_polygon: state.polygon,
      reused_segments: [],
    }),
  });
  if (!response.ok) {
    els.uvStatus.textContent = `Projection failed: ${await response.text()}`;
    updatePolygonControls();
    return;
  }
  const projected = await response.json();
  applySharedBoundaryUpdates(projected.exact_boundary);
  const instance = {
    id: crypto.randomUUID(),
    created_at: new Date().toISOString(),
    crop: {
      request: state.cropRequest,
      original_face_ids: state.currentCrop.original_face_ids,
    },
    uv_polygon: state.polygon.map((point) => [...point]),
    exact_boundary: projected.exact_boundary,
    surface_labels: projected.surface_labels,
    reused_segments: reusedSegmentsFromPolygon(),
  };
  state.annotation.instances.push(instance);
  state.dirty = true;
  state.polygon = [];
  state.polygonRefs = [];
  state.polygonClosed = false;
  state.polygonHistory = [];
  updateInstanceList();
  renderSavedInstances();
  drawUv();
  updatePolygonControls();
  els.uvStatus.textContent = `Saved instance locally with ${instance.surface_labels.length.toLocaleString()} labeled triangles.`;
  els.saveAllButton.disabled = false;
  setViewMode('scan');
}

function applySharedBoundaryUpdates(projectedBoundary) {
  const byPolygonIndex = new Map();
  for (const point of projectedBoundary) {
    if (point.polygon_index !== null && point.polygon_index !== undefined) {
      byPolygonIndex.set(point.polygon_index, point);
    }
  }
  const updates = [];
  for (let i = 0; i < state.polygonRefs.length; i += 1) {
    const ref = state.polygonRefs[i];
    const point = byPolygonIndex.get(i);
    if (!ref?.instanceId || ref.sourceIndex === null || !point || point.face_id < 0) continue;
    updates.push({ instanceId: ref.instanceId, sourceIndex: ref.sourceIndex, point });
  }
  for (const update of updates) {
    const instance = state.annotation.instances.find((item) => item.id === update.instanceId);
    if (!instance?.exact_boundary?.[update.sourceIndex]) continue;
    instance.exact_boundary[update.sourceIndex] = update.point;
  }
}

async function saveAnnotations() {
  if (!state.caseInfo || !state.annotation) return;
  els.saveStatus.textContent = 'Saving annotations...';
  const response = await fetch(`/api/cases/${state.caseInfo.id}/annotation`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(state.annotation),
  });
  if (!response.ok) {
    els.saveStatus.textContent = `Save failed: ${await response.text()}`;
    return;
  }
  state.annotation = await response.json();
  state.dirty = false;
  els.saveAllButton.disabled = true;
  els.saveStatus.textContent = `Saved ${new Date(state.annotation.updated_at).toLocaleString()}`;
}

function reusedSegmentsFromPolygon() {
  const byReference = new Map();
  for (const ref of state.polygonRefs) {
    if (!ref?.referenceId || ref.segmentIndex === null) continue;
    if (!byReference.has(ref.referenceId)) byReference.set(ref.referenceId, new Set());
    byReference.get(ref.referenceId).add(ref.segmentIndex);
  }
  return [...byReference.entries()].map(([referenceId, segments]) => ({
    reference_id: referenceId,
    segment_indices: [...segments].sort((a, b) => a - b),
  }));
}

function renderSavedInstances() {
  resetFaceColors();
  boundaryGroup.clear();
  for (const [index, instance] of state.annotation?.instances?.entries() ?? []) {
    tintFaces(instance.surface_labels, colors[index % colors.length], 0.62);
    drawBoundary3d(instance, colors[index % colors.length]);
  }
  requestRender();
}

function renderCropRims3d() {
  cropRimGroup.clear();
  const crop = state.currentCrop;
  if (!crop?.virtual_patches?.length) {
    requestRender();
    return;
  }
  for (const patch of crop.virtual_patches) {
    const pts = patch.rim.map((idx) => new THREE.Vector3(...crop.local_vertices[idx]));
    if (pts.length < 3) continue;
    pts.push(pts[0].clone());
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: patch.kind === 'handle' ? 0xe8845c : 0x8a93a8, depthTest: false })
    );
    cropRimGroup.add(line);
  }
  requestRender();
}

function drawBoundary3d(instance, color) {
  const loops = new Map();
  for (const point of instance.exact_boundary) {
    if (!point.xyz?.every((v) => v !== null)) continue;
    const loopId = point.loop ?? 0;
    if (!loops.has(loopId)) loops.set(loopId, []);
    loops.get(loopId).push(new THREE.Vector3(...point.xyz));
  }
  for (const points of loops.values()) {
    if (points.length < 2) continue;
    const closed = [...points, points[0].clone()];
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(closed),
      new THREE.LineBasicMaterial({ color, linewidth: 2, depthTest: false })
    );
    line.renderOrder = 40;
    boundaryGroup.add(line);
  }
}

function tintCropPreview(faceIds) {
  resetFaceColors();
  for (const [index, instance] of state.annotation?.instances?.entries() ?? []) {
    tintFaces(instance.surface_labels, colors[index % colors.length], 0.45);
  }
  tintFaces(faceIds, '#4fc3b1', 0.55);
}

function tintFaces(faceIds, color, opacity) {
  const tint = new THREE.Color(color);
  const base = new THREE.Color(0xffffff);
  const final = base.clone().lerp(tint, opacity);
  const touched = new Set();
  for (const faceId of faceIds ?? []) {
    const record = state.faceRecords[faceId];
    if (!record) continue;
    setFaceColor(record.mesh.geometry, record.localFace, final);
    touched.add(record.mesh.geometry);
  }
  for (const geometry of touched) geometry.attributes.color.needsUpdate = true;
  requestRender();
}

function resetFaceColors() {
  for (const mesh of state.meshes) {
    const color = new THREE.Color(0xffffff);
    for (let i = 0; i < mesh.userData.localFaceCount; i += 1) setFaceColor(mesh.geometry, i, color);
    mesh.geometry.attributes.color.needsUpdate = true;
  }
}

function setFaceColor(geometry, localFace, color) {
  const attr = geometry.attributes.color;
  for (let i = 0; i < 3; i += 1) attr.setXYZ(localFace * 3 + i, color.r, color.g, color.b);
}

function ensureColorAttribute(geometry) {
  const colorsAttr = new Float32Array(geometry.attributes.position.count * 3);
  colorsAttr.fill(1);
  geometry.setAttribute('color', new THREE.BufferAttribute(colorsAttr, 3));
}

async function preloadMaterialImages() {
  for (const [name, url] of Object.entries(state.meshMeta.materials ?? {})) {
    if (!url) continue;
    try {
      const image = await loadImage(url);
      state.textureImages.set(name, image);
      state.texturePixels.set(name, imagePixels(image));
    } catch {
      state.textureImages.delete(name);
      state.texturePixels.delete(name);
    }
  }
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = url;
  });
}

function imagePixels(image) {
  const canvas = document.createElement('canvas');
  canvas.width = image.naturalWidth || image.width;
  canvas.height = image.naturalHeight || image.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return {
    width: canvas.width,
    height: canvas.height,
    data: imageData.data,
  };
}

function updateInstanceList() {
  els.instanceList.innerHTML = '';
  const instances = state.annotation?.instances ?? [];
  if (!instances.length) {
    els.instanceList.innerHTML = '<div class="meta">No instances yet.</div>';
    return;
  }
  for (const [index, instance] of instances.entries()) {
    const item = document.createElement('div');
    item.className = 'instance-item';
    item.innerHTML = `<span class="swatch" style="background:${colors[index % colors.length]}"></span><span>Instance ${index + 1}: ${instance.surface_labels.length.toLocaleString()} triangles</span>`;
    els.instanceList.append(item);
  }
}

function captureSharedBoundaryState() {
  return {
    neighborBoundaries: cloneJson(state.currentCrop?.neighbor_boundaries ?? []),
    instanceBoundaries: cloneJson((state.annotation?.instances ?? []).map((instance) => ({
      id: instance.id,
      exact_boundary: instance.exact_boundary ?? [],
    }))),
  };
}

function restoreSharedBoundaryState(snapshot) {
  if (!snapshot) return;
  if (state.currentCrop) {
    state.currentCrop.neighbor_boundaries = cloneJson(snapshot.neighborBoundaries ?? []);
    ensureNeighborBoundaryMetadata();
  }
  const byId = new Map((snapshot.instanceBoundaries ?? []).map((item) => [item.id, item.exact_boundary]));
  for (const instance of state.annotation?.instances ?? []) {
    if (byId.has(instance.id)) instance.exact_boundary = cloneJson(byId.get(instance.id));
  }
  state.hoverReference = null;
  state.draggingReference = null;
}

function hasSharedBoundaryChangedFromBaseline() {
  if (!state.cropBoundaryBaseline) return false;
  const current = captureSharedBoundaryState();
  return JSON.stringify(current) !== JSON.stringify(state.cropBoundaryBaseline);
}

function cloneJson(value) {
  return JSON.parse(JSON.stringify(value));
}

function pushPolygonHistory() {
  state.polygonHistory.push({
    polygon: state.polygon.map((p) => [...p]),
    refs: state.polygonRefs.map((ref) => ref ? { ...ref } : null),
    closed: state.polygonClosed,
    sharedBoundaryState: captureSharedBoundaryState(),
  });
  if (state.polygonHistory.length > 80) state.polygonHistory.shift();
}

function undoPolygon() {
  const prev = state.polygonHistory.pop();
  if (!prev) return;
  restoreSharedBoundaryState(prev.sharedBoundaryState);
  state.polygon = prev.polygon;
  state.polygonRefs = prev.refs ?? prev.polygon.map(() => null);
  state.polygonClosed = prev.closed;
  drawUv();
  updatePolygonControls();
}

function clearPolygon() {
  if (!state.polygon.length && !hasSharedBoundaryChangedFromBaseline()) return;
  pushPolygonHistory();
  restoreSharedBoundaryState(state.cropBoundaryBaseline);
  state.polygon = [];
  state.polygonRefs = [];
  state.polygonClosed = false;
  drawUv();
  updatePolygonControls();
}

function updatePolygonControls() {
  els.undoButton.disabled = !state.polygonHistory.length;
  els.clearButton.disabled = !state.polygon.length && !hasSharedBoundaryChangedFromBaseline();
  els.saveInstanceButton.disabled = !state.currentCrop || state.polygon.length < 3 || !state.polygonClosed;
  updateCropPolygon3d();
}

/** Lay the polygon being drawn onto the 3D crop. Rebuilding walks every edge, so it is
 *  skipped unless the polygon actually moved -- this runs on each drag step. */
function updateCropPolygon3d() {
  const key = `${state.polygonClosed}|${state.polygon.map((p) => `${p[0].toFixed(5)},${p[1].toFixed(5)}`).join(';')}`;
  if (key === state.polygon3dKey) return;
  state.polygon3dKey = key;
  cropView.setPolygon(state.polygon, state.polygonClosed);
  requestRender();
}

function onKeyDown(event) {
  if (event.key.toLowerCase() === 'c' && !event.ctrlKey && !event.metaKey && !event.altKey) {
    event.preventDefault();
    setUvMode(state.uvMode === 'texture' ? 'curvature' : 'texture');
  }
  if (event.key.toLowerCase() === 'v' && !event.ctrlKey && !event.metaKey && !event.altKey) {
    event.preventDefault();
    setViewMode(state.viewMode === 'crop' ? 'scan' : 'crop');
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
    event.preventDefault();
    undoPolygon();
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
    event.preventDefault();
    saveAnnotations();
  }
  if (event.key === 'Escape') {
    clearPolygon();
  }
}

function clearScene() {
  if (state.meshObject) {
    scene.remove(state.meshObject);
    state.meshObject.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    });
  }
  boundaryGroup.clear();
  cropRimGroup.clear();
  cropView.clear();
  cropView.setVisible(false);
  state.viewMode = 'scan';
  state.scanCamera = null;
  state.uvFromMesh = null;
  state.meshObject = null;
  state.meshes = [];
  state.faceRecords = [];
  state.hoverHit = null;
  state.hoverReference = null;
  state.cropPreview = null;
  state.cropRequest = null;
  state.currentCrop = null;
  state.cropBoundaryBaseline = null;
  state.polygon = [];
  state.polygonRefs = [];
  state.polygonClosed = false;
  state.polygonHistory = [];
  state.pendingCloseStart = null;
  state.uvBackgrounds.clear();
  state.uvFaceColors = null;
  state.uvCurvatureColors = null;
  cropDisk.visible = false;
  cropOutline.visible = false;
  updateViewModeControls();
}

function resize() {
  const width = els.host.clientWidth;
  const height = els.host.clientHeight;
  if (width && height) {
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
    controls.handleResize();
  }
  drawUv();
  requestRender();
}

function requestRender() {
  if (state.renderFrame !== null) return;
  state.renderFrame = requestAnimationFrame(() => {
    state.renderFrame = null;
    controls.update();
    renderer.render(scene, camera);
  });
}

function pointerCanvasPoint(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

function setStatus(text) {
  els.toolStatus.textContent = text;
}

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
  return sorted[idx];
}

function curvatureColor(value) {
  const t = Math.max(-1, Math.min(1, value));
  if (t < 0) {
    const a = -t;
    return rgb(Math.round(220 * (1 - a) + 84 * a), Math.round(225 * (1 - a) + 142 * a), Math.round(230 * (1 - a) + 255 * a));
  }
  return rgb(Math.round(220 * (1 - t) + 239 * t), Math.round(225 * (1 - t) + 108 * t), Math.round(230 * (1 - t) + 99 * t));
}

function rgb(r, g, b) {
  return `rgb(${r},${g},${b})`;
}

updatePolygonControls();
