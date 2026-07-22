import * as THREE from '../vendor/three.module.js';
import { TrackballControls } from '../vendor/TrackballControls.js';
import { MTLLoader } from '../vendor/MTLLoader.js';
import { OBJLoader } from '../vendor/OBJLoader.js';
import { CropView } from './cropview.js';

const els = {
  host: document.querySelector('#canvasHost'),
  caseSelect: document.querySelector('#caseSelect'),
  caseMeta: document.querySelector('#caseMeta'),
  radiusSlider: document.querySelector('#radiusSlider'),
  radiusValue: document.querySelector('#radiusValue'),
  flipViewButton: document.querySelector('#flipViewButton'),
  resetViewButton: document.querySelector('#resetViewButton'),
  scanViewButton: document.querySelector('#scanViewButton'),
  cropViewButton: document.querySelector('#cropViewButton'),
  cropStatus: document.querySelector('#cropStatus'),
  drawToolButton: document.querySelector('#drawToolButton'),
  pickToolButton: document.querySelector('#pickToolButton'),
  textureButton: document.querySelector('#textureButton'),
  curvatureButton: document.querySelector('#curvatureButton'),
  undoButton: document.querySelector('#undoButton'),
  clearButton: document.querySelector('#clearButton'),
  saveInstanceButton: document.querySelector('#saveInstanceButton'),
  drawStatus: document.querySelector('#drawStatus'),
  instanceList: document.querySelector('#instanceList'),
  saveAllButton: document.querySelector('#saveAllButton'),
  saveStatus: document.querySelector('#saveStatus'),
  toolStatus: document.querySelector('#toolStatus'),
  faceStatus: document.querySelector('#faceStatus'),
};

const colors = ['#4fc3b1', '#f0c95a', '#72a6ff', '#ef6c63', '#a88cff', '#7bd66f', '#ff9d5c', '#e879c7'];
// How near the start point counts as clicking it, in canvas pixels.
const CLOSE_RADIUS = 14;
// How far a free end of an open line may be carried on to reach the edge of the crop, as
// a fraction of the crop's radius. Enough to cross the gap behind the last molar, short
// enough that a cut wrapping round the tooth is dropped instead of drawn across it.
const RUN_OFF_LIMIT = 1.5;
// How near an existing line counts as clicking on it, in canvas pixels.
const SNAP_RADIUS = 12;
// ...and how far it may be from the surface under the cursor, as a fraction of the crop
// radius. Screen distance alone is not enough: a tooth is curved, so a line on the far
// side of it projects into the same few pixels as the near side, and snapping there sends
// the end of the line through the tooth.
const SNAP_DEPTH = 0.08;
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
  cropRequest: null,
  crop: null,
  strokes: [],
  snapPoints: [],
  snapRuns: new Map(),
  line: null,
  tool: 'draw',
  regions: null,
  selected: null,
  shading: 'texture',
  dirty: false,
  textureImages: new Map(),
  renderFrame: null,
  viewMode: 'scan',
  scanCamera: null,
  solving: false,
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
controls.keys = [];

// In the crop view the left button draws, so rotating moves to the right button. The
// scan view keeps left-to-rotate, since left there is "pick this tooth" and never drags.
const SCAN_BUTTONS = { 0: 0, 1: 2, 2: 0 };
const CROP_BUTTONS = { 0: -1, 1: 2, 2: 0 };
controls.mouseButtonActions = SCAN_BUTTONS;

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
    els.cropStatus.textContent = `Radius ${Number(els.radiusSlider.value).toFixed(1)} mm. Click to crop.`;
    updateCropDisk();
  });
  els.flipViewButton.addEventListener('click', () => resetView(true));
  els.resetViewButton.addEventListener('click', () => resetView(false));
  els.scanViewButton.addEventListener('click', () => setViewMode('scan'));
  els.cropViewButton.addEventListener('click', () => setViewMode('crop'));
  els.drawToolButton.addEventListener('click', () => setTool('draw'));
  els.pickToolButton.addEventListener('click', () => setTool('pick'));
  els.textureButton.addEventListener('click', () => setShading('texture'));
  els.curvatureButton.addEventListener('click', () => setShading('curvature'));
  els.undoButton.addEventListener('click', undoDrawing);
  els.clearButton.addEventListener('click', clearStrokes);
  els.saveInstanceButton.addEventListener('click', saveCurrentInstance);
  els.saveAllButton.addEventListener('click', saveAnnotations);
  renderer.domElement.addEventListener('pointermove', onPointerMove);
  renderer.domElement.addEventListener('pointerdown', onPointerDown);
  renderer.domElement.addEventListener('dblclick', onDoubleClick);
  renderer.domElement.addEventListener('wheel', onWheel, { passive: false, capture: true });
  renderer.domElement.addEventListener('contextmenu', (event) => event.preventDefault());
  renderer.domElement.addEventListener('pointerleave', () => {
    state.hoverHit = null;
    cropView.hideMarker();
    els.faceStatus.textContent = '';
    requestRender();
  });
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
  await preloadMaterialImages();
  resetView(false);
  updateInstanceList();
  renderSavedInstances();
  els.caseMeta.textContent = `${meta.jaw} jaw, ${meta.vertex_count.toLocaleString()} vertices, ${meta.face_count.toLocaleString()} faces`;
  els.saveStatus.textContent = annotation.updated_at ? `Saved ${new Date(annotation.updated_at).toLocaleString()}` : 'No saved annotation yet.';
  setStatus('Hover a tooth, size the crop with the wheel, then click it.');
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
  const target = mode === 'crop' && state.crop ? 'crop' : 'scan';
  if (target === state.viewMode) {
    if (target === 'crop') frameCrop();
    updateViewModeControls();
    return;
  }
  // Set first: restoreCamera can fall back to resetView, which re-enters here.
  state.viewMode = target;
  controls.mouseButtonActions = target === 'crop' ? CROP_BUTTONS : SCAN_BUTTONS;
  if (target === 'crop') {
    state.scanCamera = captureCamera();
    if (state.meshObject) state.meshObject.visible = false;
    cropView.setVisible(true);
    frameCrop();
    setStatus('Click along the outline to draw, right-drag to turn the tooth. V for the full scan.');
  } else {
    cropView.setVisible(false);
    if (state.meshObject) state.meshObject.visible = true;
    restoreCamera(state.scanCamera);
    setStatus('Full scan. Hover a tooth, size the crop with the wheel, then click it.');
  }
  state.hoverHit = null;
  cropDisk.visible = false;
  cropOutline.visible = false;
  els.faceStatus.textContent = '';
  updateViewModeControls();
  requestRender();
}

function updateViewModeControls() {
  els.cropViewButton.disabled = !state.crop;
  els.scanViewButton.classList.toggle('active', state.viewMode === 'scan');
  els.cropViewButton.classList.toggle('active', state.viewMode === 'crop');
}

function frameCrop() {
  if (!state.crop) return;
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

// -- pointer -------------------------------------------------------------------------

function canvasPoint(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top, rect };
}

function onPointerMove(event) {
  if (state.viewMode !== 'crop') {
    onScanHover(event);
    return;
  }
  const point = canvasPoint(event);
  const hit = cropView.caster(camera, point.rect)(point);
  const details = cropView.hitDetails(hit);
  cropView.showMarker(details);
  els.faceStatus.textContent = details ? `face ${details.originalFace.toLocaleString()}` : '';
  if (state.tool === 'draw') previewSegment(point, hit, event.altKey);
  else hoverRegion(hit);
  requestRender();
}

/** Rubber band from the last placed point to the cursor, laid on the surface.
 *
 *  Traced with the real tracer and then rolled back, so what is previewed is exactly what
 *  clicking would commit -- including where it runs over a ridge or breaks at a
 *  silhouette. */
function previewSegment(point, hit, straight = false) {
  const snap = state.line ? null : snapTarget(point, hit);
  if (!state.line) {
    cropView.setAnchors([], -1);
    cropView.setSnapTarget(snap?.position ?? null);
    return;
  }
  const closing = closeTarget(point);
  const onLine = closing ? null : snapTarget(point, hit);
  const target = closing ?? onLine;
  const along = straight ? null : sharedPath(state.line.anchors.at(-1), target);
  const saved = state.line.tracer.snapshot();
  if (along) state.line.tracer.follow(along);
  else extendLineTo(point, target);
  cropView.setStrokes(state.strokes, state.line.tracer.points, neighborRuns());
  state.line.tracer.restore(saved);
  cropView.setAnchors(state.line.anchors.map((anchor) => anchor.position), closing ? 0 : -1);
  cropView.setSnapTarget(onLine?.position ?? null);
}

/** Light up whichever region the pointer is over, so the annotator can see what a click
 *  would take before taking it. Recolouring is only worth doing when it changes. */
function hoverRegion(hit) {
  if (!state.regions) return;
  const component = hit ? cropView.componentAt(hit.face) : state.selected;
  if (cropView.setHighlight(component)) requestRender();
}

function onPointerDown(event) {
  if (state.viewMode !== 'crop') {
    if (event.button !== 0 || !state.hoverHit) return;
    event.preventDefault();
    state.cropRequest = makeCropRequest(state.hoverHit);
    generateCrop(state.cropRequest);
    return;
  }
  if (event.button !== 0 || !state.crop) return;
  event.preventDefault();
  const point = canvasPoint(event);
  if (state.tool === 'pick') {
    selectRegionAt(point);
    return;
  }
  placePoint(point, event.altKey);
}

/** Add the next point of the line being drawn. */
function placePoint(point, straight = false) {
  if (!state.line) {
    const tracer = cropView.makeTracer();
    const snap = snapTarget(point);
    const hit = tracer.lineTo(snap ?? cropView.caster(camera, point.rect)(point), cropView.viewer(camera));
    if (!hit) {
      els.drawStatus.textContent = 'That point is not on the tooth.';
      return;
    }
    state.line = {
      tracer,
      anchors: [{ ...anchorOf(tracer), snapped: Boolean(snap), runKey: snap?.runKey, index: snap?.index }],
      history: [],
    };
    els.drawStatus.textContent = 'Click the next point. Click the start point again to close the loop.';
    redrawStrokes();
    updateDrawControls();
    return;
  }
  const closing = closeTarget(point);
  const onLine = closing ? null : snapTarget(point);
  const target = closing ?? onLine;
  // Two clicks running on the same line mean "share this border". Alt says no: cut
  // straight across it instead, which is how a line is run from one side of a contact to
  // the other when the neighbour's outline is not the border wanted.
  const along = straight ? null : sharedPath(state.line.anchors.at(-1), target);
  state.line.history.push(state.line.tracer.snapshot());
  const before = state.line.tracer.points.length;
  const placed = along ? state.line.tracer.follow(along) : extendLineTo(point, target);
  if (closing && placed) {
    finishLine(true, Boolean(along));
    return;
  }
  if (!placed) {
    state.line.tracer.restore(state.line.history.pop());
    els.drawStatus.textContent = 'That point is not on the tooth.';
    return;
  }
  state.line.anchors.push({
    ...anchorOf(state.line.tracer),
    snapped: Boolean(onLine),
    runKey: onLine?.runKey,
    index: onLine?.index,
  });
  if (state.line.tracer.points.length > before) {
    els.drawStatus.textContent = along
      ? 'Border shared with the neighbouring tooth along that stretch.'
      : state.line.anchors.length >= 3
        ? 'Click the start point to close the loop, or double-click to leave the line open.'
        : 'Click the next point. Click the start point again to close the loop.';
  }
  redrawStrokes();
  updateDrawControls();
}

/** Run the tracer from wherever the line currently ends to a canvas point.
 *
 *  The segment is walked triangle by triangle along the straight screen line, so what
 *  lands on the surface is exactly the line drawn between the two points -- and it is
 *  measured against the view as it is now, which is what lets the tooth be turned
 *  part-way through a line. */
function extendLineTo(point, target = null) {
  const hit = target ?? cropView.caster(camera, point.rect)(point);
  if (!hit) return null;
  return state.line.tracer.lineTo(hit, cropView.viewer(camera));
}

function finishLine(closed = false, shared = false) {
  if (!state.line) return;
  const anchors = state.line.anchors;
  const stroke = state.line.tracer.points;
  state.line = null;
  if (!stroke.some((run) => run.length >= 2)) {
    els.drawStatus.textContent = 'A line needs at least two points.';
    redrawStrokes();
    updateDrawControls();
    return;
  }
  state.strokes.push(stroke);
  const ran = closed ? 0 : runEndsOffTheCrop(anchors);
  // Said out loud because an end that only looked snapped is the difference between a
  // shared border and no region at all, and there is no way to see which happened.
  const snapped = closed ? 0 : [anchors.at(-1), anchors[0]].filter((anchor) => anchor?.snapped).length;
  const ends = [
    snapped ? `${snapped} end${snapped === 1 ? '' : 's'} on an existing line` : '',
    ran ? `${ran} carried on to the crop edge` : '',
  ].filter(Boolean).join(', ');
  els.drawStatus.textContent = closed
    ? shared
      ? 'Loop closed along the neighbour\'s border. Finding regions...'
      : 'Loop closed. Finding regions...'
    : ends
      ? `Line finished (${ends}). Finding regions...`
      : 'Line finished, both ends loose. Finding regions...';
  redrawStrokes();
  solveRegions();
}

/** Carry both free ends of an open line out to the edge of the crop.
 *
 *  A line only separates anything if it reaches something -- another line or the edge --
 *  and the last tooth in the arch has no neighbour to meet, so it has to be cut off
 *  against the edge. Aiming a click exactly at the boundary is not realistic, so each end
 *  continues along the cut it was already following. Each extension is kept as its own
 *  stroke, sharing the end point exactly, which is all the solver needs to treat them as
 *  one barrier. */
function runEndsOffTheCrop(anchors) {
  if (!anchors || anchors.length < 2) return 0;
  const view = cropView.viewer(camera);
  const limit = cropView.radius * RUN_OFF_LIMIT;
  let added = 0;
  for (const [end, behind] of [[anchors.at(-1), anchors.at(-2)], [anchors[0], anchors[1]]]) {
    // An end placed on an existing line already meets a barrier; carrying it on would
    // cross that line and slice the neighbour's region in two.
    if (end.snapped) continue;
    const tracer = cropView.makeTracer();
    if (!tracer.runOff(end, behind, view, limit)) continue;
    const runs = tracer.points.filter((run) => run.length >= 2);
    if (!runs.length) continue;
    state.strokes.push(runs);
    added += 1;
  }
  return added;
}

function cancelLine() {
  if (!state.line) return false;
  state.line = null;
  els.drawStatus.textContent = 'Line discarded.';
  redrawStrokes();
  updateDrawControls();
  return true;
}

/** Double-click finishes, but the browser has already delivered the second click as a
 *  point, so that one is taken back before the line is closed. */
function onDoubleClick(event) {
  if (state.viewMode !== 'crop' || state.tool !== 'draw' || !state.line) return;
  event.preventDefault();
  undoPoint();
  finishLine();
}

function undoPoint() {
  if (!state.line?.history.length) return false;
  state.line.tracer.restore(state.line.history.pop());
  state.line.anchors.pop();
  redrawStrokes();
  updateDrawControls();
  return true;
}

function setTool(tool) {
  if (tool === 'pick' && state.line) finishLine();
  state.tool = tool;
  els.drawToolButton.classList.toggle('active', tool === 'draw');
  els.pickToolButton.classList.toggle('active', tool === 'pick');
  if (tool === 'draw') {
    cropView.setHighlight(state.selected);
    els.drawStatus.textContent = 'Click along the tooth outline. Double-click or Enter finishes a line.';
  } else {
    els.drawStatus.textContent = state.regions
      ? 'Hover a region, click to select it.'
      : 'Draw lines first, then pick the region they enclose.';
  }
  redrawStrokes();
  updateDrawControls();
  requestRender();
}

function selectRegionAt(point) {
  if (!state.regions) {
    els.drawStatus.textContent = 'Draw lines across the tooth first.';
    return;
  }
  const hit = cropView.caster(camera, point.rect)(point);
  const component = hit ? cropView.componentAt(hit.face) : null;
  if (component === null) return;
  state.selected = component;
  cropView.setHighlight(component);
  const area = state.regions.component_area[component];
  const truncated = state.regions.component_touches_border[component];
  els.drawStatus.textContent = truncated
    ? `Region selected: ${area.toFixed(1)} mm2, but it runs off the edge of the crop.`
    : `Region selected: ${area.toFixed(1)} mm2.`;
  updateDrawControls();
  requestRender();
}

function onScanHover(event) {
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
  els.cropStatus.textContent = `Radius ${Number(els.radiusSlider.value).toFixed(1)} mm. Click to crop.`;
  updateCropDisk();
}

function onWheel(event) {
  event.preventDefault();
  event.stopImmediatePropagation();
  if (state.viewMode === 'crop' || !state.hoverHit) {
    dollyCamera(event.deltaY);
    return;
  }
  const input = els.radiusSlider;
  const step = Number(input.step || 0.5);
  const direction = event.deltaY > 0 ? -1 : 1;
  const next = Math.max(Number(input.min), Math.min(Number(input.max), Number(input.value) + direction * step));
  if (next === Number(input.value)) return;
  input.value = String(next);
  els.radiusValue.textContent = `${next.toFixed(1)} mm`;
  state.cropRequest = makeCropRequest(state.hoverHit);
  els.cropStatus.textContent = `Radius ${next.toFixed(1)} mm. Click to crop.`;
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

// -- crop and regions ----------------------------------------------------------------

async function generateCrop(request) {
  if (!state.caseInfo) return;
  els.cropStatus.textContent = 'Cropping...';
  try {
    const response = await fetch(`/api/cases/${state.caseInfo.id}/crop`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // Recorded teeth travel with the request. They live in the browser until the
      // annotation is saved, and a tooth drawn a minute ago still has to bound this one.
      body: JSON.stringify({ ...request, instances: recordedInstances() }),
    });
    if (!response.ok) throw new Error(await response.text());
    state.crop = await response.json();
    state.strokes = [];
    state.line = null;
    state.regions = null;
    state.selected = null;
    const neighbours = neighborRuns().length;
    els.cropStatus.textContent = `${state.crop.face_count.toLocaleString()} crop faces.`;
    els.drawStatus.textContent = neighbours
      ? `${neighbours} boundary line${neighbours === 1 ? '' : 's'} from teeth already annotated (orange) cut here too. Draw the rest and end on them — they snap.`
      : 'Click along the tooth outline. Cross your own lines rather than stopping short.';
    cropView.setCrop(state.crop, state.textureImages);
    cropView.setShading(state.shading);
    redrawStrokes();
    setViewMode('crop');
    updateDrawControls();
    if (neighbours) solveRegions();
  } catch (error) {
    els.cropStatus.textContent = String(error.message ?? error);
  }
}

/** Re-solve the arrangement whenever the set of strokes changes. Hover highlighting then
 *  runs off the returned labels without touching the server again. */
async function solveRegions() {
  if (!state.crop) return;
  // Neighbouring teeth cut too, so there can be regions before anything is drawn here.
  if (!state.strokes.length && !neighborRuns().length) {
    state.regions = null;
    state.selected = null;
    cropView.setRegions(null);
    updateDrawControls();
    requestRender();
    return;
  }
  state.solving = true;
  els.drawStatus.textContent = 'Finding regions...';
  updateDrawControls();
  try {
    const response = await fetch(`/api/cases/${state.caseInfo.id}/regions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ crop_token: state.crop.token, strokes: flatStrokes() }),
    });
    if (!response.ok) throw new Error(await response.text());
    const regions = await response.json();
    regions.cutByFace = new Map(regions.cut_faces.map((cut) => [cut.face, cut]));
    state.regions = regions;
    state.selected = null;
    cropView.setRegions(regions);
    els.drawStatus.textContent = regions.component_count > 1
      ? `${regions.component_count} regions. Switch to Pick (P) and click the tooth.`
      : 'The lines do not separate the crop yet. If a loop goes round a tunnel between glued teeth it cannot on its own -- draw a second loop further along.';
  } catch (error) {
    els.drawStatus.textContent = String(error.message ?? error);
  } finally {
    state.solving = false;
    updateDrawControls();
    requestRender();
  }
}

/** Strokes go to the server as one flat point list each; a stroke broken into runs by a
 *  silhouette is sent as separate strokes, since its runs are separate curves. */
function flatStrokes() {
  return state.strokes.flatMap((stroke) => stroke.filter((run) => run.length >= 2));
}

function redrawStrokes(highlight = -1) {
  cropView.setStrokes(state.strokes, state.line ? state.line.tracer.points : [], neighborRuns());
  cropView.setAnchors((state.line?.anchors ?? []).map((anchor) => anchor.position), highlight);
  rebuildSnapPoints();
  requestRender();
}

/** Every point of every line already on this crop, with its position worked out once.
 *
 *  Adjacent teeth share a border, so a line for this tooth has to be able to *end on* the
 *  neighbour's outline rather than merely near it -- near it leaves a sliver between the
 *  two teeth that belongs to neither. Lines finished on this crop count too, so a second
 *  line can be run into the first. */
function rebuildSnapPoints() {
  const points = [];
  const runs = new Map();
  let key = 0;
  for (const run of [...neighborRuns(), ...state.strokes.flat()]) {
    // The run is kept whole. Snapping searches the thinned copy, but following a stretch
    // of a line has to hand back every point of it: the thinning drops the second half of
    // each crossing pair, and a face change is only legal when both faces record it.
    runs.set(key, run);
    let previous = null;
    for (let index = 0; index < run.length; index += 1) {
      const position = cropView.positionOf(run[index]);
      // Every crossing appears twice, once in each of the faces sharing the edge, at the
      // same place. Snapping only cares where the point is, so the second copy is dead
      // weight in a list walked on every pointer move.
      if (previous && position[0] === previous[0] && position[1] === previous[1] && position[2] === previous[2]) continue;
      previous = position;
      points.push({ face: run[index].face, bary: run[index].bary, position, runKey: key, index });
    }
    key += 1;
  }
  state.snapPoints = points;
  state.snapRuns = runs;
}

/** The stretch of an existing line between two points that both sit on it.
 *
 *  This is what lets each tooth be its own closed polygon while the pair still share one
 *  border: between two clicks on the neighbour's outline the segment *is* the neighbour's
 *  outline, copied point for point, rather than a fresh curve drawn alongside it. Around a
 *  closed outline there are two ways to go and the shorter one is the contact. */
function sharedPath(from, to) {
  if (!from?.snapped || !to || from.runKey === undefined || from.runKey !== to.runKey) return null;
  const run = state.snapRuns.get(from.runKey);
  if (!run) return null;
  const closed = isClosedRun(run);
  const count = closed ? run.length - 1 : run.length;
  // A closed run repeats its start as its last point; snapping there is the same place as
  // index 0, and left as-is the walk would look for an index it never visits.
  const start = closed && from.index >= count ? 0 : from.index;
  const end = closed && to.index >= count ? 0 : to.index;
  if (start === end) return null;
  const forward = walkRun(start, end, count, closed, 1);
  const backward = walkRun(start, end, count, closed, -1);
  const chosen = backward && (!forward || backward.length < forward.length) ? backward : forward;
  return chosen?.length ? chosen.map((index) => run[index]) : null;
}

function walkRun(from, to, count, closed, step) {
  const out = [];
  let index = from;
  while (index !== to) {
    const next = index + step;
    if (next < 0 || next >= count) {
      if (!closed) return null;
      index = (next + count) % count;
    } else {
      index = next;
    }
    out.push(index);
    if (out.length > count) return null;
  }
  return out;
}

function isClosedRun(run) {
  if (run.length < 3) return false;
  const first = cropView.positionOf(run[0]);
  const last = cropView.positionOf(run[run.length - 1]);
  return first[0] === last[0] && first[1] === last[1] && first[2] === last[2];
}

/** The point on an existing line nearest the cursor, if it is close enough to count.
 *
 *  Snapping returns that line's own `face` and barycentric unchanged, so the two curves
 *  meet at exactly one surface point and the regions either side of the shared border
 *  agree to the last triangle.
 *
 *  Candidates have to be near the cursor *and* near the surface under it. The screen test
 *  alone picks up the far side of the tooth, which projects into the same pixels; snapping
 *  there puts the end of the line on a surface the annotator cannot even see. */
function snapTarget(point, hit) {
  if (!state.snapPoints.length) return null;
  const surface = hit ?? cropView.caster(camera, point.rect)(point);
  if (!surface) return null;
  const toScreen = cropView.pointProjector(camera, point.rect);
  const reach = cropView.radius * SNAP_DEPTH;
  let best = null;
  let bestDistance = SNAP_RADIUS;
  for (const candidate of state.snapPoints) {
    const away = Math.hypot(
      candidate.position[0] - surface.point[0],
      candidate.position[1] - surface.point[1],
      candidate.position[2] - surface.point[2]
    );
    if (away > reach) continue;
    const screen = toScreen(candidate.position);
    const distance = Math.hypot(screen[0] - point.x, screen[1] - point.y);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = candidate;
    }
  }
  return best;
}

function anchorOf(tracer) {
  return { face: tracer.previous.face, bary: tracer.previous.bary, position: tracer.previous.position };
}

/** The start point, when clicking it would close the loop.
 *
 *  Closing by landing a fresh click exactly on the first point is not something anyone
 *  can do by eye, so the start point is a target in its own right: within this radius the
 *  line snaps to it, the preview shows the closing segment, and the point is drawn large.
 *  Ending on the *same* surface point is also what makes the ring meet cleanly for the
 *  region solver -- a click merely near it leaves a gap the region leaks through. */
function closeTarget(point) {
  const anchors = state.line?.anchors ?? [];
  if (anchors.length < 3) return null;
  const toScreen = cropView.pointProjector(camera, point.rect);
  const start = toScreen(anchors[0].position);
  return Math.hypot(start[0] - point.x, start[1] - point.y) <= CLOSE_RADIUS ? anchors[0] : null;
}

/** The instances this crop should treat as neighbours, trimmed to what the server reads:
 *  the stroke points, without the xyz carried alongside them for the scan view. */
function recordedInstances() {
  return (state.annotation?.instances ?? []).map((instance) => ({
    id: instance.id,
    strokes: (instance.strokes ?? []).map((stroke) => ({
      points: (stroke.points ?? []).map((point) => ({
        face_id: point.face_id,
        barycentric: point.barycentric,
      })),
    })),
  }));
}

function neighborRuns() {
  return (state.crop?.neighbor_strokes ?? []).map((item) => item.points);
}

function setShading(mode) {
  state.shading = mode;
  els.textureButton.classList.toggle('active', mode === 'texture');
  els.curvatureButton.classList.toggle('active', mode === 'curvature');
  cropView.setShading(mode);
  requestRender();
}

/** Undo peels back the smallest thing outstanding: the last point of the line being
 *  drawn, else the last finished line. */
function undoDrawing() {
  if (undoPoint()) return;
  if (cancelLine()) return;
  if (!state.strokes.length) return;
  state.strokes.pop();
  redrawStrokes();
  solveRegions();
}

function clearStrokes() {
  const hadLine = cancelLine();
  if (!state.strokes.length) {
    if (hadLine) solveRegions();
    return;
  }
  state.strokes = [];
  redrawStrokes();
  solveRegions();
}

function updateDrawControls() {
  const pending = Boolean(state.line);
  els.undoButton.disabled = (!state.strokes.length && !pending) || state.solving;
  els.clearButton.disabled = (!state.strokes.length && !pending) || state.solving;
  els.saveInstanceButton.disabled = state.selected === null || state.solving;
}

// -- saving --------------------------------------------------------------------------

async function saveCurrentInstance() {
  if (!state.crop || state.selected === null) return;
  els.saveInstanceButton.disabled = true;
  els.drawStatus.textContent = 'Recording the tooth...';
  try {
    const response = await fetch(`/api/cases/${state.caseInfo.id}/instance`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        crop_token: state.crop.token,
        strokes: flatStrokes(),
        component: state.selected,
      }),
    });
    if (!response.ok) throw new Error(await response.text());
    const body = await response.json();
    state.annotation.instances.push({
      id: crypto.randomUUID(),
      created_at: new Date().toISOString(),
      crop: { request: state.cropRequest },
      ...body,
    });
    state.dirty = true;
    state.strokes = [];
    state.line = null;
    state.regions = null;
    state.selected = null;
    cropView.setRegions(null);
    redrawStrokes();
    updateInstanceList();
    renderSavedInstances();
    updateDrawControls();
    const note = body.touches_crop_border ? ' It runs off the crop edge, so it may be cut short.' : '';
    els.drawStatus.textContent = `Recorded ${body.surface_labels.length.toLocaleString()} whole triangles and ${body.partial_faces.length.toLocaleString()} partial ones.${note}`;
    els.saveAllButton.disabled = false;
    setViewMode('scan');
  } catch (error) {
    els.drawStatus.textContent = String(error.message ?? error);
    updateDrawControls();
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

// -- scan-view display of saved work -------------------------------------------------

function renderSavedInstances() {
  resetFaceColors();
  boundaryGroup.clear();
  for (const [index, instance] of state.annotation?.instances?.entries() ?? []) {
    const color = colors[index % colors.length];
    tintFaces(instance.surface_labels, color, 0.62);
    tintFaces((instance.partial_faces ?? []).map((item) => item.face_id), color, 0.3);
    drawStrokes3d(instance, color);
  }
  requestRender();
}

function drawStrokes3d(instance, color) {
  for (const stroke of instance.strokes ?? []) {
    const points = (stroke.points ?? [])
      .filter((point) => point.xyz?.every((value) => value !== null))
      .map((point) => new THREE.Vector3(...point.xyz));
    if (points.length < 2) continue;
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({ color, depthTest: false })
    );
    line.renderOrder = 40;
    boundaryGroup.add(line);
  }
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
      state.textureImages.set(name, await loadImage(url));
    } catch {
      state.textureImages.delete(name);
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
    const area = instance.area_mm2 ? `${instance.area_mm2.toFixed(1)} mm2` : `${instance.surface_labels.length.toLocaleString()} triangles`;
    item.innerHTML = `<span class="swatch" style="background:${colors[index % colors.length]}"></span><span>Instance ${index + 1}: ${area}</span>`;
    els.instanceList.append(item);
  }
}

function onKeyDown(event) {
  if (event.ctrlKey || event.metaKey) {
    if (event.key.toLowerCase() === 'z') {
      event.preventDefault();
      undoDrawing();
    }
    if (event.key.toLowerCase() === 's') {
      event.preventDefault();
      saveAnnotations();
    }
    return;
  }
  if (event.altKey) return;
  if (event.key.toLowerCase() === 'c') {
    event.preventDefault();
    setShading(state.shading === 'texture' ? 'curvature' : 'texture');
  }
  if (event.key.toLowerCase() === 'v') {
    event.preventDefault();
    setViewMode(state.viewMode === 'crop' ? 'scan' : 'crop');
  }
  if (event.key.toLowerCase() === 'd') {
    event.preventDefault();
    updateDrawControls();
  }
  if (event.key.toLowerCase() === 'p') {
    event.preventDefault();
    setTool('pick');
  }
  if (event.key === 'Enter') {
    event.preventDefault();
    finishLine();
  }
  if (event.key === 'Escape' && !cancelLine()) clearStrokes();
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
  cropView.clear();
  cropView.setVisible(false);
  controls.mouseButtonActions = SCAN_BUTTONS;
  state.viewMode = 'scan';
  state.scanCamera = null;
  state.meshObject = null;
  state.meshes = [];
  state.faceRecords = [];
  state.hoverHit = null;
  state.cropRequest = null;
  state.crop = null;
  state.strokes = [];
  state.line = null;
  state.tool = 'draw';
  state.regions = null;
  state.selected = null;
  cropDisk.visible = false;
  cropOutline.visible = false;
  updateViewModeControls();
  updateDrawControls();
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

function setStatus(text) {
  els.toolStatus.textContent = text;
}

setTool('draw');
