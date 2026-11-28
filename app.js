// Watermark Remover — main thread only.
// No model code, no onnxruntime-web here: all detection / masking /
// inpainting runs in worker.js (a classic Web Worker). The main thread keeps
// file upload, canvas display, brush painting, the before/after slider and
// download, so the page stays responsive while a job runs. If the worker
// fails to start (e.g. file://), the UI says so instead of freezing.
//
// Pipeline: upload -> worker 'detect' (YOLO26) -> worker 'mask' (SAM2 +
// edge refinement, dilate) -> worker 'remove' (Moebius / LaMa on a 512 crop,
// paste back only masked pixels) -> download PNG at original resolution.

'use strict';
const $ = (id) => document.getElementById(id);
const logEl = $('log'), statusEl = $('status'), timingEl = $('timing');
const baseCanvas = $('base-canvas'), resultCanvas = $('result-canvas');
const maskCanvas = $('mask-canvas'), boxCanvas = $('box-canvas');
const stage = $('stage'), viewer = $('viewer'), divider = $('divider');
const brushCursor = $('brush-cursor');

function log(msg) {
  const t = new Date().toLocaleTimeString();
  logEl.textContent += '[' + t + '] ' + msg + '\n';
  const lines = logEl.textContent.split('\n');
  if (lines.length > 400) logEl.textContent = lines.slice(-400).join('\n');
  logEl.scrollTop = logEl.scrollHeight;
  console.log('[wm]', msg);
}
function setStatus(msg) { statusEl.textContent = msg; log(msg); }
function toast(msg, kind, retryFn) {
  const region = $('toast-region');
  const el = document.createElement('div');
  el.className = 'toast' + (kind ? ' toast-' + kind : '');
  const span = document.createElement('span');
  span.textContent = msg;
  el.appendChild(span);
  if (retryFn) {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = 'Retry';
    b.onclick = () => { el.remove(); retryFn(); };
    el.appendChild(b);
  }
  const x = document.createElement('button');
  x.type = 'button'; x.textContent = '✕'; x.setAttribute('aria-label', 'Dismiss');
  x.onclick = () => el.remove();
  el.appendChild(x);
  region.appendChild(el);
  setTimeout(() => { if (el.isConnected) el.remove(); }, 12000);
}
function setModel(name, state, detail) {
  const li = document.querySelector('#model-status li[data-model="' + name + '"]');
  if (!li) return;
  const s = li.querySelector('.chip-state');
  s.dataset.state = state;
  s.textContent = state === 'ready' ? 'Ready' : state === 'loading' ? 'Loading…' : state === 'failed' ? 'Failed' : 'Not loaded';
  li.querySelector('.chip-detail').textContent = detail || '';
}
function setStep(n) {
  document.querySelectorAll('#stepper li').forEach((li) => {
    const s = +li.dataset.step;
    li.classList.toggle('done', s < n);
    li.classList.toggle('active', s === n);
  });
}

// ---------- Worker client ----------
let worker = null, nextId = 1;
const pending = new Map();
let jobRunning = false, jobStart = 0, elapsedTimer = null;
let cancelRequested = false;

function ensureWorker() {
  if (worker) return worker;
  try {
    // ?v= cache-bust: GitHub Pages caches worker.js ~10 min and a hard
    // reload did not reliably fetch the new copy on 2026-11-27. Bump this
    // with WORKER_VERSION in worker.js on every worker change.
    worker = new Worker('worker.js?v=20261128i');
  } catch (e) {
    throw new Error('Web Worker could not start (' + e.message + '). Serve the site over http(s) — file:// will not work.');
  }
  worker.onmessage = (e) => {
    const msg = e.data || {};
    const entry = pending.get(msg.id);
    if (msg.type === 'progress' && entry) { entry.onProgress && entry.onProgress(msg); return; }
    if (msg.type === 'log') { log(msg.message); return; }
    if (msg.type === 'model-status') { setModel(msg.model, msg.state, msg.detail); return; }
    if (!entry) return;
    pending.delete(msg.id);
    if (msg.type === 'result') entry.resolve(msg);
    else if (msg.type === 'error') entry.reject(Object.assign(new Error(msg.message || 'Worker error'), { cancelled: !!msg.cancelled }));
  };
  worker.onerror = (e) => {
    const err = new Error('Worker error: ' + (e.message || 'unknown'));
    pending.forEach((entry) => entry.reject(err));
    pending.clear();
    toast('The background worker failed. Reload the page and try again.', 'error');
    log('Worker error: ' + (e.message || e));
  };
  return worker;
}
function workerCall(type, payload, transfer, onProgress) {
  const w = ensureWorker();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    w.postMessage({ id, type, payload }, transfer || []);
  });
}
async function runJob(type, payload, transfer, opts) {
  opts = opts || {};
  jobRunning = true; cancelRequested = false; jobStart = performance.now();
  const overlay = $('progress-overlay');
  overlay.hidden = false;
  $('progress-stage').textContent = opts.stage || 'Working…';
  $('progress-label').textContent = 'Starting…';
  $('progress-fill').style.width = '0%';
  $('progress-fill').classList.add('indeterminate');
  const cancelBtn = $('cancel-btn');
  cancelBtn.disabled = false; cancelBtn.textContent = 'Cancel';
  clearInterval(elapsedTimer);
  elapsedTimer = setInterval(() => {
    $('progress-elapsed').textContent = ((performance.now() - jobStart) / 1000).toFixed(0) + 's';
  }, 250);
  // One job at a time: the worker is single-threaded and its model sessions
  // must not run two jobs interleaved. Cancel stays available.
  const jobButtons = ['detect', 'remove', 'remove-again', 'dilate'].map((id) => $(id));
  const wasDisabled = jobButtons.map((b) => b.disabled);
  jobButtons.forEach((b) => { b.disabled = true; });
  try {
    const res = await workerCall(type, payload, transfer, (msg) => {
      $('progress-stage').textContent = msg.stage || opts.stage || 'Working…';
      $('progress-label').textContent = msg.message || msg.stage || '';
      const fill = $('progress-fill');
      if (msg.total > 0) {
        fill.classList.remove('indeterminate');
        fill.style.width = Math.min(100, (msg.done / msg.total) * 100) + '%';
      } else {
        fill.classList.add('indeterminate');
      }
    });
    return res;
  } finally {
    clearInterval(elapsedTimer);
    overlay.hidden = true;
    jobRunning = false;
    jobButtons.forEach((b, i) => { b.disabled = wasDisabled[i]; });
  }
}
function cancelJob() {
  if (!jobRunning || cancelRequested) return;
  cancelRequested = true;
  $('cancel-btn').disabled = true;
  $('cancel-btn').textContent = 'Cancelling…';
  try { worker && worker.postMessage({ type: 'cancel' }); } catch (e) { /* ignore */ }
  setStatus('Cancelling — the current step finishes first, then the job stops.');
}
$('cancel-btn').addEventListener('click', cancelJob);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && jobRunning) cancelJob(); });

// Ping the worker on load so the WebGPU badge is honest before any job.
// BUG FIX 2026-11-27: this ping had no timeout, so if the worker / CDN
// stalled the badge stayed "Checking WebGPU…" forever on page load. Ping is
// now ort-free in the worker (see worker.js) and times out after 5s here.
(async () => {
  try {
    const res = await Promise.race([
      workerCall('ping', {}),
      new Promise((_, reject) => setTimeout(() => reject(new Error('Worker ping timed out after 5s')), 5000)),
    ]);
    const badge = $('webgpu-badge');
    if (res.webgpu) { badge.textContent = 'WebGPU ready'; badge.classList.add('badge-webgpu'); }
    else { badge.textContent = 'WebGPU unavailable — WASM (slower)'; badge.classList.add('badge-wasm'); }
    log('Worker ready. WebGPU: ' + res.webgpu + ', backend: ' + res.backend + ', worker version: ' + (res.version || 'unknown — old cached copy?'));
  } catch (e) {
    $('webgpu-badge').textContent = 'WebGPU check timed out — will check on first job';
    $('webgpu-badge').classList.add('badge-wasm');
    log('Worker ping failed/timed out: ' + (e.stack || e));
  }
})();

// ---------- state ----------
let srcData = null, srcW = 0, srcH = 0, srcName = '';
// Working copy for detection/masking, capped at 2048px on the longest
// edge (see setImage). Display, brush, remove and download stay full
// resolution; only detect + mask run on this copy.
let workData = null, workW = 0, workH = 0;
let resultData = null;
let mask = null; // Uint8Array, 1 = remove, original resolution
let boxes = []; // {x,y,w,h,score,active}
let zoom = 1, zoomMode = 'fit';
let sliderPos = 50;

function imagePayload(data, w, h) {
  const copy = new Uint8ClampedArray(data);
  return { buffer: copy.buffer, width: w, height: h };
}

// ---------- viewer ----------
function fitZoom() {
  if (!srcW) return 1;
  const pad = 24;
  return Math.min(1, (viewer.clientWidth - pad) / srcW, (viewer.clientHeight - pad) / srcH);
}
function applyZoom() {
  if (!srcW) return;
  if (zoomMode === 'fit') zoom = fitZoom();
  stage.style.width = Math.round(srcW * zoom) + 'px';
  stage.style.height = Math.round(srcH * zoom) + 'px';
  $('zoom-label').textContent = zoomMode === 'fit' ? 'Fit' : Math.round(zoom * 100) + '%';
  renderBoxesOverlay();
}
function setZoom(mode, value) {
  zoomMode = mode;
  if (value) zoom = value;
  applyZoom();
}
$('zoom-in').addEventListener('click', () => setZoom('manual', Math.min(4, zoom * 1.25)));
$('zoom-out').addEventListener('click', () => setZoom('manual', Math.max(0.1, zoom / 1.25)));
$('zoom-fit').addEventListener('click', () => setZoom('fit'));
$('zoom-100').addEventListener('click', () => setZoom('manual', 1));
window.addEventListener('resize', () => { if (zoomMode === 'fit') applyZoom(); });

function drawImageData(canvas, data, w, h) {
  canvas.width = w; canvas.height = h;
  canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data), w, h), 0, 0);
}
function renderMaskOverlay() {
  if (!mask || !srcW) return;
  maskCanvas.width = srcW; maskCanvas.height = srcH;
  const ctx = maskCanvas.getContext('2d');
  const img = ctx.createImageData(srcW, srcH);
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]) { img.data[i * 4] = 255; img.data[i * 4 + 1] = 0; img.data[i * 4 + 2] = 0; img.data[i * 4 + 3] = 110; }
  }
  ctx.putImageData(img, 0, 0);
  maskCanvas.style.display = $('show-mask').checked ? 'block' : 'none';
}
function renderBoxesOverlay() {
  if (!srcW) return;
  boxCanvas.width = srcW; boxCanvas.height = srcH;
  const ctx = boxCanvas.getContext('2d');
  ctx.clearRect(0, 0, srcW, srcH);
  if (!$('show-boxes').checked) { boxCanvas.style.display = 'none'; return; }
  boxCanvas.style.display = 'block';
  ctx.lineWidth = Math.max(2, 2 / zoom);
  ctx.font = 'bold ' + Math.max(12, 14 / zoom) + 'px system-ui, sans-serif';
  boxes.forEach((b, i) => {
    ctx.strokeStyle = b.active ? '#ff5a5a' : '#888';
    ctx.setLineDash(b.active ? [] : [6, 4]);
    ctx.strokeRect(b.x, b.y, b.w, b.h);
    ctx.setLineDash([]);
    const label = 'Box ' + (i + 1) + ' · ' + b.score.toFixed(2) + (b.active ? '' : ' · dismissed');
    const tw = ctx.measureText(label).width + 12;
    ctx.fillStyle = b.active ? 'rgba(255,90,90,0.9)' : 'rgba(120,120,120,0.9)';
    ctx.fillRect(b.x, Math.max(0, b.y - 20 / zoom), tw, 20 / zoom);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, b.x + 6, Math.max(14 / zoom, b.y - 5 / zoom));
  });
}
function updateDivider() {
  divider.style.left = sliderPos + '%';
  resultCanvas.style.clipPath = 'inset(0 0 0 ' + sliderPos + '%)';
  divider.hidden = !resultData;
  $('compare-bar').hidden = !resultData;
}
$('slider').addEventListener('input', (e) => { sliderPos = +e.target.value; updateDivider(); });
let dividerDrag = false;
divider.addEventListener('pointerdown', (e) => { dividerDrag = true; divider.setPointerCapture(e.pointerId); e.preventDefault(); });
divider.addEventListener('pointermove', (e) => {
  if (!dividerDrag) return;
  const r = stage.getBoundingClientRect();
  sliderPos = Math.max(0, Math.min(100, (e.clientX - r.left) / r.width * 100));
  $('slider').value = sliderPos;
  updateDivider();
});
divider.addEventListener('pointerup', () => { dividerDrag = false; });
$('show-mask').addEventListener('change', renderMaskOverlay);
$('show-boxes').addEventListener('change', renderBoxesOverlay);

// ---------- image loading ----------
function setImage(data, w, h, name, info) {
  srcData = data; srcW = w; srcH = h; srcName = name;
  resultData = null; mask = new Uint8Array(w * h); boxes = [];
  drawImageData(baseCanvas, srcData, w, h);
  drawImageData(resultCanvas, srcData, w, h);
  // Working copy for detection/masking, capped at 2048px on the longest
  // edge. The mask job builds several full-size Float32 planes
  // (luminance + radius-25 blur + edge refinement) and a 48MP phone
  // photo is ~195MB per plane — that is what killed the tab on mobile
  // during Auto-detect, on large images only. At 2048px every plane is
  // under ~17MB. Display, brush, remove and download stay full
  // resolution; the mask is upscaled back to full resolution after the
  // mask job. Detection downsamples to 640/1024 and inpainting crops
  // to 512 anyway, so 2048 loses nothing the pipeline can use.
  const WORK_MAX = 2048;
  const ws = Math.max(1, Math.max(w, h) / WORK_MAX);
  workW = Math.max(1, Math.round(w / ws)); workH = Math.max(1, Math.round(h / ws));
  const wc = document.createElement('canvas'); wc.width = workW; wc.height = workH;
  wc.getContext('2d').drawImage(baseCanvas, 0, 0, workW, workH);
  workData = new Uint8ClampedArray(wc.getContext('2d').getImageData(0, 0, workW, workH).data);
  renderMaskOverlay(); renderBoxesOverlay();
  $('viewer-empty').style.display = 'none';
  $('image-info').textContent = info;
  $('detect').disabled = false; $('remove').disabled = false;
  $('download').disabled = true; $('remove-again').disabled = true;
  sliderPos = 50; $('slider').value = 50; updateDivider();
  setZoom('fit');
  setStep(2);
  setStatus('Image loaded: ' + w + '×' + h + '. Run Auto-detect, or brush a mask.');
}
function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) { toast('That is not an image file.', 'error'); return; }
  const img = new Image();
  img.onload = () => {
    const c = document.createElement('canvas');
    c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.getContext('2d').drawImage(img, 0, 0);
    const data = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    setImage(new Uint8ClampedArray(data), c.width, c.height, file.name,
      file.name + ' · ' + c.width + '×' + c.height + ' px · ' + (file.size / 1024).toFixed(0) + ' KB');
    URL.revokeObjectURL(img.src);
  };
  img.onerror = () => { toast('Could not read that image file.', 'error'); setStatus('Could not read that image file.'); };
  img.src = URL.createObjectURL(file);
}
function loadSample() {
  // Generated locally — no download, no hotlink.
  const w = 1024, h = 768;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, w, h);
  g.addColorStop(0, '#7db8e8'); g.addColorStop(0.6, '#e8d27d'); g.addColorStop(1, '#7de8a8');
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#2b4a6b'; ctx.beginPath(); ctx.arc(220, 560, 150, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#6b2b4a'; ctx.fillRect(520, 380, 320, 260);
  ctx.fillStyle = '#fff'; ctx.font = 'bold 64px system-ui, sans-serif'; ctx.fillText('Sample', 90, 180);
  ctx.font = '28px system-ui, sans-serif'; ctx.fillText('A locally generated test image.', 90, 230);
  ctx.save();
  ctx.translate(w / 2, h / 2); ctx.rotate(-0.5);
  ctx.globalAlpha = 0.45; ctx.fillStyle = '#fff';
  ctx.font = 'bold 72px system-ui, sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('SAMPLE WATERMARK', 0, 0);
  ctx.font = 'bold 40px system-ui, sans-serif';
  ctx.fillText('© sample — not a real photo', 0, 70);
  ctx.restore();
  const data = ctx.getImageData(0, 0, w, h).data;
  setImage(new Uint8ClampedArray(data), w, h, 'sample.png', 'Sample image (generated locally) · ' + w + '×' + h + ' px');
  toast('Sample loaded — it has a fake diagonal watermark to test on.', 'success');
}
$('file').addEventListener('change', (e) => loadFile(e.target.files[0]));
$('sample-btn').addEventListener('click', loadSample);
$('empty-sample').addEventListener('click', loadSample);
const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); loadFile(e.dataTransfer.files[0]); });
drop.addEventListener('click', (e) => { if (e.target === drop) $('file').click(); });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
document.addEventListener('paste', (e) => {
  const item = Array.from(e.clipboardData?.items || []).find(i => i.type.startsWith('image/'));
  if (item) loadFile(item.getAsFile());
});

// ---------- segmented controls ----------
function bindSegmented(id, onChange) {
  const el = $(id);
  el.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    el.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
    onChange(btn.dataset.value);
  });
  return () => el.querySelector('button[aria-pressed="true"]').dataset.value;
}
const getMaskMode = bindSegmented('mask-mode', () => {});
const getBrushMode = bindSegmented('brush-mode', () => {});
const getEngine = bindSegmented('engine', () => {});
$('threshold').addEventListener('input', (e) => { $('threshold-v').textContent = (+e.target.value).toFixed(2); });
$('brush-size').addEventListener('input', (e) => { $('brush-size-v').textContent = e.target.value + ' px'; });
$('steps').addEventListener('input', (e) => { $('steps-v').textContent = e.target.value; });
$('cfg').addEventListener('input', (e) => { $('cfg-v').textContent = (+e.target.value).toFixed(1); });

// ---------- boxes list ----------
function renderBoxes() {
  const ul = $('boxes'); ul.innerHTML = '';
  boxes.forEach((b, i) => {
    const li = document.createElement('li');
    if (!b.active) li.classList.add('dismissed');
    const span = document.createElement('span');
    span.textContent = 'Box ' + (i + 1) + ': ' + Math.round(b.x) + ',' + Math.round(b.y) + ' · ' + Math.round(b.w) + '×' + Math.round(b.h) + ' · ' + b.score.toFixed(2);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = b.active ? 'Dismiss' : 'Restore';
    btn.title = b.active ? 'Dismiss this box (wrong detection) and rebuild the mask' : 'Restore this box';
    btn.onclick = async () => {
      b.active = !b.active;
      renderBoxes(); renderBoxesOverlay();
      await rebuildMask();
    };
    li.appendChild(span); li.appendChild(btn); ul.appendChild(li);
  });
  if (!boxes.length) ul.innerHTML = '<li>No boxes yet — run Auto-detect, or brush a mask by hand.</li>';
}

// ---------- manual brush (main thread, small strokes only) ----------
let painting = false, lastPt = null;
function brushPoint(e) {
  const r = stage.getBoundingClientRect();
  return [Math.floor((e.clientX - r.left) / r.width * srcW), Math.floor((e.clientY - r.top) / r.height * srcH)];
}
function paintAt(x, y) {
  if (!mask) return;
  const size = +$('brush-size').value, add = getBrushMode() === 'add';
  const rad = size / 2;
  for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
    if (dx * dx + dy * dy > rad * rad) continue;
    const px = x + dx, py = y + dy;
    if (px < 0 || py < 0 || px >= srcW || py >= srcH) continue;
    mask[py * srcW + px] = add ? 1 : 0;
  }
  // Draw the stroke directly on the overlay canvas — no full re-render.
  const ctx = maskCanvas.getContext('2d');
  ctx.save();
  if (add) { ctx.fillStyle = 'rgba(255,0,0,0.43)'; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill(); }
  else { ctx.globalCompositeOperation = 'destination-out'; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill(); }
  ctx.restore();
  setStep(3);
}
function updateBrushCursor(e) {
  const size = +$('brush-size').value * zoom;
  brushCursor.style.width = size + 'px';
  brushCursor.style.height = size + 'px';
  const r = stage.getBoundingClientRect();
  brushCursor.style.left = (e.clientX - r.left) + 'px';
  brushCursor.style.top = (e.clientY - r.top) + 'px';
  brushCursor.hidden = false;
}
stage.addEventListener('pointerdown', (e) => {
  if (!mask || e.target === divider || divider.contains(e.target)) return;
  painting = true; lastPt = brushPoint(e);
  stage.setPointerCapture(e.pointerId);
  paintAt(lastPt[0], lastPt[1]);
  e.preventDefault();
});
stage.addEventListener('pointermove', (e) => {
  if (!srcW) return;
  updateBrushCursor(e);
  if (!painting) return;
  const [x, y] = brushPoint(e);
  // Interpolate between points so fast strokes don't leave gaps.
  if (lastPt) {
    const dx = x - lastPt[0], dy = y - lastPt[1];
    const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 4));
    for (let i = 1; i <= steps; i++) paintAt(Math.round(lastPt[0] + dx * i / steps), Math.round(lastPt[1] + dy * i / steps));
  } else paintAt(x, y);
  lastPt = [x, y];
});
stage.addEventListener('pointerup', () => { painting = false; lastPt = null; });
stage.addEventListener('pointerleave', () => { brushCursor.hidden = true; });
$('clear-mask').addEventListener('click', () => {
  if (!mask) return;
  mask.fill(0);
  renderMaskOverlay();
  setStatus('Mask cleared.');
});
$('dilate').addEventListener('click', async () => {
  if (!mask) return;
  try {
    const copy = new Uint8Array(mask);
    const res = await runJob('dilate', { mask: copy.buffer, width: srcW, height: srcH, radius: 2 }, [copy.buffer], { stage: 'Dilating mask' });
    mask = new Uint8Array(res.mask);
    renderMaskOverlay();
    setStatus('Mask dilated +2 px (' + res.count + ' px).');
  } catch (e) {
    if (e.cancelled) { setStatus('Dilate cancelled.'); return; }
    toast('Dilate failed: ' + e.message, 'error');
  }
});

// Nearest-neighbour upscale of a work-resolution mask to full
// resolution. Returns { mask, count }.
function upscaleMask(workMask, ww, wh, fw, fh) {
  const out = new Uint8Array(fw * fh);
  let count = 0;
  for (let y = 0; y < fh; y++) {
    const sy = Math.min(wh - 1, (y * wh / fh) | 0);
    for (let x = 0; x < fw; x++) {
      const sx = Math.min(ww - 1, (x * ww / fw) | 0);
      const v = workMask[sy * ww + sx];
      out[y * fw + x] = v; count += v;
    }
  }
  return { mask: out, count };
}

// ---------- auto-detect + mask (worker) ----------
async function rebuildMask() {
  const active = boxes.filter(b => b.active);
  if (!active.length) {
    mask = new Uint8Array(srcW * srcH);
    renderMaskOverlay();
    setStatus('No active boxes — mask is empty. Brush a mask by hand, or restore a box.');
    return;
  }
  try {
    // Mask on the working copy, boxes mapped down to work coordinates;
    // the returned mask is upscaled to full resolution for brush/remove.
    // allowSam2 is false on touch devices: SAM2 is ~289MB and its lazy
    // load killed the tab on iOS (Nov 28, 894x1280 image, FastSAM matched
    // nothing). Auto then falls back to the stroke mask instead.
    const sx = srcW / workW, sy = srcH / workH;
    const payload = imagePayload(workData, workW, workH);
    const workBoxes = active.map(b => Object.assign({}, b, { x: b.x / sx, y: b.y / sy, w: b.w / sx, h: b.h / sy }));
    const res = await runJob('mask',
      { image: payload.buffer, width: workW, height: workH, boxes: workBoxes, mode: getMaskMode(), allowSam2: !window.matchMedia('(pointer: coarse)').matches },
      [payload.buffer], { stage: 'Building mask' });
    const up = upscaleMask(new Uint8Array(res.mask), workW, workH, srcW, srcH);
    mask = up.mask;
    renderMaskOverlay();
    setStep(3);
    setStatus('Mask ready: ' + up.count + ' px. Review the red overlay, brush to fix, then Remove.');
  } catch (e) {
    if (e.cancelled) { setStatus('Masking cancelled.'); return; }
    toast('Masking failed: ' + e.message, 'error');
    setStatus('Masking failed: ' + e.message + ' — you can still brush a mask by hand.');
  }
}
$('detect').addEventListener('click', async () => {
  if (!srcData) return;
  const threshold = +$('threshold').value;
  const doDetect = async () => {
    try {
      // Detect on the working copy; boxes come back in work
      // coordinates and are scaled up to full resolution for display
      // and the mask job's box list.
      const payload = imagePayload(workData, workW, workH);
      const res = await runJob('detect',
        { image: payload.buffer, width: workW, height: workH, threshold },
        [payload.buffer], { stage: 'Detecting watermarks' });
      const sx = srcW / workW, sy = srcH / workH;
      boxes = res.boxes.map(b => Object.assign({}, b, { x: b.x * sx, y: b.y * sy, w: b.w * sx, h: b.h * sy, active: true }));
      renderBoxes(); renderBoxesOverlay();
      if (!boxes.length) {
        setStatus('No watermark detected above ' + threshold + '. Lower the threshold, or brush a mask by hand.');
        toast('No watermark detected above ' + threshold + '.', 'error');
        return;
      }
      setStatus('Detected ' + boxes.length + ' box(es). Building the mask…');
      await rebuildMask();
    } catch (e) {
      if (e.cancelled) { setStatus('Detection cancelled.'); return; }
      setModel('yolo', 'failed', e.message);
      setStatus('YOLO detection failed: ' + e.message + ' — you can still brush a mask by hand.');
      toast('Detection failed: ' + e.message, 'error', doDetect);
    }
  };
  await doDetect();
});

// ---------- remove (worker) ----------
// Moebius seed: blank = a fresh random seed every run (2026-11-28 — the
// field used to default to 42, so every Remove produced the same noise).
// A typed seed is used as-is, so a good result is reproducible: the seed
// actually used is written back into the field and shown in the status.
function randomSeed() {
  const a = new Uint32Array(1);
  crypto.getRandomValues(a);
  return a[0];
}
async function runRemove() {
  if (!mask) { toast('Load an image first.', 'error'); return; }
  let count = 0;
  for (let i = 0; i < mask.length; i++) count += mask[i];
  if (!count) { toast('Mask is empty — run Auto-detect or brush a mask first.', 'error'); setStatus('Mask is empty — run Auto-detect or brush a mask first.'); return; }
  const engine = getEngine();
  const base = resultData || srcData;
  const seed = $('seed').value === '' ? randomSeed() : (+$('seed').value >>> 0);
  $('seed').value = seed; // show the seed actually used
  const t0 = performance.now();
  const doRemove = async () => {
    try {
      const payload = imagePayload(base, srcW, srcH);
      const maskCopy = new Uint8Array(mask);
      const res = await runJob('remove',
        {
          image: payload.buffer, width: srcW, height: srcH,
          mask: maskCopy.buffer, engine,
          steps: +$('steps').value, guidance: +$('cfg').value, seed,
        },
        [payload.buffer, maskCopy.buffer], { stage: 'Removing watermark' });
      resultData = new Uint8ClampedArray(res.image);
      drawImageData(resultCanvas, resultData, srcW, srcH);
      sliderPos = 50; $('slider').value = 50; updateDivider();
      $('download').disabled = false; $('remove-again').disabled = false;
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      timingEl.textContent = 'Last remove: ' + secs + 's (' + engine + ')';
      setStep(4);
      setStatus('Done in ' + secs + 's with ' + engine + (engine === 'moebius' ? ' (seed ' + seed + ')' : '') + '. Drag the divider to compare. Download is at original resolution.');
      toast('Watermark removed in ' + secs + 's.', 'success');
    } catch (e) {
      if (e.cancelled) { setStatus('Remove cancelled.'); return; }
      setModel(engine, 'failed', e.message);
      setStatus('Inpainting failed (' + engine + '): ' + e.message + '. Try the other engine, or check the log.');
      toast('Inpainting failed: ' + e.message, 'error', doRemove);
    }
  };
  await doRemove();
}
$('remove').addEventListener('click', runRemove);
$('remove-again').addEventListener('click', runRemove);
$('seed-random').addEventListener('click', () => { $('seed').value = randomSeed(); });
$('download').addEventListener('click', () => {
  if (!resultData) return;
  resultCanvas.toBlob((blob) => {
    if (!blob) { toast('Download failed — no result to save.', 'error'); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = (srcName ? srcName.replace(/\.[^.]+$/, '') : 'image') + '-watermark-removed.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    setStatus('Downloaded result PNG at original resolution.');
  }, 'image/png');
});

renderBoxes();
setStep(1);
