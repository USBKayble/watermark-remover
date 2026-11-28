// Watermark Remover — dedicated Web Worker (classic worker, NOT a module worker).
// ALL model work lives here: YOLO26 detection, FastSAM segment-everything
// masking (SAM2 + edge heuristic as fallback), Moebius DDIM + VAE,
// Big-LaMa, and the heavy mask math (dilate, edge refinement, crop,
// paste-back feathering). The main thread keeps only file upload,
// canvas display, brush painting, the before/after slider and download, so
// the page stays responsive while a job runs.
//
// GitHub Pages sends no COOP/COEP, so self.crossOriginIsolated is false and
// SharedArrayBuffer is unavailable. This worker does NOT use SAB, does NOT
// need cross-origin isolation, and does NOT use a coi-serviceworker.
// WASM therefore runs single-threaded (numThreads = 1); WebGPU is the fast
// path and needs no SAB. If WebGPU is unavailable inside the worker, the
// runtime falls back to WASM and the UI says so — it does not crash.
//
// Protocol (main <-> worker), all messages are plain objects:
//   main -> worker: { id, type, payload }  (payload buffers are transferred)
//     types: 'ping' | 'detect' | 'mask' | 'remove' | 'dilate' | 'cancel'
//   worker -> main:
//     { id, type: 'progress', stage, done, total, message }
//     { id, type: 'log', message }
//     { id, type: 'model-status', model, state, detail }
//     { id, type: 'result', ...payload }   (big buffers transferred back)
//     { id, type: 'error', message, cancelled }
//   'cancel' sets a cooperative flag; the current job aborts at the next
//   checkpoint (between DDIM steps / boxes / loop chunks). A job stuck inside
//   a single onnxruntime session.run() finishes that call first, then aborts.
//
// Model URLs, pipeline constants and the YOLO [1,300,6] live fix are kept
// exactly as in the v1 main-thread code — see README for attributions.
//   YOLO LIVE FIX 2026-11-27: the ONNX model returns [1,300,6], not the
//   card's [1,300,5]. 6th column = class id (0 = watermark). Format
//   detection (centre/size vs corners) is preserved below.

/* global importScripts, ort */
'use strict';

// ORT 1.27.0 (was 1.20.1): Simon Willison's moebius-web Phase 3 notes say
// his demo was built/tested on 1.27.0, and 1.20.1 fails Moebius UNet session
// creation on this machine (live, 2026-11-27). WebGPU backend changed a lot
// between 1.20 and 1.27; pin to the version the reference demo uses.
const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';
const ORT_SCRIPT = ORT_CDN + 'ort.webgpu.min.js';
const MOEBIUS_BASE = 'https://huggingface.co/simonw/Moebius-ONNX/resolve/main';
const YOLO_URL = 'https://huggingface.co/ayan4m1/Watermark-Detection-YOLO26-ONNX/resolve/main/onnx/model.onnx';
const SAM2_BASE = 'https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx/resolve/main';
const FASTSAM_URL = 'https://huggingface.co/anakhiu/fastsam-onnx/resolve/main/fastsam_s.onnx';
const LAMA_URL = 'https://huggingface.co/othytenk/lama-int4-int8/resolve/main/lama_int4_int8_r4.onnx';
const IMG = 512, LAT = 64;
// Bump on every worker.js change, and bump the ?v= query in app.js to match.
// 2026-11-27 re-test showed the old worker could still be served from the
// Pages CDN ~10 min after a push, with no way to tell from the UI which copy
// was running. The ping reply now carries this version and app.js logs it.
const WORKER_VERSION = '2026-11-28k';
const SCALING_FACTOR = 0.13025; // Moebius VAE, NOT SD's 0.18215
const NOISE_OFFSET = 0.0357;
const HALF_IDS = 10;
const CACHE_NAME = 'watermark-remover-moebius-v1';

let ortLoaded = false;
let ortError = null;
let webgpuAvailable = false;
// Set by the run-level fallback in removeJob: a WebGPU *run* failure
// (LaMa Add kernel, Moebius numeric throw) is not a session-creation
// failure, so createSession's fallback never fires for it. Once set, all
// later sessions are WASM-only and the failed job is retried once.
let forceWasm = false;
let cancelled = false;
let currentJobId = null;

function post(msg, transfer) { self.postMessage(msg, transfer || []); }
function log(id, message) { post({ id, type: 'log', message }); }
function progress(id, stage, done, total, message) {
  post({ id, type: 'progress', stage, done: done || 0, total: total || 0, message: message || stage });
}
function modelStatus(id, model, state, detail) {
  post({ id, type: 'model-status', model, state, detail: detail || '' });
}
function checkCancel() { if (cancelled) throw new Error('__cancelled__'); }

function ensureOrt() {
  if (ortLoaded) return;
  if (ortError) throw ortError;
  try {
    importScripts(ORT_SCRIPT);
  } catch (e) {
    ortError = new Error('onnxruntime-web failed to load from the CDN: ' + (e && e.message ? e.message : e));
    throw ortError;
  }
  // WebGPU inside a worker: available in Chrome/Edge; absent in some browsers.
  webgpuAvailable = typeof navigator !== 'undefined' && 'gpu' in navigator;
  ort.env.wasm.wasmPaths = ORT_CDN;
  ort.env.wasm.numThreads = 1; // not cross-origin isolated: no SharedArrayBuffer, no >1 thread
  ortLoaded = true;
}
function providers() { if (forceWasm) return ['wasm']; return webgpuAvailable ? ['webgpu', 'wasm'] : ['wasm']; }
// Human-readable form for a thrown value: ONNX Runtime / WebGPU sometimes
// throws a bare numeric code (e.g. Moebius failed live 2026-11-27 with just
// "1844276208", 0x6ded6bf0) instead of an Error, which the UI then showed
// verbatim with no explanation. Always surface code + hex + message.
function describeError(err) {
  if (err instanceof Error) return err.message + (err.stack ? '\n' + err.stack.split('\n').slice(0, 3).join('\n') : '');
  if (typeof err === 'number') return 'ONNX/WebGPU error code ' + err + ' (0x' + err.toString(16) + ') — session creation failed, no message from the runtime';
  return String(err);
}
// Create a session, WebGPU first, WASM on failure. Passing
// executionProviders: ['webgpu','wasm'] does NOT reliably fall back when
// WebGPU session creation itself throws (live Moebius failure 2026-11-27:
// VAE encoder, cached, failed in ~5s with bare code 1844276208, while YOLO
// and SAM2 had already run fine on WebGPU). So try WebGPU explicitly, log
// the failure, then retry WASM-only before giving up.
async function createSession(bytes, opts, label, id) {
  const ep = (opts && opts.executionProviders) || providers();
  if (ep.includes('webgpu')) {
    try {
      return await ort.InferenceSession.create(bytes, Object.assign({}, opts, { executionProviders: ['webgpu'] }));
    } catch (e) {
      log(id, label + ': WebGPU session failed (' + describeError(e).split('\n')[0] + '), falling back to WASM — this will be slower.');
    }
  }
  try {
    return await ort.InferenceSession.create(bytes, Object.assign({}, opts, { executionProviders: ['wasm'] }));
  } catch (e2) {
    throw new Error(label + ' failed on WebGPU and on WASM: ' + describeError(e2).split('\n')[0]);
  }
}

// ---------- Cache Storage ----------
async function loadModelBytes(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch (e) { cache = null; }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress && onProgress(buf.byteLength, buf.byteLength, true);
      return new Uint8Array(buf);
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error('fetch ' + url + ' -> HTTP ' + resp.status);
  const total = Number(resp.headers.get('content-length')) || 0;
  const reader = resp.body && resp.body.getReader ? resp.body.getReader() : null;
  let bytes;
  if (reader && total > 0) {
    bytes = new Uint8Array(total);
    let loaded = 0;
    for (;;) {
      checkCancel();
      const r = await reader.read();
      if (r.done) break;
      bytes.set(r.value, loaded);
      loaded += r.value.length;
      onProgress && onProgress(loaded, total, false);
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
    onProgress && onProgress(bytes.length, bytes.length, false);
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes.buffer, {
        headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(bytes.length) },
      }));
    } catch (e) { /* cache failure is non-fatal */ }
  }
  return bytes;
}

// ---------- seeded noise / DDIM (Moebius constants, unchanged) ----------
function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s |= 0; s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(n, seed) {
  const rng = mulberry32(seed);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    out[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  return out;
}
function makeDDIM(numSteps, strength) {
  strength = strength == null ? 0.99 : strength;
  const N = 1000, BETA_START = 0.00085, BETA_END = 0.012;
  const betas = new Float64Array(N);
  const a = Math.sqrt(BETA_START), b = Math.sqrt(BETA_END);
  for (let i = 0; i < N; i++) { const s = a + (b - a) * (i / (N - 1)); betas[i] = s * s; }
  const alphasCumprod = new Float64Array(N);
  let acc = 1;
  for (let i = 0; i < N; i++) { acc *= 1 - betas[i]; alphasCumprod[i] = acc; }
  const stepRatio = Math.floor(N / numSteps);
  const ts = [];
  for (let i = 0; i < numSteps; i++) ts.push(Math.round(i * stepRatio));
  ts.reverse();
  const initTimestep = Math.min(Math.floor(numSteps * strength), numSteps);
  const timesteps = ts.slice(Math.max(numSteps - initTimestep, 0));
  return { alphasCumprod, timesteps };
}
function ddimStep(eps, sample, t, prevT, ddim) {
  const acT = ddim.alphasCumprod[t];
  const acPrev = prevT >= 0 ? ddim.alphasCumprod[prevT] : 1.0;
  const sqrtAcT = Math.sqrt(acT), sqrtBetaT = Math.sqrt(1 - acT);
  const sqrtAcPrev = Math.sqrt(acPrev), sqrtOneMinusAcPrev = Math.sqrt(1 - acPrev);
  const out = new Float32Array(sample.length);
  for (let i = 0; i < sample.length; i++) {
    const predX0 = (sample[i] - sqrtBetaT * eps[i]) / sqrtAcT;
    out[i] = sqrtAcPrev * predX0 + sqrtOneMinusAcPrev * eps[i];
  }
  return out;
}
function maskToLatent(maskBin) {
  const out = new Float32Array(LAT * LAT);
  const r = IMG / LAT;
  for (let y = 0; y < LAT; y++) for (let x = 0; x < LAT; x++) {
    out[y * LAT + x] = maskBin[y * r * IMG + x * r];
  }
  return out;
}

// ---------- typed-array image helpers (no DOM canvas in a worker) ----------
// Bilinear resize of an RGBA buffer. dst is a fresh Uint8ClampedArray.
function resizeRGBA(src, srcW, srcH, dstW, dstH) {
  const dst = new Uint8ClampedArray(dstW * dstH * 4);
  const sx = srcW / dstW, sy = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const fy = Math.min(srcH - 1, (y + 0.5) * sy - 0.5);
    const y0 = Math.max(0, Math.floor(fy)), y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < dstW; x++) {
      const fx = Math.min(srcW - 1, (x + 0.5) * sx - 0.5);
      const x0 = Math.max(0, Math.floor(fx)), x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;
      const di = (y * dstW + x) * 4;
      for (let c = 0; c < 4; c++) {
        const v00 = src[(y0 * srcW + x0) * 4 + c], v01 = src[(y0 * srcW + x1) * 4 + c];
        const v10 = src[(y1 * srcW + x0) * 4 + c], v11 = src[(y1 * srcW + x1) * 4 + c];
        dst[di + c] = Math.round((v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy);
      }
    }
    if ((y & 63) === 0) checkCancel();
  }
  return dst;
}
// Nearest resize of a binary (Uint8 0/1) mask.
function resizeMaskNearest(src, srcW, srcH, dstW, dstH) {
  const dst = new Uint8Array(dstW * dstH);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor(y * srcH / dstH));
    for (let x = 0; x < dstW; x++) dst[y * dstW + x] = src[sy * srcW + Math.min(srcW - 1, Math.floor(x * srcW / dstW))];
  }
  return dst;
}
// Separable box blur on a Float32 mask (0..1), radius r. Returns a new array.
function blurFloat(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  const k = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    let sum = 0;
    for (let x = -r; x <= r; x++) sum += src[y * w + Math.max(0, Math.min(w - 1, x))];
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = sum / k;
      sum += src[y * w + Math.min(w - 1, x + r + 1)] - src[y * w + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let y = -r; y <= r; y++) sum += tmp[Math.max(0, Math.min(h - 1, y)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = sum / k;
      sum += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}
function dilateMask(m, w, h, r) {
  const src = m.slice();
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (src[y * w + x]) continue;
      let hit = false;
      for (let dy = -r; dy <= r && !hit; dy++) for (let dx = -r; dx <= r; dx++) {
        const px = x + dx, py = y + dy;
        if (px < 0 || py < 0 || px >= w || py >= h) continue;
        if (src[py * w + px]) { hit = true; break; }
      }
      if (hit) m[y * w + x] = 1;
    }
    if ((y & 31) === 0) checkCancel();
  }
  return m;
}
function maskPixelCount(m) { let n = 0; for (let i = 0; i < m.length; i++) n += m[i]; return n; }
function maskBBox(m, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!m[y * w + x]) continue;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return x1 < 0 ? null : { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}

// ---------- YOLO26 ----------
let yoloSession = null;
async function loadYolo(id) {
  if (yoloSession) return;
  ensureOrt();
  modelStatus(id, 'yolo', 'loading', '');
  progress(id, 'Loading YOLO26 detector (15 MB)', 0, 0);
  const bytes = await loadModelBytes(YOLO_URL, (l, t) =>
    progress(id, 'Downloading YOLO26', l, t, 'Downloading YOLO26 (' + (l / 1e6).toFixed(1) + '/' + (t / 1e6).toFixed(1) + ' MB)'));
  yoloSession = await createSession(bytes, { executionProviders: providers() }, 'YOLO26', id);
  modelStatus(id, 'yolo', 'ready', '15 MB, AGPL-3.0 · ' + providers()[0]);
}
function yoloLetterbox(rgba, srcW, srcH) {
  const SIZE = 640;
  const scale = Math.min(SIZE / srcW, SIZE / srcH);
  const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
  const x = Math.floor((SIZE - w) / 2), y = Math.floor((SIZE - h) / 2);
  const small = resizeRGBA(rgba, srcW, srcH, w, h);
  const input = new Float32Array(3 * SIZE * SIZE);
  const plane = SIZE * SIZE;
  // Grey 114 padding, Ultralytics convention.
  for (let p = 0; p < plane; p++) { input[p] = 114 / 255; input[plane + p] = 114 / 255; input[2 * plane + p] = 114 / 255; }
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const si = (yy * w + xx) * 4, di = (y + yy) * SIZE + (x + xx);
    input[di] = small[si] / 255; input[plane + di] = small[si + 1] / 255; input[2 * plane + di] = small[si + 2] / 255;
  }
  return { input, rect: { x, y, w, h, scale } };
}
// One YOLO26 run over a single image (whole frame or one tile). Returns
// boxes in that image's own pixel coordinates, already thresholded.
async function yoloRunOnce(id, rgba, w, h, threshold, quiet) {
  const { input, rect } = yoloLetterbox(rgba, w, h);
  const out = await yoloSession.run({ images: new ort.Tensor('float32', input, [1, 3, 640, 640]) });
  const key = Object.keys(out)[0];
  const tensor = out[key];
  if (!quiet) log(id, 'YOLO output "' + key + '" dims=[' + tensor.dims.join(',') + ']');
  const d = tensor.dims, arr = tensor.data;
  let cols = 0, rows = [];
  const readRow = (i, c) => { const r = []; for (let j = 0; j < c; j++) r.push(arr[i * c + j]); return r; };
  if (d.length === 3 && (d[2] === 5 || d[2] === 6)) {
    cols = d[2];
    for (let i = 0; i < d[1]; i++) rows.push(readRow(i, cols));
  } else if (d.length === 3 && (d[1] === 5 || d[1] === 6)) {
    cols = d[1]; const n = d[2];
    for (let i = 0; i < n; i++) { const r = []; for (let j = 0; j < cols; j++) r.push(arr[j * n + i]); rows.push(r); }
  } else if (d.length === 2 && (d[1] === 5 || d[1] === 6)) {
    cols = d[1];
    for (let i = 0; i < d[0]; i++) rows.push(readRow(i, cols));
  } else {
    throw new Error('Unexpected YOLO output shape [' + d.join(',') + '] — manual brush is the fallback.');
  }
  if (!quiet) {
    const topRaw = rows.slice().sort((a, b) => (b[4] || 0) - (a[4] || 0)).slice(0, 3)
      .map(r => '[' + r.map(v => Number(v).toFixed(3)).join(', ') + ']').join(' ');
    log(id, 'YOLO rows: ' + cols + ' cols, top scores: ' + topRaw);
  }
  const SIZE = 640;
  const toPx = (v) => (v <= 1.5 ? v * SIZE : v);
  const plausible = (fmt) => {
    let ok = 0, total = 0;
    const top = rows.slice().sort((a, b) => (b[4] || 0) - (a[4] || 0)).slice(0, 20);
    for (const r of top) {
      const s = r[4];
      if (s == null) continue;
      total++;
      let cx, cy, w2, h2;
      if (fmt === 'corners') {
        const x1 = toPx(r[0]), y1 = toPx(r[1]), x2 = toPx(r[2]), y2 = toPx(r[3]);
        if (!(x2 > x1 && y2 > y1)) continue;
        cx = (x1 + x2) / 2; cy = (y1 + y2) / 2; w2 = x2 - x1; h2 = y2 - y1;
      } else {
        cx = toPx(r[0]); cy = toPx(r[1]); w2 = toPx(r[2]); h2 = toPx(r[3]);
      }
      if (w2 > 0 && h2 > 0 && w2 <= SIZE && h2 <= SIZE && cx >= -w2 / 2 && cx <= SIZE + w2 / 2 && cy >= -h2 / 2 && cy <= SIZE + h2 / 2) ok++;
    }
    return total ? ok / total : 0;
  };
  const pc = plausible('centre'), pk = plausible('corners');
  const fmt = pk > pc ? 'corners' : 'centre';
  if (!quiet) log(id, 'YOLO format: ' + fmt + ' (centre ' + pc.toFixed(2) + ' vs corners ' + pk.toFixed(2) + ')');
  const boxes = [];
  for (const row of rows) {
    let cx, cy, w2, h2;
    if (fmt === 'corners') {
      const x1 = toPx(row[0]), y1 = toPx(row[1]), x2 = toPx(row[2]), y2 = toPx(row[3]);
      cx = (x1 + x2) / 2; cy = (y1 + y2) / 2; w2 = x2 - x1; h2 = y2 - y1;
    } else {
      cx = toPx(row[0]); cy = toPx(row[1]); w2 = toPx(row[2]); h2 = toPx(row[3]);
    }
    let score = row[4];
    if (score < 0 || score > 1) score = 1 / (1 + Math.exp(-row[4]));
    if (!(score >= threshold)) continue;
    const x = (cx - w2 / 2 - rect.x) / rect.scale;
    const y = (cy - h2 / 2 - rect.y) / rect.scale;
    boxes.push({ x: Math.max(0, x), y: Math.max(0, y), w: Math.min(w, w2 / rect.scale), h: Math.min(h, h2 / rect.scale), score });
  }
  return boxes;
}
function cropRGBA(rgba, srcW, srcH, x, y, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let yy = 0; yy < h; yy++) {
    const si = ((y + yy) * srcW + x) * 4, di = yy * w * 4;
    out.set(rgba.subarray(si, si + w * 4), di);
  }
  return out;
}
// Tile grid for YOLO. The model has a FIXED 640x640 input (verified
// Nov 28 from the ONNX graph: input [1,3,640,640], output [1,300,6]),
// so the input size itself cannot be raised. Tiling is the uncap:
// each tile is letterboxed to 640 on its own, so a small watermark in
// a big image is seen at ~2x the relative size it would get from one
// 640 run over the whole frame. Local test Nov 28 on the real comic
// (2x upscale, full-res tiles): whole-frame score 0.68, tiled 0.79;
// tight crop 0.80 vs 0.67 at native size. Caveat: the browser detects
// on the <=2048 working copy, so the tiled gain there is smaller —
// on the 2x comic the live tiled box scored 0.56 vs 0.68 whole-frame.
// Tiles are 1280px with 256px overlap; the tile grows so the grid
// never exceeds 3x3 (9 runs). Images <=1280 on the long side run
// exactly as before (one tile). The whole-frame run is ALWAYS kept
// alongside the tiles (detectJob): tiles-only regressed large
// watermarks in live testing — a diagonal spanning the frame gets cut
// into fragments, some below threshold, and the 4096 sample lost its
// left half (mask 543k px vs 765k px single-run).
function yoloTiles(w, h) {
  const OVERLAP = 256;
  let tile = 1280;
  const axisCount = (len) => Math.ceil((len - tile) / (tile - OVERLAP)) + 1;
  while (axisCount(w) > 3 || axisCount(h) > 3) tile += 256;
  const axis = (len) => {
    if (len <= tile) return [0];
    const pos = [];
    for (let p = 0; p + tile < len; p += tile - OVERLAP) pos.push(p);
    if (pos[pos.length - 1] + tile < len) pos.push(len - tile);
    return pos;
  };
  const xs = axis(w), ys = axis(h);
  const tiles = [];
  for (const y of ys) for (const x of xs) tiles.push({ x, y, w: Math.min(tile, w - x), h: Math.min(tile, h - y) });
  return tiles;
}
async function detectJob(id, p) {
  await loadYolo(id);
  const srcW = p.width, srcH = p.height;
  const rgba = new Uint8ClampedArray(p.image);
  const threshold = p.threshold == null ? 0.5 : p.threshold;
  const tiles = yoloTiles(srcW, srcH);
  // Hybrid (2026-11-28, after the 28j live test): tiles-only REGRESSED
  // large watermarks — a diagonal spanning the whole frame gets cut
  // into fragments, some scoring below threshold, so the 4096 sample
  // lost its left half (mask 543k px vs 765k px single-run). So the
  // whole-frame run always happens first (it sees big watermarks whole),
  // and the tiles are added on top for small watermarks in big images.
  // Boxes from every run merge with one global IoU 0.5 NMS below.
  const runs = [{ x: 0, y: 0, w: srcW, h: srcH }];
  if (tiles.length > 1) {
    log(id, 'YOLO tiled: ' + tiles.length + ' tiles (' + tiles[0].w + 'x' + tiles[0].h + ', 256px overlap) + whole frame — fixed 640 model input, so big images are detected per tile and whole');
    for (const t of tiles) runs.push(t);
  }
  let boxes = [];
  for (let i = 0; i < runs.length; i++) {
    const t = runs[i];
    if (runs.length > 1) progress(id, 'Running YOLO26 detection (run ' + (i + 1) + '/' + runs.length + (i === 0 ? ', whole frame' : ', tile ' + i + '/' + tiles.length) + ')', i, runs.length);
    else progress(id, 'Running YOLO26 detection', 0, 0);
    const runRGBA = (i === 0 && runs.length > 1) || runs.length === 1 ? rgba : cropRGBA(rgba, srcW, srcH, t.x, t.y, t.w, t.h);
    const found = await yoloRunOnce(id, runRGBA, t.w, t.h, threshold, i > 0);
    for (const b of found) boxes.push({ x: b.x + t.x, y: b.y + t.y, w: b.w, h: b.h, score: b.score });
  }
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const b of boxes) {
    if (kept.some(k => {
      const ix = Math.max(0, Math.min(b.x + b.w, k.x + k.w) - Math.max(b.x, k.x));
      const iy = Math.max(0, Math.min(b.y + b.h, k.y + k.h) - Math.max(b.y, k.y));
      const inter = ix * iy, union = b.w * b.h + k.w * k.h - inter;
      return union > 0 && inter / union > 0.5;
    })) continue;
    kept.push(b);
  }
  log(id, 'YOLO found ' + kept.length + ' box(es) above ' + threshold + ' (' + boxes.length + ' raw across ' + runs.length + ' run(s))');
  return { boxes: kept };
}

// ---------- SAM2 Tiny ----------
let samEnc = null, samDec = null, samEmbeddings = null, samRect = null;
const SAM_SIZE = 1024, SAM_MASK = 256;
const SAM_MEAN = [0.485, 0.456, 0.406], SAM_STD = [0.229, 0.224, 0.225];
async function loadSam2(id) {
  if (samEnc && samDec) return;
  ensureOrt();
  modelStatus(id, 'sam2', 'loading', '');
  const opts = { executionProviders: providers() };
  try {
    const encBytes = await loadModelBytes(SAM2_BASE + '/encoder.with_runtime_opt.ort',
      (l, t) => progress(id, 'Downloading SAM2 encoder', l, t, 'Downloading SAM2 encoder (' + (l / 1e6).toFixed(1) + '/' + (t / 1e6).toFixed(1) + ' MB)'));
    samEnc = await createSession(encBytes, Object.assign({}, opts, { graphOptimizationLevel: 'disabled' }), 'SAM2 encoder (.ort)', id);
  } catch (e) {
    log(id, 'SAM2 .ort encoder failed, trying encoder.onnx: ' + e.message);
    const encBytes = await loadModelBytes(SAM2_BASE + '/encoder.onnx',
      (l, t) => progress(id, 'Downloading SAM2 encoder.onnx', l, t));
    samEnc = await createSession(encBytes, opts, 'SAM2 encoder', id);
  }
  progress(id, 'Loading SAM2 decoder', 0, 0);
  const decBytes = await loadModelBytes(SAM2_BASE + '/decoder.onnx');
  samDec = await createSession(decBytes, opts, 'SAM2 decoder', id);
  modelStatus(id, 'sam2', 'ready', '38.9M params, Apache-2.0 · ' + providers()[0]);
}
async function samEncode(rgba, srcW, srcH) {
  const scale = Math.min(SAM_SIZE / srcW, SAM_SIZE / srcH);
  const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
  const x = Math.floor((SAM_SIZE - w) / 2), y = Math.floor((SAM_SIZE - h) / 2);
  const small = resizeRGBA(rgba, srcW, srcH, w, h);
  const input = new Float32Array(3 * SAM_SIZE * SAM_SIZE);
  const plane = SAM_SIZE * SAM_SIZE;
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const si = (yy * w + xx) * 4, di = (y + yy) * SAM_SIZE + (x + xx);
    input[di] = (small[si] / 255 - SAM_MEAN[0]) / SAM_STD[0];
    input[plane + di] = (small[si + 1] / 255 - SAM_MEAN[1]) / SAM_STD[1];
    input[2 * plane + di] = (small[si + 2] / 255 - SAM_MEAN[2]) / SAM_STD[2];
  }
  // Padded area stays 0 in the tensor (canvas fill was black -> (0-MEAN)/STD is
  // not 0; the original code used a black canvas, so replicate it exactly):
  for (let p = 0; p < plane; p++) {
    const px = p % SAM_SIZE, py = Math.floor(p / SAM_SIZE);
    if (px >= x && px < x + w && py >= y && py < y + h) continue;
    input[p] = (0 - SAM_MEAN[0]) / SAM_STD[0];
    input[plane + p] = (0 - SAM_MEAN[1]) / SAM_STD[1];
    input[2 * plane + p] = (0 - SAM_MEAN[2]) / SAM_STD[2];
  }
  const out = await samEnc.run({ image: new ort.Tensor('float32', input, [1, 3, SAM_SIZE, SAM_SIZE]) });
  samEmbeddings = out;
  samRect = { x, y, w, h, scale };
}
async function samSegmentBox(box, srcW, srcH) {
  if (!samEmbeddings) throw new Error('SAM2 encoder has not run for this image.');
  const r = samRect;
  const cx = r.x + (box.x + box.w / 2) * r.scale;
  const cy = r.y + (box.y + box.h / 2) * r.scale;
  const out = await samDec.run({
    image_embed: samEmbeddings.image_embed,
    high_res_feats_0: samEmbeddings.high_res_feats_0,
    high_res_feats_1: samEmbeddings.high_res_feats_1,
    point_coords: new ort.Tensor('float32', [cx, cy, 0, 0], [1, 2, 2]),
    point_labels: new ort.Tensor('float32', [1, -1], [1, 2]),
    mask_input: new ort.Tensor('float32', new Float32Array(SAM_MASK * SAM_MASK), [1, 1, SAM_MASK, SAM_MASK]),
    has_mask_input: new ort.Tensor('float32', [0], [1]),
  });
  const masks = out.masks.data, ious = out.iou_predictions.data;
  let best = 0;
  for (let i = 1; i < 3; i++) if (ious[i] > ious[best]) best = i;
  if (ious[best] < 0.3) return null;
  const plane = SAM_MASK * SAM_MASK;
  const bestMask = masks.subarray(best * plane, (best + 1) * plane);
  const result = new Uint8Array(srcW * srcH);
  const dil = 4;
  for (let py = 0; py < srcH; py++) {
    for (let px = 0; px < srcW; px++) {
      if (px < box.x - dil || px >= box.x + box.w + dil || py < box.y - dil || py >= box.y + box.h + dil) continue;
      const mx = Math.min(SAM_MASK - 1, Math.floor(((r.x + px * r.scale) / SAM_SIZE) * SAM_MASK));
      const my = Math.min(SAM_MASK - 1, Math.floor(((r.y + py * r.scale) / SAM_SIZE) * SAM_MASK));
      if (bestMask[my * SAM_MASK + mx] > 0) result[py * srcW + px] = 1;
    }
    if ((py & 63) === 0) checkCancel();
  }
  return maskPixelCount(result) > 20 ? result : null;
}
// ---------- FastSAM (segment-everything, per-instance masks) ----------
// 2026-11-28: the YOLO box is not per-watermark and does not fully cover
// the watermark (sample: box 663x431, diagonal text extends past it), and
// SAM2 + the edge heuristic both work inside that box, so they inherit its
// errors. The high-pass fix cut the mask from 190,875 px to 57,460 px but
// live inspection still found the diagonal text patchy (SAMP and W only)
// and solid edge bands on the rectangle/circle rims. FastSAM
// (anakhiu/fastsam-onnx, FastSAM-s = YOLOv8s-seg, 11.8M params, ~47.6 MB,
// Apache-2.0) segments the whole image into instances in one run — input
// [1,3,1024,1024] float32 0..1, letterboxed top-left, pad 114/255;
// output0 [1,37,21504] (rows 0-3 box xywh in 1024-space, row 4 score with
// sigmoid already applied, rows 5-36 = 32 mask coefficients), output1
// [1,32,256,256] prototypes. Instance mask = sigmoid(sum coeff_i *
// proto_i), cropped to the instance box. Verified locally 2026-11-28 with
// onnxruntime 1.32 on a replica of the sample image: 57 instances after
// score>0.5 + NMS 0.5 — the blue circle as one instance, the diagonal text
// as per-letter instances, the purple rectangle split into pieces. So the
// mask is assembled per instance and is never clipped to the YOLO box.
// Instance selection per YOLO box: a glyph is small relative to the box
// (bbox w and h each <= 30% of the box's), a solid logo's bbox roughly
// equals the box (IoU >= 0.5). A background shape inside the box fails
// both — the circle is 45% of the box width with IoU 0.26, the rectangle
// 57% with IoU 0.11 — so neither is selected. The instance must also
// touch the box (expanded 5% per side, so glyphs straddling its edge
// still count). That was still not enough: the sample's box genuinely
// contains the title and caption, so glyph-sized instances also pass an
// opacity test — median implied alpha of the instance's pixels against
// a radius-25 local blur must be < 0.75 (watermark = blend toward the
// background, opaque text = 1.0; measured on the exact sample image
// 2026-11-28: watermark median 0.38, title/caption median 1.00). Solid
// logos are exempt from the opacity test. If no instance matches a box,
// that box falls back to the SAM2 + stroke path.
const FASTSAM_SIZE = 1024, FASTSAM_PROTO = 256, FASTSAM_COEFFS = 32;
let fastsamSession = null;

async function loadFastSam(id) {
  if (fastsamSession) return;
  ensureOrt();
  modelStatus(id, 'fastsam', 'loading', '');
  const bytes = await loadModelBytes(FASTSAM_URL, (l, t) => progress(id, 'Downloading FastSAM', l, t));
  fastsamSession = await createSession(bytes, { executionProviders: providers() }, 'FastSAM', id);
  modelStatus(id, 'fastsam', 'ready', '11.8M params, Apache-2.0 · ' + providers()[0]);
}

function boxIoU(a, b) { // a, b = {x, y, w, h} in the same space
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  return inter / Math.max(1e-6, a.w * a.h + b.w * b.h - inter);
}

async function fastSamInstances(id, rgba, srcW, srcH) {
  await loadFastSam(id);
  progress(id, 'Segmenting image with FastSAM', 0, 0);
  const scale = FASTSAM_SIZE / Math.max(srcW, srcH);
  const nw = Math.round(srcW * scale), nh = Math.round(srcH * scale);
  const plane = FASTSAM_SIZE * FASTSAM_SIZE;
  const input = new Float32Array(3 * plane);
  input.fill(114 / 255);
  // Letterbox top-left: [3,1024,1024], one plane per channel.
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(srcH - 1, Math.floor(y / scale));
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(srcW - 1, Math.floor(x / scale));
      const s = (sy * srcW + sx) * 4, d = y * FASTSAM_SIZE + x;
      input[d] = rgba[s] / 255;
      input[plane + d] = rgba[s + 1] / 255;
      input[2 * plane + d] = rgba[s + 2] / 255;
    }
    if ((y & 127) === 0) checkCancel();
  }
  const out = await fastsamSession.run({ images: new ort.Tensor('float32', input, [1, 3, FASTSAM_SIZE, FASTSAM_SIZE]) });
  const pred = out.output0.data; // [37, 21504] row-major
  const protos = out.output1.data; // [32, 256, 256]
  const N = 21504;
  const cand = [];
  for (let i = 0; i < N; i++) if (pred[4 * N + i] > 0.5) cand.push(i);
  cand.sort((a, b) => pred[4 * N + b] - pred[4 * N + a]);
  const kept = [];
  for (const i of cand) {
    const cx = pred[i], cy = pred[N + i], w = pred[2 * N + i], h = pred[3 * N + i];
    const box = { x: cx - w / 2, y: cy - h / 2, w, h }; // 1024-space
    let dup = false;
    for (const k of kept) if (boxIoU(box, k.box) > 0.5) { dup = true; break; }
    if (dup) continue;
    const coeff = new Float32Array(FASTSAM_COEFFS);
    for (let c = 0; c < FASTSAM_COEFFS; c++) coeff[c] = pred[(5 + c) * N + i];
    kept.push({ box, score: pred[4 * N + i], coeff });
    if (kept.length >= 100) break;
  }
  log(id, 'FastSAM: ' + kept.length + ' instances (score>0.5, NMS 0.5)');
  return { instances: kept, protos, scale };
}

// Assemble the mask for one YOLO box from the FastSAM instances that match
// it (see selection rule above). Returns { mask, count, instances }.
// The mask is computed only inside each instance's own box in prototype
// space, so a per-letter instance costs ~12x12x32 multiply-adds, not a full
// 256x256. One prototype pixel covers (4/scale) original pixels.
// Assemble the mask for one YOLO box from the FastSAM instances that match
// it (see selection rule above). Returns { mask, count, instances,
// droppedOpaque }. lumBlur ({ lum, blur }) is the image luminance and its
// radius-25 blur, for the opacity test below (null = skip the test).
function fastSamMaskForBox(fs, box, srcW, srcH, lumBlur) {
  const out = new Uint8Array(srcW * srcH);
  const S = FASTSAM_PROTO, step = FASTSAM_SIZE / S; // 4
  const protoPlane = S * S;
  const block = step / fs.scale; // original px per prototype px
  let selected = 0, droppedOpaque = 0;
  for (const inst of fs.instances) {
    const ib = { x: inst.box.x / fs.scale, y: inst.box.y / fs.scale, w: inst.box.w / fs.scale, h: inst.box.h / fs.scale };
    const smallPiece = ib.w <= 0.30 * box.w && ib.h <= 0.30 * box.h;
    const bigMatch = boxIoU(ib, box) >= 0.5;
    if (!smallPiece && !bigMatch) continue;
    // The instance must also touch the YOLO box: size alone selected
    // everything small anywhere in the image — live test 2026-11-28
    // (worker 2026-11-28b) matched 64 of 65 instances, including the
    // sample's own caption text far outside the box. Expand the box 5%
    // per side so glyphs straddling its edge still count (the box
    // under-covers the watermark by design), but a fully outside
    // instance is rejected. That was not enough on the sample: the box
    // (144,133,666x436) genuinely contains the title and caption, so
    // the opacity test below does the remaining work.
    const ex = { x: box.x - 0.05 * box.w, y: box.y - 0.05 * box.h, w: box.w * 1.1, h: box.h * 1.1 };
    const ox = Math.min(ib.x + ib.w, ex.x + ex.w) - Math.max(ib.x, ex.x);
    const oy = Math.min(ib.y + ib.h, ex.y + ex.h) - Math.max(ib.y, ex.y);
    if (ox <= 0 || oy <= 0) continue;
    // Instance box in prototype space, clamped. Collect the passing
    // prototype cells first, so the opacity test can reject the whole
    // instance before any of its pixels are written.
    const px0 = Math.max(0, Math.floor(inst.box.x / step)), py0 = Math.max(0, Math.floor(inst.box.y / step));
    const px1 = Math.min(S, Math.ceil((inst.box.x + inst.box.w) / step)), py1 = Math.min(S, Math.ceil((inst.box.y + inst.box.h) / step));
    const cells = [];
    const alphas = [];
    for (let my = py0; my < py1; my++) {
      for (let mx = px0; mx < px1; mx++) {
        let sum = 0;
        const pi = my * S + mx;
        for (let c = 0; c < FASTSAM_COEFFS; c++) sum += inst.coeff[c] * fs.protos[c * protoPlane + pi];
        if (1 / (1 + Math.exp(-sum)) <= 0.5) continue;
        cells.push(mx, my);
        if (!bigMatch && lumBlur) {
          // Implied opacity of the mark in this prototype block, against
          // the local background (radius-25 blur): take the MAXIMUM over
          // the block's pixels, not the centre pixel. A visible
          // watermark is a blend toward the background; opaque image
          // text is not. The centre pixel of a 4px block is often an
          // anti-aliased edge pixel of a thin stroke, which reads as a
          // low implied alpha — that kept 6 caption letters masked in
          // the 2026-11-28f live test even with the 75th percentile.
          // An opaque stroke crossing a block always leaves at least
          // one near-opaque interior pixel in it, so the block maximum
          // reads ~1.0; a semi-transparent mark's maximum stays at its
          // own alpha. Measured 2026-11-28 on the exact sample image,
          // per-block max, 75th percentile: caption/title 1.00,
          // watermark 0.57 (p90 0.65).
          const bx0 = Math.max(0, Math.floor(mx * block)), by0 = Math.max(0, Math.floor(my * block));
          const bx1 = Math.min(srcW, Math.ceil((mx + 1) * block)), by1 = Math.min(srcH, Math.ceil((my + 1) * block));
          let best = -1;
          for (let py = by0; py < by1; py++) {
            for (let px = bx0; px < bx1; px++) {
              const i = py * srcW + px;
              const d = lumBlur.lum[i] - lumBlur.blur[i];
              if (Math.abs(d) < 25) continue;
              const denom = d > 0 ? (255 - lumBlur.blur[i]) : lumBlur.blur[i];
              if (denom < 30) continue;
              const a = Math.abs(d) / denom;
              if (a > best) best = a;
            }
          }
          if (best >= 0) alphas.push(best);
        }
      }
      checkCancel();
    }
    if (!cells.length) continue;
    if (!bigMatch && alphas.length >= 5) {
      // Opacity test (measured 2026-11-28 on the exact sample image,
      // radius-25 blur, per-block maximum, 75th percentile): diagonal
      // watermark (drawn at alpha 0.45) 0.57, p90 0.65; opaque title
      // and caption 1.00. The statistic is the 75th percentile of the
      // per-block maxima, not the median of centre samples: a thin
      // 28px caption stroke is mostly edge pixels at 4px/prototype
      // resolution, and edge pixels read as a low implied alpha, which
      // kept the caption masked under the median (2026-11-28e: title
      // clean, caption still masked) and under the 75th percentile of
      // centre samples (2026-11-28f: 6 caption letters still masked).
      // An opaque mark always has SOME fully-opaque interior pixels,
      // so its upper quartile is ~1.0; a semi-transparent mark has
      // none. A solid logo is exempt (bigMatch) — logos are often
      // opaque, and SAM2 is the fallback if one is wrongly dropped. No samples (mark matches
      // the background) means keep: never drop on missing evidence.
      alphas.sort((a, b) => a - b);
      const p75 = alphas[Math.floor(0.75 * (alphas.length - 1))];
      if (p75 >= 0.75) { droppedOpaque++; continue; }
    }
    selected++;
    for (let k = 0; k < cells.length; k += 2) {
      const mx = cells[k], my = cells[k + 1];
      const ox0 = Math.max(0, Math.floor(mx * block)), oy0 = Math.max(0, Math.floor(my * block));
      const ox1 = Math.min(srcW, Math.ceil((mx + 1) * block)), oy1 = Math.min(srcH, Math.ceil((my + 1) * block));
      for (let oy = oy0; oy < oy1; oy++) for (let ox = ox0; ox < ox1; ox++) out[oy * srcW + ox] = 1;
    }
  }
  if (!selected) return { mask: out, count: 0, instances: 0, droppedOpaque };
  dropSpecks(out, srcW, srcH, 12);
  return { mask: out, count: maskPixelCount(out), instances: selected, droppedOpaque };
}

// Drop connected components smaller than minArea px (high-pass noise specks).
function dropSpecks(mask, w, h, minArea) {
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || seen[start]) continue;
    let sp = 0, area = 0;
    stack[sp++] = start; seen[start] = 1;
    const comp = [];
    while (sp > 0) {
      const p = stack[--sp];
      comp.push(p); area++;
      const px = p % w, py = (p / w) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const qx = px + dx, qy = py + dy;
        if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
        const q = qy * w + qx;
        if (mask[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; }
      }
    }
    if (area < minArea) for (const p of comp) mask[p] = 0;
  }
  return mask;
}
// Text/stroke mask (NOT OCR): high-pass vs a LOCAL blur, not vs a global
// background colour. The old version compared every pixel to the median
// luminance of the box's border ring, so on a gradient background whole
// areas differed by >28 and were flagged solid, and any saturated shape
// (blue circle, purple rectangle) was flagged solid too. Live test
// 2026-11-28 on the sample image: 190,875 px (24.3% of the image, 67% of
// the box) — a solid orange polygon over plain gradient, a solid red
// rectangle over the purple rectangle, a solid cap over the blue circle —
// while SAM2 itself found only 1,168 px. A flat interior differs little
// from its own local blur, so only stroke edges and shape boundaries are
// flagged; a 3px dilation then fills the stroke itself.
function edgeRefineMask(rgba, srcW, srcH, box) {
  const x0 = Math.max(0, Math.floor(box.x)), y0 = Math.max(0, Math.floor(box.y));
  const x1 = Math.min(srcW, Math.ceil(box.x + box.w)), y1 = Math.min(srcH, Math.ceil(box.y + box.h));
  const n = srcW * srcH;
  const lum = new Float32Array(n), sat = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sat[i] = mx ? (mx - mn) / mx : 0;
  }
  const blurLum = blurFloat(lum, srcW, srcH, 9);
  const blurSat = blurFloat(sat, srcW, srcH, 9);
  const out = new Uint8Array(n);
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = y * srcW + x;
    if (Math.abs(lum[i] - blurLum[i]) > 28 || Math.abs(sat[i] - blurSat[i]) > 0.30) out[i] = 1;
  }
  dilateMask(out, srcW, srcH, 3);
  return dropSpecks(out, srcW, srcH, 12);
}
async function maskJob(id, p) {
  const srcW = p.width, srcH = p.height;
  const rgba = new Uint8ClampedArray(p.image);
  const mode = p.mode || 'auto';
  // SAM2 is ~289MB of weights: on a phone it can kill the tab while it
  // loads. Confirmed Nov 28 on a 894x1280 image — FastSAM matched
  // nothing for the "@ba.annan" box, Auto fell through to SAM2, ~70s
  // load on WASM, tab died on iOS. app.js passes allowSam2=false on
  // coarse-pointer (touch) devices, so Auto falls back to the stroke
  // mask there instead. An explicit "SAM2 only" mask mode still loads
  // it: that is the user's choice.
  const allowSam2 = mode === 'sam' || p.allowSam2 !== false;
  const boxes = (p.boxes || []).filter(b => b.active !== false);
  const mask = new Uint8Array(srcW * srcH);
  // FastSAM is the mask source in Auto mode: one segment-everything run
  // per image, instances matched per box. SAM2 is only loaded lazily, for
  // boxes FastSAM matched nothing on (or if FastSAM itself failed).
  let fs = null;
  if (mode === 'auto' && boxes.length) {
    try {
      fs = await fastSamInstances(id, rgba, srcW, srcH);
    } catch (e) {
      modelStatus(id, 'fastsam', 'failed', e.message);
      log(id, 'FastSAM failed, falling back to SAM2 + stroke: ' + e.message);
      fs = null;
    }
  }
  let samReady = false, samTried = false;
  // Luminance + radius-25 blur, once per image, for the FastSAM opacity
  // test (watermark = blend toward background, opaque text = not).
  let lumBlur = null;
  if (fs) {
    const n = srcW * srcH;
    const lum = new Float32Array(n);
    for (let i = 0; i < n; i++) lum[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    lumBlur = { lum, blur: blurFloat(lum, srcW, srcH, 25) };
  }
  async function ensureSam() {
    if (samTried) return samReady;
    samTried = true;
    try {
      await loadSam2(id);
      progress(id, 'Encoding image with SAM2', 0, 0);
      await samEncode(rgba, srcW, srcH);
      samReady = true;
    } catch (e) {
      modelStatus(id, 'sam2', 'failed', e.message);
      log(id, 'SAM2 failed, falling back to edge refinement: ' + e.message);
    }
    return samReady;
  }
  for (let bi = 0; bi < boxes.length; bi++) {
    checkCancel();
    const box = boxes[bi];
    progress(id, 'Masking box ' + (bi + 1) + '/' + boxes.length, bi, boxes.length);
    let m = null, fromFastSam = false;
    if (fs) {
      const r = fastSamMaskForBox(fs, box, srcW, srcH, lumBlur);
      if (r.count > 0) {
        m = r.mask; fromFastSam = true;
        log(id, 'FastSAM mask for box (' + Math.round(box.x) + ',' + Math.round(box.y) + '): ' + r.count + ' px (' + r.instances + ' instances' + (r.droppedOpaque ? ', ' + r.droppedOpaque + ' dropped as opaque' : '') + ')');
      }
    }
    if (!m && mode !== 'edge') {
      if (!allowSam2) {
        log(id, 'SAM2 fallback skipped on this device (too heavy for mobile memory); using edge refinement only.');
      } else if (await ensureSam()) {
        try { m = await samSegmentBox(box, srcW, srcH); } catch (e) { log(id, 'SAM2 box failed: ' + e.message); }
        if (m) log(id, 'SAM2 mask for box (' + Math.round(box.x) + ',' + Math.round(box.y) + '): ' + maskPixelCount(m) + ' px');
      }
    }
    if (!m) {
      m = edgeRefineMask(rgba, srcW, srcH, box);
      log(id, 'Stroke mask for box (' + Math.round(box.x) + ',' + Math.round(box.y) + '): ' + maskPixelCount(m) + ' px (high-pass, not OCR)');
    } else if (mode === 'auto' && !fromFastSam) {
      // Union is correct once the stroke mask is a real stroke mask: for
      // text SAM2 finds almost nothing and the strokes are the mask; for a
      // solid logo SAM2 is the mask and the strokes are its border. The old
      // median-background edge mask made the union 99% solid fill.
      // NOT applied to FastSAM masks: the model mask is already the mask,
      // unioning the stroke heuristic back in would re-add the edge bands.
      const e = edgeRefineMask(rgba, srcW, srcH, box);
      log(id, 'SAM2 ' + maskPixelCount(m) + ' px + stroke mask ' + maskPixelCount(e) + ' px for box (' + Math.round(box.x) + ',' + Math.round(box.y) + ')');
      for (let i = 0; i < m.length; i++) if (e[i]) m[i] = 1;
    }
    for (let i = 0; i < mask.length; i++) if (m[i]) mask[i] = 1;
  }
  progress(id, 'Dilating mask', 0, 0);
  dilateMask(mask, srcW, srcH, 3);
  const count = maskPixelCount(mask);
  log(id, 'Total mask: ' + count + ' px (' + (100 * count / mask.length).toFixed(1) + '% of image)');
  return { mask: mask.buffer, width: srcW, height: srcH, count };
}

// ---------- Moebius ----------
let moeEnc = null, moeDec = null, moeUnet = null;
async function loadMoebius(id) {
  if (moeEnc && moeDec && moeUnet) return;
  // Free GPU memory first: YOLO26 + SAM2 sessions stay resident otherwise,
  // and the 907 MB Moebius UNet then has to share the WebGPU device with
  // ~300 MB of detection models plus their tensors. Simon's demo loads
  // ONLY Moebius. Release the detection sessions (their work is done — the
  // mask is already built) before creating the Moebius sessions.
  try { if (yoloSession && yoloSession.release) yoloSession.release(); } catch (e) { /* ignore */ }
  yoloSession = null;
  try { if (samEnc && samEnc.release) samEnc.release(); } catch (e) { /* ignore */ }
  try { if (samDec && samDec.release) samDec.release(); } catch (e) { /* ignore */ }
  samEnc = samDec = null; samEmbeddings = null;
  try { if (fastsamSession && fastsamSession.release) fastsamSession.release(); } catch (e) { /* ignore */ }
  fastsamSession = null;
  log(id, 'Released YOLO26/SAM2/FastSAM sessions to free the GPU for Moebius.');
  ensureOrt();
  modelStatus(id, 'moebius', 'loading', '');
  const ep = providers();
  const opts = { executionProviders: ep, graphOptimizationLevel: 'all' };
  const get = async (file, label, idx) => {
    const bytes = await loadModelBytes(MOEBIUS_BASE + '/' + file, (loaded, total, fromCache) =>
      progress(id, (fromCache ? label + ' (cached, ' + idx + '/3)' : 'Downloading ' + label + ' (' + idx + '/3)'), loaded, total,
        (fromCache ? label + ' (cached, ' + idx + '/3)' : 'Downloading ' + label + ' (' + idx + '/3)') + ' — ' + (loaded / 1e6).toFixed(1) + '/' + (total / 1e6).toFixed(1) + ' MB'));
    return bytes;
  };
  moeEnc = await createSession(await get('vae_encoder.onnx', 'VAE encoder', 1), opts, 'Moebius VAE encoder', id);
  moeDec = await createSession(await get('vae_decoder.onnx', 'VAE decoder', 2), opts, 'Moebius VAE decoder', id);
  moeUnet = await createSession(await get('unet.onnx', 'UNet', 3), opts, 'Moebius UNet', id);
  modelStatus(id, 'moebius', 'ready', 'WebGPU/' + ep[0] + ', ~1.27 GB cached');
}
function rgbaToCHW(rgba512) {
  const out = new Float32Array(3 * IMG * IMG);
  const plane = IMG * IMG;
  for (let p = 0; p < plane; p++) {
    out[p] = (rgba512[p * 4] / 255) * 2 - 1;
    out[plane + p] = (rgba512[p * 4 + 1] / 255) * 2 - 1;
    out[2 * plane + p] = (rgba512[p * 4 + 2] / 255) * 2 - 1;
  }
  return out;
}
function chwToRGBA(chw) {
  const plane = IMG * IMG;
  const out = new Uint8ClampedArray(IMG * IMG * 4);
  for (let p = 0; p < plane; p++) {
    for (let c = 0; c < 3; c++) {
      let v = (chw[c * plane + p] + 1) / 2;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      out[p * 4 + c] = Math.round(v * 255);
    }
    out[p * 4 + 3] = 255;
  }
  return out;
}
async function moeEncode(chw) {
  const t = new ort.Tensor('float32', chw, [1, 3, IMG, IMG]);
  const out = await moeEnc.run({ image: t });
  const m = out.moments.data;
  const r = new Float32Array(4 * LAT * LAT);
  for (let i = 0; i < r.length; i++) r[i] = m[i] * SCALING_FACTOR;
  return r;
}
async function moeDecode(latent) {
  const scaled = new Float32Array(latent.length);
  for (let i = 0; i < latent.length; i++) scaled[i] = latent[i] / SCALING_FACTOR;
  const t = new ort.Tensor('float32', scaled, [1, 4, LAT, LAT]);
  const out = await moeDec.run({ latent: t });
  return chwToRGBA(out.image.data);
}
async function moeUnetCFG(latents, mask64, maskedLat, t, guidance) {
  const plane = LAT * LAT;
  const nine = new Float32Array(9 * plane);
  nine.set(latents.subarray(0, 4 * plane), 0);
  nine.set(mask64, 4 * plane);
  nine.set(maskedLat.subarray(0, 4 * plane), 5 * plane);
  const nine2 = new Float32Array(2 * 9 * plane);
  nine2.set(nine, 0); nine2.set(nine, 9 * plane);
  const ids = new BigInt64Array(2 * HALF_IDS);
  for (let i = 0; i < HALF_IDS; i++) { ids[i] = BigInt(HALF_IDS + i); ids[HALF_IDS + i] = BigInt(i); }
  const ts = new BigInt64Array([BigInt(t), BigInt(t)]);
  const out = await moeUnet.run({
    latent: new ort.Tensor('float32', nine2, [2, 9, LAT, LAT]),
    timesteps: new ort.Tensor('int64', ts, [2]),
    input_ids: new ort.Tensor('int64', ids, [2, HALF_IDS]),
  });
  const noise = out.noise.data;
  const n = 4 * plane, cfg = new Float32Array(n);
  for (let i = 0; i < n; i++) cfg[i] = noise[i] + guidance * (noise[n + i] - noise[i]);
  return cfg;
}
async function moebiusRun(id, rgba512, maskBin, opts) {
  // 2026-11-28: the seed used to default to 42 in app.js, so every run
  // produced identical noise. A null seed now gets a fresh random one
  // here too, so no caller can silently reuse a fixed seed.
  const steps = opts.steps || 20, guidance = opts.guidance == null ? 2.5 : opts.guidance, seed = opts.seed == null ? crypto.getRandomValues(new Uint32Array(1))[0] : opts.seed;
  log(id, 'Moebius seed: ' + seed + ', ' + steps + ' steps, CFG ' + guidance);
  const ddim = makeDDIM(steps);
  progress(id, 'Encoding image', 0, 0);
  const imgCHW = rgbaToCHW(rgba512);
  const maskedCHW = new Float32Array(imgCHW.length);
  const plane = IMG * IMG;
  for (let c = 0; c < 3; c++) for (let p = 0; p < plane; p++) maskedCHW[c * plane + p] = imgCHW[c * plane + p] * (1 - maskBin[p]);
  const mask64 = maskToLatent(maskBin);
  const maskedLat = await moeEncode(maskedCHW);
  // BUG FIX 2026-11-27: `plane` here is IMG*IMG (262144, the image plane),
  // NOT the latent plane. The old code did randn(4 * plane) = 1,048,576
  // latents instead of 4*64*64 = 16,384. The UNet only ever read the first
  // 16,384, so denoising *looked* fine for 13 steps, then moeDecode built
  // a [1,4,64,64] tensor (size 16384) from the 1,048,576-long array and
  // ORT threw exactly "Tensor's size(16384) does not match data
  // length(1048576)." — the live failure in test 4. Simon's run() uses
  // plane = LAT*LAT here; use the latent plane explicitly.
  const latPlane = LAT * LAT;
  let latents = randn(4 * latPlane, seed);
  const off = randn(4, seed ^ 0x9e3779b9);
  for (let c = 0; c < 4; c++) for (let p = 0; p < latPlane; p++) latents[c * latPlane + p] += NOISE_OFFSET * off[c];
  const tl = ddim.timesteps;
  for (let i = 0; i < tl.length; i++) {
    checkCancel();
    const t = tl[i], prevT = i + 1 < tl.length ? tl[i + 1] : -1;
    progress(id, 'Denoising', i + 1, tl.length, 'Denoising step ' + (i + 1) + '/' + tl.length);
    const eps = await moeUnetCFG(latents, mask64, maskedLat, t, guidance);
    latents = ddimStep(eps, latents, t, prevT, ddim);
  }
  progress(id, 'Decoding', 0, 0);
  const result = await moeDecode(latents);
  // Feathered paste-back: result*blur(mask) + (1-blur(mask))*original, blur radius 3.
  const maskF = new Float32Array(plane);
  for (let p = 0; p < plane; p++) maskF[p] = maskBin[p];
  const blurred = blurFloat(maskF, IMG, IMG, 3);
  const out = new Uint8ClampedArray(plane * 4);
  for (let p = 0; p < plane; p++) {
    const m = blurred[p];
    for (let c = 0; c < 3; c++) out[p * 4 + c] = Math.round(result[p * 4 + c] * m + rgba512[p * 4 + c] * (1 - m));
    out[p * 4 + 3] = 255;
  }
  return out;
}

// ---------- Big-LaMa ----------
let lamaSession = null;
async function loadLama(id) {
  if (lamaSession) return;
  ensureOrt();
  modelStatus(id, 'lama', 'loading', '');
  const bytes = await loadModelBytes(LAMA_URL, (l, t) =>
    progress(id, 'Downloading LaMa', l, t, 'Downloading LaMa (' + (l / 1e6).toFixed(1) + '/' + (t / 1e6).toFixed(1) + ' MB)'));
  lamaSession = await createSession(bytes, {
    executionProviders: providers(),
    extra: { session: { disable_quant_qdq: '1' } },
  }, 'Big-LaMa', id);
  modelStatus(id, 'lama', 'ready', '37 MB quantized, Apache-2.0 · ' + providers()[0]);
}
async function lamaRun(rgba512, maskBin) {
  const plane = IMG * IMG;
  const img = new Float32Array(3 * plane);
  for (let p = 0; p < plane; p++) {
    img[p] = rgba512[p * 4] / 255; img[plane + p] = rgba512[p * 4 + 1] / 255; img[2 * plane + p] = rgba512[p * 4 + 2] / 255;
  }
  const mask = new Float32Array(plane);
  for (let p = 0; p < plane; p++) mask[p] = maskBin[p];
  const out = await lamaSession.run({
    image: new ort.Tensor('float32', img, [1, 3, IMG, IMG]),
    mask: new ort.Tensor('float32', mask, [1, 1, IMG, IMG]),
  });
  const key = Object.keys(out)[0];
  const res = out[key].data;
  const result = new Uint8ClampedArray(plane * 4);
  for (let p = 0; p < plane; p++) {
    for (let c = 0; c < 3; c++) result[p * 4 + c] = mask[p] ? Math.max(0, Math.min(255, Math.round(res[c * plane + p]))) : rgba512[p * 4 + c];
    result[p * 4 + 3] = 255;
  }
  return result;
}

// ---------- Remove (crop 512 -> inpaint -> paste back, all in worker) ----------
async function removeJob(id, p) {
  const srcW = p.width, srcH = p.height;
  const rgba = new Uint8ClampedArray(p.image);
  const mask = new Uint8Array(p.mask);
  const engine = p.engine || 'lama';
  const bbox = maskBBox(mask, srcW, srcH);
  if (!bbox) throw new Error('Mask is empty — run Auto-detect or brush a mask first.');
  const pad = Math.max(32, Math.round(0.25 * Math.max(bbox.w, bbox.h)));
  let cx = Math.max(0, bbox.x - pad), cy = Math.max(0, bbox.y - pad);
  let cw = Math.min(srcW - cx, bbox.w + 2 * pad), ch = Math.min(srcH - cy, bbox.h + 2 * pad);
  const side = Math.max(cw, ch);
  if (cx + side > srcW) cx = Math.max(0, srcW - side);
  if (cy + side > srcH) cy = Math.max(0, srcH - side);
  cw = ch = Math.min(side, Math.min(srcW, srcH));
  const square = { x: cx, y: cy, w: cw, h: ch };
  log(id, 'Inpainting crop ' + square.w + '×' + square.h + ' at (' + square.x + ',' + square.y + '), engine=' + engine);
  // Crop image -> 512 (bilinear), mask -> 512 (nearest).
  const cropRGBA = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const si = ((cy + y) * srcW + (cx + x)) * 4, di = (y * cw + x) * 4;
    cropRGBA[di] = rgba[si]; cropRGBA[di + 1] = rgba[si + 1]; cropRGBA[di + 2] = rgba[si + 2]; cropRGBA[di + 3] = 255;
  }
  const img512 = resizeRGBA(cropRGBA, cw, ch, IMG, IMG);
  const cropMask = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) cropMask[y * cw + x] = mask[(cy + y) * srcW + (cx + x)];
  const mask512 = resizeMaskNearest(cropMask, cw, ch, IMG, IMG);
  const maskBin = new Float32Array(IMG * IMG);
  for (let p = 0; p < maskBin.length; p++) maskBin[p] = mask512[p];
  // Run-level WebGPU fallback (2026-11-27 re-test): both engines failed
  // AFTER their sessions were created, during session.run() — LaMa with a
  // readable "[WebGPU] Kernel Add … Can't perform binary op" error after
  // ~27s, Moebius with a bare numeric throw that changes every run
  // (1844276208, then 1876515704, then 2806145384 — not a stable error
  // code, looks like a thrown pointer/address). createSession's fallback
  // only covers session *creation*, so it never fired. On a WebGPU run
  // failure, drop the inpainting sessions, force WASM for all later
  // sessions, and retry the whole inpaint once. WASM is single-threaded
  // here (no COOP/COEP on Pages), so Moebius on WASM will be slow — but
  // slow beats a bare-number failure.
  const runEngine = async () => {
    if (engine === 'moebius') {
      await loadMoebius(id);
      return moebiusRun(id, img512, maskBin, { steps: p.steps, guidance: p.guidance, seed: p.seed });
    }
    await loadLama(id);
    progress(id, 'LaMa inpainting', 0, 0);
    return lamaRun(img512, maskBin);
  };
  let tile512;
  try {
    tile512 = await runEngine();
  } catch (e) {
    if (forceWasm) throw new Error(engine + ' failed on WASM too: ' + describeError(e).split('\n')[0]);
    log(id, engine + ' failed on WebGPU (' + describeError(e).split('\n')[0] + '). Retrying the whole inpaint on WASM — this will be slower.');
    forceWasm = true;
    moeEnc = moeDec = moeUnet = null; lamaSession = null;
    tile512 = await runEngine();
  }
  checkCancel();
  // Tile back to crop size, feathered mask at crop resolution, blend only masked pixels.
  const tileCrop = resizeRGBA(tile512, IMG, IMG, cw, ch);
  const maskF = new Float32Array(cw * ch);
  for (let p = 0; p < maskF.length; p++) maskF[p] = cropMask[p];
  const blurred = blurFloat(maskF, cw, ch, 3);
  const out = new Uint8ClampedArray(rgba);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const m = blurred[y * cw + x];
    if (!m) continue;
    const si = (y * cw + x) * 4, di = ((cy + y) * srcW + (cx + x)) * 4;
    for (let c = 0; c < 3; c++) out[di + c] = Math.round(tileCrop[si + c] * m + out[di + c] * (1 - m));
    out[di + 3] = 255;
  }
  return { image: out.buffer, width: srcW, height: srcH, engine };
}

// ---------- dispatcher ----------
self.onmessage = async (e) => {
  const msg = e.data || {};
  const id = msg.id;
  const type = msg.type;
  if (type === 'cancel') { cancelled = true; return; }
  if (type === 'ping') {
    // BUG FIX 2026-11-27: ping used to call ensureOrt(), which synchronously
    // importScripts()s onnxruntime-web from the CDN. If that download was
    // slow / blocked (e.g. Tracking Prevention on the jsDelivr script), the
    // ping never resolved and the header badge stayed "Checking WebGPU…"
    // forever on page load. Ping is now instant and ort-free: it only checks
    // navigator.gpu. Ort loads lazily on the first real job, inside runJob's
    // progress overlay where a slow load is visible and cancellable.
    try {
      const gpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
      post({ id, type: 'result', webgpu: gpu, isolated: false, backend: gpu ? 'webgpu' : 'wasm', version: WORKER_VERSION });
    } catch (err) {
      post({ id, type: 'error', message: err.message });
    }
    return;
  }
  cancelled = false;
  currentJobId = id;
  try {
    let result, transfer = [];
    if (type === 'detect') {
      result = await detectJob(id, msg.payload);
    } else if (type === 'mask') {
      result = await maskJob(id, msg.payload);
      transfer = [result.mask];
    } else if (type === 'remove') {
      result = await removeJob(id, msg.payload);
      transfer = [result.image];
    } else if (type === 'dilate') {
      const m = new Uint8Array(msg.payload.mask);
      dilateMask(m, msg.payload.width, msg.payload.height, msg.payload.radius || 2);
      result = { mask: m.buffer, width: msg.payload.width, height: msg.payload.height, count: maskPixelCount(m) };
      transfer = [result.mask];
    } else {
      throw new Error('Unknown worker message type: ' + type);
    }
    post(Object.assign({ id, type: 'result' }, result), transfer);
  } catch (err) {
    const isCancel = err && err.message === '__cancelled__';
    // Use describeError: a bare numeric throw (e.g. 1844276208) would
    // otherwise reach the UI as just that number, with no explanation.
    post({ id, type: 'error', message: isCancel ? 'Cancelled.' : describeError(err).split('\n')[0], cancelled: isCancel });
    log(id, 'Job failed: ' + describeError(err));
  } finally {
    currentJobId = null;
  }
};
