// Watermark Remover — Painter Bench (inpainting-model bench, Phase 4).
// Standalone: lives under watermark-remover/arena/ as paint.html + paint.js,
// NOT part of the main tool's UI. Scores INPAINTERS (painters), not maskers.
// The masking arena (arena.js) scores masks; this page scores what the
// painter does with a mask.
//
// Design (the point of the page):
//  - ONE fixed mask per image, same for every painter — painter quality is
//    isolated from masker quality. Sample kinds use the exact GT watermark
//    glyph mask (buildSampleGT) dilated 3 (the tool's final dilate).
//    Comic kinds use the stroke-proxy mask inside the picked YOLO watermark
//    box (buildComicGT). The mask is NOT the tool's live FastSAM mask.
//  - Same crop -> inpaint -> paste-back pipeline as the main tool's
//    worker.js removeJob (pad = max(32, 0.25*max(bbox)), square crop,
//    image -> 512 bilinear, mask -> 512 nearest, tile back, feathered
//    paste-back with blur radius 3, blend only masked pixels). Only the
//    painter model is swapped.
//  - Metrics: masked-region PSNR + L1 vs the CLEAN reference (sample kinds
//    only — the clean scene is rendered in-app without the watermark, so
//    ground truth exists), full-image PSNR, and YOLO26 re-detection on the
//    RESULT for every image (residual check: if YOLO still finds a watermark
//    box, the painter left a detectable watermark). The sample is the
//    critical test — that is where the "RK" ghost reproduces.
//  - Timing / load ms / peak heap / provider per painter, WebGPU first
//    with the same run-level WASM retry as the main tool.
//
// Registry (2026-11-30, all URLs verified HTTP 200):
//  P0 Big-LaMa int4/int8 (shipped baseline, 37 MB, dual input image+mask,
//     session option disable_quant_qdq=1, output 0..255).
//  P1 LaMa big-lama full-fp16 compute, g-ronimo (106.6 MB, single 4ch input
//     [1,4,512,512], fixed 512, FFTs replaced by matmuls — no DFT op, the
//     safe WebGPU pick). TOP PICK.
//  P2 LaMa big-lama weight-only fp16, g-ronimo (110.5 MB, single 4ch input,
//     dynamic H/W multiples of 32 — fed 512 here; still uses DFT ops, so
//     likely CPU fallback on WebGPU under ORT 1.27.0).
//  P3 LaMa manga fp16, Liiesl (108.8 MB, single 4ch input, fixed 512;
//     manga-trained — contrast test, could be better on the comic).
//  P4 LaMa-Dilated, Qualcomm AI Hub via pxGeniusAI (182.8 MB — 2.8 MB OVER
//     the 180 MB band; input tensor names UNVERIFIED, no published quality
//     numbers; the only non-FFC LaMa here).
// Over band (not in the registry): fp32 big-lama variants 207–209 MB.
// Rejected (no usable ONNX): MAT, ZITS, FcF, CoModGAN, PUT, HiFill,
// WaveFill, EdgeConnect, diffusion (Moebius, PixelHacker, SD/SDXL).
// Video: ProPainter-ONNX fp16 ~128.6 MB is the only video-inpainting
// browser ONNX (non-commercial licence); E2FGVI-HQ .pth 164.5 MB is
// export-only. Neither is benched here — this page is single-image.
//
// Live-browser only: needs onnxruntime-web + WebGPU/WASM. No results
// exist until this page is run in a real browser — see arena-README.md.
//
// ORT pin: 1.27.0, same as the main tool (worker.js).
'use strict';

/* global ort */

const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';
const ORT_SCRIPT_OK = (typeof ort !== 'undefined');
const YOLO_URL = 'https://huggingface.co/ayan4m1/Watermark-Detection-YOLO26-ONNX/resolve/main/onnx/model.onnx';
const CACHE_NAME = 'watermark-paint-v1';
const IMG = 512;

// ---------------------------------------------------------------- painter registry
const PAINTERS = [
  {
    id: 'lama-int4-int8', rank: 0, baseline: true, kind: 'dual',
    label: 'Big-LaMa int4/int8 (shipped baseline)', license: 'Apache-2.0',
    size_mb_total: 37.0, input_size: [512, 512],
    files: [
      { role: 'single', url: 'https://huggingface.co/othytenk/lama-int4-int8/resolve/main/lama_int4_int8_r4.onnx', size_mb: 37.0, note: 'Same file the main tool loads. Session option disable_quant_qdq=1 (worker.js loadLama). Output 0..255, first output key.' },
    ],
    io: 'dual input: image [1,3,512,512] 0..1 + mask [1,1,512,512] 0/1 -> output [1,3,512,512] 0..255',
    sessionOptions: { disable_quant_qdq: '1' },
    note: 'Baseline. Same weights as P1/P2, quantized int4/int8. othytenk card PSNR 31.4/24.2 dB (two unnamed cases) vs int8-only 36.8/31.2 dB — quantization is measurably lossy, which is the ghost hypothesis.',
  },
  {
    id: 'lama-512-fp16', rank: 1, kind: '4ch',
    label: 'LaMa big-lama full-fp16 compute (g-ronimo)', license: 'Apache-2.0',
    size_mb_total: 106.6, input_size: [512, 512],
    files: [
      { role: 'single', url: 'https://huggingface.co/g-ronimo/lama/resolve/main/lama_512_fp16.onnx', size_mb: 106.6, note: 'Verified HTTP 200, 106,559,381 B, 2026-11-30. Single input input [1,4,512,512] (ch 0-2 = masked RGB 0..1 zeroed, ch 3 = mask 0/1) -> output [1,3,512,512] 0..1. Fixed 512. FFTs replaced by matmuls (no DFT op).' },
    ],
    io: 'single 4ch input: input [1,4,512,512] -> output [1,3,512,512] 0..1',
    note: 'TOP PICK. Same weights as the shipped model at ~full precision; zero pixels >50/255 vs fp32 (per card); ~5x faster on WebGPU than fp32. Directly tests whether quantization causes the RK ghost. Fixed 512 matches the tool tile size.',
  },
  {
    id: 'lama-fp16', rank: 2, kind: '4ch',
    label: 'LaMa big-lama weight-only fp16 (g-ronimo)', license: 'Apache-2.0',
    size_mb_total: 110.5, input_size: [512, 512],
    files: [
      { role: 'single', url: 'https://huggingface.co/g-ronimo/lama/resolve/main/lama_fp16.onnx', size_mb: 110.5, note: 'Verified HTTP 200, 110,513,159 B, 2026-11-30. Single input input [1,4,H,W], H/W multiples of 32 (fed 512 here) -> output [1,3,H,W] 0..1. Max pixel diff 3-11/255 vs fp32 (per card).' },
    ],
    io: 'single 4ch input: input [1,4,H,W] -> output [1,3,H,W] 0..1',
    note: 'Bench second. Same weights, dynamic size — fits the crop pipeline better than fixed-512. Caveat: still uses DFT ops -> likely CPU fallback on WebGPU under ORT 1.27.0; may need WASM or an ORT bump.',
  },
  {
    id: 'lama-manga-fp16', rank: 3, kind: '4ch',
    label: 'LaMa manga fp16 (Liiesl)', license: 'Apache-2.0',
    size_mb_total: 108.8, input_size: [512, 512],
    files: [
      { role: 'single', url: 'https://huggingface.co/Liiesl/lama-manga-onnx-quant/resolve/main/lama-manga_fp16.onnx', size_mb: 108.8, note: 'Verified HTTP 200, 108,818,588 B, 2026-11-30. Single input input [1,4,512,512] -> output [1,3,512,512] 0..1. Fixed 512. Max 3-11/255 vs its fp32 source (mayocream lama-manga, 207.5 MB).' },
    ],
    io: 'single 4ch input: input [1,4,512,512] -> output [1,3,512,512] 0..1',
    note: 'Bench as contrast. Different training distribution (manga/comics) — could be better on the comic test image, worse on photos. Tests whether training data matters more than precision for the ghost.',
  },
  {
    id: 'lama-dilated', rank: 4, kind: 'dual-unverified',
    label: 'LaMa-Dilated (Qualcomm AI Hub)', license: 'BSD-3-Clause',
    size_mb_total: 182.8, input_size: [512, 512],
    files: [
      { role: 'single', url: 'https://huggingface.co/pxGeniusAI/lama-dilated/resolve/main/lama_dilated.onnx', size_mb: 182.8, note: 'Verified HTTP 200, 182,789,617 B, 2026-11-30. Card says 512x512 RGB + 512x512 binary mask in, 512x512 out; input tensor names UNVERIFIED (likely dual image+mask, Qualcomm export — verify graph at bench time). Fixed 512. Card claims "~174 MB" — wrong; actual is 182.8 MB.' },
    ],
    io: 'UNVERIFIED — card claims dual image+mask in, single image out; verify live graph I/O at bench time',
    note: 'Borderline-over (2.8 MB over the 180 MB band). The only non-FFC LaMa here (dilated convs instead of Fourier units) — a genuinely different painter, not just a requant. No published quality numbers. Bench only if the band is soft.',
  },
];

// ---------------------------------------------------------------- state
const $ = (id) => document.getElementById(id);
const state = {
  images: [],          // {id, name, kind, w, h, rgba, yoloBoxes, yoloMs, gt, lumBlur}
  results: [],         // one row per model x image x opacity-setting
  ioLog: {},           // model id -> {inputs, outputs, notes[]} from live graph inspection
  running: false,
  customModel: null,   // {manifest, sessions, ...} once loaded
  providerUsed: null,
};
let logLines = [];
function log(msg) {
  const t = new Date().toLocaleTimeString();
  logLines.push('[' + t + '] ' + msg);
  if (logLines.length > 600) logLines = logLines.slice(-600);
  const el = $('log'); if (el) { el.textContent = logLines.join('\n'); el.scrollTop = el.scrollHeight; }
  console.log('[arena]', msg);
}
function setStatus(msg) { const el = $('status'); if (el) el.textContent = msg; log(msg); }
function heapMB() {
  if (typeof performance !== 'undefined' && performance.memory && performance.memory.usedJSHeapSize) {
    return +(performance.memory.usedJSHeapSize / 1048576).toFixed(1);
  }
  return null; // Chrome-only; Firefox/Safari return null — record as such, do not invent.
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function boxIoU(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  return inter / Math.max(1e-6, a.w * a.h + b.w * b.h - inter);
}
function maskPixelCount(m) { let n = 0; for (let i = 0; i < m.length; i++) n += m[i]; return n; }
function describeError(err) {
  if (err instanceof Error) return err.message;
  if (typeof err === 'number') return 'ONNX/WebGPU error code ' + err + ' (0x' + err.toString(16) + ')';
  return String(err);
}

// ---------------------------------------------------------------- ORT setup
function ensureOrt() {
  if (!ORT_SCRIPT_OK) throw new Error('onnxruntime-web failed to load from the CDN (ort is undefined). Check network / CDN.');
  ort.env.wasm.wasmPaths = ORT_CDN;
  ort.env.wasm.numThreads = 1; // not cross-origin isolated: no SharedArrayBuffer
}
function providers() {
  const webgpu = (typeof navigator !== 'undefined' && 'gpu' in navigator);
  return webgpu ? ['webgpu', 'wasm'] : ['wasm'];
}
// WebGPU first, WASM on failure — same pattern as worker.js createSession:
// passing ['webgpu','wasm'] does NOT reliably fall back when WebGPU session
// creation itself throws, so try explicitly in order.
async function createSession(bytes, label) {
  const eps = providers();
  if (eps.includes('webgpu')) {
    try {
      const s = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
      state.providerUsed = 'webgpu';
      return { session: s, provider: 'webgpu' };
    } catch (e) {
      log(label + ': WebGPU session failed (' + describeError(e).split('\n')[0] + '), falling back to WASM.');
    }
  }
  try {
    const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    state.providerUsed = 'wasm';
    return { session: s, provider: 'wasm' };
  } catch (e2) {
    throw new Error(label + ' failed on WebGPU and on WASM: ' + describeError(e2).split('\n')[0]);
  }
}
async function loadModelBytes(url, label) {
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch (e) { cache = null; }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) { log(label + ': cache hit'); return new Uint8Array(await hit.arrayBuffer()); }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error('fetch ' + url + ' -> HTTP ' + resp.status);
  const bytes = new Uint8Array(await resp.arrayBuffer());
  if (cache) {
    try { await cache.put(url, new Response(bytes.buffer, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(bytes.length) } })); } catch (e) { /* non-fatal */ }
  }
  return bytes;
}
// Base64 text parts (for models whose binary cannot go through the
// UTF-8-only push tool): each part is the base64 of one byte-range half,
// so each decodes standalone; concatenated they are the original bytes.
function b64ToBytes(b64) {
  const bin = atob(b64.replace(/\s/g, ''));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
async function loadModelParts(parts, label) {
  const chunks = [];
  let total = 0;
  for (let i = 0; i < parts.length; i++) {
    const resp = await fetch(parts[i]);
    if (!resp.ok) throw new Error('fetch ' + parts[i] + ' -> HTTP ' + resp.status);
    const bytes = b64ToBytes(await resp.text());
    chunks.push(bytes);
    total += bytes.length;
    log(label + ': part ' + (i + 1) + '/' + parts.length + ' decoded ' + bytes.length + ' bytes');
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}
// One registry file entry: either a plain {url} or split-base64 {parts,
// encoding: 'base64'}. The sha256 in the registry is of the reassembled
// bytes (for parts) or the file itself (for url).
async function loadModelFile(file, label) {
  if (file.parts && file.encoding === 'base64') return loadModelParts(file.parts, label);
  return loadModelBytes(file.url, label);
}
// Inspect a live session's graph I/O. ORT Web exposes names only (no dims),
// so names are what we can verify at load; shapes are verified from the
// output tensors at run time and logged there. Returns {inputs, outputs}.
function inspectSession(session, label) {
  const info = { inputs: session.inputNames ? session.inputNames.slice() : [], outputs: session.outputNames ? session.outputNames.slice() : [] };
  log(label + ' graph I/O — inputs: [' + info.inputs.join(', ') + '] outputs: [' + info.outputs.join(', ') + ']');
  return info;
}

// ---------------------------------------------------------------- typed-array image helpers (ported from worker.js)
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
  }
  return dst;
}
function resizeMaskNearest(src, srcW, srcH, dstW, dstH) {
  const dst = new Uint8Array(dstW * dstH);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor(y * srcH / dstH));
    for (let x = 0; x < dstW; x++) dst[y * dstW + x] = src[sy * srcW + Math.min(srcW - 1, Math.floor(x * srcW / dstW))];
  }
  return dst;
}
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
  }
  return m;
}
function dropSpecks(mask, w, h, minArea) {
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || seen[start]) continue;
    let sp = 0;
    stack[sp++] = start; seen[start] = 1;
    const comp = [];
    while (sp > 0) {
      const p = stack[--sp];
      comp.push(p);
      const px = p % w, py = (p / w) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const qx = px + dx, qy = py + dy;
        if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
        const q = qy * w + qx;
        if (mask[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; }
      }
    }
    if (comp.length < minArea) for (const p of comp) mask[p] = 0;
  }
  return mask;
}
function cropRGBA(rgba, srcW, srcH, x, y, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let yy = 0; yy < h; yy++) {
    const si = ((y + yy) * srcW + x) * 4, di = yy * w * 4;
    out.set(rgba.subarray(si, si + w * 4), di);
  }
  return out;
}
// Luminance + radius-25 blur, once per image — the opacity test's input
// (same as worker.js maskJob).
function buildLumBlur(rgba, w, h) {
  const n = w * h;
  const lum = new Float32Array(n);
  for (let i = 0; i < n; i++) lum[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
  return { lum, blur: blurFloat(lum, w, h, 25) };
}
// Implied alpha of one pixel against its local background (worker.js
// fastSamMaskForBox). Returns -1 when the pixel carries no evidence.
function impliedAlpha(lumBlur, i) {
  const d = lumBlur.lum[i] - lumBlur.blur[i];
  if (Math.abs(d) < 25) return -1;
  const denom = d > 0 ? (255 - lumBlur.blur[i]) : lumBlur.blur[i];
  if (denom < 30) return -1;
  return Math.abs(d) / denom;
}

// ---------------------------------------------------------------- sample image + ground truth
// loadSample geometry, copied exactly from app.js loadSample() (1024x768):
// gradient bg, blue circle (220,560,r150), purple rect (520,380,320x260),
// title 'Sample' bold 64px at (90,180), caption 28px at (90,230),
// diagonal watermark rotated -0.5 about centre, alpha 0.45, white,
// 'SAMPLE WATERMARK' bold 72px at (0,0), '© sample — not a real photo'
// bold 40px at (0,70). `scale` replays the same drawing at any size
// (sample-4096x3072.png is a 4x render of the same scene).
function drawSampleScene(ctx, w, h, what) {
  const s = w / 1024;
  const g = ctx.createLinearGradient(0, 0, w, h);
  g.addColorStop(0, '#7db8e8'); g.addColorStop(0.6, '#e8d27d'); g.addColorStop(1, '#7de8a8');
  if (what === 'full' || what === 'background') {
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#2b4a6b'; ctx.beginPath(); ctx.arc(220 * s, 560 * s, 150 * s, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#6b2b4a'; ctx.fillRect(520 * s, 380 * s, 320 * s, 260 * s);
  }
  if (what === 'full' || what === 'mustnot') {
    ctx.fillStyle = '#fff'; ctx.font = 'bold ' + (64 * s) + 'px system-ui, sans-serif'; ctx.fillText('Sample', 90 * s, 180 * s);
    ctx.font = (28 * s) + 'px system-ui, sans-serif'; ctx.fillText('A locally generated test image.', 90 * s, 230 * s);
  }
  if (what === 'full' || what === 'watermark') {
    ctx.save();
    ctx.translate(w / 2, h / 2); ctx.rotate(-0.5);
    if (what === 'full') { ctx.globalAlpha = 0.45; }
    ctx.fillStyle = '#fff';
    ctx.font = 'bold ' + (72 * s) + 'px system-ui, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('SAMPLE WATERMARK', 0, 0);
    ctx.font = 'bold ' + (40 * s) + 'px system-ui, sans-serif';
    ctx.fillText('© sample — not a real photo', 0, 70 * s);
    ctx.restore();
  }
}
// Ground truth for a sample-kind image, from the exact drawing geometry:
//  - watermark GT = the watermark glyph pixels ONLY (watermark drawn at
//    alpha 1.0 on a black canvas, thresholded). Exact, not a band/box.
//  - must-not GT = the title + caption glyph pixels ONLY (same method).
// Limit (stated plainly): for sample-4096x3072.png this assumes the file is
// a 4x render of the same scene. If it is a resampled upscale instead, glyph
// edges differ by a pixel or two and coverage moves by ~1%. The diagonal
// band is NOT the GT — a mask covering the whole band but no glyphs would
// score ~0, and a mask covering the band's background would not be rewarded.
function buildSampleGT(w, h) {
  const wmCanvas = document.createElement('canvas'); wmCanvas.width = w; wmCanvas.height = h;
  const wmCtx = wmCanvas.getContext('2d');
  wmCtx.fillStyle = '#000'; wmCtx.fillRect(0, 0, w, h);
  drawSampleScene(wmCtx, w, h, 'watermark');
  const wmData = wmCtx.getImageData(0, 0, w, h).data;
  const wm = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) if (wmData[i * 4] > 0) wm[i] = 1;
  const mnCanvas = document.createElement('canvas'); mnCanvas.width = w; mnCanvas.height = h;
  const mnCtx = mnCanvas.getContext('2d');
  mnCtx.fillStyle = '#000'; mnCtx.fillRect(0, 0, w, h);
  drawSampleScene(mnCtx, w, h, 'mustnot');
  const mnData = mnCtx.getImageData(0, 0, w, h).data;
  const mn = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) if (mnData[i * 4] > 0) mn[i] = 1;
  return {
    kind: 'sample-glyphs',
    wm, mustnot: mn,
    wmPx: maskPixelCount(wm), mustnotPx: maskPixelCount(mn),
    note: 'Exact glyph pixels re-rendered from the loadSample geometry (watermark at alpha 1.0 on black; title/caption likewise). 4096 version assumes a 4x render of the same scene.',
  };
}
// Ground truth for a comic-kind image. There is no hand-marked pixel
// annotation for the comic, so the watermark GT is a PROXY, defined here:
//  - watermark GT = high-pass stroke pixels (the main tool's edgeRefine
//    rule: |lum - blur(r=9)| > 28 or |sat - blurSat| > 0.30, dilated 3px,
//    specks < 12px dropped) INSIDE the operator-selected YOLO watermark box.
//  - must-not GT = the operator-selected YOLO box for the "coins on blood?"
//    speech bubble (the confirmed ~0.82 false positive), as a rectangle.
// Limits, stated plainly: the stroke proxy counts ANY edge inside the
// watermark box (background linework included), so coverage is approximate
// and slightly generous to masks that over-cover the box; the must-not
// rectangle includes bubble background, so leakage counts mask pixels
// falling anywhere in the bubble rect, not only on its glyphs. Both
// selections are recorded in the exported JSON, so a run can be re-scored.
function buildComicGT(img, wmBox, mustnotBox) {
  const { rgba, w, h } = img;
  const n = w * h;
  const lum = new Float32Array(n), sat = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sat[i] = mx ? (mx - mn) / mx : 0;
  }
  const blurLum = blurFloat(lum, w, h, 9);
  const blurSat = blurFloat(sat, w, h, 9);
  const wm = new Uint8Array(n);
  const x0 = Math.max(0, Math.floor(wmBox.x)), y0 = Math.max(0, Math.floor(wmBox.y));
  const x1 = Math.min(w, Math.ceil(wmBox.x + wmBox.w)), y1 = Math.min(h, Math.ceil(wmBox.y + wmBox.h));
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = y * w + x;
    if (Math.abs(lum[i] - blurLum[i]) > 28 || Math.abs(sat[i] - blurSat[i]) > 0.30) wm[i] = 1;
  }
  dilateMask(wm, w, h, 3);
  dropSpecks(wm, w, h, 12);
  const mustnot = new Uint8Array(n);
  if (mustnotBox) {
    const mx0 = Math.max(0, Math.floor(mustnotBox.x)), my0 = Math.max(0, Math.floor(mustnotBox.y));
    const mx1 = Math.min(w, Math.ceil(mustnotBox.x + mustnotBox.w)), my1 = Math.min(h, Math.ceil(mustnotBox.y + mustnotBox.h));
    for (let y = my0; y < my1; y++) for (let x = mx0; x < mx1; x++) mustnot[y * w + x] = 1;
  }
  return {
    kind: 'comic-proxy',
    wm, mustnot,
    wmPx: maskPixelCount(wm), mustnotPx: maskPixelCount(mustnot),
    wmBox: { x: wmBox.x, y: wmBox.y, w: wmBox.w, h: wmBox.h, score: wmBox.score },
    mustnotBox: mustnotBox ? { x: mustnotBox.x, y: mustnotBox.y, w: mustnotBox.w, h: mustnotBox.h, score: mustnotBox.score } : null,
    note: 'Watermark GT is a high-pass stroke proxy inside the selected YOLO box (not hand-marked glyphs). Must-not GT is the selected speech-bubble YOLO box as a rectangle.',
  };
}

// ---------------------------------------------------------------- image slots
function guessKind(file, w, h) {
  if (w === 1024 && h === 768) return 'sample';
  if (w === 4096 && h === 3072) return 'sample-4096';
  if (w === 894 && h === 1280) return 'comic';
  if (w === 1788 && h === 2560) return 'comic-2x';
  return 'generic';
}
function addImage(name, rgba, w, h) {
  const kind = guessKind(name, w, h);
  const img = {
    id: 'img' + (state.images.length + 1), name, kind, w, h, rgba,
    yoloBoxes: null, yoloMs: null, gt: null, lumBlur: null,
    wmBoxIdx: 0, mustnotBoxIdx: -1, mustnotPicked: false,
  };
  state.images.push(img);
  renderImageList();
  log('Image added: ' + name + ' ' + w + 'x' + h + ' -> kind ' + kind);
  return img;
}
function loadImageFile(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, c.width, c.height).data;
      URL.revokeObjectURL(img.src);
      resolve(addImage(file.name, new Uint8ClampedArray(data), c.width, c.height));
    };
    img.onerror = () => reject(new Error('Could not read ' + file.name));
    img.src = URL.createObjectURL(file);
  });
}
function generateSample() {
  const w = 1024, h = 768;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  drawSampleScene(c.getContext('2d'), w, h, 'full');
  const data = c.getContext('2d').getImageData(0, 0, w, h).data;
  const img = addImage('sample.png (generated, loadSample geometry)', new Uint8ClampedArray(data), w, h);
  log('Sample generated exactly like the main tool loadSample (1024x768, diagonal watermark alpha 0.45, opaque title/caption).');
  return img;
}

// ---------------------------------------------------------------- YOLO26 (ported from worker.js — same model, same recipe)
// Fixed 640x640 input, output [1,300,6] (6th col = class id), centre/size
// vs corners decided per run by plausibility, hybrid whole-frame + 1280px
// tiles (256px overlap, grid capped 3x3), one global NMS at IoU 0.5.
let yoloSession = null;
async function loadYolo() {
  if (yoloSession) return yoloSession;
  ensureOrt();
  const bytes = await loadModelBytes(YOLO_URL, 'YOLO26');
  const { session } = await createSession(bytes, 'YOLO26');
  inspectSession(session, 'YOLO26');
  yoloSession = session;
  return session;
}
function yoloLetterbox(rgba, srcW, srcH) {
  const SIZE = 640;
  const scale = Math.min(SIZE / srcW, SIZE / srcH);
  const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
  const x = Math.floor((SIZE - w) / 2), y = Math.floor((SIZE - h) / 2);
  const small = resizeRGBA(rgba, srcW, srcH, w, h);
  const input = new Float32Array(3 * SIZE * SIZE);
  const plane = SIZE * SIZE;
  for (let p = 0; p < plane; p++) { input[p] = 114 / 255; input[plane + p] = 114 / 255; input[2 * plane + p] = 114 / 255; }
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const si = (yy * w + xx) * 4, di = (y + yy) * SIZE + (x + xx);
    input[di] = small[si] / 255; input[plane + di] = small[si + 1] / 255; input[2 * plane + di] = small[si + 2] / 255;
  }
  return { input, rect: { x, y, w, h, scale } };
}
async function yoloRunOnce(rgba, w, h, threshold) {
  const { input, rect } = yoloLetterbox(rgba, w, h);
  const out = await yoloSession.run({ images: new ort.Tensor('float32', input, [1, 3, 640, 640]) });
  const key = Object.keys(out)[0];
  const tensor = out[key];
  const d = tensor.dims, arr = tensor.data;
  let cols = 0; const rows = [];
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
    throw new Error('Unexpected YOLO output shape [' + d.join(',') + ']');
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
      } else { cx = toPx(r[0]); cy = toPx(r[1]); w2 = toPx(r[2]); h2 = toPx(r[3]); }
      if (w2 > 0 && h2 > 0 && w2 <= SIZE && h2 <= SIZE && cx >= -w2 / 2 && cx <= SIZE + w2 / 2 && cy >= -h2 / 2 && cy <= SIZE + h2 / 2) ok++;
    }
    return total ? ok / total : 0;
  };
  const fmt = plausible('corners') > plausible('centre') ? 'corners' : 'centre';
  const boxes = [];
  for (const row of rows) {
    let cx, cy, w2, h2;
    if (fmt === 'corners') {
      const x1 = toPx(row[0]), y1 = toPx(row[1]), x2 = toPx(row[2]), y2 = toPx(row[3]);
      cx = (x1 + x2) / 2; cy = (y1 + y2) / 2; w2 = x2 - x1; h2 = y2 - y1;
    } else { cx = toPx(row[0]); cy = toPx(row[1]); w2 = toPx(row[2]); h2 = toPx(row[3]); }
    let score = row[4];
    if (score < 0 || score > 1) score = sigmoid(row[4]);
    if (!(score >= threshold)) continue;
    const x = (cx - w2 / 2 - rect.x) / rect.scale;
    const y = (cy - h2 / 2 - rect.y) / rect.scale;
    boxes.push({ x: Math.max(0, x), y: Math.max(0, y), w: Math.min(w, w2 / rect.scale), h: Math.min(h, h2 / rect.scale), score });
  }
  return boxes;
}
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
// Runs YOLO26 once per image (whole frame + tiles, global NMS 0.5) and
// caches the boxes on the image object. Every candidate reuses them.
async function detectImage(img, threshold) {
  if (img.yoloBoxes) return img.yoloBoxes;
  await loadYolo();
  const t0 = performance.now();
  const srcW = img.w, srcH = img.h, rgba = img.rgba;
  const tiles = yoloTiles(srcW, srcH);
  const runs = [{ x: 0, y: 0, w: srcW, h: srcH }];
  if (tiles.length > 1) for (const t of tiles) runs.push(t);
  let boxes = [];
  for (let i = 0; i < runs.length; i++) {
    const t = runs[i];
    const runRGBA = (i === 0) ? rgba : cropRGBA(rgba, srcW, srcH, t.x, t.y, t.w, t.h);
    const found = await yoloRunOnce(runRGBA, t.w, t.h, threshold);
    for (const b of found) boxes.push({ x: b.x + t.x, y: b.y + t.y, w: b.w, h: b.h, score: b.score });
  }
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const b of boxes) {
    if (kept.some(k => boxIoU(b, k) > 0.5)) continue;
    kept.push(b);
  }
  img.yoloBoxes = kept;
  img.yoloMs = Math.round(performance.now() - t0);
  img.yoloRuns = runs.length;
  log(img.name + ': YOLO26 found ' + kept.length + ' box(es) in ' + img.yoloMs + ' ms (' + runs.length + ' run(s), threshold ' + threshold + ')');
  kept.forEach((b, i) => log('  box ' + (i + 1) + ': ' + Math.round(b.x) + ',' + Math.round(b.y) + ' ' + Math.round(b.w) + 'x' + Math.round(b.h) + ' score ' + b.score.toFixed(2)));
  return kept;
}

// ---------------------------------------------------------------- scoring
// coverage = |mask ∩ WM_GT| / |WM_GT|  (fraction of watermark pixels covered)
// leakage  = |mask ∩ MUSTNOT_GT| / |mask|  (% of mask pixels falling on
//            must-not-mask text — the definition in the research report)
// Both are null when the GT is missing (generic images) or the mask is empty.

// ---------------------------------------------------------------- painter bench
// (appended after the shared core extracted from arena.js — helpers, sample
// scene + GT, image slots, YOLO26. This section is painter-specific.)

function maskBBox(m, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!m[y * w + x]) continue;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return x1 < 0 ? null : { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}

// Clean reference for sample kinds: the scene WITHOUT the watermark
// (background shapes + title/caption), rendered in-app from the same
// geometry. This is the ground truth the painters are scored against.
function cleanReference(img) {
  const c = document.createElement('canvas'); c.width = img.w; c.height = img.h;
  const ctx = c.getContext('2d');
  drawSampleScene(ctx, img.w, img.h, 'background');
  drawSampleScene(ctx, img.w, img.h, 'mustnot');
  return new Uint8ClampedArray(ctx.getImageData(0, 0, img.w, img.h).data);
}

// One fixed mask per image, same for every painter — isolates painter
// quality from masker quality. Sample kinds: exact GT watermark glyph
// mask dilated 3 (the tool's final dilate). Comic kinds: stroke-proxy
// mask inside the picked YOLO watermark box (buildComicGT).
function paintMaskFor(img) {
  if (img.kind === 'sample' || img.kind === 'sample-4096') {
    const gt = buildSampleGT(img.w, img.h);
    const m = gt.wm.slice();
    dilateMask(m, img.w, img.h, 3);
    return { mask: m, px: maskPixelCount(m), kind: 'sample-gt-dilated3' };
  }
  const box = img.yoloBoxes && img.yoloBoxes[img.wmBoxIdx || 0];
  if (!box) throw new Error('No YOLO watermark box for ' + img.name + ' — run YOLO detect first.');
  const gt = buildComicGT(img, box, null);
  return { mask: gt.wm, px: gt.wmPx, kind: 'comic-proxy', box: { x: box.x, y: box.y, w: box.w, h: box.h, score: box.score } };
}

// Default watermark-box pick for comic kinds. Comic 1x: the only box.
// Comic-2x: the @ba.annan watermark is Box 2 @0.79 (the 1x watermark at
// 601,919 scales 2x to ~1202,1838); the bubble is Box 1 @0.83. The
// operator can override the pick in the image list.
function defaultWmBoxIdx(img) {
  if (!img.yoloBoxes || !img.yoloBoxes.length) return 0;
  if (img.kind === 'comic-2x') {
    let best = 0, bestD = Infinity;
    img.yoloBoxes.forEach((b, i) => { const d = Math.abs(b.score - 0.79); if (d < bestD) { bestD = d; best = i; } });
    return best;
  }
  return 0;
}

// Session creation with options (baseline LaMa needs
// disable_quant_qdq=1) and an optional WASM-only mode for the run-level
// retry. Mirrors createSession from the shared core.
async function createSessionOpts(bytes, label, sessionOptions, forceWasm) {
  const eps = forceWasm ? ['wasm'] : providers();
  const mkOpts = (ep) => {
    const o = { executionProviders: [ep] };
    if (sessionOptions) o.extra = { session: sessionOptions };
    return o;
  };
  if (eps.includes('webgpu')) {
    try {
      const s = await ort.InferenceSession.create(bytes, mkOpts('webgpu'));
      state.providerUsed = 'webgpu';
      return { session: s, provider: 'webgpu' };
    } catch (e) {
      log(label + ': WebGPU session failed (' + describeError(e).split('\n')[0] + '), falling back to WASM.');
    }
  }
  try {
    const s = await ort.InferenceSession.create(bytes, mkOpts('wasm'));
    state.providerUsed = 'wasm';
    return { session: s, provider: 'wasm' };
  } catch (e2) {
    throw new Error(label + ' failed on WebGPU and on WASM: ' + describeError(e2).split('\n')[0]);
  }
}

async function loadPainter(p, forceWasm) {
  const t0 = performance.now();
  const file = p.files[0];
  const bytes = await loadModelBytes(file.url, p.label);
  const { session, provider } = await createSessionOpts(bytes, p.label, p.sessionOptions || null, !!forceWasm);
  const info = inspectSession(session, p.label);
  state.ioLog[p.id] = { inputs: info.inputs, outputs: info.outputs, provider };
  const loaded = { session, provider, info, loadMs: Math.round(performance.now() - t0) };
  p._loaded = loaded;
  return loaded;
}

// Run one 512x512 tile through a painter. img512: Uint8ClampedArray RGBA
// 512x512; maskBin: Float32Array 0/1 512x512. Returns Uint8ClampedArray
// RGBA 512x512 (model output, original pixels kept where mask=0 — same
// rule as the main tool's lamaRun, so every painter gets identical
// treatment before the paste-back).
async function runPainterTile(painter, session, img512, maskBin) {
  const plane = IMG * IMG;
  const outToRGBA = (data, rangeScale) => {
    const result = new Uint8ClampedArray(plane * 4);
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) {
        result[i * 4 + c] = maskBin[i]
          ? Math.max(0, Math.min(255, Math.round(data[c * plane + i] * rangeScale)))
          : img512[i * 4 + c];
      }
      result[i * 4 + 3] = 255;
    }
    return result;
  };
  // Output range is NOT assumed: the shipped int4/int8 model outputs
  // 0..255, the g-ronimo/Liiesl fp16 models output 0..1. Sample the max
  // and scale accordingly.
  const rangeScale = (data) => {
    let mx = 0;
    for (let i = 0; i < data.length; i += 997) if (data[i] > mx) mx = data[i];
    return mx > 1.5 ? 1 : 255;
  };
  if (painter.kind === 'dual' || painter.kind === 'dual-unverified') {
    const img = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      img[i] = img512[i * 4] / 255; img[plane + i] = img512[i * 4 + 1] / 255; img[2 * plane + i] = img512[i * 4 + 2] / 255;
    }
    const mask = new Float32Array(plane);
    for (let i = 0; i < plane; i++) mask[i] = maskBin[i];
    const names = painter._loaded.info.inputs;
    // Map feeds by the live graph's input names.
    let imgName = 'image', maskName = 'mask';
    if (names.includes('image') && names.includes('mask')) { imgName = 'image'; maskName = 'mask'; }
    else if (names.includes('rgb') && names.includes('mask')) { imgName = 'rgb'; maskName = 'mask'; }
    else if (names.length >= 2) { imgName = names[0]; maskName = names[1]; }
    else throw new Error(painter.id + ': dual-input painter needs 2 graph inputs, found [' + names.join(', ') + ']');
    if (painter.kind === 'dual-unverified') log(painter.id + ': using dual feeds "' + imgName + '" + "' + maskName + '" from live graph [' + names.join(', ') + ']');
    const out = await session.run({
      [imgName]: new ort.Tensor('float32', img, [1, 3, IMG, IMG]),
      [maskName]: new ort.Tensor('float32', mask, [1, 1, IMG, IMG]),
    });
    const key = Object.keys(out)[0];
    const data = out[key].data;
    log(painter.id + ' tile output: "' + key + '" [' + out[key].dims.join(',') + ']');
    return outToRGBA(data, rangeScale(data));
  }
  if (painter.kind === '4ch') {
    const input = new Float32Array(4 * plane);
    for (let i = 0; i < plane; i++) {
      const m = maskBin[i];
      input[i] = (img512[i * 4] / 255) * (1 - m);
      input[plane + i] = (img512[i * 4 + 1] / 255) * (1 - m);
      input[2 * plane + i] = (img512[i * 4 + 2] / 255) * (1 - m);
      input[3 * plane + i] = m;
    }
    const inName = painter._loaded.info.inputs[0];
    const out = await session.run({ [inName]: new ort.Tensor('float32', input, [1, 4, IMG, IMG]) });
    const key = Object.keys(out)[0];
    const data = out[key].data;
    log(painter.id + ' tile output: "' + key + '" [' + out[key].dims.join(',') + ']');
    return outToRGBA(data, rangeScale(data));
  }
  throw new Error('unknown painter kind "' + painter.kind + '" for ' + painter.id);
}

// The main tool's removeJob pipeline (worker.js), with the 2026-11-30
// centering fix already applied: the square crop is centred on the mask
// bbox (clamped to the image) so a wide mask on a wide image is covered —
// the old top-left anchor left x 768-1024 unpainted on the 1024x768
// sample and produced the "RK" ghost. Only the painter model is swapped.
async function paintImage(painter, loaded, img, mask, reloadWasm) {
  const srcW = img.w, srcH = img.h, rgba = img.rgba;
  const bbox = maskBBox(mask, srcW, srcH);
  if (!bbox) throw new Error('Mask is empty.');
  const pad = Math.max(32, Math.round(0.25 * Math.max(bbox.w, bbox.h)));
  let cx = Math.max(0, bbox.x - pad), cy = Math.max(0, bbox.y - pad);
  let cw = Math.min(srcW - cx, bbox.w + 2 * pad), ch = Math.min(srcH - cy, bbox.h + 2 * pad);
  const side = Math.max(cw, ch);
  if (cx + side > srcW) cx = Math.max(0, srcW - side);
  if (cy + side > srcH) cy = Math.max(0, srcH - side);
  cw = ch = Math.min(side, Math.min(srcW, srcH));
  cx = Math.max(0, Math.min(srcW - cw, Math.round(bbox.x + bbox.w / 2 - cw / 2)));
  cy = Math.max(0, Math.min(srcH - ch, Math.round(bbox.y + bbox.h / 2 - ch / 2)));
  if (bbox.w > cw || bbox.h > ch) log(painter.id + ' ' + img.name + ': WARNING mask bbox ' + bbox.w + 'x' + bbox.h + ' exceeds the ' + cw + 'px crop — edges outside the crop will not be painted.');
  log(painter.id + ' ' + img.name + ': inpaint crop ' + cw + 'x' + ch + ' at (' + cx + ',' + cy + ')');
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
  for (let i = 0; i < maskBin.length; i++) maskBin[i] = mask512[i];
  const t0 = performance.now();
  let tile512, provider = loaded.provider;
  try {
    tile512 = await runPainterTile(painter, loaded.session, img512, maskBin);
  } catch (e) {
    if (loaded.provider === 'webgpu' && reloadWasm) {
      log(painter.id + ': WebGPU inpaint failed (' + describeError(e).split('\n')[0] + '). Retrying the whole inpaint on WASM.');
      const reloaded = await reloadWasm();
      provider = reloaded.provider + '-retry';
      tile512 = await runPainterTile(painter, reloaded.session, img512, maskBin);
    } else throw e;
  }
  const inpaintMs = Math.round(performance.now() - t0);
  const tileCrop = resizeRGBA(tile512, IMG, IMG, cw, ch);
  const maskF = new Float32Array(cw * ch);
  for (let i = 0; i < maskF.length; i++) maskF[i] = cropMask[i];
  const blurred = blurFloat(maskF, cw, ch, 3);
  const out = new Uint8ClampedArray(rgba);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const m = blurred[y * cw + x];
    if (!m) continue;
    const si = (y * cw + x) * 4, di = ((cy + y) * srcW + (cx + x)) * 4;
    for (let c = 0; c < 3; c++) out[di + c] = Math.round(tileCrop[si + c] * m + out[di + c] * (1 - m));
    out[di + 3] = 255;
  }
  return { result: out, inpaintMs, provider, crop: { x: cx, y: cy, w: cw, h: ch } };
}

// Masked-region PSNR + L1 vs the clean reference (sample kinds only).
// PSNR is computed over masked pixels, all 3 channels. 99.99 = exact.
function psnrL1(result, clean, mask, w, h) {
  let se = 0, ae = 0, n = 0;
  for (let i = 0; i < w * h; i++) {
    if (!mask[i]) continue;
    const o = i * 4;
    for (let c = 0; c < 3; c++) { const d = result[o + c] - clean[o + c]; se += d * d; ae += Math.abs(d); }
    n++;
  }
  const mse = se / Math.max(1, n * 3);
  return {
    psnr: mse === 0 ? 99.99 : +(10 * Math.log10(255 * 255 / mse)).toFixed(2),
    l1: +(ae / Math.max(1, n * 3)).toFixed(2),
    n,
  };
}
function psnrFull(result, clean, w, h) {
  const full = new Uint8Array(w * h).fill(1);
  return psnrL1(result, clean, full, w, h).psnr;
}

// YOLO26 re-detection on a RESULT image (residual check): if YOLO still
// finds a watermark box, the painter left a detectable watermark.
// Hybrid whole-frame + tiles, same as detectImage but on arbitrary RGBA.
async function yoloDetectRGBA(rgba, w, h, threshold) {
  await loadYolo();
  const tiles = yoloTiles(w, h);
  const runs = [{ x: 0, y: 0, w, h }];
  if (tiles.length > 1) for (const t of tiles) runs.push(t);
  let boxes = [];
  for (let i = 0; i < runs.length; i++) {
    const t = runs[i];
    const runRGBA = i === 0 ? rgba : cropRGBA(rgba, w, h, t.x, t.y, t.w, t.h);
    const found = await yoloRunOnce(runRGBA, t.w, t.h, threshold);
    for (const b of found) boxes.push({ x: b.x + t.x, y: b.y + t.y, w: b.w, h: b.h, score: b.score });
  }
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const b of boxes) {
    if (kept.some(k => boxIoU(b, k) > 0.5)) continue;
    kept.push(b);
  }
  return kept;
}

// ---------------------------------------------------------------- bench runner
function selectedPainters() {
  return PAINTERS.filter(p => {
    const el = document.getElementById('chk-' + p.id);
    return !el || el.checked;
  });
}

async function runPaintBench() {
  if (state.running) return;
  state.running = true;
  state.results = [];
  setStatus('Paint bench running…');
  const models = selectedPainters();
  if (!state.images.length) { setStatus('No images — generate the sample or load image files first.'); state.running = false; return; }
  for (const p of models) {
    let loaded;
    try {
      setStatus('Loading ' + p.label + '…');
      loaded = await loadPainter(p, false);
      log(p.id + ': loaded in ' + loaded.loadMs + ' ms on ' + loaded.provider);
    } catch (e) {
      log(p.id + ': LOAD FAILED: ' + describeError(e));
      for (const img of state.images) {
        state.results.push({ model: p.id, modelLabel: p.label, image: img.name, kind: img.kind, maskPx: null, psnr: null, l1: null, fullPsnr: null, residualBoxes: null, residualMax: null, inpaintMs: null, loadMs: null, provider: null, heapMB: heapMB(), status: 'load-failed: ' + describeError(e).split('\n')[0] });
      }
      renderResults();
      continue;
    }
    const reloadWasm = async () => {
      try { await loaded.session.release(); } catch (e) { /* ignore */ }
      const re = await loadPainter(p, true);
      loaded = re;
      return re;
    };
    for (const img of state.images) {
      try {
        const { mask, px } = paintMaskFor(img);
        const { result, inpaintMs, provider, crop } = await paintImage(p, loaded, img, mask, reloadWasm);
        let psnr = null, l1 = null, fullPsnr = null;
        if (img.kind === 'sample' || img.kind === 'sample-4096') {
          const clean = cleanReference(img);
          const s = psnrL1(result, clean, mask, img.w, img.h);
          psnr = s.psnr; l1 = s.l1;
          fullPsnr = psnrFull(result, clean, img.w, img.h);
        }
        const residual = await yoloDetectRGBA(result, img.w, img.h, 0.5);
        state.results.push({
          model: p.id, modelLabel: p.label, image: img.name, kind: img.kind,
          maskPx: px, psnr, l1, fullPsnr,
          residualBoxes: residual.length, residualMax: residual.length ? +residual[0].score.toFixed(2) : 0,
          residual: residual.map(b => ({ x: Math.round(b.x), y: Math.round(b.y), w: Math.round(b.w), h: Math.round(b.h), score: +b.score.toFixed(2) })),
          inpaintMs, loadMs: loaded.loadMs, provider, heapMB: heapMB(),
          crop, status: 'ok',
        });
        log(p.id + ' x ' + img.name + ': ' + (psnr != null ? 'masked PSNR ' + psnr + ' dB, L1 ' + l1 : 'no clean reference') + ', residual ' + residual.length + ' box(es)' + (residual.length ? ' (max ' + residual[0].score.toFixed(2) + ')' : '') + ', inpaint ' + inpaintMs + ' ms on ' + provider);
      } catch (e) {
        state.results.push({ model: p.id, modelLabel: p.label, image: img.name, kind: img.kind, maskPx: null, psnr: null, l1: null, fullPsnr: null, residualBoxes: null, residualMax: null, inpaintMs: null, loadMs: loaded.loadMs, provider: loaded.provider, heapMB: heapMB(), status: 'failed: ' + describeError(e).split('\n')[0] });
        log(p.id + ' x ' + img.name + ': FAILED: ' + describeError(e));
      }
      renderResults();
    }
    try { await loaded.session.release(); } catch (e) { /* ignore */ }
    p._loaded = null;
  }
  state.running = false;
  renderResults();
  setStatus('Paint bench complete. ' + state.results.length + ' row(s).');
}

// Ranking: mean masked PSNR across sample-kind rows (the only images with
// a clean reference), desc; ties by lower mean L1, then lower residual.
// Models with no ok rows are listed as failed, unranked.
function computePaintRanking() {
  const byModel = {};
  for (const r of state.results) {
    if (!byModel[r.model]) byModel[r.model] = { model: r.model, label: r.modelLabel, psnrs: [], l1s: [], residuals: [], inpaints: [], ok: 0, failed: 0 };
    const m = byModel[r.model];
    if (r.status === 'ok') {
      m.ok++;
      if (r.psnr != null) { m.psnrs.push(r.psnr); m.l1s.push(r.l1); }
      if (r.residualMax != null) m.residuals.push(r.residualMax);
      if (r.inpaintMs != null) m.inpaints.push(r.inpaintMs);
    } else m.failed++;
  }
  const mean = (a) => a.length ? +(a.reduce((x, y) => x + y, 0) / a.length).toFixed(2) : null;
  const ranked = Object.values(byModel).map(m => ({
    model: m.model, label: m.label,
    meanPsnr: mean(m.psnrs), meanL1: mean(m.l1s), meanResidual: mean(m.residuals), meanInpaintMs: mean(m.inpaints),
    ok: m.ok, failed: m.failed,
  }));
  ranked.sort((a, b) => {
    if (a.meanPsnr == null && b.meanPsnr == null) return (a.meanResidual || 0) - (b.meanResidual || 0);
    if (a.meanPsnr == null) return 1;
    if (b.meanPsnr == null) return -1;
    if (b.meanPsnr !== a.meanPsnr) return b.meanPsnr - a.meanPsnr;
    if ((a.meanL1 || 0) !== (b.meanL1 || 0)) return (a.meanL1 || 0) - (b.meanL1 || 0);
    return (a.meanResidual || 0) - (b.meanResidual || 0);
  });
  return ranked;
}

// ---------------------------------------------------------------- rendering
function renderImageList() {
  const el = $('images');
  if (!el) return;
  el.innerHTML = state.images.map(img => {
    const boxes = img.yoloBoxes || [];
    const boxOpts = img.kind.startsWith('comic') && boxes.length
      ? '<label>Watermark box: <select data-wmbox="' + img.id + '">' + boxes.map((b, i) =>
        '<option value="' + i + '"' + (i === (img.wmBoxIdx || 0) ? ' selected' : '') + '>Box ' + (i + 1) + ' (' + Math.round(b.x) + ',' + Math.round(b.y) + ' ' + Math.round(b.w) + 'x' + Math.round(b.h) + ' @' + b.score.toFixed(2) + ')</option>').join('') + '</select></label>'
      : (img.kind.startsWith('comic') ? '<span class="muted">run YOLO detect to pick the watermark box</span>' : '<span class="muted">mask = exact GT glyphs, dilated 3</span>');
    return '<div class="img-row"><strong>' + img.name + '</strong> ' + img.w + 'x' + img.h + ' · ' + img.kind +
      (boxes.length ? ' · YOLO ' + boxes.length + ' box(es)' : '') + '<br>' + boxOpts + '</div>';
  }).join('') || '<p class="muted">No images yet.</p>';
  el.querySelectorAll('select[data-wmbox]').forEach(sel => {
    sel.addEventListener('change', () => {
      const img = state.images.find(i => i.id === sel.getAttribute('data-wmbox'));
      if (img) { img.wmBoxIdx = parseInt(sel.value, 10); log(img.name + ': watermark box set to Box ' + (img.wmBoxIdx + 1)); }
    });
  });
}

function renderResults() {
  const el = $('results');
  if (!el) return;
  const rankEl = $('ranking');
  if (!state.results.length) { el.innerHTML = '<p class="muted">No results yet.</p>'; if (rankEl) rankEl.innerHTML = ''; return; }
  const rows = state.results.map(r => '<tr><td>' + r.modelLabel + '</td><td>' + r.image + '</td><td>' + (r.psnr != null ? r.psnr + ' dB' : '—') + '</td><td>' + (r.l1 != null ? r.l1 : '—') + '</td><td>' + (r.fullPsnr != null ? r.fullPsnr + ' dB' : '—') + '</td><td>' + (r.residualBoxes != null ? r.residualBoxes + (r.residualMax ? ' (max ' + r.residualMax + ')' : '') : '—') + '</td><td>' + (r.inpaintMs != null ? r.inpaintMs + ' ms' : '—') + '</td><td>' + (r.loadMs != null ? r.loadMs + ' ms' : '—') + '</td><td>' + (r.heapMB != null ? r.heapMB + ' MB' : 'n/a') + '</td><td>' + (r.provider || '—') + '</td><td>' + r.status + '</td></tr>').join('');
  el.innerHTML = '<table><thead><tr><th>Painter</th><th>Image</th><th>Masked PSNR</th><th>L1</th><th>Full PSNR</th><th>Residual (YOLO)</th><th>Inpaint</th><th>Load</th><th>Heap</th><th>Provider</th><th>Status</th></tr></thead><tbody>' + rows + '</tbody></table>';
  if (rankEl) {
    const rank = computePaintRanking();
    rankEl.innerHTML = '<h3>Ranking (mean masked PSNR on sample images, desc)</h3><ol>' + rank.map((m, i) =>
      '<li><strong>' + m.label + '</strong> — mean PSNR ' + (m.meanPsnr != null ? m.meanPsnr + ' dB' : 'n/a') + ', mean L1 ' + (m.meanL1 != null ? m.meanL1 : 'n/a') + ', mean residual ' + (m.meanResidual != null ? m.meanResidual : 'n/a') + ', mean inpaint ' + (m.meanInpaintMs != null ? m.meanInpaintMs + ' ms' : 'n/a') + ' (' + m.ok + ' ok, ' + m.failed + ' failed)</li>').join('') + '</ol>';
  }
}

function buildPainterCheckboxes() {
  const el = $('painters');
  if (!el) return;
  el.innerHTML = PAINTERS.map((p, i) =>
    '<label><input type="checkbox" id="chk-' + p.id + '"' + (i < 5 ? ' checked' : '') + '> #' + p.rank + ' ' + p.label + ' — ' + p.size_mb_total + ' MB, ' + p.license + '</label>').join('<br>');
}

function exportJSON() {
  const payload = {
    tool: 'watermark-remover painter bench',
    generatedAt: new Date().toISOString(),
    version: '2026-11-30',
    painters: PAINTERS,
    images: state.images.map(i => ({ name: i.name, kind: i.kind, w: i.w, h: i.h, yoloBoxes: i.yoloBoxes || null, wmBoxIdx: i.wmBoxIdx || 0 })),
    results: state.results,
    ranking: computePaintRanking(),
    ioLog: state.ioLog,
    notes: [
      'One fixed mask per image for every painter: sample kinds use the exact GT watermark glyph mask dilated 3; comic kinds use the stroke-proxy mask inside the picked YOLO watermark box.',
      'Same crop -> inpaint -> paste-back pipeline as the main tool (worker.js removeJob) with the 2026-11-30 centering fix; only the painter model is swapped.',
      'Masked PSNR/L1 are measured against the clean sample scene rendered in-app without the watermark (sample kinds only). Residual = YOLO26 re-detection on the result image at threshold 0.50.',
    ],
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'painting-bench-results-' + new Date().toISOString().slice(0, 10) + '.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  log('Exported ' + state.results.length + ' rows to JSON.');
}

function buildSummaryText() {
  const date = new Date().toISOString().slice(0, 10);
  const rank = computePaintRanking();
  const lines = [];
  lines.push('Paint bench — ' + date + ' · provider: ' + (state.providerUsed || 'n/a') + ' · mask: GT dilated3 (sample) / comic-proxy · ranking by mean masked PSNR on sample images');
  lines.push('');
  lines.push('| Painter | Sample PSNR | Sample-4096 PSNR | Mean PSNR | Mean L1 | Residual max | Inpaint ms |');
  lines.push('|---|---|---|---|---|---|---|');
  for (const m of rank) {
    const rows = state.results.filter(r => r.model === m.model && r.status === 'ok');
    const ps = (kind) => { const r = rows.find(x => x.kind === kind); return r && r.psnr != null ? r.psnr + ' dB' : '—'; };
    lines.push('| ' + m.label + ' | ' + ps('sample') + ' | ' + ps('sample-4096') + ' | ' + (m.meanPsnr != null ? m.meanPsnr + ' dB' : 'n/a') + ' | ' + (m.meanL1 != null ? m.meanL1 : 'n/a') + ' | ' + (m.meanResidual != null ? m.meanResidual : 'n/a') + ' | ' + (m.meanInpaintMs != null ? m.meanInpaintMs + ' ms' : 'n/a') + ' |');
  }
  const failed = state.results.filter(r => r.status !== 'ok');
  if (failed.length) {
    lines.push('');
    lines.push('Failed rows:');
    for (const r of failed) lines.push('- ' + r.modelLabel + ' x ' + r.image + ': ' + r.status);
  }
  lines.push('');
  lines.push('Ranking rule: mean masked PSNR on sample images desc; ties by lower mean L1, then lower residual. Failed models unranked.');
  return lines.join('\n');
}

async function copyResults() {
  const text = buildSummaryText();
  try {
    await navigator.clipboard.writeText(text);
    setStatus('Summary copied — paste it into chat.');
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); setStatus('Summary copied — paste it into chat.'); } catch (e2) { setStatus('Copy failed — use Export JSON instead.'); }
    document.body.removeChild(ta);
  }
  log('Summary text:\n' + text);
}

// ---------------------------------------------------------------- wiring
function init() {
  buildPainterCheckboxes();
  renderImageList();
  renderResults();
  $('generate-sample').addEventListener('click', () => { generateSample(); });
  $('image-files').addEventListener('change', async (e) => {
    for (const f of e.target.files) { try { await loadImageFile(f); } catch (err) { log('Could not read ' + f.name + ': ' + describeError(err)); } }
    e.target.value = '';
  });
  $('detect-all').addEventListener('click', async () => {
    if (state.running) return;
    state.running = true;
    for (const img of state.images) {
      await detectImage(img, 0.5);
      img.wmBoxIdx = defaultWmBoxIdx(img);
    }
    renderImageList();
    state.running = false;
    setStatus('YOLO detect done for ' + state.images.length + ' image(s).');
  });
  $('run-paint').addEventListener('click', () => { runPaintBench(); });
  $('export-json').addEventListener('click', () => { exportJSON(); });
  $('copy-results').addEventListener('click', () => { copyResults(); });
  $('clear-results').addEventListener('click', () => { state.results = []; renderResults(); setStatus('Results cleared.'); });
  log('Painter bench ready. ORT ' + (ORT_SCRIPT_OK ? 'loaded' : 'NOT loaded — check CDN') + '. Load images, run YOLO detect, pick the watermark box per comic image, then Run paint bench.');
}
document.addEventListener('DOMContentLoaded', init);
