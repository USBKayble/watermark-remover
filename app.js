// Watermark Remover — v1 framework, browser-only, no server upload.
// UI + detection + masking + crop/paste-back. Inpainting lives in moebius.js / lama.js.
// Pipeline: upload -> YOLO26 box -> SAM2 solid-body mask (graphics) /
// SAM2 + edge-alpha refinement (text) -> dilate + feather -> crop to 512 ->
// Moebius (or LaMa fallback) -> paste back ONLY masked pixels -> download PNG.
//
// Honest limits (see README): YOLO box coordinates / output layout are taken from
// the model card example and are NOT yet verified against a live run; SAM2's
// SharpAI ONNX export documents point prompts only, so the box is used as a
// centre-point prompt + a box intersection, not a native box prompt; there is
// no PP-OCR model bundled, so text refinement is a local edge/alpha heuristic.

import { MoebiusPipeline, MOEBIUS_BASE, IMG } from './moebius.js';
import { YoloWatermarkDetector } from './yolo.js';
import { Sam2Segmenter } from './sam2.js';
import { LamaInpainter } from './lama.js';

const $ = (id) => document.getElementById(id);
const logEl = $('log'), statusEl = $('status'), timingEl = $('timing');
const origCanvas = $('orig-canvas'), resultCanvas = $('result-canvas'), maskCanvas = $('mask-canvas');

function log(msg) {
  const t = new Date().toLocaleTimeString();
  logEl.textContent += `[${t}] ${msg}\n`;
  logEl.scrollTop = logEl.scrollHeight;
  console.log('[wm]', msg);
}
function setStatus(msg) { statusEl.textContent = msg; log(msg); }
function setModel(name, state, detail = '') {
  const li = document.querySelector(`#model-status li[data-model="${name}"]`);
  if (!li) return;
  li.querySelector('.state').dataset.state = state;
  li.querySelector('.state').textContent = state;
  li.querySelector('.detail').textContent = detail;
}
function showProgress(label, cur, total) {
  const wrap = $('progress-wrap');
  if (!total) { wrap.hidden = true; return; }
  wrap.hidden = false;
  $('progress-bar').style.width = `${(cur / total) * 100}%`;
  $('progress-label').textContent = total > 100000
    ? `${label} — ${(cur / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(0)} MB`
    : `${label} — ${cur} / ${total}`;
  setStatus(label);
}
function hideProgress() { $('progress-wrap').hidden = true; }

// ---------- state ----------
let srcImage = null; // HTMLImageElement
let srcW = 0, srcH = 0;
let mask = null; // Uint8Array, 1 = remove, original resolution
let boxes = []; // [{x,y,w,h,score,active}]
let resultImage = null; // canvas at original resolution, or null
let yolo = null, sam2 = null, moebius = null, lama = null;

if (typeof ort === 'undefined') {
  setStatus('ERROR: onnxruntime-web failed to load from the CDN. Check network / CDN access and reload.');
  log('ort global is undefined — CDN script did not load.');
} else {
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;
  $('webgpu-note').textContent = ('gpu' in navigator)
    ? 'WebGPU is available in this browser — models will try WebGPU first, then WASM.'
    : 'WebGPU was NOT detected — models will run on WASM (CPU), which is much slower. Use a recent Chrome/Edge/Safari for WebGPU.';
  log('onnxruntime-web loaded. WebGPU: ' + ('gpu' in navigator));
}

// ---------- mask rendering ----------
function renderMask() {
  if (!mask) return;
  maskCanvas.width = srcW; maskCanvas.height = srcH;
  const ctx = maskCanvas.getContext('2d');
  const img = ctx.createImageData(srcW, srcH);
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]) { img.data[i*4] = 255; img.data[i*4+1] = 0; img.data[i*4+2] = 0; img.data[i*4+3] = 110; }
  }
  ctx.putImageData(img, 0, 0);
  maskCanvas.style.display = $('show-mask').checked ? 'block' : 'none';
}
function renderBoxes() {
  const ul = $('boxes'); ul.innerHTML = '';
  boxes.forEach((b, i) => {
    const li = document.createElement('li');
    li.innerHTML = `<span>Box ${i+1}: x=${Math.round(b.x)} y=${Math.round(b.y)} w=${Math.round(b.w)} h=${Math.round(b.h)} — score ${b.score.toFixed(2)}</span>`;
    const btn = document.createElement('button');
    btn.textContent = b.active ? 'Dismiss (wrong box)' : 'Restore';
    btn.onclick = () => { b.active = !b.active; rebuildMaskFromBoxes(); renderBoxes(); };
    li.appendChild(btn);
    ul.appendChild(li);
  });
  if (!boxes.length) ul.innerHTML = '<li>No boxes yet — run Auto-detect, or brush a mask by hand.</li>';
}

// ---------- image loading ----------
function setImage(img) {
  srcImage = img; srcW = img.naturalWidth; srcH = img.naturalHeight;
  origCanvas.width = resultCanvas.width = srcW;
  origCanvas.height = resultCanvas.height = srcH;
  origCanvas.getContext('2d').drawImage(img, 0, 0);
  resultCanvas.getContext('2d').drawImage(img, 0, 0);
  mask = new Uint8Array(srcW * srcH);
  boxes = []; resultImage = null;
  renderMask(); renderBoxes();
  $('image-info').textContent = `${srcW}×${srcH} px — ${img.src.startsWith('blob:') ? 'local file' : 'pasted image'}`;
  $('detect').disabled = false; $('remove').disabled = false;
  setStatus(`Image loaded: ${srcW}×${srcH}. Run Auto-detect, or brush a mask.`);
}
function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) { setStatus('That is not an image file.'); return; }
  const img = new Image();
  img.onload = () => setImage(img);
  img.onerror = () => setStatus('Could not read that image file.');
  img.src = URL.createObjectURL(file);
}
$('file').addEventListener('change', (e) => loadFile(e.target.files[0]));
const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); loadFile(e.dataTransfer.files[0]); });
document.addEventListener('paste', (e) => {
  const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'));
  if (item) loadFile(item.getAsFile());
});
$('threshold').addEventListener('input', (e) => { $('threshold-v').textContent = (+e.target.value).toFixed(2); });
$('brush-size').addEventListener('input', (e) => { $('brush-size-v').textContent = e.target.value + ' px'; });
$('show-mask').addEventListener('change', renderMask);
$('slider').addEventListener('input', (e) => {
  resultCanvas.style.clipPath = `inset(0 0 0 ${e.target.value}%)`;
});

// ---------- manual brush ----------
let painting = false;
function brushPos(e) {
  const r = maskCanvas.getBoundingClientRect();
  return [Math.floor((e.clientX - r.left) / r.width * srcW), Math.floor((e.clientY - r.top) / r.height * srcH)];
}
function paintAt(x, y) {
  if (!mask) return;
  const size = +$('brush-size').value, add = $('brush-mode').value === 'add';
  const rad = size / 2;
  for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
    if (dx*dx + dy*dy > rad*rad) continue;
    const px = x + dx, py = y + dy;
    if (px < 0 || py < 0 || px >= srcW || py >= srcH) continue;
    mask[py * srcW + px] = add ? 1 : 0;
  }
  renderMask();
}
maskCanvas.addEventListener('pointerdown', (e) => { if (!mask) return; painting = true; maskCanvas.setPointerCapture(e.pointerId); const [x, y] = brushPos(e); paintAt(x, y); });
maskCanvas.addEventListener('pointermove', (e) => { if (!painting) return; const [x, y] = brushPos(e); paintAt(x, y); });
maskCanvas.addEventListener('pointerup', () => { painting = false; });
$('clear-mask').addEventListener('click', () => { if (mask) { mask.fill(0); renderMask(); setStatus('Mask cleared.'); } });
$('dilate').addEventListener('click', () => { if (mask) { dilateMask(mask, srcW, srcH, 2); renderMask(); setStatus('Mask dilated +2 px.'); } });

// ---------- mask helpers ----------
function dilateMask(m, w, h, r) {
  const src = m.slice();
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (src[y*w+x]) continue;
    let hit = false;
    for (let dy = -r; dy <= r && !hit; dy++) for (let dx = -r; dx <= r; dx++) {
      const px = x+dx, py = y+dy;
      if (px < 0 || py < 0 || px >= w || py >= h) continue;
      if (src[py*w+px]) { hit = true; break; }
    }
    if (hit) m[y*w+x] = 1;
  }
}
// Text heuristic (NOT OCR): inside a box, mark pixels that differ strongly in
// luminance/saturation from the box's border-ring background. Thin strokes only.
function edgeRefineMask(box) {
  const ctx = origCanvas.getContext('2d');
  const data = ctx.getImageData(0, 0, srcW, srcH).data;
  const x0 = Math.max(0, Math.floor(box.x)), y0 = Math.max(0, Math.floor(box.y));
  const x1 = Math.min(srcW, Math.ceil(box.x + box.w)), y1 = Math.min(srcH, Math.ceil(box.y + box.h));
  // Background = median luminance of a 6px ring just outside the box.
  const ring = [];
  for (let y = y0 - 6; y < y1 + 6; y++) for (let x = x0 - 6; x < x1 + 6; x++) {
    if (x < 0 || y < 0 || x >= srcW || y >= srcH) continue;
    if (x >= x0 && x < x1 && y >= y0 && y < y1) continue;
    const i = (y*srcW+x)*4;
    ring.push(0.299*data[i] + 0.587*data[i+1] + 0.114*data[i+2]);
  }
  ring.sort((a,b)=>a-b);
  const bgLum = ring.length ? ring[Math.floor(ring.length/2)] : 128;
  const out = new Uint8Array(srcW * srcH);
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = (y*srcW+x)*4, r = data[i], g = data[i+1], b = data[i+2];
    const lum = 0.299*r + 0.587*g + 0.114*b;
    const mx = Math.max(r,g,b), mn = Math.min(r,g,b);
    const sat = mx ? (mx-mn)/mx : 0;
    if (Math.abs(lum - bgLum) > 28 || sat > 0.35) out[y*srcW+x] = 1;
  }
  return out;
}
function unionMask(a, b) { const out = new Uint8Array(a.length); for (let i = 0; i < a.length; i++) out[i] = (a[i] || b[i]) ? 1 : 0; return out; }
function maskPixelCount(m) { let n = 0; for (const v of m) n += v; return n; }

// ---------- auto-detect ----------
$('detect').addEventListener('click', async () => {
  if (!srcImage) return;
  const t0 = performance.now();
  const threshold = +$('threshold').value;
  try {
    if (!yolo) {
      setModel('yolo', 'loading'); yolo = new YoloWatermarkDetector();
      await yolo.load((msg) => setStatus(msg));
      setModel('yolo', 'ready', '15 MB, AGPL-3.0');
    }
    setStatus('Running YOLO26 detection…');
    boxes = (await yolo.detect(srcImage, srcW, srcH, threshold, log)).map(b => ({ ...b, active: true }));
    log(`YOLO found ${boxes.length} box(es) above ${threshold} in ${((performance.now()-t0)/1000).toFixed(1)}s`);
    if (!boxes.length) { setStatus('No watermark detected above threshold. Lower the threshold, or brush a mask by hand.'); renderBoxes(); return; }
    renderBoxes();
    await rebuildMaskFromBoxes();
    setStatus(`Detected ${boxes.length} box(es). Review the red mask, dismiss wrong boxes, brush to fix, then Remove.`);
  } catch (e) {
    setModel('yolo', 'failed', e.message);
    setStatus('YOLO detection failed: ' + e.message + ' — you can still brush a mask by hand.');
    log('YOLO error: ' + (e.stack || e));
  } finally { hideProgress(); }
});

async function rebuildMaskFromBoxes() {
  const mode = $('mask-mode').value;
  mask.fill(0);
  const active = boxes.filter(b => b.active);
  if (!active.length) { renderMask(); return; }
  // SAM2 encoder once per image (lazy).
  let samReady = false;
  if (mode !== 'edge') {
    try {
      if (!sam2) {
        setModel('sam2', 'loading'); sam2 = new Sam2Segmenter();
        await sam2.load((msg) => setStatus(msg));
        setModel('sam2', 'ready', '38.9M params, Apache-2.0');
      }
      await sam2.encode(srcImage, srcW, srcH);
      samReady = true;
    } catch (e) {
      setModel('sam2', 'failed', e.message);
      log('SAM2 failed, falling back to edge refinement: ' + e.message);
    }
  }
  for (const box of active) {
    let m = null;
    if (samReady) {
      try { m = await sam2.segmentBox(box, srcW, srcH); } catch (e) { log('SAM2 box failed: ' + e.message); }
      if (m) log(`SAM2 mask for box (${Math.round(box.x)},${Math.round(box.y)}): ${maskPixelCount(m)} px`);
    }
    if (!m) {
      // Text / faint-mark fallback: edge/alpha refinement inside the box.
      // This is a heuristic, NOT OCR, and it is labelled as such in the UI.
      m = edgeRefineMask(box);
      log(`Edge refinement for box (${Math.round(box.x)},${Math.round(box.y)}): ${maskPixelCount(m)} px (heuristic, not OCR)`);
      if (samReady) {
        // Union SAM (if it returned a tiny/empty mask it was null, so this is the only mask)
      }
    } else if (mode === 'auto') {
      // Auto mode: union SAM solid-body mask with edge refinement — catches
      // thin text strokes SAM may miss inside a graphic box, and vice versa.
      m = unionMask(m, edgeRefineMask(box));
    }
    for (let i = 0; i < mask.length; i++) if (m[i]) mask[i] = 1;
  }
  // Dilate 4-8 px (use 6) so no watermark edge survives, then render.
  // Feathering (2-3 px) happens at paste-back time, not in this binary mask.
  dilateMask(mask, srcW, srcH, 6);
  renderMask();
  log(`Total mask: ${maskPixelCount(mask)} px (${(100*maskPixelCount(mask)/mask.length).toFixed(1)}% of image)`);
}

// ---------- inpainting on a crop ----------
function maskBBox(m) {
  let x0 = srcW, y0 = srcH, x1 = -1, y1 = -1;
  for (let y = 0; y < srcH; y++) for (let x = 0; x < srcW; x++) {
    if (!m[y*srcW+x]) continue;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return x1 < 0 ? null : { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}
function makeTileCanvases(crop) {
  // Square crop around the mask, resized to 512. Returns {img512, mask512, crop}.
  const pad = Math.max(32, Math.round(0.25 * Math.max(crop.w, crop.h)));
  let cx = Math.max(0, crop.x - pad), cy = Math.max(0, crop.y - pad);
  let cw = Math.min(srcW - cx, crop.w + 2*pad), ch = Math.min(srcH - cy, crop.h + 2*pad);
  const side = Math.max(cw, ch);
  if (cx + side > srcW) cx = Math.max(0, srcW - side);
  if (cy + side > srcH) cy = Math.max(0, srcH - side);
  cw = ch = Math.min(side, Math.min(srcW, srcH));
  const square = { x: cx, y: cy, w: cw, h: ch };
  const img512 = document.createElement('canvas'); img512.width = img512.height = IMG;
  img512.getContext('2d').drawImage(resultImage || origCanvas, cx, cy, cw, ch, 0, 0, IMG, IMG);
  const mask512 = document.createElement('canvas'); mask512.width = mask512.height = IMG;
  const mctx = mask512.getContext('2d');
  const tmp = document.createElement('canvas'); tmp.width = srcW; tmp.height = srcH;
  const tctx = tmp.getContext('2d');
  const imgData = tctx.createImageData(srcW, srcH);
  for (let i = 0; i < mask.length; i++) imgData.data[i*4+3] = mask[i] ? 255 : 0;
  tctx.putImageData(imgData, 0, 0);
  mctx.drawImage(tmp, cx, cy, cw, ch, 0, 0, IMG, IMG);
  return { img512, mask512, square };
}
function pasteTileBack(tile512, square) {
  // Resize tile back to crop size, paste ONLY masked pixels, feathered 2-3px via blur.
  const tile = document.createElement('canvas'); tile.width = square.w; tile.height = square.h;
  tile.getContext('2d').drawImage(tile512, 0, 0, square.w, square.h);
  // Feathered mask at crop resolution.
  const mCanvas = document.createElement('canvas'); mCanvas.width = square.w; mCanvas.height = square.h;
  const mctx = mCanvas.getContext('2d');
  const tmp = document.createElement('canvas'); tmp.width = srcW; tmp.height = srcH;
  const tctx = tmp.getContext('2d');
  const imgData = tctx.createImageData(srcW, srcH);
  for (let i = 0; i < mask.length; i++) { const v = mask[i]*255; imgData.data[i*4]=imgData.data[i*4+1]=imgData.data[i*4+2]=v; imgData.data[i*4+3]=255; }
  tctx.putImageData(imgData, 0, 0);
  mctx.drawImage(tmp, square.x, square.y, square.w, square.h, 0, 0, square.w, square.h);
  const blur = document.createElement('canvas'); blur.width = square.w; blur.height = square.h;
  const bctx = blur.getContext('2d'); bctx.filter = 'blur(3px)'; bctx.drawImage(mCanvas, 0, 0);
  const blurData = bctx.getImageData(0, 0, square.w, square.h).data;
  const tileData = tile.getContext('2d').getImageData(0, 0, square.w, square.h).data;
  const base = resultImage || origCanvas;
  const out = document.createElement('canvas'); out.width = srcW; out.height = srcH;
  const octx = out.getContext('2d'); octx.drawImage(base, 0, 0);
  const odata = octx.getImageData(0, 0, srcW, srcH);
  for (let y = 0; y < square.h; y++) for (let x = 0; x < square.w; x++) {
    const m = blurData[(y*square.w+x)*4] / 255;
    if (!m) continue;
    const si = (y*square.w+x)*4, di = ((square.y+y)*srcW + (square.x+x))*4;
    for (let c = 0; c < 3; c++) odata.data[di+c] = Math.round(tileData[si+c]*m + odata.data[di+c]*(1-m));
  }
  octx.putImageData(odata, 0, 0);
  return out;
}

async function runRemove() {
  if (!mask || maskPixelCount(mask) === 0) { setStatus('Mask is empty — run Auto-detect or brush a mask first.'); return; }
  const engine = $('engine').value;
  const t0 = performance.now();
  try {
    const bbox = maskBBox(mask);
    if (!bbox) { setStatus('Mask is empty.'); return; }
    const { img512, mask512, square } = makeTileCanvases(bbox);
    log(`Inpainting crop ${square.w}×${square.h} at (${square.x},${square.y}), engine=${engine}`);
    let tile;
    if (engine === 'moebius') {
      if (!moebius) {
        setModel('moebius', 'loading');
        MoebiusPipeline.configureRuntime('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/');
        moebius = new MoebiusPipeline();
        await moebius.load(MOEBIUS_BASE, (stage, cur, total) => showProgress(stage, cur, total));
        setModel('moebius', 'ready', `WebGPU/${moebius.backend}, ~1.27 GB cached`);
      }
      tile = await moebius.run(img512, mask512, {
        steps: +$('steps').value, guidance: +$('cfg').value, seed: +$('seed').value,
        onProgress: (stage, cur, total) => { if (total) showProgress(stage, cur, total); else setStatus(stage); },
      });
    } else {
      if (!lama) {
        setModel('lama', 'loading'); lama = new LamaInpainter();
        await lama.load((msg) => setStatus(msg));
        setModel('lama', 'ready', '37 MB quantized, Apache-2.0');
      }
      tile = await lama.run(img512, mask512, (msg) => setStatus(msg));
    }
    hideProgress();
    resultImage = pasteTileBack(tile, square);
    resultCanvas.getContext('2d').drawImage(resultImage, 0, 0);
    $('slider').value = 50; resultCanvas.style.clipPath = 'inset(0 0 0 50%)';
    $('download').disabled = false; $('remove-again').disabled = false;
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    timingEl.textContent = `Last remove: ${secs}s (${engine})`;
    setStatus(`Done in ${secs}s with ${engine}. Drag the slider to compare. Download is at original resolution.`);
  } catch (e) {
    hideProgress();
    if (engine === 'moebius') setModel('moebius', 'failed', e.message);
    else setModel('lama', 'failed', e.message);
    setStatus(`Inpainting failed (${engine}): ${e.message}. Try the other engine, or check the log.`);
    log('Inpaint error: ' + (e.stack || e));
  }
}
$('remove').addEventListener('click', runRemove);
$('remove-again').addEventListener('click', runRemove);
$('download').addEventListener('click', () => {
  if (!resultImage) return;
  resultImage.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'watermark-removed.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, 'image/png');
});
