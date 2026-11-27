// Moebius inpainting, browser / ONNX Runtime Web.
// Original implementation for this project, following the pipeline documented in
// simonw/moebius-web (web/src/pipeline.ts, ddim.ts, imaging.ts) and the task spec.
// Do NOT copy that repo's files into this project; the constants below are the
// published pipeline parameters and must match exactly for correct output.
//
//   VAE scaling_factor = 0.13025 (NOT the usual SD 0.18215)
//   Encode: latent = mean(moments[:, :4]) * 0.13025
//   Decode: feed latent / 0.13025
//   UNet input (9 ch): concat([noisy_latent(4), mask(1), masked_image_latent(4)], dim=1)
//   Scheduler: DDIM, beta_start=0.00085, beta_end=0.012, scaled_linear,
//              1000 train steps, clip_sample=false
//   20 steps, strength ~0.99  =>  19 actual steps
//   CFG: batch 2, input_ids [10..19] = unconditional, [0..9] = conditional
//   Noise offset 0.0357, guidance default 2.5
//   Fixed 512x512 (cross-attention position embedding is tied to that resolution)
//
// Model files (fp32, simonw/Moebius-ONNX, Apache-2.0):
//   unet.onnx ~907 MB, vae_encoder.onnx ~137 MB, vae_decoder.onnx ~198 MB
//   ~1.27 GB first download, then cached in Cache Storage.

export const MOEBIUS_BASE = 'https://huggingface.co/simonw/Moebius-ONNX/resolve/main';
export const IMG = 512;
export const LAT = 64;
const SCALING_FACTOR = 0.13025;
const NOISE_OFFSET = 0.0357;
const HALF_IDS = 10;

// ---------- Cache Storage (same idea as simonw modelcache.ts: key by the stable
// HF resolve URL, not the signed CDN redirect, and store a fresh Response) ----------
const CACHE_NAME = 'watermark-remover-moebius-v1';
export async function requestPersistentStorage() {
  try {
    if (navigator.storage?.persist && !(await navigator.storage.persisted())) {
      await navigator.storage.persist();
    }
  } catch { /* not supported */ }
}
export async function loadModelBytes(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch { cache = null; }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress?.(buf.byteLength, buf.byteLength, true);
      return new Uint8Array(buf);
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`fetch ${url} -> HTTP ${resp.status}`);
  const total = Number(resp.headers.get('content-length')) || 0;
  const reader = resp.body?.getReader();
  let bytes;
  if (reader && total > 0) {
    bytes = new Uint8Array(total);
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      bytes.set(value, loaded);
      loaded += value.length;
      onProgress?.(loaded, total, false);
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
    onProgress?.(bytes.length, bytes.length, false);
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes.buffer, {
        headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(bytes.length) },
      }));
    } catch (e) { console.warn('[moebius] cache.put failed, continuing uncached:', e); }
  }
  return bytes;
}

// ---------- seeded noise (mulberry32 + Box-Muller) ----------
export function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s |= 0; s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function randn(n, seed) {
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

// ---------- DDIM (scaled_linear betas, eta=0, clip_sample=false) ----------
export function makeDDIM(numSteps, strength = 0.99) {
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
  // Python int(20*0.99)=19, NOT round — use Math.floor to match.
  const initTimestep = Math.min(Math.floor(numSteps * strength), numSteps);
  const timesteps = ts.slice(Math.max(numSteps - initTimestep, 0));
  return { alphasCumprod, timesteps };
}
export function ddimStep(eps, sample, t, prevT, ddim) {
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

// ---------- image <-> tensor helpers (fixed 512) ----------
export function canvasToCHW(canvas) {
  const { data } = canvas.getContext('2d').getImageData(0, 0, IMG, IMG);
  const out = new Float32Array(3 * IMG * IMG);
  const plane = IMG * IMG;
  for (let p = 0; p < plane; p++) {
    out[p] = (data[p * 4] / 255) * 2 - 1;
    out[plane + p] = (data[p * 4 + 1] / 255) * 2 - 1;
    out[2 * plane + p] = (data[p * 4 + 2] / 255) * 2 - 1;
  }
  return out;
}
export function chwToImageData(chw) {
  const plane = IMG * IMG;
  const out = new ImageData(IMG, IMG);
  for (let p = 0; p < plane; p++) {
    for (let c = 0; c < 3; c++) {
      let v = (chw[c * plane + p] + 1) / 2;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      out.data[p * 4 + c] = Math.round(v * 255);
    }
    out.data[p * 4 + 3] = 255;
  }
  return out;
}
// Downsample 512 mask -> 64 latent mask, PyTorch-nearest (top-left of each 8x8 block).
export function maskToLatent(maskBin) {
  const out = new Float32Array(LAT * LAT);
  const r = IMG / LAT;
  for (let y = 0; y < LAT; y++) for (let x = 0; x < LAT; x++) {
    out[y * LAT + x] = maskBin[y * r * IMG + x * r];
  }
  return out;
}

export class MoebiusPipeline {
  constructor() { this.backend = 'unknown'; }
  static configureRuntime(wasmPaths) {
    ort.env.wasm.wasmPaths = wasmPaths;
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;
  }
  async load(modelBase, onProgress) {
    const ep = ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'];
    const opts = { executionProviders: ep, graphOptimizationLevel: 'all' };
    await requestPersistentStorage();
    const get = (file, label, idx) => loadModelBytes(`${modelBase}/${file}`,
      (loaded, total, fromCache) => onProgress?.(
        fromCache ? `${label} (cached, ${idx}/3)` : `Downloading ${label} (${idx}/3)`, loaded, total));
    this.enc = await ort.InferenceSession.create(await get('vae_encoder.onnx', 'VAE encoder', 1), opts);
    this.dec = await ort.InferenceSession.create(await get('vae_decoder.onnx', 'VAE decoder', 2), opts);
    this.unet = await ort.InferenceSession.create(await get('unet.onnx', 'UNet', 3), opts);
    this.backend = ep[0];
  }
  async encode(chw) {
    const t = new ort.Tensor('float32', chw, [1, 3, IMG, IMG]);
    const { moments } = await this.enc.run({ image: t });
    const m = moments.data;
    const out = new Float32Array(4 * LAT * LAT);
    for (let i = 0; i < out.length; i++) out[i] = m[i] * SCALING_FACTOR;
    return out;
  }
  async decode(latent) {
    const scaled = new Float32Array(latent.length);
    for (let i = 0; i < latent.length; i++) scaled[i] = latent[i] / SCALING_FACTOR;
    const t = new ort.Tensor('float32', scaled, [1, 4, LAT, LAT]);
    const { image } = await this.dec.run({ latent: t });
    return chwToImageData(image.data);
  }
  async unetCFG(latents, mask64, maskedLat, t, guidance) {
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
    const out = await this.unet.run({
      latent: new ort.Tensor('float32', nine2, [2, 9, LAT, LAT]),
      timesteps: new ort.Tensor('int64', ts, [2]),
      input_ids: new ort.Tensor('int64', ids, [2, HALF_IDS]),
    });
    const noise = out.noise.data;
    const n = 4 * plane, cfg = new Float32Array(n);
    for (let i = 0; i < n; i++) cfg[i] = noise[i] + guidance * (noise[n + i] - noise[i]);
    return cfg;
  }
  // imageCanvas + maskCanvas must both be 512x512. maskCanvas: painted alpha>0 = hole.
  // Returns a 512x512 canvas with only the masked area replaced (feathered paste-back).
  async run(imageCanvas, maskCanvas, { steps = 20, guidance = 2.5, seed = 42, onProgress } = {}) {
    const ddim = makeDDIM(steps);
    onProgress?.('Encoding image');
    const imgCHW = canvasToCHW(imageCanvas);
    const mctx = maskCanvas.getContext('2d');
    const mdata = mctx.getImageData(0, 0, IMG, IMG).data;
    const maskBin = new Float32Array(IMG * IMG);
    for (let p = 0; p < IMG * IMG; p++) maskBin[p] = mdata[p * 4 + 3] >= 128 ? 1 : 0;
    const maskedCHW = new Float32Array(imgCHW.length);
    const plane = IMG * IMG;
    for (let c = 0; c < 3; c++) for (let p = 0; p < plane; p++) {
      maskedCHW[c * plane + p] = imgCHW[c * plane + p] * (1 - maskBin[p]);
    }
    const mask64 = maskToLatent(maskBin);
    const maskedLat = await this.encode(maskedCHW);
    let latents = randn(4 * plane, seed);
    const off = randn(4, seed ^ 0x9e3779b9);
    for (let c = 0; c < 4; c++) for (let p = 0; p < plane; p++) {
      latents[c * plane + p] += NOISE_OFFSET * off[c];
    }
    const tl = ddim.timesteps;
    for (let i = 0; i < tl.length; i++) {
      const t = tl[i], prevT = i + 1 < tl.length ? tl[i + 1] : -1;
      onProgress?.('Denoising', i + 1, tl.length);
      const eps = await this.unetCFG(latents, mask64, maskedLat, t, guidance);
      latents = ddimStep(eps, latents, t, prevT, ddim);
      await new Promise((r) => setTimeout(r, 0));
    }
    onProgress?.('Decoding');
    const resultData = await this.decode(latents);
    // Feathered paste-back: result*blur(mask) + (1-blur(mask))*original, 3px blur.
    const mc = document.createElement('canvas'); mc.width = mc.height = IMG;
    const mx = mc.getContext('2d');
    const md = new ImageData(IMG, IMG);
    for (let p = 0; p < IMG * IMG; p++) { const v = maskBin[p] * 255; md.data[p*4]=md.data[p*4+1]=md.data[p*4+2]=v; md.data[p*4+3]=255; }
    mx.putImageData(md, 0, 0);
    const blur = document.createElement('canvas'); blur.width = blur.height = IMG;
    const bx = blur.getContext('2d'); bx.filter = 'blur(3px)'; bx.drawImage(mc, 0, 0);
    const blurMask = bx.getImageData(0, 0, IMG, IMG).data;
    const orig = imageCanvas.getContext('2d').getImageData(0, 0, IMG, IMG).data;
    const out = document.createElement('canvas'); out.width = out.height = IMG;
    const blended = new ImageData(IMG, IMG);
    for (let p = 0; p < IMG * IMG; p++) {
      const m = blurMask[p * 4] / 255;
      for (let c = 0; c < 3; c++) blended.data[p*4+c] = Math.round(resultData.data[p*4+c]*m + orig[p*4+c]*(1-m));
      blended.data[p*4+3] = 255;
    }
    out.getContext('2d').putImageData(blended, 0, 0);
    return out;
  }
}
