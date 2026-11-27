// YOLO26 watermark detection, run directly with onnxruntime-web.
// Model: ayan4m1/Watermark-Detection-YOLO26-ONNX
//   https://huggingface.co/ayan4m1/Watermark-Detection-YOLO26-ONNX
//   WebGPU-compatible fine-tune of YOLO26, trained to detect watermarks.
//   Licence: AGPL-3.0 (Ultralytics YOLO26 base) — see README.
//   Files: onnx/model.onnx (fp32), onnx/model_fp16.onnx, preprocessor_config.json, config.json
//   Single class: 0 = watermark.
// Preprocessor (preprocessor_config.json, verified 2026-11-27):
//   do_resize: longest edge 640, do_pad: pad to 640, do_rescale: 1/255, do_normalize: false.
//   This module does that preprocessing itself (letterbox, grey 114 padding, the
//   Ultralytics convention) so the box mapping back to the original image is exact.
// Output (per the model card example): rows [xCenter, yCenter, width, height,
// watermarkProbability]. YOLO26 is NMS-free / end-to-end, up to 300 rows.
// The example code transposes output0; this module handles both [1,N,5] and [1,5,N]
// layouts, and applies a sigmoid only if the scores do not already look like
// probabilities (values outside [0,1]). That layout/scale handling is NOT yet
// verified against a live run — see README "Not yet verified".

export const YOLO_BASE = 'https://huggingface.co/ayan4m1/Watermark-Detection-YOLO26-ONNX/resolve/main';
export const YOLO_URL = `${YOLO_BASE}/onnx/model.onnx`;
const SIZE = 640;

function letterbox(img, srcW, srcH) {
  const scale = Math.min(SIZE / srcW, SIZE / srcH);
  const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
  const x = Math.floor((SIZE - w) / 2), y = Math.floor((SIZE - h) / 2);
  const c = document.createElement('canvas'); c.width = c.height = SIZE;
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgb(114,114,114)'; ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(img, x, y, w, h);
  return { canvas: c, rect: { x, y, w, h, scale } };
}

export class YoloWatermarkDetector {
  async load(onProgress) {
    onProgress?.('Loading YOLO26 detector (15 MB)…');
    const opts = { executionProviders: ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'] };
    // Reuse the shared Cache Storage helper from moebius.js so the 15 MB file is cached.
    const { loadModelBytes } = await import('./moebius.js');
    const bytes = await loadModelBytes(YOLO_URL, (l, t) => onProgress?.(`Downloading YOLO26 (${(l/1e6).toFixed(1)}/${(t/1e6).toFixed(1)} MB)`));
    this.session = await ort.InferenceSession.create(bytes, opts);
    this.backend = opts.executionProviders[0];
  }
  // image: HTMLImageElement / canvas. Returns [{x,y,w,h,score}] in ORIGINAL image pixels.
  async detect(image, srcW, srcH, threshold = 0.5, log) {
    const { canvas, rect } = letterbox(image, srcW, srcH);
    const { data } = canvas.getContext('2d').getImageData(0, 0, SIZE, SIZE);
    const input = new Float32Array(3 * SIZE * SIZE);
    const plane = SIZE * SIZE;
    for (let p = 0; p < plane; p++) {
      input[p] = data[p * 4] / 255;
      input[plane + p] = data[p * 4 + 1] / 255;
      input[2 * plane + p] = data[p * 4 + 2] / 255;
    }
    const out = await this.session.run({ images: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) });
    const key = Object.keys(out)[0];
    const tensor = out[key];
    log?.(`YOLO output "${key}" dims=[${tensor.dims.join(',')}]`);
    const d = tensor.dims, arr = tensor.data;
    let rows = [];
    if (d.length === 3 && d[2] === 5) {
      for (let i = 0; i < d[1]; i++) rows.push([arr[i*5], arr[i*5+1], arr[i*5+2], arr[i*5+3], arr[i*5+4]]);
    } else if (d.length === 3 && d[1] === 5) {
      const n = d[2];
      for (let i = 0; i < n; i++) rows.push([arr[i], arr[n+i], arr[2*n+i], arr[3*n+i], arr[4*n+i]]);
    } else if (d.length === 2 && d[1] === 5) {
      for (let i = 0; i < d[0]; i++) rows.push([arr[i*5], arr[i*5+1], arr[i*5+2], arr[i*5+3], arr[i*5+4]]);
    } else {
      throw new Error(`Unexpected YOLO output shape [${d.join(',')}] — see log, manual brush is the fallback.`);
    }
    const boxes = [];
    for (const [cx, cy, w, h, rawScore] of rows) {
      let score = rawScore;
      if (score < 0 || score > 1) score = 1 / (1 + Math.exp(-rawScore)); // logits -> probability
      if (!(score >= threshold)) continue;
      // Coordinates: HF example gives centre/size; assume they are in the 640 input
      // space if > 1.5, otherwise normalised 0..1. Convert via the letterbox rect.
      let cxPx = cx, cyPx = cy, wPx = w, hPx = h;
      if (cx <= 1.5 && cy <= 1.5 && w <= 1.5 && h <= 1.5) { cxPx = cx*SIZE; cyPx = cy*SIZE; wPx = w*SIZE; hPx = h*SIZE; }
      const x = (cxPx - wPx / 2 - rect.x) / rect.scale;
      const y = (cyPx - hPx / 2 - rect.y) / rect.scale;
      boxes.push({
        x: Math.max(0, x), y: Math.max(0, y),
        w: Math.min(srcW, wPx / rect.scale), h: Math.min(srcH, hPx / rect.scale),
        score,
      });
    }
    // Deduplicate near-identical boxes (YOLO26 is NMS-free; keep the highest score).
    boxes.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const b of boxes) {
      if (kept.some(k => {
        const ix = Math.max(0, Math.min(b.x+b.w, k.x+k.w) - Math.max(b.x, k.x));
        const iy = Math.max(0, Math.min(b.y+b.h, k.y+k.h) - Math.max(b.y, k.y));
        const inter = ix*iy, union = b.w*b.h + k.w*k.h - inter;
        return union > 0 && inter / union > 0.5;
      })) continue;
      kept.push(b);
    }
    return kept;
  }
}
