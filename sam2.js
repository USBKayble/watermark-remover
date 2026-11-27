// SAM2 Tiny — solid-body mask inside a YOLO box.
// Model: SharpAI/sam2-hiera-tiny-onnx
//   https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx
//   SAM 2.0, 38.9M params, Apache 2.0. Files: encoder.onnx,
//   encoder.with_runtime_opt.ort (WebGPU-optimised), decoder.onnx, config.json.
//   Encoder input: image Float32[1,3,1024,1024] (normalised RGB).
//   Decoder inputs (per the model card — point prompts only in this export,
//   NO box_coords input is documented):
//     image_embed [1,256,64,64], high_res_feats_0 [1,32,256,256],
//     high_res_feats_1 [1,64,128,128], point_coords [1,2,2],
//     point_labels [1,2], mask_input [1,1,256,256], has_mask_input [1]
//   Decoder outputs: masks [1,3,256,256], iou_predictions [1,3].
//   Typical: encoder 2-3s WebGPU, decoder 0.1-0.5s per prompt.
//
// How this module uses it (the "solid body within the box" step):
//   1. Prompt the decoder with the box CENTRE as a positive point
//      (plus the documented padding point), exactly as the model card example does.
//   2. Pick the candidate mask with the highest IoU prediction.
//   3. INTERSECT that mask with the (slightly dilated) YOLO box, so the mask
//      cannot leak outside the detected watermark region. That intersection is
//      what makes this a body-inside-the-box, not a whole-image segmentation.
//   4. If SAM2 fails or returns an empty mask, the caller falls back to the
//      edge/alpha refinement in app.js — never to a plain rectangle.

export const SAM2_BASE = 'https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx/resolve/main';
const SIZE = 1024, MASK_SIZE = 256;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

export class Sam2Segmenter {
  async load(onProgress) {
    onProgress?.('Loading SAM2 Tiny encoder (~150 MB)…');
    const opts = { executionProviders: ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'] };
    const { loadModelBytes } = await import('./moebius.js');
    // Try the WebGPU-optimised .ort encoder first, fall back to plain encoder.onnx.
    let encBytes;
    try {
      encBytes = await loadModelBytes(`${SAM2_BASE}/encoder.with_runtime_opt.ort`,
        (l, t) => onProgress?.(`Downloading SAM2 encoder (${(l/1e6).toFixed(1)}/${(t/1e6).toFixed(1)} MB)`));
      this.enc = await ort.InferenceSession.create(encBytes, { ...opts, graphOptimizationLevel: 'disabled' });
    } catch (e) {
      console.warn('[sam2] .ort encoder failed, trying encoder.onnx:', e);
      encBytes = await loadModelBytes(`${SAM2_BASE}/encoder.onnx`,
        (l, t) => onProgress?.(`Downloading SAM2 encoder.onnx (${(l/1e6).toFixed(1)}/${(t/1e6).toFixed(1)} MB)`));
      this.enc = await ort.InferenceSession.create(encBytes, opts);
    }
    onProgress?.('Loading SAM2 decoder…');
    const decBytes = await loadModelBytes(`${SAM2_BASE}/decoder.onnx`);
    this.dec = await ort.InferenceSession.create(decBytes, opts);
    this.backend = opts.executionProviders[0];
    this.embeddings = null;
  }
  // Encode once per image. image: canvas/image, srcW/srcH original size.
  async encode(image, srcW, srcH) {
    const scale = Math.min(SIZE / srcW, SIZE / srcH);
    const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
    const x = Math.floor((SIZE - w) / 2), y = Math.floor((SIZE - h) / 2);
    const c = document.createElement('canvas'); c.width = c.height = SIZE;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.drawImage(image, x, y, w, h);
    const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
    const input = new Float32Array(3 * SIZE * SIZE);
    const plane = SIZE * SIZE;
    for (let p = 0; p < plane; p++) {
      input[p] = (data[p*4]/255 - MEAN[0]) / STD[0];
      input[plane+p] = (data[p*4+1]/255 - MEAN[1]) / STD[1];
      input[2*plane+p] = (data[p*4+2]/255 - MEAN[2]) / STD[2];
    }
    const out = await this.enc.run({ image: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) });
    this.embeddings = out;
    this.encodeRect = { x, y, w, h, scale };
  }
  // box: {x,y,w,h} in ORIGINAL image pixels. Returns a Uint8 mask at original
  // resolution (1 = solid body inside the box), or null if nothing was found.
  async segmentBox(box, srcW, srcH) {
    if (!this.embeddings) throw new Error('SAM2 encoder has not run for this image.');
    const r = this.encodeRect;
    // Centre point, mapped into the 1024 encoder space.
    const cx = r.x + (box.x + box.w / 2) * r.scale;
    const cy = r.y + (box.y + box.h / 2) * r.scale;
    const out = await this.dec.run({
      image_embed: this.embeddings.image_embed,
      high_res_feats_0: this.embeddings.high_res_feats_0,
      high_res_feats_1: this.embeddings.high_res_feats_1,
      point_coords: new ort.Tensor('float32', [cx, cy, 0, 0], [1, 2, 2]),
      point_labels: new ort.Tensor('float32', [1, -1], [1, 2]),
      mask_input: new ort.Tensor('float32', new Float32Array(MASK_SIZE * MASK_SIZE), [1, 1, MASK_SIZE, MASK_SIZE]),
      has_mask_input: new ort.Tensor('float32', [0], [1]),
    });
    const masks = out.masks.data, ious = out.iou_predictions.data;
    let best = 0;
    for (let i = 1; i < 3; i++) if (ious[i] > ious[best]) best = i;
    if (ious[best] < 0.3) return null; // no confident solid body in this box
    const plane = MASK_SIZE * MASK_SIZE;
    const bestMask = masks.subarray(best * plane, (best + 1) * plane);
    // Upsample 256 -> original size, intersect with the dilated YOLO box.
    const result = new Uint8Array(srcW * srcH);
    const dil = 4; // px, original scale
    for (let py = 0; py < srcH; py++) {
      for (let px = 0; px < srcW; px++) {
        if (px < box.x - dil || px >= box.x + box.w + dil || py < box.y - dil || py >= box.y + box.h + dil) continue;
        const mx = Math.min(MASK_SIZE - 1, Math.floor(((r.x + px * r.scale) / SIZE) * MASK_SIZE));
        const my = Math.min(MASK_SIZE - 1, Math.floor(((r.y + py * r.scale) / SIZE) * MASK_SIZE));
        if (bestMask[my * MASK_SIZE + mx] > 0) result[py * srcW + px] = 1;
      }
    }
    let count = 0; for (const v of result) count += v;
    return count > 20 ? result : null;
  }
}
