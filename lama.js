// Big-LaMa fallback inpainting (quantized ONNX, browser).
// Model: othytenk/lama-int4-int8
//   https://huggingface.co/othytenk/lama-int4-int8
//   Weight-only quantized copy of Carve/LaMa-ONNX lama_fp32.onnx (208 MB),
//   int4/int8 weights, 37 MB. Apache-2.0.
//   Recommended file: lama_int4_int8_r4.onnx — same weights, Fourier units
//   rewritten so no tensor has more than 4 dims; runs on WebGPU in Chrome,
//   Safari and Firefox. Use onnxruntime-web 1.30.0 or newer for WebGPU with
//   this file in the original repo's notes; here we use the 1.20.1 runtime
//   pinned for Moebius, with WASM fallback, and session option
//   disable_quant_qdq='1' as documented in the model card.
// Inputs: image float32 [1,3,512,512] RGB 0..1, mask float32 [1,1,512,512] (1 = remove)
// Output: float32 [1,3,512,512] RGB 0..255. Paste back only masked pixels
// (unmasked pixels are not guaranteed unchanged).

export const LAMA_URL = 'https://huggingface.co/othytenk/lama-int4-int8/resolve/main/lama_int4_int8_r4.onnx';

export class LamaInpainter {
  async load(onProgress) {
    onProgress?.('Loading Big-LaMa (quantized, 37 MB)…');
    const { loadModelBytes } = await import('./moebius.js');
    const bytes = await loadModelBytes(LAMA_URL, (l, t) => onProgress?.(`Downloading LaMa (${(l/1e6).toFixed(1)}/${(t/1e6).toFixed(1)} MB)`));
    this.session = await ort.InferenceSession.create(bytes, {
      executionProviders: ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'],
      extra: { session: { disable_quant_qdq: '1' } },
    });
  }
  // imageCanvas + maskCanvas both 512x512; mask alpha>0 = hole. Returns 512 canvas, paste-back only.
  async run(imageCanvas, maskCanvas, onProgress) {
    onProgress?.('LaMa inpainting…');
    const ctx = imageCanvas.getContext('2d');
    const { data } = ctx.getImageData(0, 0, 512, 512);
    const img = new Float32Array(3 * 512 * 512);
    const plane = 512 * 512;
    for (let p = 0; p < plane; p++) {
      img[p] = data[p*4] / 255; img[plane+p] = data[p*4+1] / 255; img[2*plane+p] = data[p*4+2] / 255;
    }
    const mdata = maskCanvas.getContext('2d').getImageData(0, 0, 512, 512).data;
    const mask = new Float32Array(plane);
    for (let p = 0; p < plane; p++) mask[p] = mdata[p*4+3] >= 128 ? 1 : 0;
    const out = await this.session.run({
      image: new ort.Tensor('float32', img, [1, 3, 512, 512]),
      mask: new ort.Tensor('float32', mask, [1, 1, 512, 512]),
    });
    const key = Object.keys(out)[0];
    const res = out[key].data;
    const outCanvas = document.createElement('canvas'); outCanvas.width = outCanvas.height = 512;
    const octx = outCanvas.getContext('2d');
    const imgData = octx.createImageData(512, 512);
    for (let p = 0; p < plane; p++) {
      for (let c = 0; c < 3; c++) {
        // Only masked pixels come from the model; everything else stays original.
        imgData.data[p*4+c] = mask[p] ? Math.max(0, Math.min(255, Math.round(res[c*plane+p]))) : data[p*4+c];
      }
      imgData.data[p*4+3] = 255;
    }
    octx.putImageData(imgData, 0, 0);
    return outCanvas;
  }
}
