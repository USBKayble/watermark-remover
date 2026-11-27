# Watermark Remover — browser-only, v1 framework

A static web tool that removes generic watermarks from images, entirely in the
browser. No backend, no server upload. The image never leaves the machine;
the only network traffic is downloading model weights from Hugging Face (and
the onnxruntime-web CDN) on first use, then caching them in the browser.

**Only use on images you own or have permission to edit.** Removing a
watermark does not change the copyright status of the underlying content.

## How to run

```bash
cd ~/workspace/watermark-remover
python3 -m http.server 8000
# open http://localhost:8000/ in a recent Chrome / Edge / Safari
```

A plain `file://` open will not work reliably (ES modules + Cache Storage
need an http origin). No build step, no `npm install`. A WebGPU-capable
browser is strongly recommended — without WebGPU everything falls back to
WASM/CPU and will be much slower.

## How to use

1. **Upload** — drag-drop, paste (Ctrl/⌘+V), or choose a file. PNG / JPG / WebP.
2. **Auto-detect** — YOLO26 finds watermark boxes (threshold slider, default 0.50).
   Dismiss wrong boxes with one click.
3. **Review mask** — red overlay. SAM2 finds the solid body *inside* each box
   (graphics/logos); text also gets an edge/alpha refinement inside the box.
   Brush add/erase is the manual fallback. Masks are dilated 6 px and
   feathered at paste-back.
4. **Remove** — Moebius (primary) or Big-LaMa (fallback). Work is done on a
   crop around the mask, at 512×512, and only masked pixels are pasted back.
   "Run a second pass" repeats with the same mask.
5. **Download** — PNG at the original resolution. Drag the slider to compare
   before / after.

## Architecture

```
image ──► YOLO26 (box, 640px) ──► SAM2 Tiny (solid body in box, point prompt
              │                    + box intersection)
              │                  ──► edge/alpha refinement (text / faint marks)
              └─► manual brush ──► union mask ──► dilate 6px
                                              │
                                   crop around mask (+padding, square, 512)
                                              │
                                   Moebius (primary)  OR  Big-LaMa (fallback)
                                              │
                                   paste back ONLY masked pixels, feathered 3px
                                              ▼
                                   result canvas (original resolution)
```

### 1. Auto-detection — YOLO26

- Model: `ayan4m1/Watermark-Detection-YOLO26-ONNX`
  - https://huggingface.co/ayan4m1/Watermark-Detection-YOLO26-ONNX
  - WebGPU-compatible fine-tune of YOLO26 trained to detect watermarks.
  - Single class: `0 = watermark`. Files: `onnx/model.onnx` (fp32),
    `onnx/model_fp16.onnx`, `preprocessor_config.json`, `config.json`.
  - Total repo size ~15 MB (HF API, 2026-11-27).
  - **Licence: AGPL-3.0** (Ultralytics YOLO26 base). That is the most
    restrictive licence in this stack — see "Licences" below.
- Preprocessor (verified from `preprocessor_config.json`): resize longest
  edge to 640, pad to 640, rescale 1/255, no normalisation. `yolo.js` does
  this letterboxing itself (grey 114 padding, Ultralytics convention) so
  the box mapping back to the original image is exact.
- Output (per the model card example): rows
  `[xCenter, yCenter, width, height, watermarkProbability]`, threshold 0.5.
  YOLO26 is NMS-free / end-to-end, up to 300 rows. `yolo.js` handles both
  `[1,N,5]` and `[1,5,N]` layouts and applies a sigmoid only if scores do
  not already look like probabilities.

### 2. Masking — SAM2 Tiny for graphics, edge refinement for text

- Model: `SharpAI/sam2-hiera-tiny-onnx`
  - https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx
  - SAM 2.0, 38.9M params, Apache 2.0. Files: `encoder.onnx`,
    `encoder.with_runtime_opt.ort` (WebGPU-optimised), `decoder.onnx`,
    `config.json`. Total repo ~289 MB (HF API).
  - Encoder: `image` Float32 `[1,3,1024,1024]` (normalised RGB) →
    `image_embed`, `high_res_feats_0`, `high_res_feats_1`.
    Typical encoder 2–3 s on WebGPU.
  - Decoder: `masks` `[1,3,256,256]`, `iou_predictions` `[1,3]`.
    Typical decoder 0.1–0.5 s per prompt.
- **Important limitation, found while building:** the SharpAI ONNX export
  documents **point prompts only** (`point_coords` / `point_labels`) — no
  `box_coords` input is listed in its README. So `sam2.js` does *not*
  pretend to send a native box prompt. It prompts with the box **centre**
  as a positive point (exactly as the model card example does), picks the
  candidate mask with the highest IoU, and then **intersects that mask
  with the dilated YOLO box**. That intersection is the "solid body within
  the box" step: SAM finds the shape, the box bounds where it may apply.
  If SAM returns no confident mask (best IoU < 0.3) or fails to load, the
  box falls back to the edge/alpha refinement below.
- Text / faint marks: there is **no PP-OCR model bundled** in v1 — an OCR
  ONNX build was judged too heavy to add untested. Instead, `app.js`
  refines inside the box by marking pixels that differ strongly in
  luminance/saturation from the box's border-ring background. This is a
  **heuristic, not OCR**, and the UI says so. It catches thin strokes
  SAM may miss; it can also catch background texture, which is why the
  user can brush-erase it. A real PP-OCR / glyph-mask stage is the
  obvious next step after the framework is proven.
- SAM2 struggles on very faint semi-transparent logos (no solid edge to
  find). For those, the mask is the union of SAM + edge refinement,
  dilated 6 px — deliberately inpainting a little too much rather than
  leaving a faint logo edge, which is what ClearPix left behind.
- No plain rectangle is ever used as the final mask.

### 3. Inpainting — Moebius (primary)

- Official model: `hustvl/Moebius`
  - https://huggingface.co/hustvl/Moebius
  - Code: https://github.com/hustvl/Moebius
  - Paper: arXiv 2606.19195, "Moebius: 0.2B Lightweight Image Inpainting
    Framework with 10B-Level Performance" (HUST / vivo AI Lab, ECCV'26).
  - 0.22B params. Weights MIT, code Apache 2.0.
- Browser ONNX build: `simonw/Moebius-ONNX`
  - https://huggingface.co/simonw/Moebius-ONNX
  - Live demo: https://simonw.github.io/moebius-web/
  - Source: https://github.com/simonw/moebius-web
  - The pipeline in `moebius.js` is an original implementation following
    that repo's documented pipeline (`web/src/pipeline.ts`, `ddim.ts`,
    `imaging.ts`, `modelcache.ts` — read, not copied, per the build notes).
    The constants below must match exactly:
    - VAE `scaling_factor = 0.13025` (NOT the usual SD 0.18215).
      Encode: `latent = mean(moments[:, :4]) * 0.13025`.
      Decode: feed `latent / 0.13025`.
    - 9-channel UNet input:
      `concat([noisy_latent(4), mask(1), masked_image_latent(4)], dim=1)`.
    - Scheduler: DDIM, `beta_start=0.00085`, `beta_end=0.012`,
      `scaled_linear`, 1000 train steps, `clip_sample=false`.
    - 20 steps, strength ≈ 0.99 ⇒ 19 actual steps
      (Python `int(20*0.99)=19`, not rounding).
    - CFG: batch 2, `input_ids` `[10..19]` = unconditional,
      `[0..9]` = conditional, guidance default 2.5, noise offset 0.0357.
    - Fixed 512×512 (cross-attention position embedding is tied to it).
  - Files (fp32): `unet.onnx` ~907 MB, `vae_encoder.onnx` ~137 MB,
    `vae_decoder.onnx` ~198 MB — **~1.27 GB first download**
    (simonw README), then cached in Cache Storage under the stable
    Hugging Face resolve URL. Models load lazily, only when Remove is
    clicked, with byte progress shown.
- Why Moebius instead of ClearPix's MI-GAN: MI-GAN is ~29 MB at fixed
  512 px and smears texture; Moebius is a 0.22B diffusion model that
  reconstructs structure. Working on a crop (not the whole image) and
  pasting back only masked pixels is what fixes the blur.

### 4. Inpainting fallback — Big-LaMa (quantized)

- Model: `othytenk/lama-int4-int8`
  - https://huggingface.co/othytenk/lama-int4-int8
  - Weight-only quantized copy of `Carve/LaMa-ONNX` `lama_fp32.onnx`
    (208 MB), int4/int8 weights, 37 MB. Apache-2.0.
  - Recommended file: `lama_int4_int8_r4.onnx` (Fourier units rewritten
    so no tensor has more than 4 dims; runs on WebGPU in Chrome, Safari
    and Firefox). Session option `disable_quant_qdq='1'` as documented
    in the model card.
  - Inputs: `image` float32 `[1,3,512,512]` RGB 0..1, `mask` float32
    `[1,1,512,512]` (1 = remove). Output 0..255. Only masked pixels
    are taken from the model output.
  - Use this if Moebius fails to load, is too heavy for the machine, or
    for a fast first pass. LaMa is still the best pure-background
    inpainting option at low VRAM, but it blurs on large/complex masks —
    that is exactly the failure Moebius is meant to fix.

## Files

| File | What |
| --- | --- |
| `index.html` | UI: steps 1–5, status panel, before/after slider, download |
| `styles.css` | Dark, plain styling |
| `app.js` | UI logic, YOLO/SAM orchestration, mask brush, crop + paste-back |
| `moebius.js` | Moebius DDIM pipeline, VAE, Cache Storage model loader |
| `yolo.js` | YOLO26 detection via onnxruntime-web (direct, no Transformers.js) |
| `sam2.js` | SAM2 Tiny encoder/decoder, box-centre prompt + box intersection |
| `lama.js` | Big-LaMa quantized fallback inpainting |
| `README.md` | This file |

No build step, no backend, no `node_modules`. The only external code is
`onnxruntime-web@1.20.1` from jsDelivr (global `ort`, same version as
simonw/moebius-web's `package.json`).

## Licences

| Component | Licence | Note |
| --- | --- | --- |
| Moebius weights | MIT | hustvl/Moebius |
| Moebius code / ONNX conversion | Apache 2.0 | simonw/Moebius-ONNX |
| SAM2 Tiny ONNX | Apache 2.0 | SharpAI/sam2-hiera-tiny-onnx |
| Big-LaMa (quantized) | Apache 2.0 | othytenk/lama-int4-int8 |
| YOLO26 watermark detector | **AGPL-3.0** | ayan4m1/Watermark-Detection-YOLO26-ONNX (Ultralytics base). AGPL applies to that model; if this tool were ever distributed commercially, the YOLO component would need replacing (e.g. Grounding DINO + SAM2, both Apache-2.0) or the AGPL terms complied with. For personal use by Kaleb's friend this is fine. |
| onnxruntime-web | MIT | Microsoft |
| This project's own code (`index.html`, `app.js`, etc.) | — | Written for this project; Moebius pipeline constants follow simonw/moebius-web's documented pipeline (read, not copied — see build notes in the delivery report). |

## Known limits / not yet verified

- **No live end-to-end test has been run.** No test image with a real
  watermark was available, and the full 1.27 GB Moebius set was *not*
  downloaded on the build VM. What was verified: all model URLs resolve
  (HF API listings, file names, sizes — see below), the simonw pipeline
  constants were read from the repo, and the site loads/serves locally
  without JS errors (see "Verification" in the delivery report).
- **YOLO output layout / coordinate scale is not yet verified live.**
  The model card example shows rows
  `[xCenter, yCenter, width, height, watermarkProbability]` and a 0.5
  threshold. `yolo.js` handles both `[1,N,5]` and `[1,5,N]` and both
  normalised and pixel coordinates, logs the actual output shape to the
  on-page log, and applies a sigmoid only if scores are outside [0,1].
  The first real test image will confirm which layout it actually is —
  if boxes land in the wrong place, that is the first thing to fix.
- **SAM2 box prompt:** the SharpAI export documents point prompts only.
  This build uses centre-point + box intersection (see above). A native
  box prompt, or a SAM3 text prompt (`"watermark logo"`), would be a
  server-side HQ upgrade, not a browser one.
- **Text masking is a heuristic, not OCR.** See §2. PP-OCR / glyph-level
  masking is the next model to add once the framework is proven.
- **Moebius is fixed 512×512.** Large watermarks are handled by cropping
  to the mask region; a watermark covering most of a very large image
  will be downscaled to 512 for the fill and upscaled back for paste —
  some softness is expected there. Tiled / full-image watermarks are
  out of scope for v1.
- **First load is ~1.27 GB (Moebius) + ~150 MB (SAM2 encoder) + 15 MB
  (YOLO).** Cache Storage persists across visits, but browsers may evict
  it under storage pressure. LaMa fallback is 37 MB.
- **SAM2 struggles on very faint semi-transparent logos** (no solid
  edge). Dilate + union with edge refinement mitigates, does not solve.
- **WebGPU required for usable speed.** WASM fallback works but Moebius
  19 DDIM steps on CPU will be very slow.
- **No video.** Images only (PNG/JPG/WebP).

## Verification performed (2026-11-27)

- HF API listings checked for all four models: file names, repo SHAs,
  licences, total sizes — Moebius-ONNX (files `unet.onnx`,
  `vae_encoder.onnx`, `vae_decoder.onnx`), YOLO26-ONNX (`onnx/model.onnx`,
  `onnx/model_fp16.onnx`, `preprocessor_config.json`, `config.json`),
  SAM2 (`encoder.onnx`, `encoder.with_runtime_opt.ort`, `decoder.onnx`,
  `config.json`), LaMa int4/int8 (`lama_int4_int8_r4.onnx`).
  Moebius `unet.onnx` HEAD returned HTTP 200 (302 to HF CDN).
- `preprocessor_config.json` (YOLO): longest edge 640, pad 640,
  rescale 1/255, no normalise. `config.json` (SAM2): image 1024, mask 256.
- simonw/moebius-web repo read (pipeline, DDIM, imaging, modelcache,
  main, package.json, README): constants above match the task spec.
- Local static server + headless load check: see delivery report.

## Next steps (not done — fine-tuning is explicitly out of scope for v1)

1. Test on a real watermarked image (own / licensed) in a WebGPU
   browser; confirm YOLO box placement, SAM mask quality, Moebius fill.
2. Add PP-OCR / glyph masking for text, replacing the edge heuristic.
3. Fine-tune YOLO26-seg (direct mask, no SAM) or the SegFormer
   `watermark-segmentation` model on synthetic watermark pairs once the
   framework is proven — only then, as Kaleb said.
4. Optional: quantize Moebius UNet to fp16 (halves the 907 MB download;
   the simonw notes warn fp16 can reduce quality in the lambda layers
   and is unstable for this VAE — validate before use).
