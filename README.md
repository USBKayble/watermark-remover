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

Live: https://usbkayble.github.io/watermark-remover/

A plain `file://` open will not work reliably (Web Worker + Cache Storage
need an http origin). No build step, no `npm install`. A WebGPU-capable
browser is strongly recommended — without WebGPU everything falls back to
single-threaded WASM/CPU and will be much slower.

## How to use

1. **Upload** — drag-drop, paste (Ctrl/⌘+V), or choose a file. PNG / JPG / WebP.
   A locally generated sample image is available from the Upload card if you
   just want to try the flow.
2. **Auto-detect** — YOLO26 finds watermark boxes (threshold slider, default 0.50).
   Dismiss wrong boxes from the list (the mask is rebuilt in the worker).
3. **Refine mask** — red overlay. FastSAM segments the whole image into
   instances in one run and the mask is assembled from the instances that
   match each YOLO box (small glyph-sized pieces, or an instance whose box
   roughly equals the box for a solid logo) — never clipped to the box, so
   a box that doesn't fully cover the watermark no longer limits the mask.
   A high-pass stroke refinement is the fallback for boxes FastSAM
   matches nothing on. Brush add/erase is the manual fallback. Masks are
   dilated 3 px and feathered at paste-back.
4. **Remove & download** — Big-LaMa, the only inpainting engine. Work is
   done on a crop around the mask, at 512×512, and only masked pixels are
   pasted back. "Second pass" repeats with the same mask on the current result.
   Download is a PNG at the original resolution. Drag the divider to compare
   before / after; zoom Fit / 100% / + / −.

Esc cancels a running job. The page stays responsive while a job runs — see
"Architecture" below.

## Architecture — Web Worker (since 2026-11-27)

The first version ran everything on the main thread, and the page froze
while processing. All model work now runs in a dedicated **classic Web
Worker** (`worker.js`); the main thread (`app.js`) only does upload, canvas
display, brush painting, the before/after slider and download.

```
main thread (app.js)                  worker.js (classic worker)
  upload / paste / drop                 importScripts(onnxruntime-web 1.27.0)
  canvases: base / result /             YOLO26 (box, 640px)
    mask overlay / boxes                FastSAM (instances, 1024px; stroke
  brush (small strokes only)              refinement as fallback)
  before/after divider + zoom           dilate, crop 512, paste-back feather
  download PNG                          Big-LaMa
       │  {id, type, payload}  ────────▶  (typed messages, transferables)
       ◀── {id, type: 'progress' | 'log' | 'model-status' | 'result' | 'error'}
```

- **Classic worker, not a module worker.** GitHub Pages sends no COOP/COEP,
  so `self.crossOriginIsolated` is false and SharedArrayBuffer is
  unavailable. The worker does **not** use SAB, does **not** need
  cross-origin isolation, and there is **no coi-serviceworker**. WASM runs
  single-threaded (`ort.env.wasm.numThreads = 1`); WebGPU is the fast path
  and needs no SAB. If WebGPU is unavailable inside the worker, the runtime
  falls back to WASM and the UI badge says so — it does not crash.
- **onnxruntime-web loads inside the worker only**, via
  `importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/ort.webgpu.min.js')`.
  The main thread loads no ort script and holds no `ort` global.
- **Protocol:** typed messages `{id, type, payload}` with progress events
  `{type:'progress', stage, done, total, message}`, log events, per-model
  status events, result events (big buffers sent back with transfer lists,
  not copied), and error events. Cancel is cooperative: the main thread
  sends `{type:'cancel'}`, the worker aborts at the next checkpoint
  (between boxes / loop chunks); a job stuck inside a single
  `session.run()` finishes that call first, then aborts. Cancelling does
  **not** terminate the worker, so already-downloaded models stay loaded.
- **No DOM in the worker.** All image work is on typed arrays
  (bilinear resize, nearest mask resize, separable box blur for feathering).
  The worker never touches `document` or a canvas.
- **Model loading stays lazy + cached** (Cache Storage is accessible in
  workers; same `loadModelBytes` helper, now in the worker). Models load
  only when first needed for a job.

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
  edge to 640, pad to 640, rescale 1/255, no normalisation. The worker does
  this letterboxing itself (grey 114 padding, Ultralytics convention) so
  the box mapping back to the original image is exact.
- **Fixed 640 input, tiled detection (2026-11-28):** the ONNX graph has a
  fixed input `[1,3,640,640]` and output `[1,300,6]` — the size cannot be
  raised. Instead, images with a side over 1280px are detected per tile:
  1280px tiles with 256px overlap (tile grows so the grid stays ≤3×3),
  boxes merged with a global IoU 0.5 NMS. Verified locally Nov 28 on the
  real comic (2x upscale, full-res tiles): whole-frame score 0.68, tiled
  0.79; tight 640 crop 0.80 vs 0.67 at native size. Images ≤1280 run as
  one tile, unchanged.
- **Hybrid whole-frame + tiles (2026-11-28, worker 2026-11-28k):** tiles-only
  regressed large watermarks in live testing — a diagonal spanning the
  frame gets cut into fragments, some scoring below threshold, so the
  4096 sample lost its left half (mask 543k px vs 765k px single-run).
  The whole-frame run now always happens first, with tiles added on top;
  all boxes merge with one global NMS. Note: detection used to run on a
  ≤2048 working copy, which shrank the tiled gain (on the 2x comic the
  live tiled box scored 0.56 vs 0.68 whole-frame). The 2048 cap was
  removed Nov 28 at Kaleb's request — detection and masking now run at
  full resolution, so the local full-res numbers apply again. Tradeoff:
  the mask job builds several full-res Float32 planes, so a ~48MP photo
  needs ~1GB transiently in the worker; typical 12MP phone photos are
  ~240MB and fine.
- **LIVE FIX 2026-11-27:** the ONNX model actually returns `[1,300,6]`,
  not the card's `[1,300,5]`. The 6th column is the class id. The worker
  accepts 5- or 6-column rows in `[1,N,C]`, `[1,C,N]` or `[N,C]` layout,
  and detects whether the first four numbers are centre/size
  `[cx,cy,w,h]` or corners `[x1,y1,x2,y2]` by scoring which interpretation
  gives sane boxes on the top rows, logging the raw rows and the chosen
  format. YOLO26 is NMS-free / end-to-end, up to 300 rows; near-duplicate
  boxes are deduplicated (IoU > 0.5, keep highest score).

### 2. Masking — FastSAM instances (since 2026-11-28), stroke as fallback

- **FastSAM (Auto mode, primary):** `anakhiu/fastsam-onnx`
  - https://huggingface.co/anakhiu/fastsam-onnx
  - FastSAM-s = YOLOv8s-seg, 11.8M params, ~47.6 MB, Apache-2.0.
    Input `images` Float32 `[1,3,1024,1024]` 0..1, letterboxed top-left,
    pad 114/255. Outputs `output0` `[1,37,21504]` (rows 0-3 box xywh in
    1024-space, row 4 score with sigmoid already applied, rows 5-36 = 32
    mask coefficients) and `output1` `[1,32,256,256]` prototypes.
    Instance mask = sigmoid(sum coeff_i * proto_i), cropped to the
    instance box, mapped back through the letterbox scale.
  - Selection per YOLO box: a glyph-sized instance (bbox w and h each
    <= 30% of the box's) or an instance whose bbox roughly equals the box
    (IoU >= 0.5, solid logo). Background shapes inside the box fail both:
    on a replica of the sample the circle is 45% of the box width with
    IoU 0.26, the rectangle 57% with IoU 0.11. The instance must also
    touch the box (expanded 5% per side, so glyphs straddling its edge
    still count) — but that alone was not enough: live test 2026-11-28d
    matched 63 of 65 instances and the sample's title and caption were
    still masked, because the box genuinely contains them. So glyph-sized
    instances also pass an opacity test: the 75th percentile of the
    instance's pixels' implied alpha against a radius-25 local blur
    must be < 0.75 (watermark = blend toward the background, opaque
    text = 1.0; measured on the exact sample image 2026-11-28: watermark
    median 0.38, p90 0.62; title/caption median 1.00). The statistic is
    the 75th percentile, not the median: a thin 28px caption stroke is
    mostly edge pixels at 4px/prototype resolution, and edge pixels read
    as a low implied alpha, which dragged the median under 0.75 and kept
    the caption masked in the 2026-11-28e live test (title clean, caption
    still masked). An opaque mark always has SOME fully-opaque interior
    pixels, so its upper quartile is ~1.0; a semi-transparent mark has
    none. The sample is the maximum implied alpha over each 4px
    prototype block, not the centre pixel: a block crossed by an opaque
    stroke always contains an interior pixel, so the block maximum reads
    ~1.0, while a semi-transparent mark's maximum stays at its own alpha
    (measured 2026-11-28 on the exact sample image, per-block max, 75th
    percentile: caption/title 1.00, watermark 0.57, p90 0.65). The centre
    sample still left 6 caption letters masked in the 2026-11-28f live
    test, so the block maximum is the 2026-11-28g fix, re-test running.
    Solid logos are exempt from the opacity test. The mask is assembled per instance and is **never
    clipped to the YOLO box** — the box only picks instances, it does
    not bound them. Verified locally 2026-11-28 (onnxruntime 1.32,
    replica sample): 57 instances after score>0.5 + NMS 0.5; circle as
    one instance, diagonal text as per-letter instances. Masks are
    computed only inside each instance's own box in prototype space, so
    per-letter assembly is cheap. Live test 2026-11-28 (worker
    2026-11-28b, cloud browser, WASM): 65 instances, box mask 41,520 px
    (64 instances), total 70,124 px (8.9%) — diagonal text fully covered
    including the final K, rectangle and circle interiors clean, no stray
    red on gradient. Mask edges are stepped/blocky with a few-px halo:
    prototypes are 256x256, so each mask pixel is a 4px block at scale 1,
    plus the final 3px dilate.
  - If FastSAM matches no instance for a box, that box falls back to
    the stroke mask below; if FastSAM fails to load/run, the whole job
    falls back to the stroke mask. A FastSAM mask is never unioned with the stroke mask —
    the model mask is already the mask, and unioning the heuristic back
    in would re-add the edge bands.
- Text / faint marks: there is **no PP-OCR model bundled** in v1 — an OCR
  ONNX build was judged too heavy to add untested. Instead, the worker
  builds a stroke mask by high-pass: pixels whose luminance/saturation
  differ strongly from a radius-9 local blur of themselves. This is a
  **heuristic, not OCR**, and the UI says so. It catches thin strokes
  SAM may miss; it can also catch background texture, which is why the
  user can brush-erase it. A real PP-OCR / glyph-mask stage is the
  obvious next step after the framework is proven.
- **2026-11-28 fix — the old edge mask was a solid fill:** the first
  version compared every pixel to the *median* luminance of the box's
  border ring. On a gradient background whole areas differed by >28 and
  were flagged solid, and saturated shapes were flagged solid too. Live
  test on the sample image: 190,875 px (24.3% of the image, 67% of the
  box) — a solid orange polygon over plain gradient, a solid red
  rectangle over the purple rectangle, a solid cap over the blue circle —
  The high-pass version flags
  only stroke edges and shape boundaries (flat interiors match their own
  local blur), dilates 3 px to fill the stroke, drops specks < 12 px, and
  the final mask dilate is 3 px (was 6). **Live re-test 2026-11-28
  (worker 2026-11-28a): 57,460 px (7.3%)** — the solid fills are gone,
  but the diagonal text is still only patchy (SAMP and W covered, LE and
  ATERMARK missed) and solid edge bands remain on the rectangle's
  top/left edges and the circle's rim. That is what motivated the
  FastSAM replacement above: the box itself was the problem, and no
  in-box heuristic can fix a box that doesn't cover the watermark.
- The stroke mask struggles on very faint semi-transparent logos (no solid
  edge to find). Dilating 3 px mitigates, does not solve — deliberately
  inpainting a little too much rather than leaving a faint logo edge,
  which is what ClearPix left behind.
- No plain rectangle is ever used as the final mask.

### 3. Inpainting — Big-LaMa (sole engine since 2026-11-29)

A previous ~1.27 GB diffusion engine was removed 2026-11-29: its weights
crashed the page on Kaleb's phone (out of memory), so Big-LaMa is now the
only engine.

**Live test, 2026-11-27, Chrome on Windows, sample image:** LaMa fails on WebGPU after ~27s (`[WebGPU] Kernel "[Add] /generator/model/model.5/conv1/ffc/convg2g/Add" failed. Can't perform binary op on the given tensors`), the worker auto-retries the whole inpaint on WASM and **completes in 80.2s total** (~54s WASM retry), result shown, download enabled. Second run (already on WASM) completes in 36.0s.

Big-LaMa (quantized):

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
  - LaMa is the best pure-background inpainting option at low VRAM, but
    it blurs on large/complex masks.

## Files

| File | What |
| --- | --- |
| `index.html` | UI: stepper, viewer, control cards, status chips, log |
| `styles.css` | Dark, responsive styling |
| `app.js` | Main thread only: upload, display, brush, slider, download, worker client |
| `worker.js` | Classic Web Worker: all model work + heavy mask math, no DOM |
| `README.md` | This file |

No build step, no backend, no `node_modules`. The only external code is
`onnxruntime-web@1.27.0` from jsDelivr, loaded inside the worker via
`importScripts`. The old main-thread model modules (`yolo.js`,
`lama.js`) were removed in the worker refactor —
their logic now lives in `worker.js`.

## Licences

| Component | Licence | Note |
| --- | --- | --- |
| Big-LaMa (quantized) | Apache 2.0 | othytenk/lama-int4-int8 |
| YOLO26 watermark detector | **AGPL-3.0** | ayan4m1/Watermark-Detection-YOLO26-ONNX (Ultralytics base). AGPL applies to that model; if this tool were ever distributed commercially, the YOLO component would need replacing (e.g. Grounding DINO + another Apache-2.0 segmenter) or the AGPL terms complied with. For personal use by Kaleb's friend this is fine. |
| onnxruntime-web | MIT | Microsoft |
| This project's own code (`index.html`, `app.js`, `worker.js`, etc.) | — | Written for this project. |

## Known limits / not yet verified

- **No live end-to-end test has been run in a real browser.** No test
  image with a real watermark was available, the full model set
  was *not* downloaded on the build VM, and **no headless browser
  (Chromium / Firefox / Playwright / Puppeteer) exists on this VM**, so
  the page has not been loaded in a browser at all. What was verified:
  `node --check` on `app.js` and `worker.js`; all files serve HTTP 200
  locally; the worker dispatcher + dilate logic smoke-tested in Node with
  stubbed worker globals (dilate 5×5 centre pixel, radius 1 → 9 px, as
  expected; unknown message type → error, no crash). The worker refactor
  **must** be tested in a real WebGPU browser before it is trusted:
  upload → detect → mask → remove, plus Cancel mid-run, plus the
  WASM-only fallback path.
- **WebGPU inside a worker** is supported in Chrome/Edge; if a browser
  does not expose `navigator.gpu` in a worker, the code falls back to
  WASM — that fallback path is also untested live.
- **YOLO output layout / coordinate scale:** verified live once
  (2026-11-27, `[1,300,6]`, centre format) before the refactor; the
  same parsing code was ported verbatim into the worker, but the ported
  version has not been run live yet. The worker logs the raw top rows
  and the chosen format to the on-page log, so a wrong format is
  diagnosable from the log.
- **Text masking is a heuristic, not OCR.** See §2. PP-OCR / glyph-level
  masking is the next model to add once the framework is proven.
- **Big-LaMa is fixed 512×512.** Large watermarks are handled by cropping
  to the mask region; a watermark covering most of a very large image
  will be downscaled to 512 for the fill and upscaled back for paste —
  some softness is expected there. Tiled / full-image watermarks are
  out of scope for v1.
- **First load is ~100 MB total (YOLO ~15 MB + FastSAM ~47.6 MB
  + Big-LaMa ~37 MB).** Cache Storage persists across visits, but browsers may evict
  it under storage pressure.
- **Very faint semi-transparent logos** (no solid
  edge) are hard for the stroke mask. Dilate mitigates, does not solve.
- **WebGPU required for usable speed.** WASM fallback works but is much
  slower — and on GitHub Pages it is
  single-threaded (no COOP/COEP, no SharedArrayBuffer).
- **No video.** Images only (PNG/JPG/WebP).

## Verification performed (2026-11-27)

- HF API listings checked for all three models: file names, repo SHAs,
  licences, total sizes — YOLO26-ONNX (`onnx/model.onnx`,
  `onnx/model_fp16.onnx`, `preprocessor_config.json`, `config.json`),
  LaMa int4/int8 (`lama_int4_int8_r4.onnx`).
- `preprocessor_config.json` (YOLO): longest edge 640, pad 640,
  rescale 1/255, no normalise.
- Worker refactor (2026-11-27): `node --check` passes for `app.js` and
  `worker.js`; local static server serves all 5 files HTTP 200;
  `index.html` loads no ort script; `app.js` holds no `ort` global and
  only creates `new Worker('worker.js')`; worker dispatcher + dilate
  smoke-tested in Node (see above). **No browser test was possible on
  this VM — no headless browser is installed.**

## Next steps

1. Test on a real watermarked image (own / licensed) in a WebGPU
   browser; confirm YOLO box placement, FastSAM mask quality, LaMa fill,
   Cancel mid-run, and the WASM fallback.
2. Add PP-OCR / glyph masking for text, replacing the edge heuristic.
3. **In progress (2026-11-28): Kaleb is training a custom watermark
   segmentation model on synthetic watermark pairs** — a direct
   per-watermark mask, replacing FastSAM once it is ready. FastSAM is the
   interim model-mask source; the fine-tuned model is the long-term one.
