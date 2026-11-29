# Masking Model Arena — bench harness (Phase 2)

Standalone bench harness for the watermark-remover masking models. It lives
under `watermark-remover/arena/` and is **not** part of the main tool's UI.
Main tool files (`index.html`, `app.js`, `worker.js`, `styles.css`,
`README.md`) are untouched by this harness.

**No bench results exist yet.** This harness was built and syntax-checked
only; the live bench run needs a real browser and has not been done. Do not
quote coverage/leakage numbers until that run happens and its JSON is
exported.

## Files

- `arena.html` — harness page (loads onnxruntime-web 1.27.0 from the same
  jsDelivr CDN pin as the main tool, then `arena.js`).
- `arena.js` — the harness: YOLO26 detection (ported recipe), all five
  registry models, the in-app opacity test, scoring, custom-model slot,
  results table + JSON export. ~1,700 lines.
- `arena.css` — standalone styles (deliberately separate from `styles.css`).
- `arena-README.md` — this file: run brief, ground-truth definitions and
  limits, URL-reachability record, registry corrections.

## Models benched (ranked shortlist, research 2026-11-29)

| # | Model | Weights | Licence | Notes |
|---|---|---|---|---|
| 1 | MobileSAM | 44.7 MB | Apache-2.0 / MIT export | True box prompt |
| 2 | EfficientSAM-Ti | 41.4 MB | Apache-2.0 | True box prompt; decoder I/O was **unverified** in the research — the harness inspects it live (see below) |
| 3 | YOLO11n-seg | **11.8 MB** (corrected — see below) | AGPL-3.0 | Auto, same post-processing family as FastSAM |
| 4 | FastSAM-s | 47.6 MB | Apache-2.0 / AGPL provenance | **Incumbent baseline, must-beat** |
| 5 | EdgeSAM-3x | 38.0 MB | **NTU S-Lab 1.0 NON-COMMERCIAL** | **BENCH-ONLY — do not ship.** Labelled bench-only in the UI, the table, the ranking and the JSON export wherever it appears. |

## URL reachability — verified 2026-11-29 (curl -L, all HTTP 200)

Hugging Face `resolve` URLs 302-redirect to the CDN; the final status after
following redirects was 200 for every file, with these downloaded sizes:

| File | Status | Bytes returned | Registry said |
|---|---|---|---|
| MobileSAM encoder (`t9749/mobilesam-onnx`, `mobile_sam_image_encoder.onnx`) | 200 | 28,157,093 | 28.2 MB ✓ |
| MobileSAM decoder (`sam_mask_decoder_single.onnx`) | 200 | 16,501,323 | 16.5 MB ✓ |
| EfficientSAM-Ti encoder (`yunyangx/EfficientSAM`) | 200 | 24,799,761 | ~24.8 MB ✓ |
| EfficientSAM-Ti decoder | 200 | 16,565,728 | ~16.6 MB ✓ |
| YOLO11n-seg fp32 (`EdgeFirst/yolo11-seg`, `onnx/yolo11n-seg-fp32.onnx`) | 200 | 11,777,164 | 11.1 MB — **corrected to 11.8 MB** |
| FastSAM-s (`anakhiu/fastsam-onnx`, `fastsam_s.onnx`) | 200 | 47,637,745 | 47.6 MB ✓ (exact) |
| EdgeSAM-3x encoder (`chongzhou/EdgeSAM`) | 200 | 22,098,300 | ~22.1 MB ✓ |
| EdgeSAM-3x decoder | 200 | 15,937,006 | ~15.9 MB ✓ |
| YOLO26 detector (`ayan4m1/Watermark-Detection-YOLO26-ONNX`, `onnx/model.onnx`) | 200 | 9,804,990 | main tool progress text says "15 MB" — actual is ~9.8 MB |

**No URL 404'd.** The EdgeFirst YOLO11n-seg file path exists, so the
documented fallback (local ultralytics export from `yolo11n-seg.pt`) was not
needed; it stays recorded in the registry in `arena.js` in case the path
moves later.

## Registry corrections made in the harness

1. **YOLO11n-seg size: 11.1 MB → 11.8 MB** (11,777,164 bytes returned;
   11.2 MiB). The research figure came from Qualcomm's listing; the file
   actually served is slightly larger. Still by far the smallest candidate.
2. **YOLO26 size: the main tool's "15 MB" progress text is wrong** — the
   model is 9,804,990 bytes (~9.8 MB). The harness does not repeat the 15 MB
   figure. (Main tool text untouched; flagging it here only.)
3. **EfficientSAM-Ti decoder I/O: still unverified until the live run.**
   The research could not verify decoder input/output tensor names/shapes
   from a primary source. The harness does **not** assume them: at load it
   logs `session.inputNames` / `outputNames`, and at decode time it builds
   feeds from the graph's actual input names and tries prompt encodings in
   order — `boxes [1,4]`, `point_coords [1,2,2]` + labels `[2,3]`,
   `point_coords [1,1,2,2]` + labels `[1,1,2]`, then the 2-point form plus a
   `(0,0,-1)` pad point — recording which one worked in the result row's
   notes and in the exported JSON's `ioLog`. If none works, that
   model×image row is recorded as `failed` with the error, not silently
   scored. **After the live run, copy the logged I/O into the registry and
   update this section.**
   The same live-inspection path applies to MobileSAM and EdgeSAM decoders
   (their expected names are checked against the graph and mismatches are
   logged loudly), and to the custom-model slot (see below).

## Ground truth — definitions and limits (read before trusting a number)

Coverage = % of ground-truth watermark pixels inside the mask.
Leakage = % of mask pixels falling on must-not-mask text.

### Sample images (1024×768 generated; 4096×3072 file)

Exact, not approximate: the harness re-renders the watermark glyphs alone
and the title/caption glyphs alone from the **exact `loadSample` geometry**
in `app.js` (same gradient/circle/rect scene, same fonts, positions and
-0.5 rad rotation; watermark drawn at alpha 1.0 on black, thresholded).
- Watermark GT = those watermark glyph pixels only.
- Must-not GT = the title ("Sample") + caption glyph pixels only.

Limits: the diagonal band is **not** the GT — a mask covering the whole band
but no glyphs scores ~0, and band background is not rewarded. For the 4096
file this assumes it is a 4× render of the same scene; if it is a resampled
upscale instead, glyph edges differ by a pixel or two and coverage moves by
~1%.

### Comic images (894×1280; 1788×2560 2×)

There is **no hand-marked pixel annotation** for the comic, so the GT is a
**proxy**, defined in code (`buildComicGT`):
- Watermark GT = high-pass stroke pixels (the main tool's edge-refine rule:
  |lum − blur(r=9)| > 28 or |sat − blurSat| > 0.30, dilated 3 px, specks
  < 12 px dropped) **inside the operator-selected YOLO watermark box**.
- Must-not GT = the operator-selected YOLO box for the "coins on blood?"
  speech bubble (the confirmed ~0.82 false-positive detection), as a
  rectangle.

Limits, stated plainly: the stroke proxy counts **any** edge inside the
watermark box (background linework included), so coverage is approximate and
slightly generous to masks that over-cover the box; the must-not rectangle
includes bubble background, so leakage counts mask pixels falling anywhere
in the bubble rect, not only on its glyphs. Both selections are recorded in
the exported JSON, so a run can be re-scored. The "Ba.annan" hand-written
signature at the bottom edge is a separate artist signature, never detected
and never masked — it is not part of either GT.

### Generic images

Any image whose dimensions match none of the four expected sizes gets kind
`generic`: timings and mask px are recorded, coverage/leakage are null
(no GT). It still benches, it just does not score.

## How the bench works (what the harness implements)

- **YOLO26 once per image.** Same model and same recipe as the main tool
  (`worker.js`): fixed 640×640 input, output `[1,300,6]`, centre/size vs
  corners decided per run by plausibility, hybrid whole-frame + 1280 px
  tiles (256 px overlap, grid capped 3×3), one global NMS at IoU 0.5,
  threshold 0.5 (adjustable in the UI). Every candidate reuses those boxes.
- **Same selection logic as the main tool where it applies.**
  FastSAM/YOLO-seg: instance selection (small piece — bbox w,h each ≤ 30%
  of the YOLO box — or big match IoU ≥ 0.5, must touch the box expanded 5%
  per side) + the opacity test (block-max sampling, 75th percentile < 0.75;
  solid logos exempt). Box-prompted encoder-decoder models (MobileSAM,
  EfficientSAM-Ti, EdgeSAM): the YOLO box is the prompt, and the opacity
  test is applied on top as a post-step, per connected component of the raw
  mask (letters are separate components, as they are separate instances in
  FastSAM). The opacity toggle scores every model × image with the test
  **on and off** (default "Both") from cached raw outputs — no model
  re-run needed for the comparison.
- **Sessions released between models**, so peak memory is measured per
  model in isolation and a phone tab never carries two models' weights at
  once. YOLO26 stays loaded (shared).
- **Timings recorded per row:** load time, encode time (once per image),
  decode time per box (encoder-decoder) or run time (yolo-seg), peak JS
  heap (`performance.memory`, Chrome-only — recorded as `null`/`n/a`
  elsewhere, never invented). A tab crash leaves **no rows** for that model;
  that is itself the result (see ranking rule).
- **ORT:** onnxruntime-web 1.27.0, same jsDelivr pin as the main tool,
  WebGPU-first with WASM fallback per session (same explicit try-WebGPU-
  then-WASM pattern as `worker.js`, because passing both providers does not
  reliably fall back when WebGPU session creation throws).

## Ranking rule

Maximise coverage, leakage near zero, RAM as a hard gate:
1. A model that crashes the tab (no rows) or fails to load/run is **out**,
   regardless of quality.
2. Among the rest, models with mean leakage ≤ 5% rank above models with
   mean leakage > 5%.
3. Within each group, by mean coverage descending; ties broken by smaller
   mean mask px (tighter masks).
4. EdgeSAM-3x is ranked for signal only — it is bench-only and must not be
   picked as the ship candidate however it scores.

## Custom-model slot

Manifest + weight file(s) via local file picker (weights stay on-device) or
URL, per the schema in the research report:

```json
{
  "id": "custom-<name>",
  "kind": "encoder-decoder | yolo-seg | single",
  "files": [{ "role": "encoder|decoder|single", "url_or_local": "...", "size_mb": 0 }],
  "input_size": [1024, 1024],
  "preprocess": { "resize": "letterbox|stretch|long-side", "normalize": "0..1|imagenet|none", "pad": 114, "pad_mode": "centred|top-left" },
  "prompt": { "type": "box|point|auto|none" },
  "output": { "masks": "<tensor name>", "logits_or_prob": "logits|prob", "threshold": 0.5 },
  "mask_from_output": "<free-text recipe, e.g. threshold + crop to box>",
  "license": "<string>"
}
```

Extra requirements the harness enforces:
- **Graph I/O is validated against the manifest at load and fails loudly
  on mismatch** (expected vs actual input/output names listed in the error
  and the log; no bench row is produced). The custom checkbox stays
  disabled until a custom model loads successfully.
- All three `kind`s are supported: encoder-decoder reuses the SAM
  box-prompt path; yolo-seg needs an extra `yolo_seg` block in the manifest
  (`proto_size`, `coeffs`, `classes`, `out0`, `out1`, plus optional
  `input_name`, `letterbox`, `score_min`, `nms_iou`) — without it the load
  fails loudly, because the prototype post-processing cannot be derived;
  `single` runs whole-image (or box-prompted when the graph also takes
  point/box inputs) with the manifest's threshold.
- The custom model runs the identical bench suite (same images, same YOLO
  boxes, same metrics, same opacity toggle) and appears in the same table,
  ranking and JSON export.
- File matching: a filename containing "encoder" / "decoder" / "single"
  maps to that role; otherwise files are matched to the manifest's `files`
  list in order. URLs are the fallback when no local file is given for a
  role.

## Bench-run brief (for the live run — parent agent / real browser)

Preparation only has been done so far. The live run is a separate step, in
a real browser (desktop Chrome with WebGPU first; a phone run is the RAM
gate that matters — SAM2 Tiny at ~289 MB crashed the tab, FastSAM-s at
47.6 MB runs fine).

1. **Serve the arena dir locally** (any static server; `file://` will not
   work for the worker-free page the same way — use http):
   `cd ~/workspace/watermark-remover/arena && python3 -m http.server 8123`
   then open `http://localhost:8123/arena.html`.
   Verify: page loads, the ORT badge reads "onnxruntime-web 1.27.0 loaded",
   no console errors.
2. **Load the images, in this order:**
   a. Click **Generate sample image** (1024×768, in-app geometry).
   b. Pick the comic file (894×1280) via **Pick image files**.
   c. Pick `~/workspace/user/files/comic-2x.jpg` (1788×2560).
   d. Pick `~/workspace/user/files/sample-4096x3072.png` (4096×3072).
   Do **not** copy the comic files into the repo — they are picked locally
   from the user's files each run.
3. **Run YOLO26 detect** (threshold 0.50). Confirm each image gets at
   least one box. Record the boxes per image (they are in the exported
   JSON; also note them in the run report).
4. **Check the GT box picks for the two comic images.** The watermark box
   should be the top-scoring box (the "@ba.annan" text, lower right). The
   must-not box defaults to the detected box whose score is closest to
   0.82 — confirm it is the "coins on blood?" speech bubble; if it is not,
   change the dropdown to the right box before benching. (The GT is
   re-built from the picks at bench time; changing a pick after a run
   requires re-running that image's models.)
5. **Run bench** with all five models checked (default), opacity mode
   "Both". Suggested order is the rank order and is already the run order:
   MobileSAM, EfficientSAM-Ti, YOLO11n-seg, FastSAM-s, EdgeSAM-3x last.
   Watch the log: note each model's graph I/O lines, especially
   EfficientSAM-Ti's decoder inputs/outputs (unverified — copy them into
   the registry and update the "Registry corrections" section above), and
   which prompt encoding each decoder actually used.
6. **If a model fails to load or a tab crashes:** record which model, on
   which image, with the exact error (or "tab crashed / OOM" if the page
   died). A crash is a result, not a re-run-until-it-works: that model is
   out on RAM grounds. Do not re-run a crashed model with a smaller image
   and present that as the bench — note it separately if tried.
7. **Export results JSON** (button on the page) and keep the file with the
   run report. Record in the report, per model × image × opacity:
   coverage %, leakage %, mask px, encode ms, decode ms/box, load ms, peak
   heap MB, provider (webgpu/wasm), and the one-line ranking summary the
   page shows.
8. **Phone run (the RAM gate):** repeat steps 1–7 on the phone browser if
   possible, or at minimum run the top two contenders + FastSAM-s there.
   `performance.memory` is Chrome-only, so on Safari/Firefox heap reads
   `n/a` — the crash/no-crash outcome is the RAM signal there.
9. **Custom model (only if Kaleb has delivered weights):** load via the
   slot in § Custom-model slot above, then re-run the bench with the custom
   checkbox enabled. It competes on the same numbers.

## Local verification done (preparation only)

- `node --check arena.js` — passes.
- Served the arena dir locally and curled the page + JS for 200s (see
  report to parent agent for the exact commands/results).
- All five registry models' ONNX URLs + the YOLO26 URL verified HTTP 200
  via `curl -L` on 2026-11-29 (table above). No 404s.
- **Not** verified (needs the live browser run): any model loading in
  ORT Web, any decode, any coverage/leakage number, EfficientSAM-Ti
  decoder I/O names/shapes, MobileSAM's `[H,W,3]` encoder input shape
  (the harness tries the registry recipe first and falls back to NCHW
  normalised 1024, recording which one worked).

## Blockers / open questions for the live run

- EfficientSAM-Ti decoder I/O names/shapes are unverified until the live
  run logs them (harness handles this by inspection + candidate prompt
  encodings, but the registry cannot be corrected until then).
- MobileSAM encoder input shape is registry-stated as `[H,W,3]` RGB 0–255
  for the Acly/t9749 export; other exports of the same weights take NCHW
  normalised input. The harness tries HWC first, NCHW on failure, and
  records which worked — the live run settles which export is actually
  being served.
- EdgeSAM encoder resize is "long-side, keep aspect (verify against repo
  at bench time)" — the harness assumes long-side + centre pad; if the
  live run's EdgeSAM masks are systematically shifted/scaled, that
  assumption is the first suspect.
- The 4096 image builds several full-resolution Float32 planes in the
  harness (lum/blur for the opacity test); on a phone tab that image may
  be the first thing that crashes, independent of the model. If it does,
  record it as an image-size limit, not a model failure, and re-run the
  4096 image on desktop only.
