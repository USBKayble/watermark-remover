# Masking Model Arena — bench harness (Phase 3 — larger models)

Standalone bench harness for the watermark-remover masking models. It lives
under `watermark-remover/arena/` and is **not** part of the main tool's UI.
Main tool files (`index.html`, `app.js`, `worker.js`, `styles.css`,
`README.md`) are untouched by this harness.

**Phase 2 bench ran live 2026-11-29** (WASM, no GPU in the test browser):
FastSAM-s won — mean coverage 34.3%, leakage 2.5%, mean mask 176,866 px;
MobileSAM second (32.9% / 1.1% / 843,828 px — blob masks); YOLO11n-seg 0%
everywhere; EfficientSAM-Ti and EdgeSAM-3x both failed. Results JSON in
`results-2026-11-29.json`. **Phase 3 bench RAN live 2026-11-29 12:14–13:07 CST**
(WASM, no GPU in the test browser), 140 rows, results JSON in
`results-2026-11-29-phase3.json` (generatedAt 2026-11-29T19:07:19Z).
**EfficientViT-SAM-XL0 WINS — mean coverage 63.7%, leakage 4.3%, mean mask
525,717 px, peak heap 1,200 MB; XL1 2nd (59.9% / 4.5%).** FastSAM-s drops
to 3rd (34.3% / 2.5% — identical to Phase 2); RepViT-SAM 33.8% / 2.8%;
FastSAM-x 33.2% / 2.1%; MobileSAM 32.9% / 1.5%. YOLO-seg models all 0%;
EfficientViT L0/L1/L2 all 0% coverage. Failed: EdgeSAM-3x (Cast(9) load
fail), EfficientSAM-Ti AND -S (identical decode failure on every prompt
encoding — family-wide), YOLO11l-seg (singular input/output naming
"input"/"output" vs "images"/output0/output1), all 4 SAM2 (encoder
ShapeInferenceError inferred=4 declared=0), SAM ViT-B (std::bad_alloc at
OrtRun; its transformers I/O names ARE live-verified: encoder
pixel_values, decoder input_points/input_labels). XL0/XL1 caveats: 468 MB /
814 MB weights, ~262 s / ~409 s load, ~15 s / ~26 s encode per image, peak
heap ~1,200 MB (desktop-only); both score 0% on comic with opacity ON and
leak 11–12% on comic-2x, so their ≤5% mean leakage is carried by near-zero
leakage on the other images. Ship decision (swap FastSAM-s for XL0 in Auto
mode?) is Kaleb's — not yet decided. Phase 3 changes: the ~50 MB
phone-tab size cap is LIFTED (Kaleb dropped iOS support priority 2026-11-29;
desktop bench is the primary gate; mobile compatibility is a per-model
note, not a gate).

## Files

- `arena.html` — harness page (loads onnxruntime-web 1.27.0 from the same
  jsDelivr CDN pin as the main tool, then `arena.js`).
- `arena.js` — the harness: YOLO26 detection (ported recipe), all 25
  registry models, the in-app opacity test, scoring, custom-model slot,
  results table + JSON export. ~2,100 lines.
- `arena.css` — standalone styles (deliberately separate from `styles.css`).
- `arena-README.md` — this file: run brief, ground-truth definitions and
  limits, URL-reachability record, registry corrections.

## Models benched (ranked shortlist, research 2026-11-29; Phase 3 expansion)

| # | Model | Weights | Licence | Notes |
|---|---|---|---|---|
| 1 | MobileSAM | 44.7 MB | Apache-2.0 / MIT export | True box prompt |
| 2 | EfficientSAM-Ti | 41.4 MB | Apache-2.0 | True box prompt; decoder failed every encoding in the Nov 29 bench (I/O verified — see below) |
| 3 | YOLO11n-seg | **11.8 MB** (corrected — see below) | AGPL-3.0 | Auto, same post-processing family as FastSAM; scored 0% in the Nov 29 bench |
| 4 | FastSAM-s | 47.6 MB | Apache-2.0 / AGPL provenance | **Incumbent baseline, must-beat — won the Nov 29 bench (34.3% / 2.5%)** |
| 5 | EdgeSAM-3x | 38.0 MB | **NTU S-Lab 1.0 NON-COMMERCIAL** | **BENCH-ONLY — do not ship.** Load-failed in the Nov 29 bench (Cast op) |
| 6 | EfficientViT-SAM-L0 | 139.6 MB | Apache-2.0 | True box prompt; 512 frame; published GT-box mIoU 78.5, beats SAM ViT-H (77.4) |
| 7 | FastSAM-x | 289.0 MB | Apache-2.0 / AGPL provenance | Auto; direct incumbent upgrade; single-file export (do NOT use the haotruong external-data stub) |
| 8 | EfficientSAM-S | 106.1 MB | Apache-2.0 | True box prompt; decoder is Ti's architecture — likely fails the same way; benched early to settle the family |
| 9 | RepViT-SAM | 109.3 MB | Apache-2.0 | True box prompt; community ONNX export |
| 10 | EfficientViT-SAM-XL1 | 814.0 MB | Apache-2.0 | True box prompt; accuracy ceiling (mIoU 79.9); desktop only |
| 11 | EfficientViT-SAM-XL0 | 468.2 MB | Apache-2.0 | True box prompt; desktop only |
| 12 | EfficientViT-SAM-L2 | 245.9 MB | Apache-2.0 | True box prompt; 512 frame; gray-zone mobile |
| 13 | EfficientViT-SAM-L1 | 191.1 MB | Apache-2.0 | True box prompt; 512 frame |
| 14 | YOLO11m-seg | 89.9 MB | AGPL-3.0 | Auto |
| 15 | YOLO11l-seg | 110.9 MB | AGPL-3.0 | Auto; third-party (mobilint) export — verify I/O at bench time |
| 16 | YOLO11s-seg | 40.7 MB | AGPL-3.0 | Auto |
| 17 | YOLOv8m-seg | 109.4 MB | AGPL-3.0 | Auto |
| 18 | SAM2 Tiny | 154.9 MB | Apache-2.0 | **BENCH-ONLY — do not ship.** Dropped from the tool for crashing the phone tab; measures what the tool gives up |
| 19 | SAM2 Small | 183.3 MB | Apache-2.0 | **BENCH-ONLY — do not ship.** Same reason as Tiny |
| 20 | SAM2 Base+ | 360.4 MB | Apache-2.0 | **BENCH-ONLY — do not ship.** Same reason as Tiny |
| 21 | SAM2 Large | 910.0 MB | Apache-2.0 | **BENCH-ONLY — do not ship.** Same reason as Tiny; desktop only |
| 22 | SAM ViT-B | 375.9 MB | Apache-2.0 | Original SAM reference; transformers.js export, prompt naming unverified |
| 23 | YOLOv8n-seg | 13.9 MB | AGPL-3.0 | Auto; smallest YOLO-seg in the arena — added 2026-11-29, not yet benched |
| 24 | YOLOv8s-seg | 47.5 MB | AGPL-3.0 | Auto — added 2026-11-29, not yet benched |
| 25 | TinySAM (fp16 encoder) | 30.5 MB | Apache-2.0 | True box prompt; exported locally 2026-11-29 (no prebuilt ONNX exists), encoder cast to fp16 to fit the push limit, hosted in-repo — added 2026-11-29, not yet benched |
| 26 | YOLOv12l-seg | 115.5 MB | AGPL-3.0 | Auto; newest YOLO-seg, graph I/O verified identical to the existing yolo-seg runner — added 2026-11-30, bench first |
| 27 | YOLOv8l-seg | 184.1 MB | AGPL-3.0 | Auto; borderline (4 MB over the 180 MB band), mobilint export — verify I/O at bench time — added 2026-11-30 |
| 28 | SlimSAM-77 (uniform 77% pruned) | 39.8 MB | Apache-2.0 | True box prompt; Xenova transformers export, below-band control row — added 2026-11-30 |

Full per-model research (published accuracy, I/O gaps, rejected models) is
in `~/workspace/masking-arena-research-expansion.md`.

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

## URL reachability — Phase 3 expansion, verified 2026-11-29 (curl -L, all HTTP 200)

Same method as Phase 2 (Hugging Face `resolve` URLs, follow redirects to
the CDN). Per-model totals; the full per-file log is in
`~/workspace/masking-arena-research-expansion.md` (§ URL verification log).

| Model | Status | Total bytes returned | Registry said |
|---|---|---|---|
| EfficientViT-SAM-L0 | 200 | 139,583,279 | 139.6 MB ✓ |
| FastSAM-x | 200 | 289,011,302 | 289.0 MB ✓ |
| EfficientSAM-S | 200 | 106,124,065 | 106.1 MB ✓ |
| RepViT-SAM | 200 | 109,331,037 | 109.3 MB ✓ |
| EfficientViT-SAM-XL1 | 200 | 813,962,190 | 814.0 MB ✓ |
| EfficientViT-SAM-XL0 | 200 | 468,233,450 | 468.2 MB ✓ |
| EfficientViT-SAM-L2 | 200 | 245,906,024 | 245.9 MB ✓ |
| EfficientViT-SAM-L1 | 200 | 191,099,563 | 191.1 MB ✓ |
| YOLO11m-seg | 200 | 89,914,970 | 89.9 MB ✓ |
| YOLO11l-seg | 200 | 110,878,178 | 110.9 MB ✓ |
| YOLO11s-seg | 200 | 40,693,863 | 40.7 MB ✓ |
| YOLOv8m-seg | 200 | 109,368,472 | 109.4 MB ✓ |
| YOLOv8n-seg | 200 | 13,893,339 | 13.9 MB ✓ |
| YOLOv8s-seg | 200 | 47,518,479 | 47.5 MB ✓ |
| TinySAM encoder fp16, part 1/3 (in-repo, GitHub Pages) | pending push | 6,280,628 chars | base64 of bytes 0–4,710,469; verify 200 after push |
| TinySAM encoder fp16, part 2/3 (in-repo, GitHub Pages) | pending push | 6,280,628 chars | base64 of bytes 4,710,470–9,420,939; verify 200 after push |
| TinySAM encoder fp16, part 3/3 (in-repo, GitHub Pages) | pending push | 6,280,628 chars | base64 of bytes 9,420,940–14,131,409; verify 200 after push |
| TinySAM decoder, part 1/3 (in-repo, GitHub Pages) | pending push | 7,283,088 chars | base64 of bytes 0–5,462,314; verify 200 after push |
| TinySAM decoder, part 2/3 (in-repo, GitHub Pages) | pending push | 7,283,088 chars | base64 of bytes 5,462,315–10,924,629; verify 200 after push |
| TinySAM decoder, part 3/3 (in-repo, GitHub Pages) | pending push | 7,283,084 chars | base64 of bytes 10,924,630–16,386,942; verify 200 after push |
| SAM2 Tiny | 200 | 154,901,169 | 154.9 MB ✓ (see correction 6 below) |
| SAM2 Small | 200 | 183,343,347 | 183.3 MB ✓ |
| SAM2 Base+ | 200 | 360,420,807 | 360.4 MB ✓ |
| SAM2 Large | 200 | 909,999,041 | 910.0 MB ✓ |
| SAM ViT-B | 200 | 375,865,882 | 375.9 MB ✓ |
| YOLOv12l-seg | 200 | 115,492,136 | 115.5 MB ✓ (2026-11-30) |
| YOLOv8l-seg | 200 | 184,133,676 | 184.1 MB ✓ (2026-11-30) |
| SlimSAM-77 encoder | 200 | 23,276,014 | 23.3 MB ✓ (2026-11-30) |
| SlimSAM-77 decoder | 200 | 16,557,892 | 16.6 MB ✓ (2026-11-30) |

## Registry corrections made in the harness

1. **YOLO11n-seg size: 11.1 MB → 11.8 MB** (11,777,164 bytes returned;
   11.2 MiB). The research figure came from Qualcomm's listing; the file
   actually served is slightly larger. Still by far the smallest candidate.
2. **YOLO26 size: the main tool's "15 MB" progress text is wrong** — the
   model is 9,804,990 bytes (~9.8 MB). The harness does not repeat the 15 MB
   figure. (Main tool text untouched; flagging it here only.)
3. **EfficientSAM-Ti decoder I/O: VERIFIED by the live bench run 2026-11-29, but the decoder fails.** Encoder inputs `[batched_images]`, outputs `[image_embeddings]`; decoder inputs `[image_embeddings, batched_point_coords, batched_point_labels, orig_im_size]`, outputs `[output_masks, iou_predictions, onnx::Shape_1830]`. Encoder used stretch NCHW ImageNet-normalised 1024, embedding `[1,256,64,64]`, ~9.5–9.7 s/image — but the decoder failed on every image for every prompt encoding tried ("box-prompt decode failed for every prompt encoding tried: null"). Out on decode failure, not a crash.
4. **MobileSAM encoder input shape: HWC confirmed.** The `[H,W,3]` 0..255 recipe worked (embeddings `[1,256,64,64]`); prompt encoding used was points-2x2 (box converted to a 2x2 point grid) on every row.
5. **Bench results 2026-11-29 (live, WASM — test browser had no GPU adapter; results JSON in `results-2026-11-29.json`):** FastSAM-s wins — mean coverage 34.3%, leakage 2.5%, mean mask 176,866 px. MobileSAM second — 32.9% coverage, 1.1% leakage, but mean mask 843,828 px (~5x FastSAM's — blob masks, not glyph-shaped). YOLO11n-seg 0% everywhere (COCO proposals don't fire on thin glyphs). EfficientSAM-Ti and EdgeSAM-3x both failed (decode failure; Cast(9) op unsupported by ORT 1.27.0). Verdict: keep FastSAM-s; the upgrade path is Kaleb's custom model. Caveat: FastSAM alone covers only 39.9% of GT on the 4096 image (the main tool's earlier full coverage there came with SAM2's help, now removed); the main tool's stroke fallback covers boxes FastSAM matches nothing on, which the arena scores separately.
6. **SAM2 Tiny size: ~289 MB → 154.9 MB (Phase 3 correction).** The old
   figure double-counted the encoder (`.onnx` 134,261,315 B +
   `.ort` 134,451,280 B + decoder 20,639,854 B = 289,352,449 B). Only one
   encoder copy is ever loaded: 134,261,315 + 20,639,854 = 154,901,169 B.
   The phone-tab crash was runtime memory (Hiera activations + high-res
   feature maps), not weight bytes — so weight-size bands are a rough
   proxy only, and SAM2 Tiny/Small are flagged crash-suspect on mobile
   despite being under 200 MB. The registry records 154.9 MB.
7. **EfficientSAM-S failure flag (Phase 3) — CONFIRMED by the live Phase 3
   bench 2026-11-29.** S failed identically to Ti on all 4 images
   ("box-prompt decode failed for every prompt encoding tried: null") —
   the EfficientSAM decoder family is out in this harness, not just Ti.
10. **Phase 3 live-bench I/O corrections (2026-11-29, from the final JSON's
    live ioLog — `results-2026-11-29-phase3.json`):**
    - Every decoder that ran used prompt=points-2x2 (MobileSAM, RepViT-SAM,
      all five EfficientViT-SAM sizes). No decoder used a box prompt in a
      scored run.
    - EfficientViT-SAM decoders (L0/L1/L2/XL0/XL1): inputs
      `[image_embeddings, point_coords, point_labels]` (no mask_input /
      has_mask_input / orig_im_size), outputs `[masks, iou_predictions]`
      — low-res masks [1,1,256,256], upscaled in post. Encoder input
      `input_image`, output `[image_embeddings]`.
    - RepViT-SAM: encoder input `x`; decoder inputs `[image_embeddings,
      point_coords, point_labels, mask_input, has_mask_input,
      orig_im_size]`, outputs `[masks, iou_predictions, low_res_masks]` —
      FULL-RES masks ([1,1,768,1024] sample, [1,1,2560,1788] comic-2x).
    - SAM ViT-B I/O naming CONFIRMED live (session created; std::bad_alloc
      hit at OrtRun, no masks produced): encoder inputs `[pixel_values]`,
      outputs `[image_embeddings, image_positional_embeddings]`; decoder
      inputs `[input_points, input_labels, image_embeddings,
      image_positional_embeddings]`, outputs `[iou_scores, pred_masks]` —
      transformers naming, NOT SAM's point_coords/point_labels.
    - YOLO11l-seg (mobilint export): live inputs `["input"]`, outputs
      `["output", "onnx::Shape_1030"]` — singular naming, vs `["images"]` /
      `["output0", "output1"]` for YOLO11n/m/s and YOLOv8m. That mismatch
      is why the harness failed reading 'dims'. No output shapes recorded.
    - SAM2: NO live I/O measured — all four encoders failed at session
      creation (ShapeInferenceError inferred=4 declared=0). Registry still
      carries expectations only: encoder_outputs `[image_embed,
      high_res_feats_0, high_res_feats_1]`, box-prompt encoding still
      UNVERIFIED.
    - YOLO-seg: YOLO11n/m/s and YOLOv8m all ran but selected 0 of 100
      instances on every image (0% coverage, 0 px masks) — COCO proposals
      don't fire on thin glyphs at any size.
11. **Must-not GT clobber bug + fix (Phase 3, 2026-11-29).** The bench-start
    auto-default overwrote ANY operator must-not pick and skipped index 0
    instead of the watermark box, so on comic-2x it picked Box 2 (the
    watermark itself) as must-not in three separate attempts — every
    comic-2x leakage value was inverted (FastSAM-s off read 47.3%). Fixed
    in arena.js (commit 7c60853d): the default runs only when the operator
    has not picked (`mustnotPicked` flag) and excludes `img.wmBoxIdx`;
    the fresh full bench verified the gate live (mustnotBoxIdx=0,
    gtMustnotPx=109,212) before running to completion.
8. **External-data ONNX is not benchable** in the single-URL-fetch
   harness: haotruong FastSAM-x (stub `.onnx` 137,837 B +
   `fastsam_x.data` 288,894,080 B) and all onnx-community SAM2.1 exports
   (`.onnx` stub + `.onnx_data`) are out for that reason. The registry
   uses the SpatialHub single-file FastSAM-x and the SharpAI SAM2
   exports instead.
9. **Mobile-compat bands (Phase 3, Kaleb 2026-11-29):** likely-fine
   < ~200 MB weights, gray-zone 200–400 MB (unproven on mobile, not
   safe), mobile-out > ~400 MB. Bands are by weight size only and are
   NOTES, not gates — nothing is excluded or demoted for its band.
   Mobile is already covered by the models in the tool (FastSAM-s
   47.6 MB, YOLO26 ~10 MB, LaMa 37 MB); desktop capability is the
   bench's job.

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
  EfficientSAM-Ti/S, EfficientViT-SAM, RepViT-SAM, EdgeSAM, SAM ViT-B):
  the YOLO box is the prompt, and the opacity test is applied on top as a
  post-step, per connected component of the raw mask (letters are separate
  components, as they are separate instances in FastSAM). The opacity
  toggle scores every model × image with the test **on and off** (default
  "Both") from cached raw outputs — no model re-run needed for the
  comparison.
- **Frame size comes from the registry** (`input_size[0]`): most
  encoder-decoder models encode at 1024; EfficientViT-SAM L0/L1/L2 encode
  at 512, and box coordinates are mapped into that frame.
- **SAM2 (bench-only)** feeds all three encoder outputs (`image_embed`,
  `high_res_feats_0`, `high_res_feats_1`) to the decoder and picks the
  highest-IoU of the 3 returned masks; the winning index is recorded in
  the row notes. Its box-prompt encoding is unverified for the SharpAI
  export — the harness tries the SAM convention first and records what
  worked.
- **YOLO-seg post-processing is derived from the live tensors**, not the
  registry: the runner logs the actual `output0`/`output1` shapes and
  derives anchor count, classes, coefficients and prototype size from
  them, overriding the registry config with a loud log on mismatch. The
  input name is likewise verified against the live graph (third-party
  exports may name it differently), falling back to `inputNames[0]`.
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

Maximise coverage, leakage near zero, RAM as a hard gate — the gate is
now the **desktop** bench environment (Phase 3: Kaleb dropped iOS support
priority; phone behaviour is recorded separately if tested but is no
longer the gate):
1. A model that crashes the tab (no rows) or fails to load/run on the
   desktop bench is **out**, regardless of quality.
2. Among the rest, models with mean leakage ≤ 5% rank above models with
   mean leakage > 5%.
3. Within each group, by mean coverage descending; ties broken by smaller
   mean mask px (tighter masks).
4. SAM2 (all sizes) and EdgeSAM-3x are ranked for signal only — they are
   bench-only and must not be picked as the ship candidate however they
   score.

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
a real browser (desktop Chrome is the gate; a phone run is optional signal
only, not the RAM gate — SAM2 Tiny at ~154.9 MB of weights crashed the tab
on the phone, FastSAM-s at 47.6 MB runs fine).

**Environment caveat:** the cloud test browser has **no GPU adapter**, so
all numbers will be WASM-only and WebGPU remains unmeasured. Expect WASM
encodes of the big encoders (XL1 814 MB, SAM2 Large 910 MB, SAM ViT-B
359 MB) to take minutes, not seconds — that is expected, not a failure.

1. **Serve the arena dir locally** (any static server; `file://` will not
   work for the worker-free page the same way — use http):
   `cd ~/workspace/watermark-remover/arena && python3 -m http.server 8123`
   then open `http://localhost:8123/arena.html`.
   Verify: page loads, the ORT badge reads "onnxruntime-web 1.27.0 loaded",
   no console errors. (For the cloud browser the arena must be on Pages —
   push first, then open
   `https://usbkayble.github.io/watermark-remover/arena/arena.html` and
   wait out the ~10–17 min Pages cache if needed.)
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
   **Nov 29 fix:** the bench-start auto-default used to overwrite ANY
   operator pick unconditionally, and it skipped index 0 instead of the
   watermark box — on comic-2x that picked Box 2 (the watermark itself)
   as must-not every time, so three bench attempts all recorded
   mustnotBoxIdx=1 and invalid comic-2x leakage. Fixed in arena.js:
   the default now runs only when the operator has not picked a must-not
   box (`mustnotPicked` flag), and it excludes `img.wmBoxIdx`, not
   index 0. An explicit pick — including "(none)" — is never overwritten.
   Verify with a mid-bench export after the first model:
   mustnotBoxIdx must be 0 for comic-2x before letting a run continue.
5. **Run bench** with all 28 models checked (default), opacity mode
   "Both". Suggested order is the rank order and is already the run order:
   MobileSAM, EfficientSAM-Ti, YOLO11n-seg, FastSAM-s, EdgeSAM-3x,
   EfficientViT-SAM-L0, FastSAM-x, EfficientSAM-S, RepViT-SAM,
   EfficientViT-SAM-XL1, XL0, L2, L1, YOLO11m-seg, YOLO11l-seg,
   YOLO11s-seg, YOLOv8m-seg, SAM2 Tiny, SAM2 Small, SAM2 Base+, SAM2
   Large, SAM ViT-B, YOLOv8n-seg, YOLOv8s-seg, TinySAM, YOLOv12l-seg,
   YOLOv8l-seg, SlimSAM-77 last. (Ranks 1–5 can be re-run in the same session
   for a single comparable table, or skipped if the Nov 29 JSON is reused
   — note which in the report.) Watch the log: note each model's graph
   I/O lines, especially EfficientViT-SAM / RepViT-SAM decoder
   inputs/outputs (unverified — copy them into the registry and update
   the "Registry corrections" section above), which prompt encoding each
   decoder actually used, SAM2's three encoder outputs + which mask index
   won on IoU, SAM ViT-B's `input_points`/`input_labels` vs SAM naming,
   and YOLO11l-seg's actual `output0`/`output1` names/shapes.
6. **If a model fails to load or a tab crashes:** record which model, on
   which image, with the exact error (or "tab crashed / OOM" if the page
   died). A crash is a result, not a re-run-until-it-works: that model is
   out on the desktop gate. Do not re-run a crashed model with a smaller
   image and present that as the bench — note it separately if tried.
7. **Export results JSON** (button on the page) and keep the file with the
   run report. Record in the report, per model × image × opacity:
   coverage %, leakage %, mask px, encode ms, decode ms/box, load ms, peak
   heap MB, provider (expect `wasm` throughout), and the one-line ranking
   summary the page shows.
8. **Phone run (optional signal only):** repeat steps 1–7 on the phone
   browser if possible, or at minimum run the top two contenders +
   FastSAM-s there. `performance.memory` is Chrome-only, so on
   Safari/Firefox heap reads `n/a` — the crash/no-crash outcome is the
   signal there. A phone crash is recorded as a mobile note, not a bench
   failure.
9. **Custom model (only if Kaleb has delivered weights):** load via the
   slot in § Custom-model slot above, then re-run the bench with the custom
   checkbox enabled. It competes on the same numbers. (If the custom model
   is a SAM2-style encoder-decoder, the manifest needs `sam2: true` plus
   `encoder_outputs: ["image_embed", "high_res_feats_0",
   "high_res_feats_1"]` so the runner feeds all three encoder outputs.)

## Local verification done (preparation only)

- `node --check arena.js` — passes (after the Phase 3 registry + runner
  update).
- Served the arena dir locally and curled the page + JS for 200s (see
  report to parent agent for the exact commands/results).
- All 25 registry models' ONNX URLs + the YOLO26 URL verified HTTP 200
  via `curl -L` on 2026-11-29 (tables above). No 404s.
- **Not** verified (needs the live browser run): any Phase 3 model loading
  in ORT Web, any decode, any coverage/leakage number, EfficientViT-SAM /
  RepViT-SAM / SAM ViT-B decoder I/O names/shapes, SAM2's box-prompt
  encoding for the SharpAI export, YOLO11l-seg's output tensor
  names/shapes, FastSAM-x's expected `[1,37,21504]` output shape.

## Blockers / open questions for the live run

- EfficientSAM-Ti decoder I/O is now VERIFIED (see correction 3 above);
  its decoder still fails every prompt encoding. EfficientSAM-S shares
  that decoder architecture and is expected to fail the same way — the
  bench settles it.
- EfficientViT-SAM / RepViT-SAM / SAM ViT-B decoder I/O names/shapes are
  unverified until the live run logs them (harness handles this by
  inspection + candidate prompt encodings, but the registry cannot be
  corrected until then).
- SAM2's box-prompt encoding for the SharpAI export is undocumented
  (README shows points only). The harness tries the SAM convention first
  (two points, labels [2,3]) and records what worked; if none works, the
  SAM2 rows are failed rows, not silent scores.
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

## Phase 4 (2026-11-30) — 100–180 MB band + video-capable research

- **YOLOv12l-seg (rank 26, 115.5 MB)** — the pick. Newest YOLO-seg, COCO
  mAPmask 43.2, graph I/O verified identical to the existing yolo-seg
  runner (zero harness changes). Bench first.
- **YOLOv8l-seg (rank 27, 184.1 MB)** — borderline, mobilint export, I/O
  unverified (singular-names caveat from yolo11l-seg). Bench only if the
  180 MB band is soft.
- **SlimSAM-77 (rank 28, 39.8 MB)** — below-band control row, Xenova
  transformers export. Harness fixes landed with it: the generic
  encoder-decoder branch now passes ALL encoder outputs the decoder
  accepts by name, and the 3-mask best-IoU pick triggers on any IoU
  output (iou_predictions or iou_scores).
- **Copy Results button** — builds a compact markdown ranking summary to
  the clipboard for pasting into chat; full detail stays in Export JSON.
- **Video:** XMem is the only true video-VOS browser ONNX found (62.4 MB
  weights + stubs) but needs a custom loader + video pipeline — not
  benchable in this image arena, parked. ProPainter-ONNX is video
  inpainting, not masking, NTU S-Lab non-commercial. SAM2 (ranks 18–21)
  remains the only video-capable models benchable here, image-mode only.
  Video processing is planned for the tool; Safari compatibility is
  convenient but no longer required; video mode falls back to per-frame
  detection when a video model cannot run.
- **Correction:** mobilint DOES ship prebuilt single-file ONNX for
  YOLOv8x-seg (287.4 MB), YOLO11x-seg (248.7 MB), YOLOv9e-seg (239.4 MB)
  — all out of band, so the prior "not shortlisted" conclusion stands,
  but the reason is now "ONNX exists but too big," not "no ONNX exists."
  Export-only in-band options (fp16): YOLO26x-seg (~126 MB, mAPmask
  47.0 — highest YOLO-seg number anywhere), YOLOv8x-seg (~144 MB),
  YOLO11x-seg (~124 MB), YOLOv9e-seg (~121 MB), YOLOv12x-seg (~129 MB).
- **Sample-image "RK" ghost (2026-11-30):** Kaleb's own run confirms the
  Nov 29 finding — after Remove, a readable "RK" ghost (tail of
  "WATERMARK") plus a small "o" remain on the plain gradient. CAUSE FOUND
  2026-11-30 (live repro on his Chrome, WebGPU): it is the inpaint CROP,
  not the mask and not LaMa — the crop was 768×768 at (0,0) on a
  1024×768 image, so x 768–1024 was never inpainted, and the "RK" tail
  sits at x 779–848. The mask fully covers those letters (51,968 px,
  overlay confirms), LaMa never sees them, and the second pass reuses the
  same mask/crop so it cannot fix it. FIX (worker 2026-11-30a, commit
  16cabe28): the crop square is now centred on the mask bbox instead of
  anchored top-left. Faint traces inside the crop (blue circle, maroon
  square edge) are genuine LaMa remnants — the painter bench quantifies
  those. This supersedes the earlier "painter, not mask" reading.

## Phase 4 bench run (2026-11-30, Kaleb's Chrome, WebGPU) — ALL 3 FAILED, no measurements

Results JSON: `masking-arena-results-2026-11-30.json` (12 rows, ranking
empty). All three failures are fixable harness/URL issues, not model
verdicts. Fixes landed in arena.js the same day; re-run pending.

- **YOLOv12l-seg — load-failed: "Failed to fetch" on all 4 images.**
  The GitHub release URL works in curl (302 → release-assets, 200,
  115,492,136 B) but sends NO Access-Control-Allow-Origin, so a browser
  fetch from github.io is refused. Fix: re-host the file on a CORS
  origin (HuggingFace). No CORS mirror found (jsDelivr gh 404 — the
  file is a release asset, not a repo file; HF search found no
  yolov12l-seg ONNX). File downloaded locally
  (`test-tools/yolo-inspect/yolov12l-seg.onnx`, size verified) for the
  HF upload.
- **YOLOv8l-seg — inference-failed: "Cannot read properties of
  undefined (reading 'inputSize')" on all 4 images.** Root cause: the
  registry had the model but YOLOSEG_CFG did not — runYoloSeg read
  cfg.inputSize off undefined. Fix: YOLOSEG_CFG entries added for
  yolov8n-seg, yolov8s-seg, yolov12l-seg, yolov8l-seg (all 640/160/32/80,
  centred, same as yolov8m-seg). Graph I/O VERIFIED by direct inspection
  2026-11-30: input "input" [1,3,640,640]; output "output" [1,116,8400];
  prototypes under the Shape-op-artifact name "onnx::Shape_567"
  [1,32,160,160]. Fix: runYoloSeg now resolves output names from the
  live graph by shape (detection = 3-D [1, 4+classes+coeffs, anchors],
  prototypes = 4-D [1, coeffs, proto, proto]) and fails loudly with a
  clear reason if no prototype output exists.
- **SlimSAM-77 — decode-failed on all 4 images: "Invalid rank for
  input: input_points Got: 3 Expected: 4".** Encoder works (embeddings
  [1,256,64,64], encode ~8.4–11 s). Fix: two new prompt attempts added
  to decodeBoxPrompt — input-points-1x1x2x2 (float32 labels) and
  input-points-1x1x2x2-int64 (int64 labels). Live graph I/O confirmed:
  encoder pixel_values → image_embeddings + image_positional_embeddings;
  decoder input_points/input_labels + both embeddings → iou_scores,
  pred_masks [1,1,3,256,256].
- **Box picks (verified in the run):** comic-2x watermark Box 2 @0.79
  (1293,1844), must-not Box 1 @0.83 (717,980) — mustnotBoxIdx=0 as
  required. Comic 1x: only 1 box, must-not none. Sample-4096: YOLO26
  found 6 boxes (the diagonal splits into pieces at 4096).
- **Copy Results button:** works (page reported "Summary copied") but
  the browser tool could not read the clipboard back (no paste path) —
  the JSON export is the reliable record. Kaleb uploaded the JSON
  himself; it matches the browser's download byte-for-byte.

## Painter bench (2026-11-30) — paint.html / paint.js

Separate page for INPAINTERS (the masking arena scores masks; this one
scores what the painter does with a mask). One fixed mask per image,
same for every painter. Sample kinds use the exact GT watermark glyph
mask dilated 3; comic kinds use the stroke-proxy mask inside the picked
YOLO watermark box. Same crop → inpaint → paste-back pipeline as the
main tool's Remove (with the 2026-11-30 centering fix). Metrics: masked
PSNR + L1 vs the clean sample scene rendered in-app without the
watermark (sample kinds only), full-image PSNR, YOLO26 re-detection on
the result (residual check). Ranking by mean masked PSNR on sample
images, desc. Copy Results summary + JSON export, same as the arena.

Registry (all URLs verified HTTP 200, 2026-11-30):
- **P0 Big-LaMa int4/int8 (shipped baseline, 37 MB)** — dual input
  image+mask, session option disable_quant_qdq=1, output 0..255.
- **P1 LaMa big-lama full-fp16 compute, g-ronimo (106.6 MB)** — TOP
  PICK. Single 4ch input [1,4,512,512], fixed 512, FFTs replaced by
  matmuls (no DFT op — the safe WebGPU pick). Same weights as the
  shipped model at ~full precision.
- **P2 LaMa big-lama weight-only fp16, g-ronimo (110.5 MB)** — single
  4ch input, dynamic H/W multiples of 32 (fed 512). Still uses DFT ops
  → likely CPU fallback on WebGPU under ORT 1.27.0.
- **P3 LaMa manga fp16, Liiesl (108.8 MB)** — single 4ch input, fixed
  512. Manga-trained contrast test.
- **P4 LaMa-Dilated, Qualcomm AI Hub (182.8 MB)** — 2.8 MB over band,
  I/O unverified, no published numbers. The bench verifies its graph
  at load and tries the dual image+mask feeds per its card.

Painter research (2026-11-30): the 100–180 MB band is almost entirely
LaMa — the shipped 37 MB model IS big-lama quantized int4/int8
(othytenk card PSNR 31.4/24.2 dB vs int8-only 36.8/31.2 dB). MAT, ZITS,
FcF, CoModGAN, PUT, HiFill, WaveFill, EdgeConnect have no ONNX;
diffusion is out. Video: ProPainter-ONNX fp16 ~128.6 MB is the only
video-inpainting browser ONNX (non-commercial); E2FGVI-HQ .pth 164.5 MB
is export-only.

Run brief: load the 4 test images (sample generated in-app; comic,
comic-2x, sample-4096 as files), run YOLO detect once per image,
confirm the comic-2x watermark box is Box 2 @0.79, run the paint bench
with all 5 painters checked, WebGPU, then Copy Results + Export JSON.
Not yet run — pending after the arena fixes are pushed.

## Phase 5 (2026-12-02) — SAM3, text prompts vs box prompt

SAM3 (Meta, released 2026-11-20, ~860M params) is the first bench model
that can find a watermark WITHOUT a YOLO box: its text workflow detects
+ segments every instance of a text concept. The bench asks whether the
no-box approach beats the box-prompted incumbents (XL0, FastSAM-s).

Registry ranks 29–33 (all bench-only — SAM License, NOT open-source;
do not ship SAM3 as the default masker without a licence check):
- **29 SAM3 box-prompt (int8, Autognosi, ~493 MB)** — tracker vision
  encoder (483 MB) + prompt decoder (10 MB). The control: same model,
  YOLO box as prompt, directly comparable to XL0/FastSAM. Both graphs
  are external-data models (.onnx stub + model.onnx.data); the harness
  loads them via the ORT Web 1.27.0 `externalData` session option
  (verified in the dist bundle; tries the URL form first, then
  fetched-bytes with path 'model.onnx.data'). If the live bench fails
  on external data, re-host inlined single-file versions on HF.
- **30 SAM3 text 'watermark' (int8, rusen, ~889 MB)** — vision (466 MB)
  + text (387 MB) + detector (35 MB), all single-file. No box.
- **31 SAM3 text 'logo' (int8, rusen, ~889 MB)** — same files.
- **32 SAM3 text 'text' (int8, rusen, ~889 MB)** — same files. Broad
  prompt: expect it to also grab the must-not title/caption (high
  leakage). Control for "does the concept need to be watermark-specific".
- **33 SAM3 text 'watermark text' (int8, rusen, ~889 MB)** — same
  files. Two-word phrase: tests whether a more specific phrase beats
  the single word.

Verified locally on CPU (onnxruntime 1.32.0) BEFORE the arena code was
written — graph I/O, tokens, and both pipelines:
- Rusen decoder I/O (live): inputs original_height/width int32 scalars,
  vision_pos_enc_2, backbone_fpn_0/1/2, language_mask [1,32] bool,
  language_features [32,1,256], box_coords [1,1,4] float32 zeros,
  box_labels [1,1] int32 ones, box_masks [1,1] bool ones; outputs
  boxes [N,4], scores [N], masks [N,1,H,W] bool at ORIGINAL resolution
  (already thresholded). The README's types are wrong in two places
  (it says int64 for tokens and original_height/width; the graphs say
  int32) — the harness trusts the live graphs.
- Rusen vision encoder: input image uint8 [3,1008,1008] (NO batch dim);
  outputs vision_pos_enc_0/1/2 + backbone_fpn_0/1/2. Rusen language
  encoder: tokens int32 [1,32] -> text_attention_mask [1,32] bool,
  text_memory [32,1,256], text_embeds [32,1,1024].
- Autognosi tracker encoder: pixel_values [1,3,1008,1008] float32 ->
  image_embeddings_0 [1,32,288,288], _1 [1,64,144,144], _2 [1,256,72,72].
  Prompt decoder: embeddings + input_points [1,1,N,2] float32 +
  input_labels [1,1,N] int64 -> pred_masks [1,1,4,288,288], iou_scores
  [1,1,4], object_score_logits [1,1,1]. Box = two corner points,
  labels [2,3]. Pick rule (Autognosi): best of tokens 1-3 by IoU,
  unless token 0 is stable (inner/outer >= 0.98 at +/-0.05).
- CLIP BPE tokens (verified two ways: HF tokenizers on the Autognosi
  tokenizer.json, and rusen's clip_tokenizer.json encoder map):
  'watermark' = [49406, 2505, 2110, 49407], 'logo' = [49406, 5750,
  49407], 'text' = [49406, 4160, 49407], 'watermark text' = [49406,
  2505, 2110, 4160, 49407]; all 0-padded to length 32, int32.
- Preprocessing (both workflows): STRETCH to 1008x1008, bilinear.
  Box workflow normalises (x/255 - 0.5)/0.5; text workflow takes uint8
  straight in. Detector score threshold 0.5 (Autognosi default).

Local smoke-test results (CPU, 2026-12-02):
- Text 'watermark' on the comic (894x1280): 2 detections — the
  "@ba.annan" handle (0.709, mask 4426 px) AND the red "Ba.annan"
  artist signature at the bottom edge (0.673, mask 4269 px). It did NOT
  touch the "coins on blood?" must-not bubble. The signature is outside
  both GT regions, so it counts as neither coverage nor leakage in the
  bench — but masking an artist's signature would be wrong in the real
  tool, so note it.
- Text 'watermark' on the 4096 sample: 0 detections. The big diagonal
  semi-transparent text does not read as a "watermark" concept to the
  model at 1008px. The bench will score this as 0% coverage on sample
  images unless another prompt fires.
- Box workflow on the comic with the YOLO watermark box (601,919,
  274x53): picked token 0 (stable, inner 452 / outer 457), IoUs
  [0.805, 0.775, 0.441, 0.821], object score 21.5, mask 6314 px
  covering the handle cleanly, no signature, no bubbles. (One script
  bug caught locally first: input_points must be rank 4 [1,1,2,2] —
  the same "Got: 3 Expected: 4" SlimSAM-77 hit in Phase 4.)
- Memory hazard: the text detector returns up to 200 FULL-RES bool
  masks ([N,1,H,W]). A broad prompt on the 4096 image could return
  200 x 12.6 MB = 2.5 GB of mask data. The harness caps the union at
  the top 10 detections by score and logs the returned/kept counts.
  A 3-prompt CPU run on the comic OOM-killed the 6 GB VM once (the
  'text' prompt returning many detections); the bench runs on Kaleb's
  GPU browser, not the VM.

Run brief: load the 4 test images, run YOLO detect once per image,
run the bench with ONLY the 5 SAM3 rows checked (ranks 29-33),
opacity Both, WebGPU, then Copy Results + Export JSON. Not yet run —
pending the push below, on Kaleb's Chrome.

## Phase 5 bench run (2026-12-02, Kaleb's Chrome, WebGPU) — SAM3, DONE

Ran 17:06–18:24 CST (~78 min), 40 rows, no errors, no load failures.
Results: `results-2026-12-02-phase5.json` (in this folder). Environment:
Chrome 158 on Windows, WebGPU, ORT 1.27.0. YOLO26 detect: sample 1 box
@0.90, comic 1 box @0.67, comic-2x 3 boxes, sample-4096 6 boxes. Box
picks: comic-2x watermark Box 2 @0.79, must-not Box 1 @0.83.

Ranking (leakage <=5% group first, then coverage desc):
1. **SAM3 text 'watermark' — 13.3% / 0% leak**, mean mask 8,107 px,
   heap 1,173 MB. The ONLY text prompt that fires at all.
2. SAM3 text 'logo' — 0% / 0%, 0 detections everywhere.
3. SAM3 text 'text' — 0% / 0%, 0 detections everywhere.
4. SAM3 text 'watermark text' — 0% / 0%, 0 detections everywhere.
5. **SAM3 box-prompt — 41.4% / 11.2% leak**, mean mask 122,747 px,
   heap 575 MB. Highest coverage of the five, ranks last because its
   mean leakage exceeds 5%.

Per-model detail:
- **Box-prompt (493 MB, load 59 s):** external-data load WORKED on
  first try (the open risk is closed). Sample 73.7%/0.3%; comic 58%
  cov with opacity OFF but 0.3% with it ON (30 px mask — the opacity
  test nearly erases it); comic-2x 76.9% cov OFF / 0.3% ON with
  49.9%/38.2% leakage into the must-not bubble; sample-4096 24%/0%.
  Mean encode ~181 s/image.
- **Text 'watermark' (889 MB, load 46 s first, ~9 s cached after):**
  sample 0% (0 detections), sample-4096 0% (0 detections); comic
  41.5% cov OFF / 0% ON; comic-2x 64.9% cov OFF / 0% ON. Both comic
  rows return the same 2 detections (handle + red signature). With
  opacity ON the note reads "opacity dropped 1" and the surviving
  mask (~4,267 px on comic) scores 0% coverage — the opacity test
  drops the handle and keeps the signature. Mean encode ~206 s/image,
  decode ~15 s/image, heap ~1,173 MB.
- **'logo' / 'text' / 'watermark text':** 0 detections on all 4
  images, both opacity modes. More specific wording does not help;
  only the single word 'watermark' fires.

Verdict vs the incumbents (Phase 3): XL0 is 63.7%/4.3%, FastSAM-s
34.3%/2.5%. SAM3 box-prompt (41.4%/11.2%) beats FastSAM on coverage
but loses on leakage and loses to XL0 on both. SAM3 text 'watermark'
(13.3%/0%) is far below XL0 on coverage, with zero leakage. SAM3
does NOT win the bench, and at ~3.5 min/image encode it is also the
slowest model benched. Text-only is not better than YOLO+box on this
set: on the real comic it scores 41.5%/64.9% (opacity off) vs the
box model's 58%/76.9%, and 0% on both samples vs 73.7%/24%. The
narrow-validation caveat stands: the two comic images are the same
image at two scales, and the samples are synthetic — a wider set of
real watermarked images is still the missing test.

## Validation set v2 (2026-12-02) — wider text-vs-box test

Built because the Phase 5 verdict rests on a narrow set (4 images, two
the same comic at two scales, plus synthetic samples) and Kaleb would not
judge text-vs-box on that alone. Four synthetic 1024x768 styles, exact
GT, hosted on HuggingFace (`Godcraft007/watermark-validation-v2`) —
the GitHub snapshot push is UTF-8-only, so the 1.5 MB PNGs cannot go
through it; HF resolve URLs send CORS (verified Dec 2). Generator:
`~/workspace/watermark-test-set-v2/generate.py` (manifest.json
alongside it). Load with the "Load v2 validation set" button — GT
masks attach up front, so scoring needs no YOLO box (the
box-prompted runners still use the YOLO boxes, as usual).

- **v2-tiktok-handle** — opaque @example.creator handle bottom-right,
  GT 6,968 px (0.89%). Must-not: red "~ maria" signature bottom-left,
  fixed rect (22,690,150x48) from the generator geometry. Tests whether
  text prompts mask the signature (the comic failure mode).
- **v2-stock-diagonal** — semi-transparent "STOCK PHOTO" diagonal,
  -25 deg, alpha 115/255, GT 21,344 px (2.71%). Different angle/alpha
  from the sample text missed. No must-not.
- **v2-translucent-logo** — centred translucent circular logo + "ACME"
  wordmark, alpha 90/255, GT 10,343 px (1.32%). Tests whether 'logo'
  fires where 'watermark' may not. No must-not.
- **v2-corner-bug** — small opaque "© 2026 NEWS" corner bug top-left,
  GT 9,348 px (1.19%). Must-not: opaque caption "A quiet street at
  dusk" bottom-left, fixed rect (18,700,400x50).

GT convention matches the sample: a pixel is watermark iff the
watermark layer's alpha > 0. Must-not rects are approximate (same
caveat as the comic proxy: the rectangle includes background, so
leakage counts mask pixels anywhere in the rect, not only on glyphs).
Limits, stated plainly: the backgrounds are synthetic, not real
photos — wider styles, but still not real-image validation. A real
watermarked image from Kaleb's friend remains the best addition.

Run brief (not yet run): load the v2 set, run YOLO detect, check the
per-image box picks, run ONLY the 5 SAM3 rows (ranks 29-33), opacity
Both, WebGPU, Copy Results + Export JSON. Estimate ~1 hour (SAM3
vision encode ran ~145-205 s/image in Phase 5). XL0 + FastSAM-s as
controls is a follow-up option, not in this run.
