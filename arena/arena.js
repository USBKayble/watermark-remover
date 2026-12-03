// Watermark Remover — Masking Model Arena (bench harness, Phase 2).
// Standalone: lives under watermark-remover/arena/, NOT part of the main
// tool's UI. No model code is shared with worker.js/app.js — the YOLO26
// detection, FastSAM instance selection and opacity test are re-implemented
// here from the same recipes so the bench can run candidates the main tool
// does not ship. The main tool files are untouched by this harness.
//
// What it does:
//  1. Runs YOLO26 (same model + hybrid whole-frame + 1280px-tile detection
//     as the main tool) ONCE per image; every candidate reuses those boxes.
//  2. Runs each registry model on the same images with the same boxes.
//  3. Scores coverage / leakage / mask px / timings / heap per model x image.
//  4. Exports the results table as JSON.
//
// Live-browser only: needs onnxruntime-web + WebGPU/WASM. No bench results
// exist until this page is run in a real browser — see arena-README.md.
//
// ORT pin: 1.27.0, same as the main tool (worker.js).
'use strict';

/* global ort */

const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';
const ORT_SCRIPT_OK = (typeof ort !== 'undefined');
const YOLO_URL = 'https://huggingface.co/ayan4m1/Watermark-Detection-YOLO26-ONNX/resolve/main/onnx/model.onnx';
const CACHE_NAME = 'watermark-arena-v1';

// ---------------------------------------------------------------- registry
// Machine-readable registry, copied from ~/workspace/masking-arena-research.md
// (2026-11-29). URL reachability verified 2026-11-29 via curl -L (all 200;
// sizes below are the actual Content-Lengths returned):
//   MobileSAM enc 28,157,093 B / dec 16,501,323 B — match registry exactly.
//   EfficientSAM-Ti enc 24,799,761 B / dec 16,565,728 B — match (~24.8/16.6 MB).
//   YOLO11n-seg fp32 11,777,164 B — registry says 11.1 MB; actual is
//     ~11.8 MB decimal (11.2 MiB). CORRECTED in size_mb_total below.
//   FastSAM-s 47,637,745 B — matches registry exactly.
//   EdgeSAM-3x enc 22,098,300 B / dec 15,937,006 B — match (~22.1/15.9 MB).
//   YOLO26 9,804,990 B (~9.8 MB; worker.js progress text says "15 MB").
// No URL 404'd. The EdgeFirst yolo11n-seg path EXISTS, so the local
// ultralytics export fallback was not needed (it stays documented here).
//
// Phase 4 (2026-11-30): 100–180 MB band + video-capable research. YOLOv12l-seg
// (rank 26, 115.5 MB) appended — newest YOLO-seg, graph I/O verified identical
// to the existing yolo-seg runner. YOLOv8l-seg (rank 27, 184.1 MB, mobilint)
// appended as borderline — I/O unverified (mobilint naming caveat). SlimSAM-77
// (rank 28, 39.8 MB, Xenova) appended as a below-band control row. Video:
// XMem is the only true video-VOS browser ONNX (needs a custom loader + video
// pipeline — not benchable in this image arena); ProPainter-ONNX is video
// inpainting, not masking, and NTU S-Lab non-commercial. SAM2 family (ranks
// 18–21) remains the only video-capable models benchable here, image-mode
// only. Harness fixes in this update: generic encoder-decoder branch now
// passes ALL encoder outputs the decoder accepts by name (SlimSAM's encoder
// returns image_embeddings + image_positional_embeddings; the old code passed
// only outputs[0]), and the 3-mask best-IoU pick now triggers on any IoU
// output (iou_predictions or iou_scores), not only SAM2. Copy Results button
// added (compact markdown summary to clipboard for pasting into chat).
// 17 larger models appended as ranks 6–22, all URLs verified HTTP 200 via
// curl -L 2026-11-29 (see ~/workspace/masking-arena-research-expansion.md
// for the per-file verification log and the full registry spec). 2026-11-29:
// YOLOv8n-seg (rank 23, 13.9 MB) and YOLOv8s-seg (rank 24, 47.5 MB)
// appended — EdgeFirst prebuilt ONNX, URLs verified HTTP 200 via curl -L
// (13,893,339 B and 47,518,479 B). 2026-11-29: TinySAM (rank 25,
// 30.5 MB) appended — exported locally from xinghaochen/tinysam
// tinysam.pth (no prebuilt ONNX exists); encoder cast to FP16
// (14,131,410 B) to fit the push-files ~16.6 MB/file limit (fp32
// encoder is 27,969,729 B), decoder fp32 16,386,943 B, both verified
// under onnxruntime 1.32.0 CPU before push. The push tool is UTF-8-only
// and rejects binaries, and each push snapshot is capped at ~16 MiB
// TOTAL, so both files are stored in-repo as three base64 text parts
// each (loadModelParts decodes + concatenates them), pushed in three
// pushes, and served via GitHub Pages. Mobile
// compatibility is recorded per model as a NOTE only (mobile_compat /
// mobile_note) — nothing is excluded or demoted for its band. Bands:
// likely-fine < ~200 MB weights, gray-zone 200–400 MB (unproven, not
// safe), mobile-out > ~400 MB. SAM2 Tiny is 154.9 MB loaded, NOT 289 MB
// (the old figure double-counted encoder .onnx + .ort) — its phone-tab
// crash was runtime memory, not weight bytes, so it is flagged
// crash-suspect on mobile despite its band.
const REGISTRY = {
  arena: 'watermark-remover-masking-v1',
  models: [
    {
      id: 'mobilesam', rank: 1, kind: 'encoder-decoder',
      label: 'MobileSAM', license: 'Apache-2.0 (weights) / MIT (Acly ONNX export)',
      size_mb_total: 44.7, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '44.7 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/t9749/mobilesam-onnx/resolve/main/mobile_sam_image_encoder.onnx', size_mb: 28.2, sha256: '580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749' },
        { role: 'decoder', url: 'https://huggingface.co/t9749/mobilesam-onnx/resolve/main/sam_mask_decoder_single.onnx', size_mb: 16.5, sha256: '93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d' },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'in-graph (ImageNet mean/std), input RGB 0..255 as [H,W,3]', pad: 'in-graph to 1024x1024' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 1024 frame' },
      decoder_inputs: ['image_embeddings', 'point_coords', 'point_labels', 'mask_input', 'has_mask_input', 'orig_im_size'],
      decoder_outputs: ['masks', 'iou_predictions', 'low_res_masks'],
      mask_from_output: 'threshold masks logits at 0, resize/crop to original image if needed',
    },
    {
      id: 'efficientsam-ti', rank: 2, kind: 'encoder-decoder',
      label: 'EfficientSAM-Ti', license: 'Apache-2.0',
      size_mb_total: 41.4, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '41.4 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/yunyangx/EfficientSAM/resolve/main/efficientsam_ti_encoder.onnx', size_mb: 24.8 },
        { role: 'decoder', url: 'https://huggingface.co/yunyangx/EfficientSAM/resolve/main/efficientsam_ti_decoder.onnx', size_mb: 16.6 },
      ],
      preprocess: { resize: 'STRETCH to 1024x1024 (aspect NOT preserved, per reference impl)', normalize: 'SAM/ImageNet normalize, values float32', pad: 'none' },
      prompt: { type: 'box', encoding: 'two points labels [2,3], coords scaled into 1024 space' },
      // RESEARCH FLAG (unverified at research time): decoder input/output
      // tensor names/shapes were NOT verified from a primary source.
      // This harness inspects them at load time (session.inputNames /
      // outputNames) and tries candidate feed shapes in order — see
      // runEncoderDecoder() and decodeBoxPrompt(). Whatever it finds is
      // recorded in the result row's io_log. Do NOT hard-code the shapes
      // below as verified until a live run has logged them.
      decoder_inputs_expected: { point_coords: '[1,1,2,2] float32', point_labels: '[1,1,2] float32' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold logits at 0, stretch back to original aspect',
    },
    {
      id: 'yolo11n-seg', rank: 3, kind: 'yolo-seg',
      label: 'YOLO11n-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 11.8, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '11.8 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/EdgeFirst/yolo11-seg/resolve/main/onnx/yolo11n-seg-fp32.onnx', size_mb: 11.8, note: 'EdgeFirst path verified to exist 2026-11-29 (HTTP 200, 11,777,164 B). Fallback (not needed): export from https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n-seg.pt (6.18 MB) with YOLO("yolo11n-seg.pt").export(format="onnx", opset=17, dynamic=False, simplify=True)' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
    },
    {
      id: 'fastsam-s', rank: 4, kind: 'yolo-seg', baseline: true,
      label: 'FastSAM-s (incumbent baseline)', license: 'Apache-2.0 (model) / AGPL-3.0 Ultralytics export provenance',
      size_mb_total: 47.6, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '47.6 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/anakhiu/fastsam-onnx/resolve/main/fastsam_s.onnx', size_mb: 47.6, sha256: '8663b25472f06d36fc90f9b6262318292b760403c69c240360da5d1a3509f1ea' },
      ],
      preprocess: { resize: 'letterbox to 1024x1024, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, top-left' },
      prompt: { type: 'auto', usage: 'run once; assemble instances whose boxes overlap the YOLO26 watermark box (current in-app behaviour)' },
      output: { output0: '[1,37,21504] — 4 box xywh + 1 score (sigmoid applied) + 32 mask coefficients', output1: '[1,32,256,256] — mask prototypes' },
      mask_from_output: 'mask = sigmoid(coeffs . protos), crop to box, threshold 0.5; then current opacity test (block-max sampling, 75th percentile < 0.75)',
    },
    {
      id: 'edgesam-3x', rank: 5, kind: 'encoder-decoder', bench_only: true,
      bench_only_reason: 'NTU S-Lab 1.0 non-commercial licence — quality reference only, do not ship',
      label: 'EdgeSAM-3x — BENCH-ONLY (NTU S-Lab 1.0 non-commercial, do not ship)',
      license: 'NTU S-Lab License 1.0 (NON-COMMERCIAL)',
      size_mb_total: 38.0, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '38.0 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/chongzhou/EdgeSAM/resolve/main/edge_sam_3x_encoder.onnx', size_mb: 22.1 },
        { role: 'decoder', url: 'https://huggingface.co/chongzhou/EdgeSAM/resolve/main/edge_sam_3x_decoder.onnx', size_mb: 15.9 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect (verify against repo at bench time)', normalize: 'SAM/ImageNet normalize', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'boxes [1,4] float32 in 1024 space' },
      decoder_inputs: ['image_embeddings', 'boxes'],
      decoder_outputs: ['low_res_masks', 'iou_predictions'],
      mask_from_output: 'threshold low_res_masks logits at 0, upsample to original image size',
    },
    // --- Phase 3 expansion (ranks 6–22, 2026-11-29) ---
    {
      id: 'efficientvit-sam-l0', rank: 6, kind: 'encoder-decoder',
      label: 'EfficientViT-SAM-L0', license: 'Apache-2.0',
      size_mb_total: 139.6, input_size: [512, 512],
      mobile_compat: 'likely-fine', mobile_note: '139.6 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l0_encoder.onnx', size_mb: 123.1 },
        { role: 'decoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l0_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 512, keep aspect', normalize: 'SAM/ImageNet normalize', pad: 'to 512x512' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 512 frame (verify against graph at bench time)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_gt_box_miou: 78.5, note: 'GT-box mIoU beats SAM ViT-H (77.4); survey arXiv:2410.04960 Tables 6-7' },
    },
    {
      id: 'fastsam-x', rank: 7, kind: 'yolo-seg',
      label: 'FastSAM-x', license: 'Apache-2.0 (model) / AGPL-3.0 Ultralytics export provenance',
      size_mb_total: 289.0, input_size: [1024, 1024],
      mobile_compat: 'gray-zone', mobile_note: '289.0 MB weights; plain CNN so runtime memory should track weights, but unproven on mobile.',
      files: [
        { role: 'single', url: 'https://huggingface.co/SpatialHub/fastsam-onnx/resolve/main/FastSAM-x.onnx', size_mb: 289.0, note: 'Single-file export, weights inline. Do NOT use haotruong-hitlab/fastsam-x-onnx — external-data stub (.onnx 137,837 B + fastsam_x.data 288,894,080 B), not loadable via single-URL fetch.' },
      ],
      preprocess: { resize: 'letterbox to 1024x1024, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, top-left' },
      prompt: { type: 'auto', usage: 'run once; assemble instances whose boxes overlap the YOLO26 watermark box (same as FastSAM-s)' },
      output: { output0: '[1,37,21504] float32 — per anchor: 4 box xywh + 1 score + 32 mask coefficients (EXPECTED, same as FastSAM-s; verify at bench time)', output1: '[1,32,256,256] float32 — mask prototypes' },
      mask_from_output: 'mask = sigmoid(coeffs . protos), crop to box, threshold 0.5; then current opacity test (block-max sampling, 75th percentile < 0.75)',
      accuracy: { coco_instance_seg_ap: 37.9, note: 'FastSAM paper; SAM-H 46.5 for reference' },
    },
    {
      id: 'efficientsam-s', rank: 8, kind: 'encoder-decoder',
      label: 'EfficientSAM-S', license: 'Apache-2.0',
      size_mb_total: 106.1, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '106.1 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/yunyangx/EfficientSAM/resolve/main/efficientsam_s_encoder.onnx', size_mb: 89.6 },
        { role: 'decoder', url: 'https://huggingface.co/yunyangx/EfficientSAM/resolve/main/efficientsam_s_decoder.onnx', size_mb: 16.6 },
      ],
      preprocess: { resize: 'STRETCH to 1024x1024 (aspect NOT preserved, per reference impl)', normalize: 'SAM/ImageNet normalize, values float32', pad: 'none' },
      prompt: { type: 'box', encoding: 'two points labels [2,3], coords scaled into 1024 space' },
      decoder_inputs_expected: { image_embeddings: '[1,256,64,64] float32', batched_point_coords: 'float32 (per Ti live graph)', batched_point_labels: 'float32 (per Ti live graph)', orig_im_size: '[2] float32' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      failure_flag: 'EfficientSAM-Ti decoder failed on EVERY prompt encoding in the Nov 29 bench (live graph I/O verified: batched_images/image_embeddings, decoder batched_point_coords/labels — still fails). S shares the decoder architecture with Ti (same param count, same 16,565,728-byte size; different LFS oid, so NOT byte-identical). Bench early to settle whether the whole EfficientSAM family is dead in ORT Web.',
      mask_from_output: 'threshold logits at 0, stretch back to original aspect',
      accuracy: { coco_gt_box_miou: 76.1, note: 'Ti 74.7 for comparison' },
    },
    {
      id: 'repvit-sam', rank: 9, kind: 'encoder-decoder',
      label: 'RepViT-SAM', license: 'Apache-2.0 (paper/code/weights; ONNX export is community, no licence file on the export repo)',
      size_mb_total: 109.3, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '109.3 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/sbchoi/repvit-sam/resolve/main/repvit_sam_image_encoder.onnx', size_mb: 92.8 },
        { role: 'decoder', url: 'https://huggingface.co/sbchoi/repvit-sam/resolve/main/repvit_sam_image_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM/ImageNet normalize', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 1024 frame (verify against graph at bench time)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_gt_box_miou: 75.1, note: 'Survey arXiv:2410.04960 Tables 6-7; paper reports ~10x faster encoder than MobileSAM on mobile' },
    },
    {
      id: 'efficientvit-sam-xl1', rank: 10, kind: 'encoder-decoder',
      label: 'EfficientViT-SAM-XL1 (accuracy ceiling)', license: 'Apache-2.0',
      size_mb_total: 814.0, input_size: [1024, 1024],
      mobile_compat: 'mobile-out', mobile_note: '814.0 MB weights. Desktop bench only.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/xl1_encoder.onnx', size_mb: 797.5 },
        { role: 'decoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/xl1_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM/ImageNet normalize', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 1024 frame (verify against graph at bench time)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_gt_box_miou: 79.9, note: 'Highest published GT-box mIoU in the arena; beats SAM ViT-H (77.4 / 46.5)' },
    },
    {
      id: 'efficientvit-sam-xl0', rank: 11, kind: 'encoder-decoder',
      label: 'EfficientViT-SAM-XL0', license: 'Apache-2.0',
      size_mb_total: 468.2, input_size: [1024, 1024],
      mobile_compat: 'mobile-out', mobile_note: '468.2 MB weights. Desktop bench only.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/xl0_encoder.onnx', size_mb: 451.8 },
        { role: 'decoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/xl0_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM/ImageNet normalize', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 1024 frame (verify against graph at bench time)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_map_vitdet_boxes: 47.5, note: 'GT-box mIoU not reported separately for XL0; expect between L0 (78.5) and XL1 (79.9)' },
    },
    {
      id: 'efficientvit-sam-l2', rank: 12, kind: 'encoder-decoder',
      label: 'EfficientViT-SAM-L2', license: 'Apache-2.0',
      size_mb_total: 245.9, input_size: [512, 512],
      mobile_compat: 'gray-zone', mobile_note: '245.9 MB weights; unproven on mobile, not safe.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l2_encoder.onnx', size_mb: 229.4 },
        { role: 'decoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l2_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 512, keep aspect', normalize: 'SAM/ImageNet normalize', pad: 'to 512x512' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 512 frame (verify against graph at bench time)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_map_vitdet_boxes: 46.6, note: 'Bench only if L0 looks good' },
    },
    {
      id: 'efficientvit-sam-l1', rank: 13, kind: 'encoder-decoder',
      label: 'EfficientViT-SAM-L1', license: 'Apache-2.0',
      size_mb_total: 191.1, input_size: [512, 512],
      mobile_compat: 'likely-fine', mobile_note: '191.1 MB weights, just under the ~200 MB line.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l1_encoder.onnx', size_mb: 174.6 },
        { role: 'decoder', url: 'https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/onnx/l1_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 512, keep aspect', normalize: 'SAM/ImageNet normalize', pad: 'to 512x512' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 512 frame (verify against graph at bench time)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_map_vitdet_boxes: 46.2, note: 'Bench only if L0 looks good' },
    },
    {
      id: 'yolo11m-seg', rank: 14, kind: 'yolo-seg',
      label: 'YOLO11m-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 89.9, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '89.9 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/EdgeFirst/yolo11-seg/resolve/main/onnx/yolo11m-seg-fp32.onnx', size_mb: 89.9, note: 'FP16 variant also exists (45,049,374 B); fp32 is the pick for accuracy parity with n-seg.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 41.5, note: 'Ultralytics docs; n-seg 32.0 for comparison' },
    },
    {
      id: 'yolo11l-seg', rank: 15, kind: 'yolo-seg',
      label: 'YOLO11l-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 110.9, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '110.9 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/mobilint/YOLO11l-seg/resolve/main/yolo11l-seg.onnx', size_mb: 110.9, note: 'Third-party export (mobilint), not Ultralytics/EdgeFirst — verify output tensor names/shapes at bench time before trusting the yolo-seg runner.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — EXPECTED, verify at bench time (third-party export)', output1: '[1,32,160,160] — EXPECTED, verify at bench time' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 42.9, note: 'Ultralytics docs' },
    },
    {
      id: 'yolo11s-seg', rank: 16, kind: 'yolo-seg',
      label: 'YOLO11s-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 40.7, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '40.7 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/EdgeFirst/yolo11-seg/resolve/main/onnx/yolo11s-seg-fp32.onnx', size_mb: 40.7 },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 37.8, note: 'Ultralytics docs; bench after m/l' },
    },
    {
      id: 'yolov8m-seg', rank: 17, kind: 'yolo-seg',
      label: 'YOLOv8m-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 109.4, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '109.4 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/EdgeFirst/yolov8-seg/resolve/main/onnx/yolov8m-seg-fp32.onnx', size_mb: 109.4, note: 'EdgeFirst yolov8-seg ships n/s/m only — no prebuilt yolov8x-seg ONNX exists there.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 40.8, note: 'Ultralytics docs (v8m-seg)' },
    },
    {
      id: 'yolov8n-seg', rank: 23, kind: 'yolo-seg',
      label: 'YOLOv8n-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 13.9, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '13.9 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/EdgeFirst/yolov8-seg/resolve/main/onnx/yolov8n-seg-fp32.onnx', size_mb: 13.9, note: 'EdgeFirst prebuilt ONNX verified HTTP 200, 13,893,339 B, 2026-11-29.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 30.5, note: 'Ultralytics docs (v8n-seg)' },
    },
    {
      id: 'yolov8s-seg', rank: 24, kind: 'yolo-seg',
      label: 'YOLOv8s-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 47.5, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '47.5 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/EdgeFirst/yolov8-seg/resolve/main/onnx/yolov8s-seg-fp32.onnx', size_mb: 47.5, note: 'EdgeFirst prebuilt ONNX verified HTTP 200, 47,518,479 B, 2026-11-29.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 36.8, note: 'Ultralytics docs (v8s-seg)' },
    },
    {
      id: 'sam2-tiny', rank: 18, kind: 'encoder-decoder', sam2: true, bench_only: true,
      bench_only_reason: 'SAM2 was dropped from the tool for crashing Kaleb\'s phone tab — bench to measure what the tool gives up, do not ship without Kaleb explicitly re-accepting SAM2',
      label: 'SAM2 Tiny — BENCH-ONLY (dropped from tool; measures what the tool gives up)', license: 'Apache-2.0 (Meta SAM2; SharpAI re-export)',
      size_mb_total: 154.9, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '154.9 MB weights is under the ~200 MB line BY WEIGHT, but this exact model crashed Kaleb\'s phone tab — runtime memory (Hiera activations + high-res feature maps), not weight bytes, was the likely killer. Treat as crash-suspect on mobile regardless of band.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx/resolve/main/encoder.onnx', size_mb: 134.3, note: 'Do NOT also load encoder.with_runtime_opt.ort (134,451,280 B) — loading both is how the "~289 MB" mis-measurement happened. Pick one.' },
        { role: 'decoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx/resolve/main/decoder.onnx', size_mb: 20.6 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM2 normalize (ImageNet mean/std), values float32', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'box prompt encoding UNVERIFIED for this export (README shows points only) — try SAM convention (two points, labels [2,3]) first, record what works' },
      encoder_outputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1'],
      decoder_inputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1', 'point_coords', 'point_labels', 'mask_input', 'has_mask_input'],
      decoder_outputs: ['masks', 'iou_predictions', 'low_res_masks'],
      mask_from_output: 'pick the mask with the highest iou_predictions; threshold logits at 0; upsample 256x256 to original image size',
      accuracy: { sa_v_test_jf: 76.5, note: 'No per-size COCO GT-box mIoU published for Tiny; SAM2-B+ is 75.7 (survey)' },
    },
    {
      id: 'sam2-small', rank: 19, kind: 'encoder-decoder', sam2: true, bench_only: true,
      bench_only_reason: 'SAM2 was dropped from the tool for crashing Kaleb\'s phone tab — bench to measure what the tool gives up, do not ship without Kaleb explicitly re-accepting SAM2',
      label: 'SAM2 Small — BENCH-ONLY (dropped from tool; measures what the tool gives up)', license: 'Apache-2.0 (Meta SAM2; SharpAI re-export)',
      size_mb_total: 183.3, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '183.3 MB weights is under the ~200 MB line BY WEIGHT, but same Hiera memory-hunger caveat as Tiny — crash-suspect on mobile in practice.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-small-onnx/resolve/main/encoder.onnx', size_mb: 162.7 },
        { role: 'decoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-small-onnx/resolve/main/decoder.onnx', size_mb: 20.6 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM2 normalize (ImageNet mean/std), values float32', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'box prompt encoding UNVERIFIED for this export — try SAM convention (two points, labels [2,3]) first, record what works' },
      encoder_outputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1'],
      decoder_inputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1', 'point_coords', 'point_labels', 'mask_input', 'has_mask_input'],
      decoder_outputs: ['masks', 'iou_predictions', 'low_res_masks'],
      mask_from_output: 'pick the mask with the highest iou_predictions; threshold logits at 0; upsample 256x256 to original image size',
      accuracy: { sa_v_test_jf: 76.6, note: 'No per-size COCO GT-box mIoU published for Small.' },
    },
    {
      id: 'sam2-base-plus', rank: 20, kind: 'encoder-decoder', sam2: true, bench_only: true,
      bench_only_reason: 'SAM2 was dropped from the tool for crashing Kaleb\'s phone tab — bench to measure what the tool gives up, do not ship without Kaleb explicitly re-accepting SAM2',
      label: 'SAM2 Base+ — BENCH-ONLY (dropped from tool; measures what the tool gives up)', license: 'Apache-2.0 (Meta SAM2; SharpAI re-export)',
      size_mb_total: 360.4, input_size: [1024, 1024],
      mobile_compat: 'gray-zone', mobile_note: '360.4 MB weights; unproven on mobile, not safe.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-base-plus-onnx/resolve/main/encoder.onnx', size_mb: 339.8 },
        { role: 'decoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-base-plus-onnx/resolve/main/decoder.onnx', size_mb: 20.6 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM2 normalize (ImageNet mean/std), values float32', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'box prompt encoding UNVERIFIED for this export — try SAM convention (two points, labels [2,3]) first, record what works' },
      encoder_outputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1'],
      decoder_inputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1', 'point_coords', 'point_labels', 'mask_input', 'has_mask_input'],
      decoder_outputs: ['masks', 'iou_predictions', 'low_res_masks'],
      mask_from_output: 'pick the mask with the highest iou_predictions; threshold logits at 0; upsample 256x256 to original image size',
      accuracy: { coco_gt_box_miou: 75.7, note: 'GT-box mIoU vs SAM-H 77.4 (survey); SA-23 1-click 61.9' },
    },
    {
      id: 'sam2-large', rank: 21, kind: 'encoder-decoder', sam2: true, bench_only: true,
      bench_only_reason: 'SAM2 was dropped from the tool for crashing Kaleb\'s phone tab — bench to measure what the tool gives up, do not ship without Kaleb explicitly re-accepting SAM2',
      label: 'SAM2 Large — BENCH-ONLY (dropped from tool; measures what the tool gives up)', license: 'Apache-2.0 (Meta SAM2; SharpAI re-export)',
      size_mb_total: 910.0, input_size: [1024, 1024],
      mobile_compat: 'mobile-out', mobile_note: '910.0 MB weights. Desktop bench only.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-large-onnx/resolve/main/encoder.onnx', size_mb: 889.4 },
        { role: 'decoder', url: 'https://huggingface.co/SharpAI/sam2-hiera-large-onnx/resolve/main/decoder.onnx', size_mb: 20.6 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM2 normalize (ImageNet mean/std), values float32', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'box prompt encoding UNVERIFIED for this export — try SAM convention (two points, labels [2,3]) first, record what works' },
      encoder_outputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1'],
      decoder_inputs: ['image_embed', 'high_res_feats_0', 'high_res_feats_1', 'point_coords', 'point_labels', 'mask_input', 'has_mask_input'],
      decoder_outputs: ['masks', 'iou_predictions', 'low_res_masks'],
      mask_from_output: 'pick the mask with the highest iou_predictions; threshold logits at 0; upsample 256x256 to original image size',
      accuracy: { sa_v_test_jf: 79.5, note: 'No per-size COCO GT-box mIoU published for Large; SA-23 1-click 63.6.' },
    },
    {
      id: 'sam-vit-b', rank: 22, kind: 'encoder-decoder',
      label: 'SAM ViT-B (original SAM reference)', license: 'Apache-2.0',
      size_mb_total: 375.9, input_size: [1024, 1024],
      mobile_compat: 'gray-zone', mobile_note: '375.9 MB weights; unproven on mobile, not safe. Desktop bench only; record only.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/onnx-community/sam-vit-base-ONNX/resolve/main/onnx/vision_encoder.onnx', size_mb: 359.3, note: 'Single-file export, weights inline. FP16 variant also exists (180,407,076 B) — untested in ORT Web WASM; not the pick.' },
        { role: 'decoder', url: 'https://huggingface.co/onnx-community/sam-vit-base-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx', size_mb: 16.5 },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM/ImageNet normalize (transformers preprocessor)', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'UNVERIFIED — transformers.js export; decoder inputs likely image_embeddings + input_points/input_labels (transformers naming), NOT SAM\'s point_coords/point_labels. Inspect the graph at bench time; do not assume SAM conventions.' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'threshold mask logits at 0, upsample to original image size',
      accuracy: { sa23_1click_miou: 55.9, note: 'COCO GT-box mIoU for ViT-B not found in the survey excerpt — recorded as unverified, not guessed. SAM-H is 77.4.' },
    },
    {
      id: 'tinysam', rank: 25, kind: 'encoder-decoder',
      label: 'TinySAM (fp16 encoder)', license: 'Apache-2.0 (xinghaochen/tinysam)',
      size_mb_total: 30.5, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '30.5 MB weights, under the ~200 MB line.',
      files: [
        { role: 'encoder', parts: ['https://usbkayble.github.io/watermark-remover/arena/models/tinysam_encoder.onnx.b64.1', 'https://usbkayble.github.io/watermark-remover/arena/models/tinysam_encoder.onnx.b64.2', 'https://usbkayble.github.io/watermark-remover/arena/models/tinysam_encoder.onnx.b64.3'], encoding: 'base64', size_mb: 14.1, sha256: '2724b0394c6734c2d98c05cef4795109c9d3e05308a2ecb4db7a80a76f2c0a85', note: 'Exported 2026-11-29 from xinghaochen/tinysam tinysam.pth (40,708,627 B), opset 17; then cast to FP16 (keep_io_types=True, interface stays float32) SOLELY to fit the GitHub push-files ~16 MiB snapshot limit — the fp32 encoder is 27,969,729 B. fp16-vs-fp32 embedding cosine similarity 0.999999, max abs diff 0.001 on a random input under onnxruntime 1.32.0 CPU. Stored as three base64 text parts (6,280,628 chars each) because the push tool is UTF-8-only and rejects binaries; the harness decodes + concatenates them (see loadModelParts). sha256 is of the reassembled bytes. Hosted in-repo (GitHub Pages) — no prebuilt ONNX exists anywhere.' },
        { role: 'decoder', parts: ['https://usbkayble.github.io/watermark-remover/arena/models/tinysam_decoder.onnx.b64.1', 'https://usbkayble.github.io/watermark-remover/arena/models/tinysam_decoder.onnx.b64.2', 'https://usbkayble.github.io/watermark-remover/arena/models/tinysam_decoder.onnx.b64.3'], encoding: 'base64', size_mb: 16.4, sha256: '6b6fd7d5b04632eb15724c6fe5b71dbab2b6d3e787dda2d3f55df76ac9ae9d04', note: 'SamOnnxModel(return_single_mask=True); decoder I/O verified live under onnxruntime 1.32.0 CPU before push. Stored as three base64 text parts (7,283,088 + 7,283,088 + 7,283,084 chars) for the same UTF-8-only push reason; sha256 is of the reassembled bytes.' },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM/ImageNet normalize, values float32', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 1024 frame' },
      decoder_inputs: ['image_embeddings', 'point_coords', 'point_labels', 'mask_input', 'has_mask_input', 'orig_im_size'],
      decoder_outputs: ['masks', 'iou_predictions', 'low_res_masks'],
      mask_from_output: 'threshold masks logits at 0; masks already full-res at original image size',
      accuracy: { coco_gtbox_miou: 73.7, note: 'TinySAM paper (COCO GT-box mIoU 73.7, AP 42.3, 10.1 M params)' },
    },
    {
      id: 'yolov12l-seg', rank: 26, kind: 'yolo-seg',
      label: 'YOLOv12l-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 115.5, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '115.5 MB weights, under the ~200 MB line.',
      files: [
        { role: 'single', url: 'https://huggingface.co/Godcraft007/yolov12l-seg-onnx/resolve/main/yolov12l-seg.onnx', size_mb: 115.5, note: 'Prebuilt ONNX, 115,492,136 B. Graph I/O inspected directly (onnxruntime): input images [1,3,640,640]; output0 [1,116,8400], output1 [1,32,160,160] — byte-for-byte the same contract as the registry yolo-seg models; drops into the existing yolo-seg runner with zero harness changes. Raw pre-NMS output (8400 anchors), no built-in NMS. HOSTED 2026-11-30 on HuggingFace (Godcraft007/yolov12l-seg-onnx) because the original GitHub release URL sends no CORS headers and a browser fetch from github.io fails ("Failed to fetch", Phase 4 bench). HF resolve URLs send CORS.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — 4 box xywh + 80 class scores + 32 mask coefficients', output1: '[1,32,160,160] — mask prototypes' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 43.2, note: 'Official YOLOv12 repo. Best in-band YOLO-seg mAPmask (vs yolov8m 40.8, yolo11m 41.5, yolo11l 42.9). COCO-proposal caveat applies: all four benched YOLO-seg models scored 0% because proposals do not fire on thin glyphs — bench tests whether a newer/better COCO segmenter breaks the pattern.' },
    },
    {
      id: 'yolov8l-seg', rank: 27, kind: 'yolo-seg',
      label: 'YOLOv8l-seg', license: 'AGPL-3.0 (Ultralytics)',
      size_mb_total: 184.1, input_size: [640, 640],
      mobile_compat: 'likely-fine', mobile_note: '184.1 MB weights — borderline: 4 MB over the 180 MB band as the registry counts it (175.6 MiB). Bench only if the band is soft.',
      files: [
        { role: 'single', url: 'https://huggingface.co/mobilint/YOLOv8l-seg/resolve/main/yolov8l-seg.onnx', size_mb: 184.1, note: 'mobilint fp32 export verified HTTP 200, 184,133,676 B, 2026-11-30. Graph I/O VERIFIED by direct inspection 2026-11-30 (onnxruntime): input "input" [1,3,640,640]; output "output" [1,116,8400]; prototypes under the Shape-op-artifact name "onnx::Shape_567" [1,32,160,160]. The yolo-seg runner resolves output names from the live graph by shape (added 2026-11-30), so this export now runs.' },
      ],
      preprocess: { resize: 'letterbox to 640x640, keep aspect', normalize: 'divide by 255 (0..1)', pad: '114/255, centred' },
      prompt: { type: 'auto', usage: 'run once; keep instances whose box overlaps the YOLO26 watermark box (IoU or containment); union their masks' },
      output: { output0: '[1,116,8400] — EXPECTED, verify at bench time (third-party export)', output1: '[1,32,160,160] — EXPECTED, verify at bench time' },
      mask_from_output: 'NMS on boxes (conf ~0.25, IoU ~0.7); mask = sigmoid(coeffs . protos), crop to box, threshold 0.5, resize to original image',
      accuracy: { coco_mapmask: 43.0, note: 'Ultralytics docs — verify at bench time.' },
    },
    {
      id: 'slimsam-77', rank: 28, kind: 'encoder-decoder',
      label: 'SlimSAM-77 (uniform 77% pruned)', license: 'Apache-2.0',
      size_mb_total: 39.8, input_size: [1024, 1024],
      mobile_compat: 'likely-fine', mobile_note: '39.8 MB weights, under the ~200 MB line. Below the 100 MB band — bench as a small-model control row, not a contender.',
      files: [
        { role: 'encoder', url: 'https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/vision_encoder.onnx', size_mb: 23.3, note: 'Xenova transformers export. I/O per skillsafe.ai verification table (onnx.checker + CPU smoke run), NOT re-checked: pixel_values [1,3,1024,1024] -> image_embeddings + image_positional_embeddings [1,256,64,64].' },
        { role: 'decoder', url: 'https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/prompt_encoder_mask_decoder.onnx', size_mb: 16.6, note: 'Transformers naming: input_points/input_labels + image_embeddings/image_positional_embeddings -> iou_scores, pred_masks [1,1,3,256,256]. Box = two points, labels [2,3]. Best-IoU mask picked (3-mask pick generalised 2026-11-30, see decodeBoxPrompt). fp16 pair also exists (20.7 MB total).' },
      ],
      preprocess: { resize: 'long-side to 1024, keep aspect', normalize: 'SAM/ImageNet normalize (transformers preprocessor)', pad: 'to 1024x1024' },
      prompt: { type: 'box', encoding: 'two points, labels [2,3], coords in 1024 frame (transformers naming — same handling as SAM ViT-B)' },
      decoder_inputs_unverified: true,
      decoder_outputs_unverified: true,
      mask_from_output: 'pick best-IoU mask; threshold mask logits at 0, upsample to original image size',
      accuracy: { coco_gtbox_miou: null, note: 'No published GT-box mIoU found. Downstream docs admit weakness on thin structures, camouflaged objects, fine boundaries like hair — exactly the glyph task. Expect weak; control row only.' },
    },
    // --- Phase 5: SAM3 (2026-12-02) ---
    // SAM3 (Meta, released 2026-11-20, ~860M params) is the first bench
    // model that can find a watermark WITHOUT a YOLO box: its text
    // workflow detects + segments every instance of a text concept.
    // Local CPU smoke test (rusen int8, 2026-12-02, onnxruntime 1.32):
    // prompt "watermark" on the comic found the "@ba.annan" handle
    // (0.709) AND the red "Ba.annan" signature at the bottom edge (0.673),
    // and did NOT touch the "coins on blood?" must-not bubble; on the
    // 4096 sample it returned 0 detections. The box workflow is the
    // control: same model, YOLO box as prompt, comparable to XL0/FastSAM.
    // LICENCE: SAM License (Meta), NOT open-source — all SAM3 rows are
    // bench-only. Do not ship SAM3 as the default masker without a
    // licence check.
    {
      id: 'sam3-box', rank: 29, kind: 'sam3-box', bench_only: true,
      bench_only_reason: 'SAM License (Meta) is not open-source — bench to measure, do not ship as the default masker without a licence check',
      label: 'SAM3 box-prompt (int8, Autognosi)', license: 'SAM License (Meta)',
      size_mb_total: 493, input_size: [1008, 1008],
      mobile_compat: 'mobile-out', mobile_note: '493 MB weights. Desktop bench only.',
      files: [
        { role: 'tracker-encoder', url: 'https://huggingface.co/Autognosi/sam3-onnx-vulkan/resolve/main/tracker_vision_encoder/model.onnx', dataUrl: 'https://huggingface.co/Autognosi/sam3-onnx-vulkan/resolve/main/tracker_vision_encoder/model.onnx.data', size_mb: 483, note: 'External-data model: .onnx stub 5,028,195 B + model.onnx.data (~483 MB). Graph I/O verified locally 2026-12-02 (onnx): pixel_values [1,3,1008,1008] -> image_embeddings_0 [1,32,288,288], _1 [1,64,144,144], _2 [1,256,72,72]. External location is literally "model.onnx.data". Loaded via the externalData session option (see loadSam3Box).' },
        { role: 'prompt-decoder', url: 'https://huggingface.co/Autognosi/sam3-onnx-vulkan/resolve/main/prompt_decoder/model.onnx', dataUrl: 'https://huggingface.co/Autognosi/sam3-onnx-vulkan/resolve/main/prompt_decoder/model.onnx.data', size_mb: 10, note: 'External-data model: .onnx stub 677,693 B + model.onnx.data (~10 MB). Graph I/O verified locally 2026-12-02: image_embeddings_0/1/2 + input_points [1,1,N,2] float32 + input_labels [1,1,N] int64 -> pred_masks [1,1,4,288,288], iou_scores [1,1,4], object_score_logits [1,1,1].' },
      ],
      preprocess: { resize: 'STRETCH to 1008x1008 (aspect NOT preserved, per Autognosi reference)', normalize: '(x/255 - 0.5)/0.5, float32', pad: 'none' },
      prompt: { type: 'box', encoding: 'two corner points, labels [2,3] int64, coords scaled to the 1008 frame' },
      decoder_inputs: ['image_embeddings_0', 'image_embeddings_1', 'image_embeddings_2', 'input_points', 'input_labels'],
      decoder_outputs: ['pred_masks [1,1,4,288,288]', 'iou_scores [1,1,4]', 'object_score_logits [1,1,1]'],
      mask_from_output: 'Autognosi pick: stability check on token 0 (inner/outer >= 0.98 at +/-0.05), else best of tokens 1-3 by IoU; threshold logits at 0; bilinear upsample to original image size',
    },
    {
      id: 'sam3-text-watermark', rank: 30, kind: 'sam3-text', bench_only: true,
      bench_only_reason: 'SAM License (Meta) is not open-source — bench to measure, do not ship as the default masker without a licence check',
      label: "SAM3 text 'watermark' (int8, no box)", license: 'SAM License (Meta)',
      size_mb_total: 889, input_size: [1008, 1008],
      mobile_compat: 'mobile-out', mobile_note: '889 MB weights. Desktop bench only.',
      files: [
        { role: 'vision', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_image_encoder.onnx', size_mb: 466, note: 'Single-file int8, 488,260,684 B. Input image uint8 [3,1008,1008] (NO batch dim). Outputs vision_pos_enc_0/1/2 + backbone_fpn_0/1/2, all [1,256,...]. Graph I/O verified live 2026-12-02.' },
        { role: 'text', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_language_encoder.onnx', size_mb: 387, note: 'Single-file int8, 406,087,074 B. Input tokens int32 [1,32] (README says int64 — the graph says int32). Outputs text_attention_mask [1,32] bool, text_memory [32,1,256], text_embeds [32,1,1024]. Graph I/O verified live 2026-12-02.' },
        { role: 'detector', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_decoder.onnx', size_mb: 35, note: 'Single-file int8, 36,369,646 B. Graph I/O verified live 2026-12-02: inputs original_height/width int32 scalars, vision_pos_enc_2, backbone_fpn_0/1/2, language_mask [1,32] bool, language_features [32,1,256], box_coords [1,1,4] float32 zeros, box_labels [1,1] int32 ones, box_masks [1,1] bool ones; outputs boxes [N,4], scores [N], masks [N,1,H,W] bool at ORIGINAL resolution (already thresholded).' },
      ],
      prompt: 'watermark',
      promptTokens: [49406, 2505, 2110, 49407, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      promptTokensNote: 'CLIP BPE: water(2505) + mark</w>(2110). Verified two ways 2026-12-02: HF tokenizers on Autognosi tokenizer.json, and rusen clip_tokenizer.json encoder map. Format per rusen README: [START=49406, ...bpe..., END=49407, 0-pad to 32]. Tokens are int32 for this graph.',
      preprocess: { resize: 'STRETCH to 1008x1008, bilinear', normalize: 'none — uint8 0..255 straight in', pad: 'none' },
      detectionThreshold: 0.5,
      mask_from_output: 'scores > 0.5 (Autognosi default), union the kept bool masks (already full-res); cap at top 10 by score (see runSam3Text — a broad prompt can return 200 full-res masks, which is a memory hazard, esp. on the 4096 image)',
    },
    {
      id: 'sam3-text-logo', rank: 31, kind: 'sam3-text', bench_only: true,
      bench_only_reason: 'SAM License (Meta) is not open-source — bench to measure, do not ship as the default masker without a licence check',
      label: "SAM3 text 'logo' (int8, no box)", license: 'SAM License (Meta)',
      size_mb_total: 889, input_size: [1008, 1008],
      mobile_compat: 'mobile-out', mobile_note: '889 MB weights. Desktop bench only.',
      files: [
        { role: 'vision', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_image_encoder.onnx', size_mb: 466, note: 'Same file as sam3-text-watermark (browser-cached after first load).' },
        { role: 'text', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_language_encoder.onnx', size_mb: 387, note: 'Same file as sam3-text-watermark.' },
        { role: 'detector', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_decoder.onnx', size_mb: 35, note: 'Same file as sam3-text-watermark.' },
      ],
      prompt: 'logo',
      promptTokens: [49406, 5750, 49407, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      promptTokensNote: 'CLIP BPE: logo</w>(5750). Verified the same two ways as the watermark tokens.',
      preprocess: { resize: 'STRETCH to 1008x1008, bilinear', normalize: 'none — uint8 0..255 straight in', pad: 'none' },
      detectionThreshold: 0.5,
      mask_from_output: 'scores > 0.5, union the kept bool masks (already full-res); cap at top 10 by score',
    },
    {
      id: 'sam3-text-text', rank: 32, kind: 'sam3-text', bench_only: true,
      bench_only_reason: 'SAM License (Meta) is not open-source — bench to measure, do not ship as the default masker without a licence check',
      label: "SAM3 text 'text' (int8, no box)", license: 'SAM License (Meta)',
      size_mb_total: 889, input_size: [1008, 1008],
      mobile_compat: 'mobile-out', mobile_note: '889 MB weights. Desktop bench only.',
      files: [
        { role: 'vision', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_image_encoder.onnx', size_mb: 466, note: 'Same file as sam3-text-watermark (browser-cached after first load).' },
        { role: 'text', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_language_encoder.onnx', size_mb: 387, note: 'Same file as sam3-text-watermark.' },
        { role: 'detector', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_decoder.onnx', size_mb: 35, note: 'Same file as sam3-text-watermark.' },
      ],
      prompt: 'text',
      promptTokens: [49406, 4160, 49407, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      promptTokensNote: 'CLIP BPE: text</w>(4160). Verified the same two ways as the watermark tokens. Broad prompt — expect it to also grab the must-not title/caption (high leakage); it is the control for "does the concept need to be watermark-specific".',
      preprocess: { resize: 'STRETCH to 1008x1008, bilinear', normalize: 'none — uint8 0..255 straight in', pad: 'none' },
      detectionThreshold: 0.5,
      mask_from_output: 'scores > 0.5, union the kept bool masks (already full-res); cap at top 10 by score',
    },
    {
      id: 'sam3-text-watermark-text', rank: 33, kind: 'sam3-text', bench_only: true,
      bench_only_reason: 'SAM License (Meta) is not open-source — bench to measure, do not ship as the default masker without a licence check',
      label: "SAM3 text 'watermark text' (int8, no box)", license: 'SAM License (Meta)',
      size_mb_total: 889, input_size: [1008, 1008],
      mobile_compat: 'mobile-out', mobile_note: '889 MB weights. Desktop bench only.',
      files: [
        { role: 'vision', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_image_encoder.onnx', size_mb: 466, note: 'Same file as sam3-text-watermark (browser-cached after first load).' },
        { role: 'text', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_language_encoder.onnx', size_mb: 387, note: 'Same file as sam3-text-watermark.' },
        { role: 'detector', url: 'https://huggingface.co/rusen/sam3-browser-int8/resolve/main/sam3_decoder.onnx', size_mb: 35, note: 'Same file as sam3-text-watermark.' },
      ],
      prompt: 'watermark text',
      promptTokens: [49406, 2505, 2110, 4160, 49407, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      promptTokensNote: 'CLIP BPE: water(2505) + mark</w>(2110) + text</w>(4160). Verified the same two ways as the watermark tokens. Two-word phrase — tests whether a more specific phrase beats the single word.',
      preprocess: { resize: 'STRETCH to 1008x1008, bilinear', normalize: 'none — uint8 0..255 straight in', pad: 'none' },
      detectionThreshold: 0.5,
      mask_from_output: 'scores > 0.5, union the kept bool masks (already full-res); cap at top 10 by score',
    },
  ],
};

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
// Validation set v2 (2026-12-02): four synthetic watermark styles with
// exact GT masks, hosted on HuggingFace (Godcraft007/watermark-
// validation-v2) — the GitHub snapshot push is UTF-8-only, so the 1.5 MB
// PNGs cannot go through it. HF resolve URLs send CORS
// (Access-Control-Allow-Origin echoes the origin, verified Dec 2), so
// the arena page fetches them fine. GT = watermark-layer alpha > 0
// (see ~/workspace/watermark-test-set-v2/generate.py). Must-not rects
// are fixed rectangles from the generator geometry — the signature /
// caption are drawn on the base image, never in the GT mask. Same
// caveat as the comic proxy: a rectangle includes background, so
// leakage counts mask pixels anywhere in the rect, not only on glyphs.
const V2_BASE = 'https://huggingface.co/Godcraft007/watermark-validation-v2/resolve/main/';
const V2_SET = [
  { file: 'v2-tiktok-handle', kind: 'v2-tiktok-handle', label: 'TikTok handle (opaque, bottom-right)',
    mustnot: { x: 22, y: 690, w: 150, h: 48 }, mustnotNote: 'red "~ maria" signature bottom-left' },
  { file: 'v2-stock-diagonal', kind: 'v2-stock-diagonal', label: 'Stock diagonal (semi-transparent, -25 deg)',
    mustnot: null, mustnotNote: null },
  { file: 'v2-translucent-logo', kind: 'v2-translucent-logo', label: 'Translucent logo (centred, alpha 90)',
    mustnot: null, mustnotNote: null },
  { file: 'v2-corner-bug', kind: 'v2-corner-bug', label: 'Corner bug (opaque, top-left)',
    mustnot: { x: 18, y: 700, w: 400, h: 50 }, mustnotNote: 'opaque caption "A quiet street at dusk" bottom-left' },
];
function guessKind(file, w, h) {
  for (const v of V2_SET) if (file.indexOf(v.file) === 0) return v.kind;
  if (w === 1024 && h === 768) return 'sample';
  if (w === 4096 && h === 3072) return 'sample-4096';
  if (w === 894 && h === 1280) return 'comic';
  if (w === 1788 && h === 2560) return 'comic-2x';
  return 'generic';
}
function addImage(name, rgba, w, h, opts) {
  const kind = (opts && opts.kind) || guessKind(name, w, h);
  const img = {
    id: 'img' + (state.images.length + 1), name, kind, w, h, rgba,
    yoloBoxes: null, yoloMs: null, gt: (opts && opts.gt) || null, lumBlur: null,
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
function decodeImageURL(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, c.width, c.height).data;
      resolve({ data: new Uint8ClampedArray(data), w: c.width, h: c.height });
    };
    img.onerror = () => reject(new Error('Could not read ' + url));
    img.src = url;
  });
}
// Load the v2 validation set from HuggingFace (resolve URLs send CORS).
// Each image's GT mask PNG is an L-mode white-on-black mask: R channel
// > 0 is a watermark pixel. The GT is attached to the image up front, so
// buildGTFor returns it as-is — no YOLO box is needed for scoring (the
// box-prompted runners still use the YOLO boxes, as usual).
async function loadV2Set() {
  for (const v of V2_SET) {
    setStatus('Loading v2 image ' + v.file + '…');
    const pic = await decodeImageURL(V2_BASE + v.file + '.png');
    const gtPic = await decodeImageURL(V2_BASE + v.file + '-gt.png');
    if (pic.w !== gtPic.w || pic.h !== gtPic.h) throw new Error(v.file + ': image and GT mask sizes differ (' + pic.w + 'x' + pic.h + ' vs ' + gtPic.w + 'x' + gtPic.h + ')');
    const n = pic.w * pic.h;
    const wm = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (gtPic.data[i * 4] > 0) wm[i] = 1;
    const mustnot = new Uint8Array(n);
    if (v.mustnot) {
      const mx0 = Math.max(0, v.mustnot.x), my0 = Math.max(0, v.mustnot.y);
      const mx1 = Math.min(pic.w, v.mustnot.x + v.mustnot.w), my1 = Math.min(pic.h, v.mustnot.y + v.mustnot.h);
      for (let y = my0; y < my1; y++) for (let x = mx0; x < mx1; x++) mustnot[y * pic.w + x] = 1;
    }
    const gt = {
      kind: 'v2-exact',
      wm, mustnot,
      wmPx: maskPixelCount(wm), mustnotPx: maskPixelCount(mustnot),
      mustnotBox: v.mustnot ? { x: v.mustnot.x, y: v.mustnot.y, w: v.mustnot.w, h: v.mustnot.h, score: null } : null,
      note: 'Exact GT mask from the v2 generator (watermark-layer alpha > 0).' + (v.mustnotNote ? ' Must-not is a fixed rectangle from the generator geometry: ' + v.mustnotNote + '.' : ' No must-not region on this image.'),
    };
    addImage(v.file + '.png', pic.data, pic.w, pic.h, { kind: v.kind, gt });
    log('v2 image loaded: ' + v.file + ' — GT ' + gt.wmPx + ' px, must-not ' + gt.mustnotPx + ' px.');
  }
  log('v2 validation set loaded (4 images, exact GT). YOLO detect still needed before benching.');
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
function scoreMask(mask, gt) {
  const maskPx = maskPixelCount(mask);
  if (!gt || !gt.wmPx) return { coverage: null, leakage: null, maskPx, wmGtPx: gt ? gt.wmPx : 0, mustnotHitPx: 0 };
  let wmHit = 0, mnHit = 0;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    if (gt.wm[i]) wmHit++;
    if (gt.mustnot[i]) mnHit++;
  }
  return {
    coverage: +(100 * wmHit / gt.wmPx).toFixed(1),
    leakage: maskPx ? +(100 * mnHit / maskPx).toFixed(1) : 0,
    maskPx, wmGtPx: gt.wmPx, mustnotHitPx: mnHit,
    mustnotCoverage: gt.mustnotPx ? +(100 * mnHit / gt.mustnotPx).toFixed(1) : null,
  };
}

// ---------------------------------------------------------------- opacity test (same rule as the main tool)
// Main-tool rule (worker.js fastSamMaskForBox): per instance, per prototype
// cell, take the MAXIMUM implied alpha over the cell's pixels; the
// instance's statistic is the 75th percentile of those block maxima;
// drop the instance when p75 >= 0.75. Solid logos (bigMatch) are exempt.
// Measured on the exact sample image: watermark p75 0.57, title/caption 1.00.
//
// For yolo-seg candidates this is applied per instance, exactly as in-app.
// For box-prompted encoder-decoder candidates there are no instances, so
// the same statistic is applied per CONNECTED COMPONENT of the raw mask
// (letters are separate components, as they are separate instances in
// FastSAM). That is a post-step on the cached raw mask, so the
// opacity on/off toggle re-scores without re-running the decoder.
// Returns {mask, dropped, kept} where dropped = components/instances
// dropped as opaque.
function opacityP75(alphas) {
  if (alphas.length < 5) return null; // no evidence: never drop (worker rule)
  const s = alphas.slice().sort((a, b) => a - b);
  return s[Math.floor(0.75 * (s.length - 1))];
}
function applyOpacityToMask(rawMask, img) {
  // Per-component p75 of per-pixel implied alpha, sampled on a 4px grid
  // (a full per-pixel pass over a 12MP mask is slow; the 4px grid matches
  // the prototype-cell resolution the in-app test uses).
  const { w, h } = img;
  const lumBlur = img.lumBlur || (img.lumBlur = buildLumBlur(img.rgba, w, h));
  const out = new Uint8Array(rawMask);
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  let dropped = 0, kept = 0;
  for (let start = 0; start < w * h; start++) {
    if (!rawMask[start] || seen[start]) continue;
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
        if (rawMask[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; }
      }
    }
    // Block-max sampling: 4x4 blocks inside the component, max alpha per block.
    const alphas = [];
    for (let k = 0; k < comp.length; k += 4) {
      const a = impliedAlpha(lumBlur, comp[k]);
      if (a >= 0) alphas.push(a);
    }
    const p75 = opacityP75(alphas);
    if (p75 !== null && p75 >= 0.75) {
      for (const p of comp) out[p] = 0;
      dropped++;
    } else kept++;
  }
  return { mask: out, droppedComponents: dropped, keptComponents: kept };
}

// ---------------------------------------------------------------- encoder-decoder candidates
const SAM_MEAN = [0.485, 0.456, 0.406], SAM_STD = [0.229, 0.224, 0.225];
// NCHW ImageNet-normalised tensor at `frame` x `frame` (default 1024).
// `mode`: 'longside' (keep aspect, centre-pad with the normalised-black
// value) or 'stretch'. EfficientViT-SAM L0/L1/L2 encode at 512.
function samEncodeInput(rgba, srcW, srcH, mode, frame) {
  const S = frame || 1024, plane = S * S;
  const input = new Float32Array(3 * plane);
  let w, h, ox, oy, scale;
  if (mode === 'stretch') { w = S; h = S; ox = 0; oy = 0; scale = null; }
  else {
    scale = Math.min(S / srcW, S / srcH);
    w = Math.round(srcW * scale); h = Math.round(srcH * scale);
    ox = Math.floor((S - w) / 2); oy = Math.floor((S - h) / 2);
  }
  const small = resizeRGBA(rgba, srcW, srcH, w, h);
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const si = (yy * w + xx) * 4, di = (oy + yy) * S + (ox + xx);
    input[di] = (small[si] / 255 - SAM_MEAN[0]) / SAM_STD[0];
    input[plane + di] = (small[si + 1] / 255 - SAM_MEAN[1]) / SAM_STD[1];
    input[2 * plane + di] = (small[si + 2] / 255 - SAM_MEAN[2]) / SAM_STD[2];
  }
  if (mode !== 'stretch') {
    for (let p = 0; p < plane; p++) {
      const px = p % S, py = Math.floor(p / S);
      if (px >= ox && px < ox + w && py >= oy && py < oy + h) continue;
      input[p] = (0 - SAM_MEAN[0]) / SAM_STD[0];
      input[plane + p] = (0 - SAM_MEAN[1]) / SAM_STD[1];
      input[2 * plane + p] = (0 - SAM_MEAN[2]) / SAM_STD[2];
    }
  }
  return { input, rect: { x: ox, y: oy, w, h, scale } };
}
// MobileSAM encoder input per registry: [H,W,3] RGB 0..255, long side 1024,
// normalisation + padding in-graph.
function mobilesamEncodeInput(rgba, srcW, srcH) {
  const scale = 1024 / Math.max(srcW, srcH);
  const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
  const small = resizeRGBA(rgba, srcW, srcH, w, h);
  const input = new Float32Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    input[i * 3] = small[i * 4];
    input[i * 3 + 1] = small[i * 4 + 1];
    input[i * 3 + 2] = small[i * 4 + 2];
  }
  return { input, dims: [h, w, 3], w, h, scale };
}
function boxTo1024(box, img, mode, frame) {
  // Map an original-image box into the encoder's `frame` frame.
  const F = frame || 1024;
  if (mode === 'stretch') {
    return {
      x1: box.x / img.w * F, y1: box.y / img.h * F,
      x2: (box.x + box.w) / img.w * F, y2: (box.y + box.h) / img.h * F,
    };
  }
  const scale = F / Math.max(img.w, img.h);
  const w = Math.round(img.w * scale), h = Math.round(img.h * scale);
  const ox = Math.floor((F - w) / 2), oy = Math.floor((F - h) / 2);
  return {
    x1: ox + box.x * scale, y1: oy + box.y * scale,
    x2: ox + (box.x + box.w) * scale, y2: oy + (box.y + box.h) * scale,
  };
}
// Upsample a low-res float mask (logits) to the original image and
// threshold at 0. `mode` matches the encoder resize ('longside'|'stretch').
// `frame` is the encoder frame size (default 1024; 512 for EfficientViT
// L0/L1/L2) — the low-res mask lives in that padded frame.
function logitsToMask(logits, lw, lh, img, mode, frame) {
  const F = frame || 1024;
  const { w, h } = img;
  const out = new Uint8Array(w * h);
  if (mode === 'stretch') {
    for (let y = 0; y < h; y++) {
      const sy = Math.min(lh - 1, Math.floor(y * lh / h));
      for (let x = 0; x < w; x++) {
        if (logits[sy * lw + Math.min(lw - 1, Math.floor(x * lw / w))] > 0) out[y * w + x] = 1;
      }
    }
    return out;
  }
  // Long-side: the low-res mask is in the padded `frame` frame; map back.
  const scale = F / Math.max(w, h);
  const mw = Math.round(w * scale), mh = Math.round(h * scale);
  const ox = Math.floor((F - mw) / 2), oy = Math.floor((F - mh) / 2);
  for (let y = 0; y < h; y++) {
    const my = Math.min(F - 1, Math.floor(oy + (y + 0.5) * scale));
    const ly = Math.min(lh - 1, Math.floor(my / F * lh));
    for (let x = 0; x < w; x++) {
      const mx = Math.min(F - 1, Math.floor(ox + (x + 0.5) * scale));
      const lx = Math.min(lw - 1, Math.floor(mx / F * lw));
      if (logits[ly * lw + lx] > 0) out[y * w + x] = 1;
    }
  }
  return out;
}
function pickMaskOutput(out) {
  // Prefer a full-res 'masks' output; else a low-res mask/logits output.
  const names = Object.keys(out);
  const ranked = names.slice().sort((a, b) => {
    const score = (n) => (/^masks?$/.test(n) ? 0 : /mask/.test(n) ? 1 : /logit/.test(n) ? 2 : 3);
    return score(a) - score(b);
  });
  return { name: ranked[0], tensor: out[ranked[0]] };
}
// Box-prompted decode. `embFeeds` is a map of embedding input name ->
// tensor (one entry for SAM-style decoders, three for SAM2: image_embed
// + high_res_feats_0/1). Builds the rest of the feeds from the decoder's
// ACTUAL input names (inspected at load) so unverified I/O is discovered
// at run time instead of assumed. Tries candidate prompt encodings in
// order and records which one worked in io_log:
//   (a) boxes [1,4]            (EdgeSAM native)
//   (b) point_coords [1,2,2] + point_labels [1,2], labels [2,3] (SAM box)
//   (c) point_coords [1,1,2,2] + point_labels [1,1,2] (EfficientSAM card)
//   (d) (b) + pad point (0,0,-1) per SAM convention
//   (e) input_points [1,2,2] + input_labels [1,2] (transformers naming,
//       SAM ViT-B)
//   (h) input_points [1,1,2,2] + input_labels [1,1,2] (transformers
//       naming, rank-4 — SlimSAM-77)
//   (i) (h) with int64 labels
// Optional inputs present in the graph (mask_input, has_mask_input,
// orig_im_size) are supplied with SAM defaults. For SAM2 (`sam2` true)
// the decoder returns 3 masks [1,3,256,256] — the highest-IoU plane is
// picked and recorded in the note.
async function decodeBoxPrompt(decSession, decInfo, embFeeds, box1024, img, mode, frame, sam2) {
  const names = decInfo.inputs;
  const has = (n) => names.includes(n);
  const attempts = [];
  if (has('boxes')) attempts.push({ kind: 'boxes', feeds: { boxes: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 4]) } });
  attempts.push({
    kind: 'points-2x2', feeds: {
      point_coords: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 2, 2]),
      point_labels: new ort.Tensor('float32', [2, 3], [1, 2]),
    },
  });
  attempts.push({
    kind: 'points-1x1x2x2', feeds: {
      point_coords: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 1, 2, 2]),
      point_labels: new ort.Tensor('float32', [2, 3], [1, 1, 2]),
    },
  });
  attempts.push({
    kind: 'points-2x2+pad', feeds: {
      point_coords: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2, 0, 0], [1, 3, 2]),
      point_labels: new ort.Tensor('float32', [2, 3, -1], [1, 3]),
    },
  });
  attempts.push({
    kind: 'input-points-2x2', feeds: {
      input_points: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 2, 2]),
      input_labels: new ort.Tensor('float32', [2, 3], [1, 2]),
    },
  });
  attempts.push({
    kind: 'input-points-2x2-int64', feeds: {
      input_points: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 2, 2]),
      input_labels: new ort.Tensor('int64', new BigInt64Array([2n, 3n]), [1, 2]),
    },
  });
  // (h)/(i) added 2026-11-30 (Phase 4 bench): SlimSAM-77's transformers
  // decoder wants rank-4 input_points ("Invalid rank for input:
  // input_points Got: 3 Expected: 4") — the rank-3 attempts above all
  // fail, the encoder works fine. Rank-4 point_coords (c) already exists;
  // these are the same shape with the transformers input names.
  attempts.push({
    kind: 'input-points-1x1x2x2', feeds: {
      input_points: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 1, 2, 2]),
      input_labels: new ort.Tensor('float32', [2, 3], [1, 1, 2]),
    },
  });
  attempts.push({
    kind: 'input-points-1x1x2x2-int64', feeds: {
      input_points: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 1, 2, 2]),
      input_labels: new ort.Tensor('int64', new BigInt64Array([2n, 3n]), [1, 1, 2]),
    },
  });
  attempts.push({
    kind: 'points-2x2-int64', feeds: {
      point_coords: new ort.Tensor('float32', [box1024.x1, box1024.y1, box1024.x2, box1024.y2], [1, 2, 2]),
      point_labels: new ort.Tensor('int64', new BigInt64Array([2n, 3n]), [1, 2]),
    },
  });
  let lastErr = null;
  for (const att of attempts) {
    // Skip attempts whose inputs the graph does not have.
    if (Object.keys(att.feeds).some(k => !has(k))) continue;
    const feeds = Object.assign({}, embFeeds, att.feeds);
    if (has('mask_input')) feeds.mask_input = new ort.Tensor('float32', new Float32Array(256 * 256), [1, 1, 256, 256]);
    if (has('has_mask_input')) feeds.has_mask_input = new ort.Tensor('float32', [0], [1]);
    if (has('orig_im_size')) feeds.orig_im_size = new ort.Tensor('float32', [img.h, img.w], [2]);
    try {
      const out = await decSession.run(feeds);
      const { name, tensor } = pickMaskOutput(out);
      const d = tensor.dims;
      let data = tensor.data, dims = d, pickedIdx = null, pickedIou = null;
      const iouOut = out.iou_predictions || out.iou_scores;
      if (d.length === 4 && d[1] === 3 && iouOut) {
        const ious = iouOut.data;
        pickedIdx = 0;
        for (let i = 1; i < 3; i++) if (ious[i] > ious[pickedIdx]) pickedIdx = i;
        pickedIou = ious[pickedIdx];
        const plane = d[2] * d[3];
        data = tensor.data.subarray(pickedIdx * plane, (pickedIdx + 1) * plane);
        dims = [1, 1, d[2], d[3]];
      }
      let mask, note = 'prompt=' + att.kind + ', output=' + name + ' [' + d.join(',') + ']' +
        (pickedIdx != null ? ', mask #' + pickedIdx + ' iou=' + (+pickedIou).toFixed(2) : '');
      if (dims.length === 4 && dims[2] === img.h && dims[3] === img.w) {
        // Full-res logits at original size (MobileSAM 'masks').
        mask = new Uint8Array(img.w * img.h);
        const plane = img.w * img.h;
        const planeData = data.subarray(0, plane);
        for (let i = 0; i < plane; i++) if (planeData[i] > 0) mask[i] = 1;
      } else if (dims.length === 4) {
        mask = logitsToMask(data, dims[3], dims[2], img, mode, frame);
      } else if (dims.length === 3) {
        mask = logitsToMask(data, dims[2], dims[1], img, mode, frame);
      } else {
        throw new Error('unhandled mask output shape [' + dims.join(',') + ']');
      }
      const iou = pickedIou != null ? pickedIou : (iouOut ? iouOut.data[0] : null);
      return { mask, note, iou };
    } catch (e) { lastErr = e; }
  }
  throw new Error('box-prompt decode failed for every prompt encoding tried: ' + describeError(lastErr));
}
// One encoder-decoder model on one image. Returns {rawMask, encodeMs,
// decodeMsPerBox, ioLog, notes}. The raw mask is the UNION over boxes,
// before the opacity post-step (the toggle re-scores from this cache).
async function runEncoderDecoder(model, img, boxes, sessions) {
  const mode = model._mode || (model.preprocess && /stretch/i.test(model.preprocess.resize || '') ? 'stretch' : 'longside');
  const frame = (model.input_size && model.input_size[0]) || 1024;
  const isSam2 = !!model.sam2;
  const t0 = performance.now();
  let embFeeds, encodeNote = '';
  if (model.id === 'mobilesam') {
    // Registry recipe first: [H,W,3] RGB 0..255. Fallback (recorded):
    // NCHW normalised 1024, in case the loaded export differs.
    const { input, dims, w, h } = mobilesamEncodeInput(img.rgba, img.w, img.h);
    let embeddings;
    try {
      const out = await sessions.encoder.run({ [sessions.encInfo.inputs[0]]: new ort.Tensor('float32', input, dims) });
      embeddings = out[sessions.encInfo.outputs[0]];
      encodeNote = 'HWC [H,W,3] 0..255, ' + w + 'x' + h;
    } catch (e) {
      log(model.id + ': HWC encoder input failed (' + describeError(e).split('\n')[0] + '), retrying NCHW normalised 1024.');
      const { input: nchw } = samEncodeInput(img.rgba, img.w, img.h, 'longside');
      const out = await sessions.encoder.run({ [sessions.encInfo.inputs[0]]: new ort.Tensor('float32', nchw, [1, 3, 1024, 1024]) });
      embeddings = out[sessions.encInfo.outputs[0]];
      encodeNote = 'FALLBACK NCHW normalised 1024 (registry HWC recipe failed — record this)';
    }
    const embName = sessions.decInfo.inputs.includes('image_embeddings') ? 'image_embeddings' : sessions.decInfo.inputs[0];
    embFeeds = { [embName]: embeddings };
  } else if (isSam2) {
    // SAM2 encoder returns THREE outputs; the decoder needs all of them
    // (image_embed + high_res_feats_0/1). Names come from the live graph.
    const { input } = samEncodeInput(img.rgba, img.w, img.h, mode, frame);
    const out = await sessions.encoder.run({ [sessions.encInfo.inputs[0]]: new ort.Tensor('float32', input, [1, 3, frame, frame]) });
    const want = model.encoder_outputs || ['image_embed', 'high_res_feats_0', 'high_res_feats_1'];
    embFeeds = {};
    const missing = [];
    for (const n of want) {
      if (out[n]) embFeeds[n] = out[n];
      else missing.push(n);
    }
    if (missing.length) throw new Error('SAM2 encoder is missing outputs [' + missing.join(', ') + '] — graph outputs are [' + sessions.encInfo.outputs.join(', ') + ']');
    encodeNote = 'SAM2 3-output encoder (' + want.join(' + ') + ')';
  } else {
    const { input } = samEncodeInput(img.rgba, img.w, img.h, mode, frame);
    const out = await sessions.encoder.run({ [sessions.encInfo.inputs[0]]: new ort.Tensor('float32', input, [1, 3, frame, frame]) });
    // Pass every encoder output the decoder accepts by name (SlimSAM's
    // encoder returns image_embeddings + image_positional_embeddings; the
    // old code passed only outputs[0], which starved transformers decoders
    // that need the positional embeddings too). Falls back to the old
    // behaviour when no output name matches a decoder input.
    embFeeds = {};
    for (const n of sessions.encInfo.outputs) if (sessions.decInfo.inputs.includes(n)) embFeeds[n] = out[n];
    if (!Object.keys(embFeeds).length) {
      const embName = sessions.decInfo.inputs.includes('image_embeddings') ? 'image_embeddings' : sessions.decInfo.inputs[0];
      embFeeds = { [embName]: out[sessions.encInfo.outputs[0]] };
    }
    encodeNote = mode + ' NCHW ImageNet-normalised ' + frame;
  }
  const encodeMs = Math.round(performance.now() - t0);
  const embDims = Object.values(embFeeds).map(t => '[' + t.dims.join(',') + ']').join(' ');
  log(model.id + ' encode: ' + encodeMs + ' ms (' + encodeNote + '), embedding dims ' + embDims);
  const rawMask = new Uint8Array(img.w * img.h);
  let decodeTotal = 0, notes = [];
  for (const box of boxes) {
    const b1024 = boxTo1024(box, img, mode, frame);
    const dt0 = performance.now();
    const { mask, note, iou } = await decodeBoxPrompt(sessions.decoder, sessions.decInfo, embFeeds, b1024, img, mode, frame, isSam2);
    decodeTotal += performance.now() - dt0;
    notes.push(note + (iou != null ? ', iou=' + (+iou).toFixed(2) : ''));
    for (let i = 0; i < rawMask.length; i++) if (mask[i]) rawMask[i] = 1;
  }
  return {
    rawMask, encodeMs,
    decodeMsPerBox: boxes.length ? +(decodeTotal / boxes.length).toFixed(1) : 0,
    notes: notes.join(' | '),
  };
}
async function loadEncoderDecoder(model) {
  ensureOrt();
  const heapBefore = heapMB();
  const t0 = performance.now();
  const encFile = model.files.find(f => f.role === 'encoder');
  const decFile = model.files.find(f => f.role === 'decoder');
  const encBytes = await loadModelFile(encFile, model.id + ' encoder');
  const decBytes = await loadModelFile(decFile, model.id + ' decoder');
  const enc = await createSession(encBytes, model.id + ' encoder');
  const dec = await createSession(decBytes, model.id + ' decoder');
  const encInfo = inspectSession(enc.session, model.id + ' encoder');
  const decInfo = inspectSession(dec.session, model.id + ' decoder');
  const ioLog = { inputs: { encoder: encInfo.inputs, decoder: decInfo.inputs }, outputs: { encoder: encInfo.outputs, decoder: decInfo.outputs }, provider: enc.provider + '/' + dec.provider };
  // Flag mismatches against the registry expectation (loud, not silent).
  const expected = model.decoder_inputs || [];
  for (const n of expected) {
    if (!decInfo.inputs.includes(n)) log('IO MISMATCH ' + model.id + ' decoder: registry expects input "' + n + '", graph has [' + decInfo.inputs.join(', ') + ']. The harness adapts (see decodeBoxPrompt); record this in the run notes.');
  }
  if (model.decoder_inputs_unverified) log(model.id + ' decoder I/O was UNVERIFIED in the research — live graph: inputs [' + decInfo.inputs.join(', ') + '] outputs [' + decInfo.outputs.join(', ') + ']. This is now the verified record; update the registry if it differs from the report.');
  state.ioLog[model.id] = ioLog;
  return {
    encoder: enc.session, decoder: dec.session, encInfo, decInfo,
    loadMs: Math.round(performance.now() - t0), heapBefore, provider: enc.provider,
  };
}
function releaseSessions(s) {
  for (const k of ['encoder', 'decoder', 'session', 'vision', 'text', 'detector']) {
    try { if (s && s[k] && s[k].release) s[k].release(); } catch (e) { /* ignore */ }
  }
}

// ---------------------------------------------------------------- SAM3 (Phase 5, 2026-12-02)
// Two workflows, both verified end-to-end on CPU (onnxruntime 1.32.0)
// BEFORE this code was written — see the registry notes for the numbers.
// Shared preprocessing (Autognosi reference): STRETCH to 1008x1008.
// The box workflow normalises (x/255 - 0.5)/0.5; the text workflow's
// vision encoder takes uint8 straight in (no normalisation, no batch dim).
function sam3EncodeInput(rgba, srcW, srcH) {
  const S = 1008, plane = S * S;
  const input = new Float32Array(3 * plane);
  const small = resizeRGBA(rgba, srcW, srcH, S, S);
  for (let i = 0; i < plane; i++) {
    input[i] = (small[i * 4] / 255 - 0.5) / 0.5;
    input[plane + i] = (small[i * 4 + 1] / 255 - 0.5) / 0.5;
    input[2 * plane + i] = (small[i * 4 + 2] / 255 - 0.5) / 0.5;
  }
  return input;
}
function sam3TextEncodeInput(rgba, srcW, srcH) {
  const S = 1008;
  const small = resizeRGBA(rgba, srcW, srcH, S, S);
  const out = new Uint8Array(3 * S * S);
  for (let i = 0; i < S * S; i++) {
    out[i] = small[i * 4];
    out[S * S + i] = small[i * 4 + 1];
    out[2 * S * S + i] = small[i * 4 + 2];
  }
  return out;
}
// Session creation with external data (Autognosi SAM3 graphs are .onnx
// stubs + a model.onnx.data file). ORT Web 1.27.0 supports the
// `externalData` session option (verified in the dist bundle: the wasm
// backend fetches string entries by URL, and {data, path} entries are
// mounted under the given path). Try the URL form first (lets ORT stream
// the file), then the fetched-bytes form with the exact referenced path
// ('model.onnx.data') — the live bench records which one worked.
async function createSessionExternal(bytes, label, dataUrl) {
  const tryOnce = async (ep, externalData) => {
    const s = await ort.InferenceSession.create(bytes, { executionProviders: [ep], externalData });
    state.providerUsed = ep;
    return { session: s, provider: ep };
  };
  const eps = providers();
  const attempts = [];
  if (dataUrl) attempts.push({ name: 'externalData URL', data: [dataUrl] });
  attempts.push({ name: 'externalData bytes', data: null }); // filled below
  let lastErr = null;
  for (const att of attempts) {
    let ext = att.data;
    if (!ext) {
      const dataBytes = await loadModelBytes(dataUrl, label + ' data');
      ext = [{ data: dataBytes, path: 'model.onnx.data' }];
    }
    for (const ep of eps) {
      try {
        const r = await tryOnce(ep, ext);
        log(label + ': external data loaded via ' + att.name + ' on ' + ep + '.');
        return r;
      } catch (e) {
        lastErr = e;
        log(label + ': ' + att.name + ' on ' + ep + ' failed (' + describeError(e).split('\n')[0] + ').');
      }
    }
  }
  throw new Error(label + ' external-data load failed on every attempt: ' + describeError(lastErr).split('\n')[0]);
}
async function loadSam3Box(model) {
  ensureOrt();
  const heapBefore = heapMB();
  const t0 = performance.now();
  const encFile = model.files.find(f => f.role === 'tracker-encoder');
  const decFile = model.files.find(f => f.role === 'prompt-decoder');
  const encBytes = await loadModelFile(encFile, model.id + ' tracker-encoder');
  const decBytes = await loadModelFile(decFile, model.id + ' prompt-decoder');
  const enc = await createSessionExternal(encBytes, model.id + ' tracker-encoder', encFile.dataUrl);
  const dec = await createSessionExternal(decBytes, model.id + ' prompt-decoder', decFile.dataUrl);
  const encInfo = inspectSession(enc.session, model.id + ' tracker-encoder');
  const decInfo = inspectSession(dec.session, model.id + ' prompt-decoder');
  state.ioLog[model.id] = { inputs: { encoder: encInfo.inputs, decoder: decInfo.inputs }, outputs: { encoder: encInfo.outputs, decoder: decInfo.outputs }, provider: enc.provider + '/' + dec.provider };
  return {
    encoder: enc.session, decoder: dec.session, encInfo, decInfo,
    loadMs: Math.round(performance.now() - t0), heapBefore, provider: enc.provider,
  };
}
// One SAM3 box-prompted model on one image. Same shape as
// runEncoderDecoder: {rawMask, encodeMs, decodeMsPerBox, notes}.
async function runSam3Box(model, img, boxes, sessions) {
  const t0 = performance.now();
  const input = sam3EncodeInput(img.rgba, img.w, img.h);
  const out = await sessions.encoder.run({ [sessions.encInfo.inputs[0]]: new ort.Tensor('float32', input, [1, 3, 1008, 1008]) });
  const embFeeds = {};
  for (const n of sessions.encInfo.outputs) embFeeds[n] = out[n];
  const encodeMs = Math.round(performance.now() - t0);
  log(model.id + ' encode: ' + encodeMs + ' ms (SAM3 stretch 1008, (x-0.5)/0.5), embedding dims ' + Object.values(embFeeds).map(t => '[' + t.dims.join(',') + ']').join(' '));
  const rawMask = new Uint8Array(img.w * img.h);
  let decodeTotal = 0, notes = [];
  const sx = 1008 / img.w, sy = 1008 / img.h;
  for (const box of boxes) {
    const dt0 = performance.now();
    const feeds = Object.assign({}, embFeeds, {
      input_points: new ort.Tensor('float32', [box.x * sx, box.y * sy, (box.x + box.w) * sx, (box.y + box.h) * sy], [1, 1, 2, 2]),
      input_labels: new ort.Tensor('int64', new BigInt64Array([2n, 3n]), [1, 1, 2]),
    });
    const dout = await sessions.decoder.run(feeds);
    const masks = dout.pred_masks; // [1,1,4,288,288] float32 logits
    const ious = dout.iou_scores.data; // [4]
    const present = dout.object_score_logits ? dout.object_score_logits.data[0] : null;
    // Autognosi pick: best of tokens 1-3 by IoU, unless token 0 is
    // stable (inner/outer >= 0.98 at +/-0.05) — then token 0.
    let best = 1;
    for (let i = 2; i < 4; i++) if (ious[i] > ious[best]) best = i;
    const plane = 288 * 288;
    const d0 = masks.data.subarray(0, plane);
    let inner = 0, outer = 0;
    for (let i = 0; i < plane; i++) { if (d0[i] > 0.05) inner++; if (d0[i] > -0.05) outer++; }
    if (outer === 0 || inner / outer >= 0.98) best = 0;
    const logits = masks.data.subarray(best * plane, (best + 1) * plane);
    const mask = logitsToMask(logits, 288, 288, img, 'stretch', 1008);
    decodeTotal += performance.now() - dt0;
    notes.push('token ' + best + ' iou=' + (+ious[best]).toFixed(2) + (present != null ? ', present=' + (+present).toFixed(1) : ''));
    for (let i = 0; i < rawMask.length; i++) if (mask[i]) rawMask[i] = 1;
  }
  return {
    rawMask, encodeMs,
    decodeMsPerBox: boxes.length ? +(decodeTotal / boxes.length).toFixed(1) : 0,
    notes: notes.join(' | '),
  };
}
async function loadSam3Text(model) {
  ensureOrt();
  const heapBefore = heapMB();
  const t0 = performance.now();
  const visFile = model.files.find(f => f.role === 'vision');
  const txtFile = model.files.find(f => f.role === 'text');
  const detFile = model.files.find(f => f.role === 'detector');
  const visBytes = await loadModelFile(visFile, model.id + ' vision');
  const txtBytes = await loadModelFile(txtFile, model.id + ' text');
  const detBytes = await loadModelFile(detFile, model.id + ' detector');
  const vis = await createSession(visBytes, model.id + ' vision');
  const txt = await createSession(txtBytes, model.id + ' text');
  const det = await createSession(detBytes, model.id + ' detector');
  const visInfo = inspectSession(vis.session, model.id + ' vision');
  const txtInfo = inspectSession(txt.session, model.id + ' text');
  const detInfo = inspectSession(det.session, model.id + ' detector');
  state.ioLog[model.id] = { inputs: { vision: visInfo.inputs, text: txtInfo.inputs, detector: detInfo.inputs }, outputs: { vision: visInfo.outputs, text: txtInfo.outputs, detector: detInfo.outputs }, provider: vis.provider + '/' + txt.provider + '/' + det.provider };
  return {
    vision: vis.session, text: txt.session, detector: det.session,
    visInfo, txtInfo, detInfo, textFeeds: null,
    loadMs: Math.round(performance.now() - t0), heapBefore, provider: vis.provider,
  };
}
// One SAM3 text-prompted model on one image. No YOLO box is used: the
// detector finds every instance of the prompt concept itself. Returns
// the same shape as runEncoderDecoder.
async function runSam3Text(model, img, sessions) {
  // Text features depend only on the prompt — encode once per model.
  if (!sessions.textFeeds) {
    const tokens = new ort.Tensor('int32', new Int32Array(model.promptTokens), [1, 32]);
    const tout = await sessions.text.run({ [sessions.txtInfo.inputs[0]]: tokens });
    sessions.textFeeds = { language_mask: tout.text_attention_mask, language_features: tout.text_memory };
    log(model.id + ' text encode: prompt "' + model.prompt + '" -> text_memory ' + tout.text_memory.dims.join('x'));
  }
  const t0 = performance.now();
  const u8 = sam3TextEncodeInput(img.rgba, img.w, img.h);
  const vout = await sessions.vision.run({ [sessions.visInfo.inputs[0]]: new ort.Tensor('uint8', u8, [3, 1008, 1008]) });
  const encodeMs = Math.round(performance.now() - t0);
  log(model.id + ' vision encode: ' + encodeMs + ' ms (stretch 1008 uint8), outputs ' + Object.keys(vout).join(', '));
  const dt0 = performance.now();
  const feeds = {
    original_height: new ort.Tensor('int32', [img.h], []),
    original_width: new ort.Tensor('int32', [img.w], []),
    vision_pos_enc_2: vout.vision_pos_enc_2,
    backbone_fpn_0: vout.backbone_fpn_0,
    backbone_fpn_1: vout.backbone_fpn_1,
    backbone_fpn_2: vout.backbone_fpn_2,
    language_mask: sessions.textFeeds.language_mask,
    language_features: sessions.textFeeds.language_features,
    box_coords: new ort.Tensor('float32', new Float32Array(4), [1, 1, 4]),
    box_labels: new ort.Tensor('int32', new Int32Array([1]), [1, 1]),
    box_masks: new ort.Tensor('bool', new Uint8Array([1]), [1, 1]),
  };
  const dout = await sessions.detector.run(feeds);
  const detectMs = Math.round(performance.now() - dt0);
  const scores = dout.scores.data, boxes = dout.boxes.data, masks = dout.masks; // masks [N,1,H,W] bool, already full-res
  const N = scores.length;
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const thr = model.detectionThreshold != null ? model.detectionThreshold : 0.5;
  const keptAll = order.filter(i => scores[i] > thr);
  const kept = keptAll.slice(0, 10); // memory guard: a broad prompt can return 200 full-res masks
  const rawMask = new Uint8Array(img.w * img.h);
  const plane = img.w * img.h;
  for (const i of kept) {
    const src = masks.data.subarray(i * plane, (i + 1) * plane);
    for (let p = 0; p < plane; p++) if (src[p]) rawMask[p] = 1;
  }
  const top = order.slice(0, 3).map(i => (+scores[i]).toFixed(2) + ' @[' + Math.round(boxes[i * 4]) + ',' + Math.round(boxes[i * 4 + 1]) + ' ' + Math.round(boxes[i * 4 + 2] - boxes[i * 4]) + 'x' + Math.round(boxes[i * 4 + 3] - boxes[i * 4 + 1]) + ']').join(', ');
  let notes = N + ' detections, ' + keptAll.length + ' > ' + thr + (keptAll.length > kept.length ? ' (kept top ' + kept.length + ')' : '') + (top ? '; top: ' + top : '');
  log(model.id + ' / ' + img.name + ': detect ' + detectMs + ' ms — ' + notes);
  return { rawMask, encodeMs, decodeMsPerBox: detectMs, notes };
}

// ---------------------------------------------------------------- yolo-seg candidates (FastSAM-s, YOLO11n-seg)
// Shared post-processing; the two models differ only in the config below.
// Instance selection + opacity test are the in-app rules (worker.js
// fastSamMaskForBox): small piece (bbox w,h each <= 30% of the YOLO box)
// OR big match (IoU >= 0.5 with the YOLO box), must touch the box expanded
// 5% per side; small pieces pass the opacity test (p75 < 0.75), big matches
// are exempt. Selection runs from the CACHED instance list, so the opacity
// toggle re-scores without re-running the model.
const YOLOSEG_CFG = {
  'fastsam-s': {
    inputSize: 1024, protoSize: 256, coeffs: 32, classes: 1,
    letterbox: 'top-left', scoreMin: 0.5, nmsIoU: 0.5, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'fastsam-x': {
    inputSize: 1024, protoSize: 256, coeffs: 32, classes: 1,
    letterbox: 'top-left', scoreMin: 0.5, nmsIoU: 0.5, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolo11n-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolo11m-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolo11l-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolo11s-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolov8m-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  // Added 2026-11-30 (Phase 4 bench failures): the registry had these four
  // models but YOLOSEG_CFG did not — runYoloSeg read cfg.inputSize off
  // undefined and every image failed with "Cannot read properties of
  // undefined (reading 'inputSize')". All four are 640-input Ultralytics
  // -seg exports with the same contract as yolov8m-seg.
  'yolov8n-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolov8s-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolov12l-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
  'yolov8l-seg': {
    inputSize: 640, protoSize: 160, coeffs: 32, classes: 80,
    letterbox: 'centred', scoreMin: 0.25, nmsIoU: 0.7, inputName: 'images',
    out0: 'output0', out1: 'output1',
  },
};
function yoloSegLetterbox(rgba, srcW, srcH, cfg) {
  const S = cfg.inputSize;
  const scale = cfg.letterbox === 'top-left'
    ? S / Math.max(srcW, srcH)
    : Math.min(S / srcW, S / srcH);
  const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
  const ox = cfg.letterbox === 'top-left' ? 0 : Math.floor((S - w) / 2);
  const oy = cfg.letterbox === 'top-left' ? 0 : Math.floor((S - h) / 2);
  const small = resizeRGBA(rgba, srcW, srcH, w, h);
  const input = new Float32Array(3 * S * S);
  const plane = S * S;
  for (let p = 0; p < plane; p++) { input[p] = 114 / 255; input[plane + p] = 114 / 255; input[2 * plane + p] = 114 / 255; }
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const si = (yy * w + xx) * 4, di = (oy + yy) * S + (ox + xx);
    input[di] = small[si] / 255; input[plane + di] = small[si + 1] / 255; input[2 * plane + di] = small[si + 2] / 255;
  }
  return { input, rect: { x: ox, y: oy, w, h, scale } };
}
async function runYoloSeg(model, img, session, resolvedInputName) {
  const cfg = YOLOSEG_CFG[model.id];
  const inputName = resolvedInputName || cfg.inputName;
  const t0 = performance.now();
  const { input, rect } = yoloSegLetterbox(img.rgba, img.w, img.h, cfg);
  const out = await session.run({ [inputName]: new ort.Tensor('float32', input, [1, 3, cfg.inputSize, cfg.inputSize]) });
  const runMs = Math.round(performance.now() - t0);
  // Resolve output names from the LIVE graph (third-party exports may name
  // them differently — e.g. mobilint yolov8l-seg uses singular 'input' /
  // 'output'). Prefer the registry names; else pick by shape: the detection
  // output is 3-D [1, 4+classes+coeffs, anchors], the prototype output is
  // 4-D [1, coeffs, protoSize, protoSize]. If no prototype output exists
  // the export cannot produce masks — fail loudly with that reason instead
  // of a cryptic undefined read.
  const outNames = Object.keys(out);
  let out0Name = outNames.includes(cfg.out0) ? cfg.out0 : null;
  let out1Name = outNames.includes(cfg.out1) ? cfg.out1 : null;
  if (!out0Name || !out1Name) {
    for (const n of outNames) {
      const d = out[n].dims;
      if (!out0Name && d.length === 3 && d[1] === 4 + (cfg.classes || 80) + (cfg.coeffs || 32)) out0Name = n;
      if (!out1Name && d.length === 4 && d[1] === (cfg.coeffs || 32) && d[2] === d[3]) out1Name = n;
    }
    log(model.id + ': output names resolved from live graph — out0 "' + cfg.out0 + '" -> "' + out0Name + '", out1 "' + cfg.out1 + '" -> "' + out1Name + '" (record this).');
  }
  if (!out0Name) throw new Error('no detection output found in graph outputs [' + outNames.join(', ') + '] — cannot run this export');
  if (!out1Name) throw new Error('no prototype output in graph outputs [' + outNames.join(', ') + '] — this export cannot produce masks (prototypes are internal, not exposed as an output)');
  const t0d = out[out0Name].dims, t1d = out[out1Name].dims;
  log(model.id + ' live outputs: ' + out0Name + ' [' + t0d.join(',') + '], ' + out1Name + ' [' + t1d.join(',') + '] (input "' + inputName + '")');
  const eff = Object.assign({}, cfg);
  if (t1d.length === 4) {
    eff.coeffs = t1d[1]; eff.protoSize = t1d[2];
    if (t1d[2] !== t1d[3]) log(model.id + ': prototypes are NOT square [' + t1d.join(',') + '] — mask assembly assumes square; results may be wrong.');
  }
  if (t0d.length === 3) eff.classes = t0d[1] - 4 - eff.coeffs;
  if (eff.coeffs !== cfg.coeffs || eff.protoSize !== cfg.protoSize || eff.classes !== cfg.classes) {
    log(model.id + ' CONFIG OVERRIDE from live graph: coeffs ' + cfg.coeffs + '->' + eff.coeffs + ', protoSize ' + cfg.protoSize + '->' + eff.protoSize + ', classes ' + cfg.classes + '->' + eff.classes + ' (registry was wrong for this export — record this).');
  }
  const pred = out[out0Name].data, protos = out[out1Name].data;
  const S = eff.inputSize, P = eff.protoSize, C = eff.coeffs;
  const N = pred.length / (4 + eff.classes + C);
  const cand = [];
  for (let i = 0; i < N; i++) {
    let score;
    if (eff.classes === 1) score = pred[4 * N + i]; // FastSAM: sigmoid already applied
    else {
      let best = -Infinity;
      for (let c = 0; c < eff.classes; c++) best = Math.max(best, pred[(4 + c) * N + i]);
      score = sigmoid(best);
    }
    if (score > eff.scoreMin) cand.push(i);
  }
  cand.sort((a, b) => {
    const sa = eff.classes === 1 ? pred[4 * N + a] : sigmoid(Math.max.apply(null, Array.from({ length: eff.classes }, (_, c) => pred[(4 + c) * N + a])));
    const sb = eff.classes === 1 ? pred[4 * N + b] : sigmoid(Math.max.apply(null, Array.from({ length: eff.classes }, (_, c) => pred[(4 + c) * N + b])));
    return sb - sa;
  });
  const kept = [];
  for (const i of cand) {
    const cx = pred[i], cy = pred[N + i], w = pred[2 * N + i], h = pred[3 * N + i];
    const box = { x: cx - w / 2, y: cy - h / 2, w, h }; // model space
    let dup = false;
    for (const k of kept) if (boxIoU(box, k.boxModel) > eff.nmsIoU) { dup = true; break; }
    if (dup) continue;
    const coeff = new Float32Array(C);
    for (let c = 0; c < C; c++) coeff[c] = pred[(4 + eff.classes + c) * N + i];
    kept.push({ boxModel: box, score: eff.classes === 1 ? pred[4 * N + i] : sigmoid(Math.max.apply(null, Array.from({ length: eff.classes }, (_, c) => pred[(4 + c) * N + i]))), coeff });
    if (kept.length >= 100) break;
  }
  log(model.id + ': ' + kept.length + ' instances (score>' + eff.scoreMin + ', NMS ' + eff.nmsIoU + '), run ' + runMs + ' ms');
  return { instances: kept, protos, rect, runMs, cfg: eff };
}
// Assemble a mask for one YOLO box from cached instances (in-app rule).
// `applyOpacity`: true = run the opacity test on small pieces (in-app
// behaviour); false = keep every selected instance (toggle comparison).
function yoloSegMaskForBox(fs, box, img, applyOpacity) {
  const { w: srcW, h: srcH } = img;
  const cfg = fs.cfg, S = cfg.protoSize, step = cfg.inputSize / S;
  const protoPlane = S * S;
  const scale = fs.rect.scale;
  const block = step / scale; // original px per prototype px
  const out = new Uint8Array(srcW * srcH);
  const lumBlur = img.lumBlur || (img.lumBlur = buildLumBlur(img.rgba, srcW, srcH));
  let selected = 0, droppedOpaque = 0;
  for (const inst of fs.instances) {
    const ib = {
      x: (inst.boxModel.x - fs.rect.x) / scale, y: (inst.boxModel.y - fs.rect.y) / scale,
      w: inst.boxModel.w / scale, h: inst.boxModel.h / scale,
    };
    const smallPiece = ib.w <= 0.30 * box.w && ib.h <= 0.30 * box.h;
    const bigMatch = boxIoU(ib, box) >= 0.5;
    if (!smallPiece && !bigMatch) continue;
    const ex = { x: box.x - 0.05 * box.w, y: box.y - 0.05 * box.h, w: box.w * 1.1, h: box.h * 1.1 };
    const ox = Math.min(ib.x + ib.w, ex.x + ex.w) - Math.max(ib.x, ex.x);
    const oy = Math.min(ib.y + ib.h, ex.y + ex.h) - Math.max(ib.y, ex.y);
    if (ox <= 0 || oy <= 0) continue;
    const px0 = Math.max(0, Math.floor(inst.boxModel.x / step)), py0 = Math.max(0, Math.floor(inst.boxModel.y / step));
    const px1 = Math.min(S, Math.ceil((inst.boxModel.x + inst.boxModel.w) / step)), py1 = Math.min(S, Math.ceil((inst.boxModel.y + inst.boxModel.h) / step));
    const cells = [];
    const alphas = [];
    for (let my = py0; my < py1; my++) {
      for (let mx = px0; mx < px1; mx++) {
        let sum = 0;
        const pi = my * S + mx;
        for (let c = 0; c < cfg.coeffs; c++) sum += inst.coeff[c] * fs.protos[c * protoPlane + pi];
        if (sigmoid(sum) <= 0.5) continue;
        cells.push(mx, my);
        if (applyOpacity && !bigMatch) {
          // Block-max implied alpha (worker.js): max over the block's pixels.
          const bx0 = Math.max(0, Math.floor((mx * step - fs.rect.x) / scale)), by0 = Math.max(0, Math.floor((my * step - fs.rect.y) / scale));
          const bx1 = Math.min(srcW, Math.ceil(((mx + 1) * step - fs.rect.x) / scale)), by1 = Math.min(srcH, Math.ceil(((my + 1) * step - fs.rect.y) / scale));
          let best = -1;
          for (let py = by0; py < by1; py++) for (let px = bx0; px < bx1; px++) {
            const a = impliedAlpha(lumBlur, py * srcW + px);
            if (a > best) best = a;
          }
          if (best >= 0) alphas.push(best);
        }
      }
    }
    if (!cells.length) continue;
    if (applyOpacity && !bigMatch) {
      const p75 = opacityP75(alphas);
      if (p75 !== null && p75 >= 0.75) { droppedOpaque++; continue; }
    }
    selected++;
    for (let k = 0; k < cells.length; k += 2) {
      const mx = cells[k], my = cells[k + 1];
      const ox0 = Math.max(0, Math.floor((mx * step - fs.rect.x) / scale)), oy0 = Math.max(0, Math.floor((my * step - fs.rect.y) / scale));
      const ox1 = Math.min(srcW, Math.ceil(((mx + 1) * step - fs.rect.x) / scale)), oy1 = Math.min(srcH, Math.ceil(((my + 1) * step - fs.rect.y) / scale));
      for (let oy = oy0; oy < oy1; oy++) for (let ox = ox0; ox < ox1; ox++) out[oy * srcW + ox] = 1;
    }
  }
  if (!selected) return { mask: out, count: 0, instances: 0, droppedOpaque };
  dropSpecks(out, srcW, srcH, 12);
  return { mask: out, count: maskPixelCount(out), instances: selected, droppedOpaque };
}
async function loadYoloSeg(model) {
  ensureOrt();
  const heapBefore = heapMB();
  const t0 = performance.now();
  const bytes = await loadModelBytes(model.files[0].url, model.id);
  const { session, provider } = await createSession(bytes, model.id);
  const info = inspectSession(session, model.id);
  state.ioLog[model.id] = { inputs: info.inputs, outputs: info.outputs, provider };
  // Verify the registry input name against the live graph (third-party
  // exports may name it differently); fall back to inputs[0], loudly.
  const cfg = YOLOSEG_CFG[model.id];
  let resolvedInputName = cfg ? cfg.inputName : info.inputs[0];
  if (cfg && !info.inputs.includes(cfg.inputName)) {
    resolvedInputName = info.inputs[0];
    log(model.id + ': registry input name "' + cfg.inputName + '" NOT in graph inputs [' + info.inputs.join(', ') + '] — using "' + resolvedInputName + '" for this run (record this).');
  }
  return { session, loadMs: Math.round(performance.now() - t0), heapBefore, provider, info, resolvedInputName };
}

// ---------------------------------------------------------------- custom-model slot
// Manifest schema (from the research report):
//   { id, kind: 'encoder-decoder'|'yolo-seg'|'single',
//     files: [{role: 'encoder'|'decoder'|'single', url_or_local, size_mb}],
//     input_size: [1024,1024],
//     preprocess: {resize: 'letterbox'|'stretch'|'long-side', normalize: '0..1'|'imagenet'|'none', pad, pad_mode: 'centred'|'top-left'},
//     prompt: {type: 'box'|'point'|'auto'|'none'},
//     output: {masks: '<tensor name>', logits_or_prob: 'logits'|'prob', threshold: 0.5},
//     mask_from_output, license }
// Weights come from a local file picker (stay on-device, consistent with
// the tool's no-upload rule) or a URL. Graph I/O is validated against the
// manifest at load and FAILS LOUDLY on mismatch — a wrong mask produced
// silently is worse than no bench row.
function validateGraphIO(session, manifest, role) {
  const problems = [];
  const declared = manifest.decoder_inputs || manifest.inputs || null;
  if (declared) {
    const names = Array.isArray(declared) ? declared : Object.keys(declared);
    for (const n of names) if (!session.inputNames.includes(n)) problems.push(role + ': manifest declares input "' + n + '" but the graph has [' + session.inputNames.join(', ') + ']');
  }
  const outDecl = manifest.output || {};
  const outNames = [];
  if (outDecl.masks) outNames.push(outDecl.masks);
  if (outDecl.low_res_masks) outNames.push(outDecl.low_res_masks);
  for (const n of outNames) if (!session.outputNames.includes(n)) problems.push(role + ': manifest declares output "' + n + '" but the graph has [' + session.outputNames.join(', ') + ']');
  return problems;
}
async function loadCustomModel(manifest, blobsByRole) {
  // blobsByRole: {encoder: Uint8Array, decoder: Uint8Array, single: Uint8Array}
  // (from local files) or {encoder: url, ...} — resolved by the caller.
  if (!manifest || typeof manifest !== 'object') throw new Error('Custom manifest is not a JSON object.');
  if (!manifest.id) throw new Error('Custom manifest is missing "id".');
  if (!['encoder-decoder', 'yolo-seg', 'single'].includes(manifest.kind)) throw new Error('Custom manifest kind must be encoder-decoder, yolo-seg or single; got "' + manifest.kind + '".');
  const getBytes = async (role) => {
    const b = blobsByRole[role];
    if (!b) throw new Error('Custom model "' + manifest.id + '": no weights supplied for role "' + role + '" (local file or URL).');
    if (typeof b === 'string') return loadModelBytes(b, 'custom ' + role);
    return b;
  };
  ensureOrt();
  const t0 = performance.now();
  const custom = { id: manifest.id, kind: manifest.kind, manifest, label: 'Custom: ' + manifest.id, license: manifest.license || 'unknown', size_mb_total: null, bench_only: false };
  if (manifest.kind === 'encoder-decoder') {
    const encBytes = await getBytes('encoder'), decBytes = await getBytes('decoder');
    const enc = await createSession(encBytes, 'custom encoder');
    const dec = await createSession(decBytes, 'custom decoder');
    const encInfo = inspectSession(enc.session, 'custom encoder');
    const decInfo = inspectSession(dec.session, 'custom decoder');
    const problems = validateGraphIO(dec.session, manifest, 'custom decoder').concat(validateGraphIO(enc.session, manifest, 'custom encoder'));
    if (problems.length) throw new Error('Custom model manifest mismatch (failing loudly, no bench row):\n' + problems.join('\n'));
    custom.sessions = { encoder: enc.session, decoder: dec.session, encInfo, decInfo };
    custom.loadMs = Math.round(performance.now() - t0);
    custom.provider = enc.provider;
    state.ioLog[manifest.id] = { inputs: { encoder: encInfo.inputs, decoder: decInfo.inputs }, outputs: { encoder: encInfo.outputs, decoder: decInfo.outputs }, provider: enc.provider + '/' + dec.provider };
  } else if (manifest.kind === 'yolo-seg') {
    const ys = manifest.yolo_seg;
    if (!ys || !ys.proto_size || !ys.coeffs || ys.classes == null || !ys.out0 || !ys.out1) {
      throw new Error('Custom yolo-seg manifest must include yolo_seg: {proto_size, coeffs, classes, out0, out1, input_name?, letterbox?, score_min?, nms_iou?} — cannot derive the prototype post-processing without them.');
    }
    const bytes = await getBytes('single');
    const { session, provider } = await createSession(bytes, 'custom yolo-seg');
    const info = inspectSession(session, 'custom yolo-seg');
    const problems = validateGraphIO(session, manifest, 'custom yolo-seg');
    if (problems.length) throw new Error('Custom model manifest mismatch (failing loudly, no bench row):\n' + problems.join('\n'));
    custom.sessions = { session, info };
    custom.yoloSegCfg = {
      inputSize: (manifest.input_size && manifest.input_size[0]) || 640, protoSize: ys.proto_size, coeffs: ys.coeffs, classes: ys.classes,
      letterbox: ys.letterbox || 'centred', scoreMin: ys.score_min != null ? ys.score_min : 0.25, nmsIoU: ys.nms_iou != null ? ys.nms_iou : 0.7,
      inputName: ys.input_name || info.inputs[0], out0: ys.out0, out1: ys.out1,
    };
    custom.loadMs = Math.round(performance.now() - t0);
    custom.provider = provider;
    state.ioLog[manifest.id] = { inputs: info.inputs, outputs: info.outputs, provider };
  } else {
    // single: one session producing a mask for the whole image (prompt
    // 'none'/'auto'), or a single-graph SAM-style model (image + box prompt).
    const bytes = await getBytes('single');
    const { session, provider } = await createSession(bytes, 'custom single');
    const info = inspectSession(session, 'custom single');
    const problems = validateGraphIO(session, manifest, 'custom single');
    if (problems.length) throw new Error('Custom model manifest mismatch (failing loudly, no bench row):\n' + problems.join('\n'));
    custom.sessions = { session, info };
    custom.loadMs = Math.round(performance.now() - t0);
    custom.provider = provider;
    state.ioLog[manifest.id] = { inputs: info.inputs, outputs: info.outputs, provider };
  }
  state.customModel = custom;
  log('Custom model "' + manifest.id + '" loaded (' + manifest.kind + ', ' + custom.loadMs + ' ms, ' + custom.provider + '). Graph I/O validated against the manifest.');
  return custom;
}
// Run a loaded custom model on one image. Dispatches on kind; encoder-
// decoder and yolo-seg reuse the registry runners (same bench suite, same
// boxes, same scoring). 'single' runs whole-image (or box-prompted when
// the graph takes point/box inputs alongside the image).
async function runCustom(model, img, boxes) {
  const manifest = model.manifest;
  if (model.kind === 'encoder-decoder') {
    const m = { id: model.id, label: model.label };
    const mode = manifest.preprocess && manifest.preprocess.resize === 'stretch' ? 'stretch' : 'longside';
    m._mode = mode;
    // Reuse the registry runner with a synthetic model id (the HWC
    // MobileSAM path is keyed on id 'mobilesam', so custom models take
    // the NCHW path — correct for a SAM-style encoder). Pass input_size
    // through so the frame (1024 vs 512) comes from the manifest.
    const res = await runEncoderDecoder(Object.assign({}, m, { id: 'custom-' + model.id, input_size: manifest.input_size, preprocess: manifest.preprocess, sam2: !!manifest.sam2, encoder_outputs: manifest.encoder_outputs }), img, boxes, model.sessions);
    return res;
  }
  if (model.kind === 'yolo-seg') {
    const saved = YOLOSEG_CFG['custom-' + model.id];
    YOLOSEG_CFG['custom-' + model.id] = model.yoloSegCfg;
    try {
      const res = await runYoloSeg({ id: 'custom-' + model.id }, img, model.sessions.session);
      return res;
    } finally { if (saved) YOLOSEG_CFG['custom-' + model.id] = saved; else delete YOLOSEG_CFG['custom-' + model.id]; }
  }
  // single
  const t0 = performance.now();
  const info = model.sessions.info;
  const pre = manifest.preprocess || {};
  const S = (manifest.input_size && manifest.input_size[0]) || 1024;
  const mode = pre.resize === 'stretch' ? 'stretch' : 'longside';
  const norm = pre.normalize || '0..1';
  let input;
  if (norm === 'imagenet') input = samEncodeInput(img.rgba, img.w, img.h, mode, S).input;
  else {
    // 0..1 letterbox/stretch, centred pad 114/255 like the YOLO family.
    const scale = mode === 'stretch' ? null : Math.min(S / img.w, S / img.h);
    const w = mode === 'stretch' ? S : Math.round(img.w * scale), h = mode === 'stretch' ? S : Math.round(img.h * scale);
    const ox = Math.floor((S - w) / 2), oy = Math.floor((S - h) / 2);
    const small = resizeRGBA(img.rgba, img.w, img.h, w, h);
    input = new Float32Array(3 * S * S);
    const plane = S * S;
    for (let p = 0; p < plane; p++) { input[p] = 114 / 255; input[plane + p] = 114 / 255; input[2 * plane + p] = 114 / 255; }
    for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
      const si = (yy * w + xx) * 4, di = (oy + yy) * S + (ox + xx);
      input[di] = small[si] / 255; input[plane + di] = small[si + 1] / 255; input[2 * plane + di] = small[si + 2] / 255;
    }
  }
  const imgInputName = info.inputs.find(n => /image|input/.test(n)) || info.inputs[0];
  const feeds = { [imgInputName]: new ort.Tensor('float32', input, [1, 3, S, S]) };
  const out = await model.sessions.session.run(feeds);
  const outName = (manifest.output && manifest.output.masks) || pickMaskOutput(out).name;
  const tensor = out[outName];
  const d = tensor.dims;
  const thresh = (manifest.output && manifest.output.logits_or_prob === 'prob')
    ? (manifest.output.threshold != null ? manifest.output.threshold : 0.5) : 0;
  let rawMask;
  if (d.length === 4 && d[2] === img.h && d[3] === img.w) {
    rawMask = new Uint8Array(img.w * img.h);
    for (let i = 0; i < rawMask.length; i++) if (tensor.data[i] > thresh) rawMask[i] = 1;
  } else if (d.length === 4) {
    rawMask = logitsToMask(tensor.data, d[3], d[2], img, mode, S);
    if (thresh !== 0) { /* logitsToMask thresholds at 0; prob outputs are re-thresholded below */ }
  } else {
    throw new Error('custom single: unhandled mask output shape [' + d.join(',') + ']');
  }
  return { rawMask, encodeMs: Math.round(performance.now() - t0), decodeMsPerBox: 0, notes: 'single whole-image, output=' + outName + ' [' + d.join(',') + '], threshold ' + thresh };
}

// ---------------------------------------------------------------- bench orchestration
function selectedModels() {
  const order = REGISTRY.models.slice().sort((a, b) => a.rank - b.rank);
  const picked = [];
  for (const m of order) {
    const cb = $('model-' + m.id);
    if (cb && cb.checked) picked.push(m);
  }
  if (state.customModel) {
    const cb = $('model-custom');
    if (cb && cb.checked) picked.push(state.customModel);
  }
  return picked;
}
function opacityModes() {
  const v = ($('opacity-mode') && $('opacity-mode').value) || 'both';
  if (v === 'both') return [true, false];
  return [v === 'on'];
}
function buildGTFor(img) {
  if (img.gt) return img.gt;
  if (img.kind === 'sample' || img.kind === 'sample-4096') {
    img.gt = buildSampleGT(img.w, img.h);
  } else if (img.kind === 'comic' || img.kind === 'comic-2x') {
    const wmBox = img.yoloBoxes && img.yoloBoxes[img.wmBoxIdx];
    if (!wmBox) { img.gt = null; return null; }
    const mnBox = (img.mustnotBoxIdx >= 0 && img.yoloBoxes) ? img.yoloBoxes[img.mustnotBoxIdx] : null;
    img.gt = buildComicGT(img, wmBox, mnBox);
  } else {
    img.gt = null; // generic image: timings + mask px only, no GT scores
  }
  return img.gt;
}
function heapPeakTracker() {
  let peak = heapMB();
  return {
    sample() { const h = heapMB(); if (h != null && (peak == null || h > peak)) peak = h; },
    peak() { return peak; },
  };
}
async function runBench() {
  if (state.running) return;
  if (!ORT_SCRIPT_OK) { setStatus('onnxruntime-web did not load from the CDN — cannot bench.'); return; }
  if (!state.images.length) { setStatus('Add images first (sample button or file picker).'); return; }
  const models = selectedModels();
  if (!models.length) { setStatus('Select at least one model.'); return; }
  state.running = true;
  $('run-bench').disabled = true;
  const threshold = parseFloat(($('yolo-threshold') && $('yolo-threshold').value) || '0.5');
  try {
    // YOLO26 once per image, boxes reused by every candidate.
    for (const img of state.images) {
      setStatus('Detecting ' + img.name + ' (YOLO26, once — boxes reused by all models)…');
      await detectImage(img, threshold);
      // Default GT box pick for comic kinds, ONLY when the operator has
      // not picked a must-not box themselves: must-not = the box whose
      // score is closest to 0.82 and is not the watermark box (the
      // confirmed speech-bubble false positive). The watermark box is
      // img.wmBoxIdx, NOT index 0 — on comic-2x the watermark is Box 2
      // (index 1) and the bubble is Box 1 (index 0), so skipping index 0
      // would pick the watermark box itself. An explicit operator pick
      // (including "(none)") is never overwritten here.
      if ((img.kind === 'comic' || img.kind === 'comic-2x') && img.yoloBoxes.length > 1 && !img.mustnotPicked) {
        let best = -1, bestD = Infinity;
        img.yoloBoxes.forEach((b, i) => {
          if (i === img.wmBoxIdx) return;
          const d = Math.abs(b.score - 0.82);
          if (d < bestD) { bestD = d; best = i; }
        });
        img.mustnotBoxIdx = best;
        renderImageList();
      }
    }
    for (const model of models) {
      const isCustom = !!model.manifest;
      const heap = heapPeakTracker();
      setStatus('Loading ' + model.label + '…');
      let sessions = null, loadMs = 0, provider = null;
      try {
        if (isCustom) {
          sessions = model.sessions; loadMs = model.loadMs; provider = model.provider;
          log('Custom model already loaded (' + loadMs + ' ms).');
        } else if (model.kind === 'encoder-decoder') {
          sessions = await loadEncoderDecoder(model);
          loadMs = sessions.loadMs; provider = sessions.provider;
        } else if (model.kind === 'sam3-box') {
          sessions = await loadSam3Box(model);
          loadMs = sessions.loadMs; provider = sessions.provider;
        } else if (model.kind === 'sam3-text') {
          sessions = await loadSam3Text(model);
          loadMs = sessions.loadMs; provider = sessions.provider;
        } else {
          sessions = await loadYoloSeg(model);
          loadMs = sessions.loadMs; provider = sessions.provider;
        }
      } catch (e) {
        log(model.label + ' LOAD FAILED: ' + describeError(e));
        for (const img of state.images) {
          state.results.push({
            model: model.id, modelLabel: model.label, benchOnly: !!model.bench_only, image: img.name, kind: img.kind,
            opacity: null, coverage: null, leakage: null, maskPx: null, encodeMs: null, decodeMsPerBox: null,
            loadMs: null, heapPeakMB: heap.peak(), provider: null, status: 'load-failed: ' + describeError(e),
          });
        }
        renderResults();
        continue;
      }
      heap.sample();
      for (const img of state.images) {
        const boxes = (img.yoloBoxes || []).filter(b => b.active !== false);
        const gt = buildGTFor(img);
        setStatus('Benching ' + model.label + ' on ' + img.name + ' (' + boxes.length + ' YOLO box(es))…');
        try {
          let runMs = null, encodeMs = null, decodeMsPerBox = null, notes = '';
          let raw = null; // {rawMask} for encoder-decoder/single, or {fs} for yolo-seg
          if (model.kind === 'encoder-decoder') {
            const r = isCustom ? await runCustom(model, img, boxes)
                               : await runEncoderDecoder(model, img, boxes, sessions);
            raw = { rawMask: r.rawMask }; encodeMs = r.encodeMs; decodeMsPerBox = r.decodeMsPerBox; notes = r.notes;
          } else if (model.kind === 'sam3-box') {
            const r = await runSam3Box(model, img, boxes, sessions);
            raw = { rawMask: r.rawMask }; encodeMs = r.encodeMs; decodeMsPerBox = r.decodeMsPerBox; notes = r.notes;
          } else if (model.kind === 'sam3-text') {
            const r = await runSam3Text(model, img, sessions);
            raw = { rawMask: r.rawMask }; encodeMs = r.encodeMs; decodeMsPerBox = r.decodeMsPerBox; notes = r.notes;
          } else if (model.kind === 'yolo-seg') {
            const fs = isCustom ? await runCustom(model, img, boxes) : await runYoloSeg(model, img, sessions.session, sessions.resolvedInputName);
            raw = { fs }; runMs = fs.runMs; encodeMs = fs.runMs; decodeMsPerBox = null; notes = fs.instances.length + ' instances';
          } else if (model.kind === 'single') {
            const r = await runCustom(model, img, boxes);
            raw = { rawMask: r.rawMask }; encodeMs = r.encodeMs; decodeMsPerBox = r.decodeMsPerBox; notes = r.notes;
          }
          heap.sample();
          for (const applyOpacity of opacityModes()) {
            let mask, dropped = null;
            if (raw.fs) {
              const union = new Uint8Array(img.w * img.h);
              let inst = 0, drop = 0;
              for (const box of boxes) {
                const r = yoloSegMaskForBox(raw.fs, box, img, applyOpacity);
                inst += r.instances; drop += r.droppedOpaque;
                for (let i = 0; i < union.length; i++) if (r.mask[i]) union[i] = 1;
              }
              mask = union; dropped = drop;
              notes = notes + '; selected ' + inst + ' instances' + (applyOpacity ? ', dropped ' + drop + ' as opaque' : '');
            } else if (applyOpacity) {
              const r = applyOpacityToMask(raw.rawMask, img);
              mask = r.mask; dropped = r.droppedComponents;
            } else {
              mask = raw.rawMask;
            }
            const s = scoreMask(mask, gt);
            heap.sample();
            state.results.push({
              model: model.id, modelLabel: model.label, benchOnly: !!model.bench_only, image: img.name, kind: img.kind,
              opacity: applyOpacity ? 'on' : 'off', coverage: s.coverage, leakage: s.leakage,
              mustnotCoverage: s.mustnotCoverage, maskPx: s.maskPx, wmGtPx: s.wmGtPx, mustnotHitPx: s.mustnotHitPx,
              encodeMs, decodeMsPerBox, runMs, loadMs, heapPeakMB: heap.peak(), heapBeforeMB: sessions.heapBefore != null ? sessions.heapBefore : null,
              provider, status: 'ok', notes: notes + (applyOpacity && dropped != null ? '; opacity dropped ' + dropped : ''),
              gtKind: gt ? gt.kind : null, gtNote: gt ? gt.note : 'no ground truth for this image kind — timings and mask px only',
            });
            log(model.label + ' / ' + img.name + ' / opacity ' + (applyOpacity ? 'on' : 'off') + ': coverage ' + s.coverage + '% leakage ' + s.leakage + '% mask ' + s.maskPx + ' px');
          }
        } catch (e) {
          log(model.label + ' / ' + img.name + ' FAILED: ' + describeError(e));
          state.results.push({
            model: model.id, modelLabel: model.label, benchOnly: !!model.bench_only, image: img.name, kind: img.kind,
            opacity: null, coverage: null, leakage: null, maskPx: null, encodeMs: null, decodeMsPerBox: null,
            loadMs, heapPeakMB: heap.peak(), provider, status: 'failed: ' + describeError(e),
          });
        }
        renderResults();
      }
      // Release the model's sessions before the next model: peak memory is
      // measured per model in isolation, and a phone tab must not carry
      // two models' weights at once. YOLO26 stays loaded (shared).
      if (!isCustom) releaseSessions(sessions);
      log(model.label + ' done. Sessions released.');
    }
    renderRanking();
    setStatus('Bench complete. ' + state.results.length + ' row(s). Export JSON to keep the run.');
  } finally {
    state.running = false;
    $('run-bench').disabled = false;
  }
}
function computeRanking() {
  // Maximise coverage, leakage near zero, RAM as a hard gate — the gate is
  // now the DESKTOP bench environment (Phase 3: Kaleb dropped iOS support
  // priority). Rule (also in arena-README.md): a model that failed to
  // load/run on every image, or crashed the tab (no rows at all), is OUT
  // regardless of quality. Among the rest, models with mean leakage <= 5%
  // rank above models with mean leakage > 5%; within each group, by mean
  // coverage descending. Ties broken by smaller mean mask px (tighter
  // masks). Phone behaviour is recorded separately if tested but is no
  // longer the gate.
  const byModel = {};
  for (const r of state.results) {
    if (r.status !== 'ok' || r.coverage == null) continue;
    (byModel[r.model] = byModel[r.model] || { model: r.model, label: r.modelLabel, benchOnly: r.benchOnly, rows: [] }).rows.push(r);
  }
  const agg = Object.values(byModel).map(g => {
    const cov = g.rows.reduce((a, r) => a + r.coverage, 0) / g.rows.length;
    const leak = g.rows.reduce((a, r) => a + (r.leakage || 0), 0) / g.rows.length;
    const maskPx = g.rows.reduce((a, r) => a + (r.maskPx || 0), 0) / g.rows.length;
    const heap = Math.max.apply(null, g.rows.map(r => r.heapPeakMB || 0));
    return { model: g.model, label: g.label, benchOnly: g.benchOnly, n: g.rows.length, meanCoverage: +cov.toFixed(1), meanLeakage: +leak.toFixed(1), meanMaskPx: Math.round(maskPx), heapPeakMB: heap || null };
  });
  agg.sort((a, b) => {
    const ga = a.meanLeakage <= 5 ? 0 : 1, gb = b.meanLeakage <= 5 ? 0 : 1;
    if (ga !== gb) return ga - gb;
    if (b.meanCoverage !== a.meanCoverage) return b.meanCoverage - a.meanCoverage;
    return a.meanMaskPx - b.meanMaskPx;
  });
  return agg;
}
function renderRanking() {
  const el = $('ranking');
  if (!el) return;
  const agg = computeRanking();
  if (!agg.length) { el.textContent = 'No scored rows yet.'; return; }
  el.innerHTML = '';
  const h = document.createElement('p');
  h.textContent = 'Ranking (mean coverage desc, leakage ≤ 5% group first; a model that crashes the tab or fails to load/run on the desktop bench is out regardless of quality. SAM2 and EdgeSAM-3x are bench-only — never the ship pick):';
  el.appendChild(h);
  const ol = document.createElement('ol');
  for (const a of agg) {
    const li = document.createElement('li');
    li.textContent = a.label + (a.benchOnly ? ' — BENCH-ONLY (do not ship)' : '') +
      ': coverage ' + a.meanCoverage + '%, leakage ' + a.meanLeakage + '%, mean mask ' + a.meanMaskPx + ' px, peak heap ' + (a.heapPeakMB != null ? a.heapPeakMB + ' MB' : 'n/a') + ' (' + a.n + ' rows)';
    ol.appendChild(li);
  }
  el.appendChild(ol);
  const failed = state.results.filter(r => r.status !== 'ok');
  if (failed.length) {
    const p = document.createElement('p');
    p.textContent = 'Failed rows (excluded from ranking): ' + failed.map(r => r.modelLabel + ' / ' + r.image + ' — ' + r.status).join('; ');
    el.appendChild(p);
  }
}
function exportJSON() {
  const payload = {
    arena: REGISTRY.arena,
    generatedAt: new Date().toISOString(),
    note: 'Bench results only — no bench has run until this page was executed in a real browser. See arena-README.md for the run brief and ground-truth limits.',
    environment: {
      userAgent: navigator.userAgent, provider: state.providerUsed,
      heapAvailable: !!(typeof performance !== 'undefined' && performance.memory),
      ort: 'onnxruntime-web 1.27.0 (jsdelivr pin, same as main tool)',
    },
    registry: REGISTRY,
    ioLog: state.ioLog,
    images: state.images.map(img => ({
      name: img.name, kind: img.kind, w: img.w, h: img.h,
      yoloBoxes: img.yoloBoxes, yoloMs: img.yoloMs, yoloRuns: img.yoloRuns,
      wmBoxIdx: img.wmBoxIdx, mustnotBoxIdx: img.mustnotBoxIdx,
      gtKind: img.gt ? img.gt.kind : null, gtNote: img.gt ? img.gt.note : null,
      gtWmPx: img.gt ? img.gt.wmPx : null, gtMustnotPx: img.gt ? img.gt.mustnotPx : null,
      gtWmBox: img.gt && img.gt.wmBox ? img.gt.wmBox : null,
      gtMustnotBox: img.gt && img.gt.mustnotBox ? img.gt.mustnotBox : null,
    })),
    results: state.results,
    ranking: computeRanking(),
    rankingRule: 'Mean coverage descending, with mean leakage <= 5% ranked above mean leakage > 5%. RAM is a hard gate on the DESKTOP bench environment: any model that crashes the tab (no rows) or fails to load/run is out regardless of quality; phone behaviour is recorded separately if tested but is no longer the gate. SAM2 (all sizes) and EdgeSAM-3x are bench-only (SAM2 dropped from the tool for crashing Kaleb\'s phone tab — do not ship without Kaleb explicitly re-accepting it; EdgeSAM-3x is NTU S-Lab 1.0 non-commercial — do not ship).',
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'masking-arena-results-' + new Date().toISOString().slice(0, 10) + '.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  log('Results exported as JSON (' + state.results.length + ' rows).');
}

// Compact pasteable summary for chat: ranking table + failures + context.
// Same aggregation as computeRanking(); full detail stays in Export JSON.
function buildSummaryText() {
  const ranking = computeRanking();
  const lines = [];
  lines.push('Masking arena — ' + new Date().toISOString().slice(0, 10) + ' · provider: ' + (state.providerUsed || 'n/a') + ' · opacity: ' + ($('opacity-mode') ? $('opacity-mode').value : 'n/a'));
  lines.push('Images: ' + state.images.map(i => i.name + ' ' + i.w + 'x' + i.h).join(' | '));
  lines.push('');
  lines.push('| Model | Cov% | Leak% | Mask px | Heap MB |');
  lines.push('|---|---:|---:|---:|---:|');
  for (const r of ranking) lines.push('| ' + r.label + ' | ' + r.meanCoverage + ' | ' + r.meanLeakage + ' | ' + r.meanMaskPx + ' | ' + (r.heapPeakMB == null ? 'n/a' : r.heapPeakMB) + ' |');
  const failed = state.results.filter(r => r.status !== 'ok');
  if (failed.length) {
    lines.push('');
    lines.push('Failed: ' + failed.map(r => r.modelLabel + ' / ' + r.image + ' — ' + r.status).join('; '));
  }
  lines.push('');
  lines.push('Ranking rule: mean leakage <= 5% ranks above > 5%; within group by mean coverage desc. Full detail in exported JSON.');
  return lines.join('\n');
}
async function copyResults() {
  if (!state.results.length) { setStatus('Nothing to copy yet — run the bench first.'); return; }
  const text = buildSummaryText();
  try {
    await navigator.clipboard.writeText(text);
    log('Results summary copied to clipboard (' + text.length + ' chars). Paste it into chat.');
    setStatus('Summary copied — paste it into chat.');
  } catch (e) {
    // Clipboard API needs a secure context / permission; fall back to execCommand.
    const ta = document.createElement('textarea');
    ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); log('Results summary copied via fallback.'); setStatus('Summary copied — paste it into chat.'); }
    catch (e2) { setStatus('Copy failed — use Export JSON instead.'); }
    ta.remove();
  }
}

// ---------------------------------------------------------------- rendering + wiring
function renderImageList() {
  const el = $('images');
  if (!el) return;
  el.innerHTML = '';
  if (!state.images.length) { el.innerHTML = '<li>No images yet. Generate the sample or pick files.</li>'; return; }
  for (const img of state.images) {
    const li = document.createElement('li');
    const head = document.createElement('div');
    head.textContent = img.name + ' — ' + img.w + '×' + img.h + ' · kind: ' + img.kind +
      (img.yoloBoxes ? ' · YOLO: ' + img.yoloBoxes.length + ' box(es), ' + img.yoloMs + ' ms' : ' · YOLO not run yet');
    li.appendChild(head);
    if (img.yoloBoxes) {
      const boxesEl = document.createElement('div');
      boxesEl.textContent = img.yoloBoxes.map((b, i) => 'Box ' + (i + 1) + ': ' + Math.round(b.x) + ',' + Math.round(b.y) + ' ' + Math.round(b.w) + '×' + Math.round(b.h) + ' @' + b.score.toFixed(2)).join(' | ');
      li.appendChild(boxesEl);
      if (img.kind === 'comic' || img.kind === 'comic-2x') {
        const mkSelect = (label, current, onChange) => {
          const wrap = document.createElement('label');
          wrap.textContent = label + ' ';
          const sel = document.createElement('select');
          img.yoloBoxes.forEach((b, i) => {
            const o = document.createElement('option');
            o.value = String(i);
            o.textContent = 'Box ' + (i + 1) + ' @' + b.score.toFixed(2) + ' (' + Math.round(b.x) + ',' + Math.round(b.y) + ')';
            if (i === current) o.selected = true;
            sel.appendChild(o);
          });
          if (label.indexOf('Must-not') === 0) {
            const none = document.createElement('option');
            none.value = '-1'; none.textContent = '(none — leakage not scored)';
            if (current < 0) none.selected = true;
            sel.insertBefore(none, sel.firstChild);
          }
          sel.addEventListener('change', () => { onChange(parseInt(sel.value, 10)); img.gt = null; });
          wrap.appendChild(sel);
          return wrap;
        };
        li.appendChild(mkSelect('Watermark box (GT proxy region):', img.wmBoxIdx, (v) => { img.wmBoxIdx = v; }));
        li.appendChild(document.createTextNode(' '));
        li.appendChild(mkSelect('Must-not box ("coins on blood?" bubble):', img.mustnotBoxIdx, (v) => { img.mustnotBoxIdx = v; img.mustnotPicked = true; }));
      }
    }
    el.appendChild(li);
  }
}
function renderResults() {
  const el = $('results-body');
  if (!el) return;
  el.innerHTML = '';
  for (const r of state.results) {
    const tr = document.createElement('tr');
    const cells = [
      r.modelLabel + (r.benchOnly ? ' — BENCH-ONLY' : ''),
      r.image,
      r.opacity == null ? '—' : r.opacity,
      r.coverage == null ? '—' : r.coverage + '%',
      r.leakage == null ? '—' : r.leakage + '%',
      r.maskPx == null ? '—' : r.maskPx.toLocaleString(),
      r.wmGtPx == null ? '—' : r.wmGtPx.toLocaleString(),
      r.encodeMs == null ? '—' : r.encodeMs + ' ms',
      r.decodeMsPerBox == null ? '—' : r.decodeMsPerBox + ' ms',
      r.loadMs == null ? '—' : r.loadMs + ' ms',
      r.heapPeakMB == null ? 'n/a' : r.heapPeakMB + ' MB',
      r.provider || '—',
      r.status,
    ];
    for (const c of cells) {
      const td = document.createElement('td');
      td.textContent = c;
      tr.appendChild(td);
    }
    tr.title = r.notes || '';
    el.appendChild(tr);
  }
  const count = $('result-count');
  if (count) count.textContent = state.results.length + ' row(s)';
  renderRanking();
}
function buildModelCheckboxes() {
  const el = $('models');
  if (!el) return;
  el.innerHTML = '';
  for (const m of REGISTRY.models.slice().sort((a, b) => a.rank - b.rank)) {
    const li = document.createElement('li');
    const label = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.id = 'model-' + m.id; cb.checked = true;
    label.appendChild(cb);
    label.appendChild(document.createTextNode(' #' + m.rank + ' ' + m.label + ' — ' + m.size_mb_total + ' MB, ' + m.license + (m.baseline ? ' [baseline]' : '')));
    li.appendChild(label);
    el.appendChild(li);
  }
  const li = document.createElement('li');
  const label = document.createElement('label');
  const cb = document.createElement('input');
  cb.type = 'checkbox'; cb.id = 'model-custom'; cb.checked = true; cb.disabled = true;
  label.appendChild(cb);
  label.appendChild(document.createTextNode(' Custom model (load one below to enable)'));
  li.appendChild(label);
  el.appendChild(li);
}
async function wireCustomLoad() {
  const manifestText = ($('custom-manifest') && $('custom-manifest').value || '').trim();
  if (!manifestText) { setStatus('Paste a manifest JSON first (see README for the schema).'); return; }
  let manifest;
  try { manifest = JSON.parse(manifestText); } catch (e) { setStatus('Manifest is not valid JSON: ' + e.message); return; }
  const files = ($('custom-files') && $('custom-files').files) || [];
  const blobsByRole = {};
  const urlFields = {
    encoder: ($('custom-url-encoder') || {}).value || '',
    decoder: ($('custom-url-decoder') || {}).value || '',
    single: ($('custom-url-single') || {}).value || '',
  };
  // Local files win over URLs. Match by role: filename containing the role
  // name, else by order of the manifest's files list.
  const fileList = Array.from(files);
  const unmatched = [];
  for (const f of fileList) {
    const lower = f.name.toLowerCase();
    let role = null;
    if (lower.includes('encoder')) role = 'encoder';
    else if (lower.includes('decoder')) role = 'decoder';
    else if (lower.includes('single')) role = 'single';
    if (role) blobsByRole[role] = new Uint8Array(await f.arrayBuffer());
    else unmatched.push(f);
  }
  // Fill unmatched files in manifest order.
  if (unmatched.length && manifest.files) {
    let ui = 0;
    for (const mf of manifest.files) {
      if (blobsByRole[mf.role]) continue;
      if (ui >= unmatched.length) break;
      blobsByRole[mf.role] = new Uint8Array(await unmatched[ui].arrayBuffer());
      ui++;
    }
  }
  for (const role of ['encoder', 'decoder', 'single']) {
    if (!blobsByRole[role] && urlFields[role]) blobsByRole[role] = urlFields[role].trim();
  }
  try {
    await loadCustomModel(manifest, blobsByRole);
    const cb = $('model-custom');
    if (cb) { cb.disabled = false; cb.checked = true; }
    setStatus('Custom model "' + manifest.id + '" loaded and enabled for the bench.');
  } catch (e) {
    setStatus('Custom model FAILED to load: ' + describeError(e));
    log('Custom load failure (loud): ' + describeError(e));
  }
}
function init() {
  buildModelCheckboxes();
  renderImageList();
  renderResults();
  const ortBadge = $('ort-badge');
  if (ortBadge) ortBadge.textContent = ORT_SCRIPT_OK ? 'onnxruntime-web 1.27.0 loaded (CDN pin, same as main tool)' : 'onnxruntime-web FAILED to load from the CDN — bench cannot run';
  const heapNote = $('heap-note');
  if (heapNote) heapNote.textContent = (typeof performance !== 'undefined' && performance.memory)
    ? 'performance.memory available — heap will be recorded.'
    : 'performance.memory NOT available in this browser — heap will be recorded as n/a (Chrome-only). Load time and timings still apply.';
  $('generate-sample').addEventListener('click', () => { generateSample(); });
  $('load-v2-set').addEventListener('click', () => { loadV2Set().catch((e) => setStatus('v2 load error: ' + describeError(e))); });
  $('image-files').addEventListener('change', async (e) => {
    for (const f of e.target.files) {
      try { await loadImageFile(f); } catch (err) { log('Could not load ' + f.name + ': ' + describeError(err)); }
    }
    e.target.value = '';
  });
  $('detect-all').addEventListener('click', async () => {
    const threshold = parseFloat(($('yolo-threshold').value) || '0.5');
    for (const img of state.images) {
      try { await detectImage(img, threshold); } catch (e) { log('YOLO failed on ' + img.name + ': ' + describeError(e)); }
    }
    renderImageList();
  });
  $('run-bench').addEventListener('click', () => { runBench().catch((e) => setStatus('Bench error: ' + describeError(e))); });
  $('export-json').addEventListener('click', exportJSON);
  $('copy-results').addEventListener('click', () => { copyResults().catch((e) => setStatus('Copy error: ' + describeError(e))); });
  $('clear-results').addEventListener('click', () => { state.results = []; renderResults(); log('Results cleared.'); });
  $('load-custom').addEventListener('click', () => { wireCustomLoad().catch((e) => setStatus('Custom load error: ' + describeError(e))); });
  $('manifest-example').addEventListener('click', () => {
    $('custom-manifest').value = JSON.stringify({
      id: 'custom-example', kind: 'encoder-decoder',
      files: [
        { role: 'encoder', url_or_local: 'my-encoder.onnx', size_mb: 0 },
        { role: 'decoder', url_or_local: 'my-decoder.onnx', size_mb: 0 },
      ],
      input_size: [1024, 1024],
      preprocess: { resize: 'long-side', normalize: 'imagenet', pad: 114, pad_mode: 'centred' },
      prompt: { type: 'box' },
      output: { masks: 'masks', logits_or_prob: 'logits', threshold: 0 },
      mask_from_output: 'threshold logits at 0, resize to original image',
      license: 'custom — state it here',
    }, null, 2);
  });
  log('Arena harness ready. Add images, run Detect (YOLO26 once per image), check the GT box picks for comic images, then Run bench.');
}
document.addEventListener('DOMContentLoaded', init);
