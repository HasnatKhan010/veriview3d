# Photo-only reconstruction engineering baseline

This integrates four or five photos and one manually drawn box per photo into a Gaussian appearance asset. It uses no annotated cameras, reference masks, held-out images, or reference geometry during inference. It remains an experimental baseline; producing a file does not establish image quality or correct hidden geometry.

## Frozen execution

`benchmarks/capture_reconstruction_v1.json` fixes the first public input, pretrained source commits and checkpoint hashes, depth-bound rule, normalization, silhouette intersection, seed and training budget. The first input is the already studied NAVI colored box; this is integration development, not a new blind object test. The existing private capture package contains only four full-resolution photos and RGB-only box prompts.

Stages:

1. Validate the exact photo/box schema, dimensions, checksums and file inventory. Reject injected camera fields or reference files.
2. Run pinned SAM 2.1 Tiny in float32 with box prompts and no mask postprocessing. Save full-resolution predicted masks. Its predicted IoU is a model confidence value, not an independently measured mask accuracy.
3. Letterbox full RGB to 512 square, then run pinned VGGT at its standard 518 square. Verify the 5 GB checkpoint by streaming SHA-256 before loading. Release each model before the next GPU stage.
4. Unproject predicted depth with predicted cameras. Use finite foreground depth above its pooled median confidence. Form bounds from per-axis 1st/99th percentiles plus 35% padding. Center and scale both geometry and camera translations consistently.
5. Intersect estimated-camera silhouettes on a 128-cubed grid within those predicted bounds. Fail explicitly if fewer than 20,000 voxels survive. Sample 20,000 points and initialize colors by averaging projected input colors; this simple rule does not resolve occlusion and can mix different surface colors.
6. Optimize fixed-density, constant-color Gaussians for 3,000 steps. Save a checkpoint, 32-byte-per-Gaussian splat, input-camera renders and camera/depth provenance. Input renders are training fits; they cannot serve as unseen-view quality measurements.

The reported status `artifact_produced` means all required artifacts were written and hashed. `quality_status` remains `unverified`. Stage timings include downloads/loading or compilation where performed; peak allocated memory is PyTorch allocation, not total GPU usage. Version 1 did not reset the peak counter before CPU initialization, so that row inherits the camera/depth peak of 7.87 GiB; it is not the CPU stage's own GPU requirement. Exceptions preserve a failed-stage report and fail the job.

## Running and review

The tested CPU modules are in `src/veriview3d/capture_input.py` and `capture_initialization.py`; GPU orchestration is in `capture_reconstruction.py`. Generate the single-file Kaggle entry with:

```powershell
python scripts/build_capture_reconstruction_runner.py
python kaggle/capture_reconstruction/run.py --validate-only path/to/capture.zip
```

The generator embeds readable source sections with normalized-text hashes. Do not edit the generated runner independently. Private kernel: `hasnatkhan010/veriview3d-photo-only-reconstruction`; its dataset privacy was checked with the authenticated API. GPU version 1 completed on a Tesla T4 in 1,333.881 seconds. It produced 20,000 Gaussians from 325,241 hull voxels, using only the four photos and manual boxes during inference. All 16 artifact hashes, predicted bounds, normalized cameras and seeded initialization were validated locally. The saved splat exactly matches checkpoint centers, RGBA and rotations after canonical sorting; scale values differ by at most one float32 ULP between Kaggle Torch 2.10 and local Torch 2.14. The validator allows at most two ULPs for scale exponentiation and retains the original downloaded-byte hash. It does not hide the failed initial byte-identical re-export check.

Before any final evaluation, declare a separate scoring alignment if annotated held-out cameras are needed. That alignment must never change reconstructed parameters or choose a checkpoint. Check all reserved directions, not only the input-facing view. The independently captured three-object phone gate remains open.


## Verified engineering result and remaining quality work

The four training-view renders scored 31.04–31.27 dB PSNR and 0.979–0.992 silhouette IoU. These are **training fits**, not held-out results. A later, separately declared evaluation now scores eight reserved views: 20.57340 dB full-frame PSNR, 12.43879 dB foreground PSNR, 0.89648 SSIM and 0.84331 IoU. It fits a single coordinate alignment only to annotated input camera centers; reconstructed parameters are unchanged. See [PHOTO_ONLY_RESERVED.md](./PHOTO_ONLY_RESERVED.md). Browser checks loaded all four RGB/mask/render selections and the real 640,000-byte splat; rotation testing exposed blurred hardware and warped surfaces. This passes artifact integration, not the reconstruction quality gate.

Open `/experiments/photo-only/` with the local app. Its missing-result state hides preview controls; its completed state explicitly says quality is unverified. The default orbit uses estimated-camera scale, with the normalized object origin centered for navigation. The original MIT renderer stays on disk unchanged; the server adapts its four navigation distances using a bounded numeric URL setting. This changes navigation only.

Evidence is saved in `evidence/navi_third_photo_only_gpu_2026-09-26.json` and `evidence/navi_third_photo_only_validation_2026-09-26.json`. Validation recomputes initialization with the same CPU helpers, so it is a consistency check rather than an independent algorithm audit. Next: improve the surface/appearance backend under controlled comparisons, then test independently captured phone objects. Reserved views have now been scored with the separately disclosed evaluation alignment; they confirm remaining blur and warped surfaces.
