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

The reported status `artifact_produced` means all required artifacts were written and hashed. `quality_status` remains `unverified`. Stage timings include downloads/loading or compilation where performed; peak allocated memory is PyTorch allocation, not total GPU usage. Exceptions preserve a failed-stage report and fail the job.

## Running and review

The tested CPU modules are in `src/veriview3d/capture_input.py` and `capture_initialization.py`; GPU orchestration is in `capture_reconstruction.py`. Generate the single-file Kaggle entry with:

```powershell
python scripts/build_capture_reconstruction_runner.py
python kaggle/capture_reconstruction/run.py --validate-only path/to/capture.zip
```

The generator embeds readable source sections with normalized-text hashes. Do not edit the generated runner independently. Private kernel: `hasnatkhan010/veriview3d-photo-only-reconstruction`; its dataset privacy was checked with the authenticated API. GPU version 1 has been submitted; completion and quality must be checked from downloaded outputs before merging a success claim.

Before any final evaluation, declare a separate scoring alignment if annotated held-out cameras are needed. That alignment must never change reconstructed parameters or choose a checkpoint. Check all reserved directions, not only the input-facing view. The independently captured three-object phone gate remains open.
