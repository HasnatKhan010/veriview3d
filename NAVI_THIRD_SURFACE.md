# Third-object initialization ablation

This is a controlled exploratory follow-up after inspecting the third NAVI box's blurred and distorted Gaussian previews. It tests initialization under identical annotated cameras; it is not a photo-only pipeline or a blind generalization result.

The frozen full hull contains 180,344 voxels, of which 22,204 are on its six-neighbor boundary. Three branches retain the same four input photos, frozen SAM2 masks, 20,000 Gaussians, seed, optimizer, loss, cameras and 3,000-step primary checkpoint:

- `volume_average`: repeat the original volume initialization byte for byte.
- `surface_average`: sample 20,000 boundary voxels without replacement, with the original projected-color averaging.
- `surface_visible`: identical sampled surface positions, average only projections within two voxel diagonals of each pixel's frontmost full-hull depth.

The visibility rule is approximate voxel depth testing. It cannot recover unobserved texture. 4,449 of 20,000 surface points have no qualifying front input and retain the all-input color average; this fallback is recorded, not claimed as observed detail. All eight reserved views and both fixed checkpoints are retained. No reserved RGB photos or masks enter the GPU package; annotated reserved cameras are used only to render.

`benchmarks/navi_third_surface_v1.json` was committed before package construction and training. Package checksums and fallback counts are in `benchmarks/navi_third_surface_package_v1.json`. Tests cover boundary holes and opposing-camera color occlusion. The private dataset status was verified through the authenticated API. Private GPU kernel version 1 has been submitted; no improvement result is available yet.

After downloading outputs, run `python scripts/evaluate_navi_third_surface.py --source-workspace path/to/private/workspace`. It checks protocol, checkpoints, all 48 saved render hashes, paired IDs and local source annotations before scoring and creating an all-view comparison. Inspect every unseen direction, report all failures, and independently audit saved-image PSNR/IoU before a performance claim. A successful improvement here still cannot pass the separate three-object real-phone gate.

## Pre-result metadata correction

Review while version 1 was still running found inherited camera-study descriptions in the parent protocol. The committed addendum deprecates those descriptive fields and fixes the contrasts: surface-average minus volume-average is primary; surface-visible minus surface-average is the color-only comparison. Actual cameras, inputs, initialization files, optimizer and checkpoints are unchanged. The original hash is retained for GPU provenance. No output score was inspected before this correction.
