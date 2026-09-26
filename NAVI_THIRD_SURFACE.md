# Third-object initialization ablation

This is a controlled exploratory follow-up after inspecting the third NAVI box's blurred and distorted Gaussian previews. It tests initialization under identical annotated cameras; it is not a photo-only pipeline or a blind generalization result.

The frozen full hull contains 180,344 voxels, of which 22,204 are on its six-neighbor boundary. Three branches retain the same four input photos, frozen SAM2 masks, 20,000 Gaussians, seed, optimizer, loss, cameras and 3,000-step primary checkpoint:

- `volume_average`: repeat the original volume initialization byte for byte.
- `surface_average`: sample 20,000 boundary voxels without replacement, with the original projected-color averaging.
- `surface_visible`: identical sampled surface positions, average only projections within two voxel diagonals of each pixel's frontmost full-hull depth.

The visibility rule is approximate voxel depth testing. It cannot recover unobserved texture. 4,449 of 20,000 surface points have no qualifying front input and retain the all-input color average; this fallback is recorded, not claimed as observed detail. All eight reserved views and both fixed checkpoints are retained. No reserved RGB photos or masks enter the GPU package; annotated reserved cameras are used only to render.

`benchmarks/navi_third_surface_v1.json` was committed before package construction and training. Package checksums and fallback counts are in `benchmarks/navi_third_surface_package_v1.json`. Tests cover boundary holes and opposing-camera color occlusion. The private dataset status was verified through the authenticated API. Private GPU kernel version 1 completed in 1,272.31 seconds. All three branches completed; checkpoint and all 48 render hashes were verified.

After downloading outputs, run `python scripts/evaluate_navi_third_surface.py --source-workspace path/to/private/workspace`. It checks protocol, checkpoints, all 48 saved render hashes, paired IDs and local source annotations before scoring and creating an all-view comparison. Inspect every unseen direction, report all failures, and independently audit saved-image PSNR/IoU before a performance claim. A successful improvement here still cannot pass the separate three-object real-phone gate.

## Pre-result metadata correction

Review while version 1 was still running found inherited camera-study descriptions in the parent protocol. The committed addendum deprecates those descriptive fields and fixes the contrasts: surface-average minus volume-average is primary; surface-visible minus surface-average is the color-only comparison. Actual cameras, inputs, initialization files, optimizer and checkpoints are unchanged. The original hash is retained for GPU provenance. No output score was inspected before this correction.


## Primary result: candidates rejected

| Initialization | Full-frame PSNR (dB) | Foreground PSNR (dB) | SSIM | Silhouette IoU |
| --- | ---: | ---: | ---: | ---: |
| Volume, average colors | 21.32614 | 16.39090 | 0.89975 | 0.90322 |
| Surface, average colors | 20.83817 | 16.14003 | 0.89781 | 0.89455 |
| Surface, front-visible colors | 20.67948 | 15.96965 | 0.89687 | 0.89408 |

Boundary sampling lost 0.48797 dB mean full-frame and 0.25087 dB foreground PSNR versus volume sampling; silhouette IoU declined in all eight views. The front-visible color rule then lost another 0.15869 dB full-frame and 0.17038 dB foreground PSNR versus surface averaging, improving full-frame PSNR in zero of eight views. Its combined loss versus volume is 0.64666 dB. These candidates do not replace the baseline under this frozen objective.

The volume repeat differs from the preceding 21.33685 dB run by −0.01071 dB, despite an identical initialization file and settings. A seeded CUDA run is not guaranteed bit-identical. This single repeat is not a confidence interval or a general noise estimate.

Independent PIL/NumPy PSNR, foreground PSNR and IoU rescores passed all 48 saved renders, with 24 mean checks and corrected paired contrasts; SSIM arithmetic only. The all-eight-view contact sheet was inspected: every branch retains warped faces, blurred hardware and spiky/overlapping edges. Browser inspection loaded all 48 selections at their actual 512-square dimensions. The surface-visible 640,000-byte asset loaded and rotated in WebGL; the input-facing view looks cleaner than unseen directions. No human ratings or gate pass are invented.

Committed GPU, evaluation and audit reports are `evidence/navi_third_surface_*_2026-09-26.json`. Open `/experiments/navi-surface/` for every reserved view and checkpoint. The original volume initialization remains the engineering baseline. The failure does not rule out other surface methods, pose/intrinsic improvements, or different optimization budgets; it rejects these precise candidates on this studied object.
