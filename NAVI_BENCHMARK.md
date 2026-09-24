# NAVI rhino real-photo benchmark

The [official NAVI v1.0 dataset](https://github.com/google/navi) includes multiview scenes of a fixed object photographed while the camera moves, with pose and mask annotations. This is a better match to our planned moving-phone capture than the turntable Dog trial. The first pilot is one textured-plastic African black rhino object, `schleich_african_black_rhino/multiview-08-pixel_4xl`. A single object is a feasibility check, not a generalization claim.

## Frozen protocol

- Four input IDs: **6, 13, 14, 22**, selected from the scene's official training split for camera-direction spread.
- Eight untouched reference IDs: **17, 18, 23, 25, 27, 28, 29, 30**, from both official training and validation labels. Our custom four/eight split is **not** an official NAVI leaderboard task. These references are excluded from inference, visual-hull construction, fitting, hyperparameter selection, and retakes.
- Each image uses its binary source mask to define a square crop at 1.5 times the foreground bounding box, resized to 512×512. The intrinsic matrix is updated for crop and resize. This **uses oracle masks**: it isolates pose/appearance feasibility and does not measure automatic segmentation quality.
- The exact split, source archive and processing parameters were committed in [`benchmarks/navi_rhino_v1.json`](benchmarks/navi_rhino_v1.json) before GPU model runs. Ignored local `processed_v1/manifest.json` records per-image SHA-256, crop, camera matrix, and adjusted intrinsic matrix.

## Reproduction

```powershell
python scripts/fetch_navi_pilot.py
python scripts/prepare_navi_rhino.py
python scripts/probe_navi_hull.py --resolution 160
python scripts/package_navi_kaggle.py
```

The fetcher streams only the first requested NAVI scene from the official archive; it does not download all ~16 GB. Generated photos and manifests stay under ignored `data/`. The private Kaggle dataset `hasnatkhan010/veriview3d-navi-rhino-v1` contains the twelve 512-pixel crops and camera metadata; do not make it public without confirming the dataset's redistribution terms.

Three GPU jobs use this frozen data:

1. [`kaggle/navi_rhino_vggt/run.py`](kaggle/navi_rhino_vggt/run.py) compares VGGT input photos with original versus white-composited background. It reports predicted camera centers after an **in-sample similarity fit to all four annotated input centers** and exports filtered points. The masks are oracle. This does not measure held-out pose or usable mesh quality.
2. [`kaggle/navi_rhino_gsplat/run.py`](kaggle/navi_rhino_gsplat/run.py) trains 20,000 Gaussians from a four-mask visual hull for 500 and 3,000 steps, with **annotated input and held-out cameras**. This is an appearance/geometry ceiling under oracle inputs, not the four-photo product pipeline.
3. [`kaggle/navi_rhino_estimated_gsplat/run.py`](kaggle/navi_rhino_estimated_gsplat/run.py) uses the **original-background VGGT estimates** for all four relative input poses and intrinsics. Its visual-hull bounds come from the 1st–99th percentile VGGT foreground point coordinates, expanded by 35%; the same four oracle input masks carve this hull. A similarity fit to the **four annotated input camera centers** fixes only the global coordinate gauge/scale for consistent optimizer units and held-out rendering. It keeps 20,000 Gaussians, 512-pixel targets, the same optimizer/loss and the preselected 500/3,000 steps. Because camera errors change the carved hull, the comparison with job 2 measures the **combined camera and initialization effect**, not a pure pose-only intervention. Annotated held-out cameras are used to render for scoring, never to train.

The held-out RGB and masks are excluded from fitting in every job.

[`scripts/evaluate_navi_points.py`](scripts/evaluate_navi_points.py) renders both VGGT point variants from all eight reserved annotated cameras at the same fixed three-pixel radius as the earlier Lego point baseline, then calls the common evaluator. Its similarity alignment fits all four annotated input camera centers, so these are **oracle-aligned** held-out image scores.

[`scripts/evaluate_navi_hull.py`](scripts/evaluate_navi_hull.py) builds a 128³ visual hull from the same four source masks. It compares annotated input cameras against each VGGT camera variant, with a frozen 5×5 projected-voxel dilation and all eight annotated held-out cameras. A separate **annotated-intrinsics substitution** leaves VGGT poses unchanged. Pose and intrinsics are coupled in the model: that substitution diagnoses compatibility, not the independent quality of either estimate. All branches use oracle input masks and four-center alignment, so these IoUs are not end-to-end capture scores.

For each held-out PNG, compare a predicted transparent render to the matching cropped reference on white: full-frame PSNR, reference-foreground PSNR, SSIM, and alpha silhouette IoU. Use `python scripts/evaluate_renderings.py REFERENCE_DIR PREDICTION_DIR --premultiplied-rgb --output REPORT.json` for gsplat PNGs, whose RGB is already alpha-weighted; omit that flag for ordinary straight-alpha images. Visually inspect multiple held-out angles: a good silhouette score can conceal blur, floaters or hallucinated surfaces. Record all failures and the exact stage at which they occurred in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

After downloading the Gaussian Kaggle outputs under ignored `results/navi_rhino/gsplat_kaggle/`, run [`scripts/evaluate_navi_gsplat.py`](scripts/evaluate_navi_gsplat.py) to score **both** frozen checkpoints against the same eight reference crops and write `evaluation.json`.
For the estimated-camera outputs, pass `--output-dir results/navi_rhino/estimated_gsplat_kaggle` to the same evaluator. Its VGGT camera report and point PLY are stored in a separate **private** Kaggle dataset prepared by `python scripts/package_navi_estimated_kaggle.py`; the local preflight `python scripts/probe_navi_estimated_hull.py --resolution 160` checks that the similarity transform preserves all source projections and records the mask-hull size before training.
The preflight also scores that exact hull against eight reserved silhouettes with the same fixed 5×5 projection used by the camera diagnostic; this is an initialization check, not an appearance score.

## Completed estimated-camera Gaussian trial

Private Kaggle `hasnatkhan010/veriview3d-navi-rhino-vggt-camera-gsplat` version 1 stopped before training because the runner expected 4×4 VGGT camera matrices, while VGGT exported valid 3×4 matrices. Version 2 corrected the shape check and completed on a T4. The failed setup attempt is retained in the experiment log.

| Input-camera pipeline | Steps | Full-frame PSNR | Foreground PSNR | SSIM | Silhouette IoU |
|---|---:|---:|---:|---:|---:|
| Annotated cameras and hull | 500 | 19.345 dB | 17.845 dB | 0.889 | 0.867 |
| VGGT cameras and hull | 500 | 13.894 dB | 10.473 dB | 0.835 | 0.615 |
| Annotated cameras and hull | 3,000 | **19.376 dB** | **17.963 dB** | **0.889** | **0.878** |
| VGGT cameras and hull | 3,000 | 13.827 dB | 10.298 dB | 0.828 | 0.616 |

At 3,000 steps the estimated-camera pipeline trails by **5.549 dB** full-frame PSNR and **0.262** silhouette IoU. Its last training-view loss fell from 0.018044 at step 500 to 0.009535 at step 3,000 while held-out PSNR fell by 0.067 dB and SSIM by 0.006. More fitting did not solve cross-view consistency on this object. Held-out frame 29 shows a recognizable rhino but duplicated lower head/leg regions, displaced silhouette and blur. The camera estimates also determine the starting hull, so this does not isolate pose error. Annotated input masks and four input camera centers still assist the pipeline; it is not an end-to-end casual-phone result. Both reports and renders are ignored locally under `results/navi_rhino/gsplat_kaggle/` and `results/navi_rhino/estimated_gsplat_kaggle/`.

**Metric correction, 24 September 2026:** The original evaluator treated gsplat's alpha-weighted RGB output as straight-alpha PNG data and multiplied edge RGB by alpha a second time. The table above is the reproducible re-score with `scripts/evaluate_navi_gsplat.py`, which composites gsplat output as `RGB + (1 − alpha)`. Earlier recorded 3,000-step full-frame PSNRs were 19.182 and 13.804 dB; silhouette IoU is unchanged. This correction changes numerical scores, not the camera-failure conclusion.

## What remains to establish

The four-camera alignment uses answers unavailable for ordinary phone photos. The Gaussian run uses known cameras and masks. A final claim needs an end-to-end reconstruction with estimated/calibrated cameras, independent held-out views, more than one object category, real team-captured phone photos, and a geometry comparison if a registered scan is available. Missing back surfaces cannot be validated from four photos alone.
