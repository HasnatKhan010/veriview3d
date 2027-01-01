# Preserving legs and sharpening small lettering

For an upright object with visible gaps between several feet, start with the first export. Use the second to bring out dark marks on a lighter surface.

```sh
python experiments/reconstruct_da3.py capture.npz legs.splat --refinement split --protect-legs --texture strokes
python experiments/reconstruct_da3.py capture.npz lettering.splat --refinement split --protect-legs --texture ridge
```

Both commands use the [DA3 research workflow](MULTIVIEW_TRIAL.md), a CUDA runtime, four or five photos and aligned foreground masks. Add `--mode rays` if using the ray capture without an original-resolution array. These options leave the local app, notebook and command defaults unchanged. Choose either `--thin-parts` or `--protect-legs`.

**Capture advice.** Include two low oblique views that show daylight between the legs. Confirm the mask retains those gaps. For writing, include one sharply focused view nearly perpendicular to the lettering. If a stroke appears in only one picture, its placement on the 3D surface remains uncertain.

## Where the distortion came from

Only one rhino input clearly separates all four feet. Its leg contours also disagree with the starting surface. Forcing that disagreement into the 3D positions pulled feet together or stretched them. In the final fit this view needed a local image shift of roughly 7 pixels. Each other view needed less than 3 pixels. This points to a local registration problem. It does not identify how much came from the camera, mask or initial depth.

The [solver](experiments/branch_fit.py) allows a small translation per image near thin features while optimizing the smooth 3D displacement field. It penalizes strain, blocked input gaps and loss of previously covered foreground. It only attempts this fit when at least one silhouette shows three or more distinct lower supports. All samples keep their scale, orientation and opacity.

**The export has to pass a second check.** The [coverage check](experiments/coverage_fit.py) discards those temporary shifts and renders the actual Gaussians in the original input cameras. It rolls the positions back unless all three conditions hold.

- Every input retains at least as many true foreground pixels.
- Total missing plus extra foreground decreases.
- Total blocked gap pixels decreases.

Check `geometry_fit.protected_legs` in the sidecar JSON. Each row in `before` and `proposed` counts missing, extra and blocked pixels for one input. These are counts. An individual pixel can still be lost or a specific gap can worsen. On the rhino, the second input went from 31 blocked pixels to 51 even as the total fell from 669 to 446.

**Lettering.** A color average softens narrow dark strokes when views disagree by a few pixels. The [ridge pass](experiments/stroke_fit.py) uses local brightness differences in the input photos to concentrate the existing bounded detail correction on dark marks. It preserves the visibility checks and ±0.18 correction limit. It cannot determine the spelling or recover text hidden from every camera. Stronger contrast can also accentuate a misplaced stroke.

## Final comparison

A free Colab Tesla T4 rendered the previous [PR #51 preset](THIN_DETAIL.md) again beside both new options. All three started from the same split-camera surface. Repeated GPU fits can vary slightly. We used the same eight reserved views of each of three NAVI objects for development and comparison.

| Measurement | PR #51 | Protected + strokes | Protected + ridge |
|---|---:|---:|---:|
| Blocked pixels in 2,903 gap pixels ↓ | 1,374 | 1,092 | 1,093 |
| Missing leg foreground ↓ | 3,441 | 2,630 | 2,651 |
| Extra leg foreground ↓ | 3,579 | 3,079 | 3,068 |
| Leg silhouette IoU ↑ | 0.7319 | 0.7745 | 0.7741 |
| Lettering edge F1 ↑ | 0.8114 | 0.8114 | 0.8310 |
| Lettering high-frequency contrast (target 1) | 0.748 | 0.748 | 0.787 |
| Lettering high-pass error ↓ | 19.08 | 19.08 | 19.47 |
| Full-view foreground PSNR, dB ↑ | 13.845 | 13.971 | 13.873 |
| Full-view silhouette IoU ↑ | 0.87494 | 0.87902 | 0.87890 |
| Full-view edge F1 ↑ | 0.7054 | 0.7064 | 0.7102 |
| Full-view gradient error ↓ | 0.04769 | 0.04740 | 0.04800 |
| Full-view SSIM ↑ | 0.92801 | 0.92827 | 0.92789 |

In the [fixed crops](evidence/finish_crops.json), all six leg views improved on all three pixel counts. Some feet still join from the rear. All four lettering views improved in edge F1 and worsened in high-pass pixel error. Use strokes for better pixel fidelity or ridge for stronger outlines. The [24-view report](evidence/finish_trial.json) includes the camera diagnostics, point counts and acceptance decisions. The box and flower skipped shape changes. References were used to evaluate and select settings, so these are development results and cannot establish accuracy on new objects.

Separate full reconstructions from the original captures exported 120,340 samples for the four-photo rhino and 158,283 for the five-photo flower. The rhino passed the coverage check. The flower correctly skipped the leg fit.

## Research and reproduction

The transport experiment draws on the use of spatial matching in [Differentiable Rendering using RGBXY Derivatives and Optimal Transport](https://cg.cs.tsinghua.edu.cn/people/~kun/2022DROT/paper_DROT.pdf). [Sparse2DGS](https://arxiv.org/abs/2504.20378) motivates testing geometric constraints separately from appearance in sparse reconstruction. The code uses the existing DA3 surface and independent silhouette and brightness fits. The strongest single-view transport and estimated contact-plane changes introduced new errors and remain benchmark controls.

Follow the [frozen input preparation and scoring steps](THIN_DETAIL.md#reproduce-the-comparison). Run `python experiments/benchmark_thin.py finish` on the GPU. Extract `finish.zip` into `results/joint` locally and run both commands below.

```sh
python scripts/score_thin_parts.py finish
python scripts/score_joint.py finish
```

Repeat with these trial names to reproduce 28 configurations across 672 renders, including controls. The matching `_crops.json` files use identical rectangles.

| Trial | What it tests |
|---|---|
| [transport](evidence/transport_trial.json) | Can a separated silhouette guide sample movement across depth layers? |
| [protected](evidence/protected_trial.json) | Does a penalty on lost coverage suffice? |
| [recovery](evidence/recovery_trial.json) | What happens when the fit prioritizes clearing gaps? |
| [focused](evidence/focused_trial.json) | How do dark-stroke weights and motion limits affect detail? |
| [guarded](evidence/guarded_trial.json) | Can local image shifts absorb misregistration while limiting surface strain? |
| [plane](evidence/plane_trial.json) | Does spreading supports along an estimated contact plane help? |
| [finish](evidence/finish_trial.json) | Does the exported shape pass the original-camera coverage check? |

Public files contain measurements. See [third-party terms](THIRD_PARTY.md) for the research data and model.
