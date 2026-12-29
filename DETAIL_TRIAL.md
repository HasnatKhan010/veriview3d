# Why are four and five views still soft?

We tested 13 configurations on a free Colab Tesla T4 with the same four box inputs, five paperweight inputs and eight reserved photographs per object as the [bundle trial](BUNDLE_TRIAL.md). These are development captures from one phone. We selected the compact setting after looking at these results. Further objects are needed for an independent test.

## What we can identify

- **Gaps in observation.** Only the first and fourth box photos formed a reliable match pair. The other two poses stayed fixed. After fitting, 65.4% of the original box splats and 53.3% of the paperweight splats exceeded the renderer’s color support threshold. Remaining points start with the nearest supported color. This can spread colors across unseen parts of a latch or petal. Support is a point count, not visible surface area.
- **Uncertain depth boundaries.** The pipeline carves away free space with a safety margin. Reducing it from 0.025 to 0.004 scene units cut into the box lid near the handle. Foreground PSNR fell from 15.93 to 14.34 dB. Lowering the margin only near apparently reliable depth samples recovered part of the loss. Results on the rounded paperweight were less sensitive. A single tighter threshold is unsafe across these objects.
- **Camera agreement is incomplete evidence.** The outline experiment projected measured points into the other masks and adjusted poses with a bounded robust loss. Held-back input point violations decreased, but reserved-image PSNR fell for both objects. Many poses can satisfy a silhouette. We kept the original bundle poses.
- **Contrast and correctness diverge.** We tested a smaller grid, a denser grid, less diffusion and tangent-aware local contrast. The smaller grid suppressed errors and softened edges. Boosting contrast strengthened both real edges and misplaced texture. The box latch still stretches and fine writing on the paperweight is unreliable. These tests do not isolate camera calibration, depth and mask errors completely.

The experiments draw on [depth regularization for few-shot Gaussian splatting](https://arxiv.org/abs/2311.13398) and [high-confidence depth propagation with normal priors](https://arxiv.org/abs/2607.03765). The code uses its own depth carving, outline loss and local filters. It does not reproduce either complete training method.

## Results

Mean foreground PSNR and silhouette IoU favor larger values. Gradient MAE compares RGB finite differences inside the eroded reference mask and favors smaller values. Contrast is the mean ratio of predicted to reference interior gradient magnitude. A ratio near one can include noise and says nothing about edge placement.

| Capture | Variant | Points | PSNR (dB) | IoU | Gradient MAE | Contrast |
|---|---|---:|---:|---:|---:|---:|
| Box | Previous | 136,132 | 15.934 | .91190 | .02789 | .729 |
| Box | Compact | 81,373 | 16.019 | .91163 | .02713 | .675 |
| Box | Compact + strong contrast | 81,373 | 15.563 | .91163 | .03079 | .919 |
| Paperweight | Previous | 84,888 | 12.258 | .85495 | .06794 | .454 |
| Paperweight | Compact | 52,368 | 12.335 | .85471 | .06674 | .416 |
| Paperweight | Compact + strong contrast | 52,368 | 11.762 | .85471 | .07419 | .634 |

Compact improved foreground PSNR and reduced gradient MAE on all 16 views. Its lower contrast and slightly lower mean silhouette overlap are reasons to keep both versions. The [single-capture runner](experiments/refine_matched.py) writes **compact.splat** alongside **optimized.splat**. Neither changes the default app. For a box, take an oblique bridge view where the lid and latch are both visible. For lettering, keep the marked face visible in two neighboring shots with the same lens and focus.

## Reproduce

Use the [bundle benchmark setup](BUNDLE_TRIAL.md#repeat-the-benchmark) to prepare the two input packages, depths, bundle solution, reference images and frozen evaluation cameras. In a clean GPU working directory place `box.npz`, `flower.npz`, `depths.npz`, `bundle.npz` and both `*_views.json` files. Copy the modules from `experiments/` and run `python detail_trial.py`. The camera JSON is used for rendering only. Individual runs can also reuse an already fitted compact model for the four color-only tests.

Extract `detail_trial.zip` to `results/detail_trial/` locally and run `python scripts/score_detail_trial.py`. The references and diagnosis file stay under `results/focal_trial/`. See the [full measurements](evidence/detail_trial.json). The original T4 runs were split into batches and combined before scoring. Small numerical differences can occur on rerun.

The compact output is labeled `coarse` in the report. Grid sizes are 176 for compact, 224 for the control and 320 for dense. Compare dense with adaptive, since both use spatially varying margins. The four contrast modes use the compact geometry. The gentle mode instead reduces color diffusion on the control grid.
