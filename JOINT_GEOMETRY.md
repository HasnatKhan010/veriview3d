# Camera and surface refinement from four or five photos

Small pose errors can put an edge in the wrong place in several photos. If the optimizer immediately moves the surface to accommodate those errors, it can improve the input outlines and distort the object from another angle. On three development captures, adjusting cameras first and limiting subsequent surface motion worked better on average.

The [follow-up camera study](POSE_STABILITY.md) separates frame alignment from relative rotation errors and tests a constrained update with edge-aware color fitting.

## Try it

Start with the [DA3 setup and packed capture](MULTIVIEW_TRIAL.md). The noncommercial checkpoint terms still apply. From the repository root in a prepared CUDA environment, run

```sh
python experiments/reconstruct_da3.py capture.npz before.splat --texture guided
python experiments/reconstruct_da3.py capture.npz camera.splat --texture guided --refinement camera
python experiments/reconstruct_da3.py capture.npz staged.splat --texture guided --refinement staged
```

Keep the same input order, masks and DA3 mode for all three commands. The default remains `--refinement none`. The camera option leaves the 3D positions fixed and refits color using corrected poses. Staged also adjusts the surface. The JSON beside each splat contains the resulting poses, per-camera corrections, input fit and surface motion in normalized object units.

## Reserved-view results

Each setting was evaluated with eight reserved photographs per object. The same 24 photographs were used for all 11 configurations, producing 264 renders on a free Colab Tesla T4. The comparison starts with the three previously selected [guided texture models](TEXTURE_ALIGNMENT.md). Each row shows the earlier guided result followed by the staged fit.

| Object | Foreground PSNR ↑ | Silhouette IoU ↑ | Interior edge F1 ↑ | Aligned input rotation error ↓ |
|---|---:|---:|---:|---:|
| Lock box · 4 photos | 16.22 → 16.91 dB | 0.928 → 0.931 | 0.567 → 0.612 | 1.43° → 1.14° |
| Flower · 5 photos | 12.63 → 12.79 dB | 0.895 → 0.897 | 0.780 → 0.784 | 2.23° → 2.77° |
| Rhino · 4 photos | 11.70 → 11.75 dB | 0.791 → 0.794 | 0.559 → 0.583 | 2.69° → 3.53° |

Across the 24 views, 15 improved in foreground PSNR, 18 in silhouette overlap, 15 in edge F1 and 22 in SSIM. The box shows the clearest gain. Latch streaks, soft lettering and fused feet remain visible. The rhino's interior gradient error rose from 0.04092 to 0.04120. Rotation error worsened on two objects. A better-looking render does not establish more accurate calibration or a metrically accurate scan.

### What contributed most?

| Variant | Mean foreground PSNR ↑ | Mean IoU ↑ | Mean edge F1 ↑ |
|---|---:|---:|---:|
| Guided texture baseline | 13.518 | 0.8710 | 0.6351 |
| Camera only | 13.791 | 0.8710 | 0.6560 |
| Surface only | 13.086 | 0.8693 | 0.6465 |
| Joint from first iteration | 13.370 | 0.8738 | 0.6507 |
| Joint with color agreement | 13.433 | 0.8738 | 0.6591 |
| Staged with color agreement | 13.817 | 0.8739 | 0.6598 |

Camera correction accounts for most of the image improvement. On the flower and rhino, camera-only PSNR was slightly higher than staged PSNR. Starting camera and surface updates together reduced input outline errors on all three objects, yet the mean reserved PSNR fell. That result motivated the staged test.

The staged setting is the `balanced` entry in the final sweep. We chose it after comparing results because it raised the mean PSNR, silhouette overlap and edge F1 for each object relative to guided. The larger `contour` update gave the strongest mean edge score but reduced rhino PSNR. These trials reuse development objects and deliberately explore multiple settings. Independent testing still needs unseen captures.

## Implementation and limits

- The optimizer projects the initial surface into each input mask. It accumulates bilinear point coverage at 256 pixels and penalizes fine and blurred outline residuals plus the distance of outlying points from the mask. This differentiable coverage estimate is only used during optimization. Final evaluation uses the existing Gaussian renderer at 512 pixels.
- Each camera receives a bounded rotation and translation correction. Centering the increments discourages common drift. Intrinsics stay fixed. The optimizer compares smoothed colors across initially visible points with at least two input observations and uses a robust error. Initial visibility is approximate and can become stale.
- The staged preset runs 36 camera-only Adam steps, then 28 joint steps. Positions sample a smooth 14³ displacement grid. The maximum allowed position correction is 0.009 normalized units. Regularization penalizes motion and differences between neighboring grid cells. Disc orientations, widths and opacity stay fixed. The fit cannot create missing parts or separate a fused surface.
- Color is refitted from the input photographs, followed by guided texture alignment. Reserved RGB and masks stay on the scoring computer. Reserved camera matrices stay fixed in the initial world frame. A separate similarity alignment diagnoses camera errors after fitting and never changes the scored images.

[BARF](https://arxiv.org/abs/2104.06405) provides background on jointly fitting scene representations and cameras. This implementation operates on the project's existing Gaussian positions. It uses no additional learned weights.

## Reproduction

1. Restore the [texture trial inputs](TEXTURE_ALIGNMENT.md) and extract `captures.zip` into a fresh working directory on the GPU. Use the repository root for the commands below. Each object retains its original DA3 mode and recovered surface.
2. Run the three trials on the GPU with `python experiments/benchmark_joint.py joint`, `python experiments/benchmark_joint.py bounded` and `python experiments/benchmark_joint.py staged`.
3. Download the three result archives to `results/joint/` on the local computer and extract them there. Keep the local NAVI annotations, splits and references from the earlier study for evaluation.
4. Run `python scripts/score_joint.py joint`, `python scripts/score_joint.py bounded` and `python scripts/score_joint.py staged`. The reports include each configuration, input diagnostics, camera errors and individual reserved scores. PyTorch GPU reductions can vary slightly. Repeating the staged fit on the three frozen captures gave a maximum coordinate RMS difference of 0.000136 normalized units and a maximum mean absolute RGB difference of 0.34 levels out of 255.

[Controls and joint runs](evidence/joint_trial.json) · [Motion limits](evidence/bounded_trial.json) · [Staged results](evidence/staged_trial.json)
