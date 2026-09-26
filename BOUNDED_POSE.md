# Bounded pose trial

The private Kaggle run `hasnatkhan010/veriview3d-bounded-pose-trial-v1` completed. The frozen protocol compares fixed predicted cameras with bounded adjustments to three cameras; the first camera and every intrinsic matrix remain fixed. Four input photos train both branches; eight reserved photos only evaluate saved renders. The evaluator verified checkpoint and camera hashes, proper rotations, the declared bounds and finite nonzero CUDA pose gradients.

| Mean over eight reserved views | Fixed pose | Bounded pose | Change |
| --- | ---: | ---: | ---: |
| PSNR dB | 20.54995 | 20.76885 | +0.21890 |
| Foreground PSNR dB | 12.41440 | 12.65170 | +0.23730 |
| SSIM | 0.89556 | 0.89798 | +0.00242 |
| Silhouette IoU | 0.84070 | 0.84557 | +0.00487 |

An independent saved-pixel audit passed 32 render pairs and 16 checkpoint means. Improvements occurred in 6/8, 7/8, 8/8 and 5/8 final views respectively. Inspecting the complete eight-view comparison still shows warped faces, blurred hardware and incorrect handle shape. This is a small numerical improvement on one object and one seed, not a solved quality problem or proof of generalization. Production settings remain unchanged.

The three JSON records in `evidence/bounded_pose_*_v1_2026-09-26.json` preserve the GPU report, evaluation and independent audit. Local renders and full comparison are under `results/navi_third/bounded_pose_evaluation_v1` in the source workspace. The pull request remains draft pending its final review; no additional pose search is planned while the connected application and mask correction are incomplete.
