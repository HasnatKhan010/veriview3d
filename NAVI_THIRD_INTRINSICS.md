# Oracle intrinsics appearance diagnostic

This exploratory follow-up tests whether estimated input intrinsic matrices contribute to the NAVI colored box's appearance error. It uses the already studied development split, not an independent generalization benchmark.

All three arms use the same four RGB photos, frozen SAM2 masks, byte-identical 20,000-point annotated-camera volume initialization, seed 42, gsplat 1.3.0, optimizer and 3,000-step primary checkpoint. Eight reserved annotated cameras are used only for rendering; reserved RGB photos and masks are absent from the GPU package.

- `annotated_shared_init`: annotated poses and intrinsics, repeated control.
- `estimated_shared_init`: frozen oracle-aligned VGGT poses and estimated intrinsics, repeated camera baseline.
- `estimated_oracle_intrinsics`: the same estimated poses with annotated input intrinsic matrices.

The primary comparison is the third arm minus the second. Only the intrinsic matrices change. The secondary comparison against the first arm measures the remaining estimated-pose effect under known intrinsics. Oracle input-center alignment, hull initialization and intrinsic matrices are explicit assistance; this is not a photo-only product improvement.

Protocol `benchmarks/navi_third_intrinsics_v1.json` was committed as `fcba434` before GPU submission. Source package and every input were checked against their frozen SHA256 hashes. The new private dataset status was verified through the authenticated Kaggle API. Private GPU version 1 completed on a Tesla T4 in 1,263.60 seconds. All three checkpoint hashes and all 48 render hashes passed verification. The result is a partial oracle recovery, not a validated product improvement.

After GPU completion, download all artifacts into `results/navi_third/intrinsics_gpu_v1` in the private workspace. Run:

```powershell
python scripts/evaluate_navi_third_intrinsics.py --source-workspace 'D:\final year project'
python scripts/audit_navi_third_intrinsics.py --source-workspace 'D:\final year project'
```

Evaluation checks completion, split, protocol, checkpoint and render hashes before scoring all eight views at both fixed checkpoints. The separate PIL/NumPy rescore verifies PSNR and silhouette IoU; SSIM arithmetic is checked, not independently reimplemented. Inspect the entire contact sheet before interpreting aggregate scores. GPU artifact production, training fit, and an oracle diagnostic cannot pass the independent real-phone quality gate.

## Measured input intrinsic difference

At the 512-square training resolution, annotated horizontal focal length is 341.33334 pixels in every input. Estimated horizontal focal lengths are 383.81428, 382.10476, 373.62216 and 373.60322 pixels, respectively: 9.45–12.45% higher. Both principal-point coordinates match exactly. The oracle arm replaces the full intrinsic matrices, including vertical focal lengths; it is not a focal multiplier fitted to held-out results. These input differences motivate the diagnostic but do not establish that correcting them improves appearance.

## Verified primary results

| Cameras | Full-frame PSNR (dB) | Foreground PSNR (dB) | SSIM | Silhouette IoU |
| --- | ---: | ---: | ---: | ---: |
| Annotated | 21.33980 | 16.30499 | 0.90029 | 0.90424 |
| Estimated | 20.20661 | 12.24549 | 0.88771 | 0.84421 |
| Estimated poses, annotated intrinsics | 20.70042 | 14.81898 | 0.88310 | 0.88781 |

Replacing intrinsic matrices gained 0.49381 dB full-frame PSNR and 2.57349 dB foreground PSNR over estimated cameras. Foreground PSNR and silhouette IoU improved in all eight views; full-frame PSNR improved in four of eight. SSIM fell by 0.00461 and improved in only one of eight. This is a mixed metric result, not uniform visual improvement.

The oracle-intrinsics arm still trails the annotated control by 0.63938 dB full-frame PSNR, 1.48601 dB foreground PSNR, 0.01719 SSIM and 0.01643 IoU. The all-eight-view sheet retains warped faces, smeared latches, spiky borders and blurred handles in every arm. Camera correction alone does not solve the appearance backend.

The original annotated repeat was 21.33685 dB; this repeat is 21.33980. The original estimated/shared repeat was 20.19366; this repeat is 20.20661. These are single seeded CUDA repeats, not confidence intervals or a general variance estimate.

The independent PIL/NumPy audit passed 48 saved-image pairs and 24 mean checks, including every paired contrast and improvement count; SSIM arithmetic only. Actual browser checks loaded all 48 branch/checkpoint/view combinations at 512 by 512 pixels, and the primary corrected-camera image was visually inspected. Pending-result states hide comparison controls. Node syntax, compile, whitespace, local tests and both CI Python versions passed. The separately combined two-PR integration passed 65 tests.

Committed reports are `evidence/navi_third_intrinsics_*_2026-09-26.json`. Open `/experiments/navi-intrinsics/`. Independent phone intrinsic calibration is now a justified follow-up diagnostic, but requires measurement before any improvement claim. The current photo-only pipeline and independent phone quality gate remain unchanged.
