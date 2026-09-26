# Oracle intrinsics appearance diagnostic

This exploratory follow-up tests whether estimated input intrinsic matrices contribute to the NAVI colored box's appearance error. It uses the already studied development split, not an independent generalization benchmark.

All three arms use the same four RGB photos, frozen SAM2 masks, byte-identical 20,000-point annotated-camera volume initialization, seed 42, gsplat 1.3.0, optimizer and 3,000-step primary checkpoint. Eight reserved annotated cameras are used only for rendering; reserved RGB photos and masks are absent from the GPU package.

- `annotated_shared_init`: annotated poses and intrinsics, repeated control.
- `estimated_shared_init`: frozen oracle-aligned VGGT poses and estimated intrinsics, repeated camera baseline.
- `estimated_oracle_intrinsics`: the same estimated poses with annotated input intrinsic matrices.

The primary comparison is the third arm minus the second. Only the intrinsic matrices change. The secondary comparison against the first arm measures the remaining estimated-pose effect under known intrinsics. Oracle input-center alignment, hull initialization and intrinsic matrices are explicit assistance; this is not a photo-only product improvement.

Protocol `benchmarks/navi_third_intrinsics_v1.json` was committed as `fcba434` before GPU submission. Source package and every input were checked against their frozen SHA256 hashes. The new private dataset status was verified through the authenticated Kaggle API. Version 1 has been submitted; results are pending. No quality improvement is claimed.

After GPU completion, download all artifacts into `results/navi_third/intrinsics_gpu_v1` in the private workspace. Run:

```powershell
python scripts/evaluate_navi_third_intrinsics.py --source-workspace 'D:\final year project'
python scripts/audit_navi_third_intrinsics.py --source-workspace 'D:\final year project'
```

Evaluation checks completion, split, protocol, checkpoint and render hashes before scoring all eight views at both fixed checkpoints. The separate PIL/NumPy rescore verifies PSNR and silhouette IoU; SSIM arithmetic is checked, not independently reimplemented. Inspect the entire contact sheet before interpreting aggregate scores. GPU artifact production, training fit, and an oracle diagnostic cannot pass the independent real-phone quality gate.

## Measured input intrinsic difference

At the 512-square training resolution, annotated horizontal focal length is 341.33334 pixels in every input. Estimated horizontal focal lengths are 383.81428, 382.10476, 373.62216 and 373.60322 pixels, respectively: 9.45–12.45% higher. Both principal-point coordinates match exactly. The oracle arm replaces the full intrinsic matrices, including vertical focal lengths; it is not a focal multiplier fitted to held-out results. These input differences motivate the diagnostic but do not establish that correcting them improves appearance.
