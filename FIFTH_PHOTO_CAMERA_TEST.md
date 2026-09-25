# Does a fifth photo help the estimated-camera hull?

The fixed-five image IDs in `benchmarks/synthetic_fifth_camera_v1.json` come from the earlier viewpoint-policy study. The three scenes—drums, ficus and ship—were chosen for this follow-up **after** their four-photo camera and Gaussian failures were seen. This is a hypothesis-driven engineering test, not an untouched generalization set.

Run the same pinned VGGT source/checkpoint on exactly five source RGB images per scene. The private input dataset will carry only those 15 images and a manifest, with no reserved image mounted. Fit Sim(3) using **only the first four annotated input centers**, exactly the same gauge information as the prior four-photo run. Report in-sample RMS/forward error for those first four and the fifth pose's residual after the fit. The latter is an input-camera diagnostic, not a reserved-view result.

Carve the same 96³ hull over [-1.5, 1.5] on each axis from the five 400-pixel alpha masks and VGGT poses/intrinsics. Score all eight fixed 800-pixel reserved silhouettes with the same seven-pixel projected-voxel dilation. The primary comparison is five-photo estimated-camera IoU minus the already recorded four-photo estimated-camera IoU, per scene. Reproduce the previous known-camera four/five hull results as a control: drums **0.71268→0.74332**, ficus **0.63321→0.66653**, ship **0.94725→0.95811**. The control separates the extra mask's geometric information from the camera-estimation problem; both effects still interact in the estimated branch.

Report every scene and all reserved views even if the fifth photo worsens the outcome. Do not infer a universal capture rule from these three reused synthetic scenes. The experiment still uses oracle input masks, four annotated input centers for gauge, and annotated reserved cameras for scoring. It does not measure appearance blur, recovered back surfaces, an editable mesh or a real phone workflow.

## Completed paired result

The input dataset `hasnatkhan010/veriview3d-synthetic-fifth-camera-v1` was verified **private** and listed only 15 source PNGs and a manifest, with no reserved view. Kaggle kernel `hasnatkhan010/veriview3d-fifth-photo-camera-test` version 1 completed on a Tesla T4 in **72.36 s** total script time; per-scene inference took **3.85/2.21/2.22 s** and peak PyTorch allocated VRAM was about **8.24 GB**. The output contains all five predicted poses/intrinsics for each scene. The local evaluator reproduced the previously recorded fixed-five known-camera hull IoUs exactly before scoring the estimated cameras.

| Scene | Known-camera IoU, four → five | Estimated-camera IoU, four → five | Estimated change | Estimated reserved views improved |
|---|---:|---:|---:|---:|
| Drums | 0.71268 → 0.74332 | 0.70157 → 0.73418 | +0.03261 | 8/8 |
| Ficus | 0.63321 → 0.66653 | 0.43014 → 0.45360 | +0.02346 | 4/8 |
| Ship | 0.94725 → 0.95811 | 0.93687 → 0.93021 | −0.00666 | 1/8 |

The scene-balanced mean known-camera gain was **+0.02494** IoU; the estimated-camera gain was **+0.01647**. Known cameras improved **23/24** paired reserved views, while estimated cameras improved **13/24**. Ficus remained **0.21293** IoU below its five-photo known-camera hull, so the fifth photo did not repair its main camera failure. Ship worsened even though first-four-center RMS improved from **0.00805 to 0.00430** and mean forward error from **0.592° to 0.410°**. These are in-sample pose fits and do not predict silhouette quality reliably.

Visual inspection of held-out overlays adds an important limit: the ship mask is dominated by its large circular water/base region. Its very high IoU and small five-photo decline mostly describe that outline; they do not demonstrate recovered rigging or hull texture. Ficus frame 40 shows both extra projected foliage/pot area and missed real silhouette under the five-photo estimate. The table remains the complete prespecified metric result, while these overlays explain what the metric can and cannot see.

The fifth input was excluded from Sim(3) fitting. Its normalized center residual after the four-center fit was **0.00368 drums, 0.02389 ficus, 0.00574 ship**; its forward errors were **0.107°/1.091°/0.329°**. These are extra input-camera checks, not independent held-out pose tests. The estimated five-photo branch also uses five masks and new model estimates for *all five* poses/intrinsics, so its gain or loss cannot be assigned solely to the added silhouette.

Reproduce locally after the private camera report is downloaded:

```powershell
python scripts/package_synthetic_camera_transfer.py --spec benchmarks/synthetic_fifth_camera_v1.json --output data/synthetic_fifth_camera_upload
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_estimated_hull_fifth_v1.json --output results/synthetic_fifth_camera/estimated_hull_v1
python scripts/compare_synthetic_fifth_camera.py
```

Full per-view and GPU reports and diagnostic overlays remain ignored in `results/synthetic_fifth_camera/`; no source photos or renders are committed. This follow-up tests a preselected fifth view on three synthetic development scenes and cannot establish a population success rate or a deployable retake policy.
