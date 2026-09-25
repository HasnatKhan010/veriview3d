# Three-scene camera-transfer extension

The first drums/ficus/ship camera and Gaussian trials found a severe ficus failure. A post hoc leave-one-input-out mask-consistency score did not flag it. Before estimating cameras or scoring any reserved views of this extension, `benchmarks/synthetic_camera_extension_v1.json` freezes three additional NeRF Synthetic scenes: **chair, hotdog and mic**. Their fixed-four image IDs come from the earlier deterministic view-selection rule; all eight reserved IDs stay unchanged. These scenes previously served in view-selection development, so this is a camera-stage replication, **not** an untouched final test.

The private camera job takes exactly four RGBA images per scene, with no reserved image mounted. It uses the same pinned VGGT code/checkpoint as the first trio. The four annotated **input** camera centers supply an in-sample Sim(3) gauge and normalized center error. Locally, the same fixed 96³ grid, 400-pixel input alpha masks, 800-pixel reserved silhouettes and seven-pixel splat compare annotated versus estimated input cameras. This measures combined camera/intrinsic/hull effects with oracle masks and gauge, not a phone workflow.

The parallel **input-only** diagnostic repeats foreground-masked ORB pair matching and the exploratory eight-inlier graph rule. Report all three scenes and compare the ordering to held-out hull losses **descriptively**. Do not select a threshold from these six scenes and call it a validated recapture policy. A future independent object set, including real phone images, would need false-accept/false-reject evaluation before a product warning is enabled.

The new private Kaggle dataset `hasnatkhan010/veriview3d-synthetic-camera-extension-v1` contains the 12 frozen input PNGs and one manifest; no reserved image was mounted. Private kernel `hasnatkhan010/veriview3d-three-scene-camera-extension` version 1 completed on a Tesla T4 with `overall_status: ok`. It used the same pinned VGGT source and model. Input-only camera diagnostics and held-out hull results under the parameters predeclared in `benchmarks/synthetic_camera_extension_v1.json` are:

| Scene | Input-center RMS | Input-forward error | Annotated-camera held-out IoU | Estimated-camera held-out IoU | Difference |
|---|---:|---:|---:|---:|---:|
| Chair | 0.00622 | 0.316° | 0.86892 | 0.85224 | −0.01668 |
| Hotdog | 0.00602 | 0.265° | 0.96340 | 0.89325 | −0.07015 |
| Mic | 0.04139 | 2.418° | 0.81669 | 0.45986 | −0.35683 |

Each of the **24 reserved views** lost silhouette IoU under estimated input cameras. Mic's large loss resembles the ficus failure in the first trio. Yet hotdog's tiny fitted input-center and forward errors accompany a 0.07015 IoU loss, so those in-sample diagnostics are insufficient as reconstruction acceptance rules. The six-scene camera/hull set now contains six negative scene means; this is a qualitative replication, not a population estimate. The known-camera hull is a control for the same four masks and rasterization, not a ground-truth mesh.

The input-only masked-ORB diagnostic produced mean pair inliers **12.83 chair, 11.00 hotdog, 4.33 mic** and four-view graph component counts **1, 1, 2** under an exploratory eight-inlier edge. Mic is weak on both input overlap and held-out hull, but the three connected scenes across both trios—drums, chair and hotdog—also lose measurable IoU. This graph is not a validated success test. Six reused synthetic scenes are too few to set a warning threshold, estimate false accept/reject rates, or claim phone generalization.

Reproduce the input-only packaging and local diagnostics with:

```powershell
python scripts/package_synthetic_camera_transfer.py --spec benchmarks/synthetic_camera_extension_v1.json --output data/synthetic_camera_extension_upload
python scripts/measure_synthetic_input_overlap.py --spec benchmarks/synthetic_camera_extension_v1.json --output results/synthetic_camera_extension
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_estimated_hull_extension_v1.json --output results/synthetic_camera_extension/estimated_hull_v1 --recompute-policy
```

The hull evaluator recomputes the deterministic fixed-four IDs from source metadata, checks the camera convention and reproduces the GPU report's four-input fit before scoring all reserved masks. Full per-view scores, predicted camera arrays and overlays remain ignored local artifacts under `results/synthetic_camera_extension/`; input images and renders remain outside Git. This experiment still relies on oracle input masks, input-center gauge, and annotated reserved evaluation cameras. It establishes neither complete-body geometry nor appearance quality for chair/hotdog/mic.
