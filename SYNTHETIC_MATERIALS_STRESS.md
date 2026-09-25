# Materials camera and focal stress test

The prior drums/ficus/ship experiment found that white alpha compositing worsened held-out silhouette IoU even where four-input pose RMS improved. A post hoc substitution of annotated focal length recovered much of the white-variant loss for ficus and ship. To probe whether that pattern repeats elsewhere, `benchmarks/synthetic_materials_camera_v1.json` freezes the **Materials** NeRF Synthetic scene before fetching images or estimating cameras. The four inputs **90, 1, 41, 76** come from the unchanged fixed-orbit selection rule using source camera metadata. Eight reserved IDs are **10, 20, 30, 40, 50, 60, 70, 80**.

Run the same pinned VGGT checkpoint on four source RGB images in two arms: raw RGBA-to-RGB conversion and alpha compositing on white. A private Kaggle dataset will contain only the four inputs and a manifest. Fit Sim(3) to the four annotated **input** centers independently for each arm. Compare both camera estimates with the same 96³ alpha-mask visual hull and score all eight reserved 800-pixel silhouettes. The primary outcome is white-minus-raw mean IoU; report every view and the annotated-camera control.

Separately, substitute the scene's annotated focal length in each predicted-camera hull. For the white arm, also preselect **0.9× and 1.1×** that focal to test sensitivity to a calibration error. These are **oracle simulations**, not results from a calibrated student phone. Camera poses and principal points stay predicted, but focal and masks use annotations. Report this secondary analysis without choosing the best factor after seeing results.

Materials adds a reflective synthetic stress category absent from the previous camera ablation. One scene cannot validate a general method or a phone capture workflow, and silhouette IoU cannot measure realistic appearance, specular highlights, surface correctness or an editable mesh. Original photos, model outputs and overlays remain outside Git.

## Completed result

The four-input-only dataset `hasnatkhan010/veriview3d-synthetic-materials-four-view-v1` was verified private. Private Kaggle kernel `hasnatkhan010/veriview3d-materials-camera-stress` version 1 finished on a Tesla T4 with `overall_status: ok` in **67.03 s** total script time. The two inference passes took about **3 s each** after model loading and used about **7.9 GiB peak PyTorch allocated** memory; these figures exclude process and framework overhead. The camera job had no reserved images. The local evaluator recomputed the fixed-four view selection and checked the camera convention before scoring the eight held-out views.

| Four-view hull camera branch | Mean eight-view silhouette IoU | Surviving 96³ voxels |
|---|---:|---:|
| Annotated cameras, oracle control | **0.79164** | 25,738 |
| VGGT from raw RGB | 0.76064 | 26,839 |
| VGGT from alpha-white input | 0.54239 | 39,901 |
| Raw VGGT pose with exact annotated focal | 0.77666 | — |
| White VGGT pose with 0.9× annotated focal | 0.62744 | — |
| White VGGT pose with exact annotated focal | 0.66626 | — |
| White VGGT pose with 1.1× annotated focal | 0.61542 | — |

The predeclared **white minus raw** contrast is **−0.21825 IoU**. It is negative on all eight reserved views: IDs **10, 20, 30, 40, 50, 60, 70, 80** have deltas **−0.20214, −0.26637, −0.19351, −0.20351, −0.17039, −0.29503, −0.17958, −0.23544**. The annotated-camera control is a mask-based visual hull, not ground-truth 3D shape. The white overlay at view 60 has broad false-positive silhouette regions, consistent with its larger surviving hull. The raw overlay also has visible false positives.

White compositing worsened four-input-center normalized RMS **0.00602→0.02246** and average input-forward error **0.326°→1.538°**. Mean predicted horizontal focal at VGGT's 518-pixel scale changed **788.96→644.15 px**, versus **809.38 px** annotated. Substituting exact annotated focal into the white pose raised IoU by **0.12387**, but it still trailed the unmodified raw result by **0.09438**. The preselected 0.9× and 1.1× substitutions both performed worse than exact focal. This is consistent with focal error contributing to the white-input loss; it does not isolate focal as the sole cause, since pose and intrinsics are coupled.

This Materials scene is an array of reflective spheres rather than one everyday tabletop object. It is a useful appearance-category stress case, but **one synthetic scene cannot establish a general reflective-object failure rate**. The experiment uses oracle input alpha masks, annotated input centers for gauge alignment and annotated held-out cameras/masks for evaluation. None of the focal interventions is an independently calibrated phone test. Silhouette scores say nothing about specular appearance fidelity, watertight geometry, or an editable mesh.

After obtaining the private four-input camera report and the public source images, reproduce the local diagnostic with:

```powershell
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_materials_hull_raw_v1.json --output results/synthetic_materials_camera/hull_raw --recompute-policy
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_materials_hull_white_v1.json --output results/synthetic_materials_camera/hull_white --recompute-policy
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_materials_hull_raw_v1.json --output results/synthetic_materials_camera/hull_raw --recompute-policy --gt-focal
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_materials_hull_white_v1.json --output results/synthetic_materials_camera/hull_white --recompute-policy --gt-focal
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_materials_hull_white_v1.json --output results/synthetic_materials_camera/hull_white --recompute-policy --gt-focal --focal-scale 0.9
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_materials_hull_white_v1.json --output results/synthetic_materials_camera/hull_white --recompute-policy --gt-focal --focal-scale 1.1
python scripts/compare_synthetic_materials_camera.py
```

Per-view metrics, camera matrices, input photos and overlays remain in ignored `results/` and `data/` or the private Kaggle dataset; only protocol and code are versioned. The next meaningful gate is **actual calibrated-phone capture on varied real objects**, scored without supplying annotated cameras to reconstruction.
