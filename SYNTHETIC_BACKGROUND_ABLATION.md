# Does transparent-background handling affect four-photo cameras?

The existing synthetic VGGT job converted each RGBA source directly to RGB, dropping alpha but retaining any RGB values under fully or partly transparent pixels. This input preparation was not previously isolated. Before another GPU run, `benchmarks/synthetic_background_camera_v1.json` fixes the same four inputs and eight reserved IDs for drums, ficus and ship, plus two additional preprocessing arms:

- **Alpha black:** composite source RGB over black using the original alpha. This tests the effect of removing hidden background RGB relative to raw conversion.
- **Alpha white:** composite over white using the same alpha. Its comparison to alpha black isolates background color after hidden RGB is removed.

The previously completed raw-conversion camera/hull result is the baseline. The same pinned VGGT model and source, image order, four annotated input-center Sim(3) gauge, 96³ mask hull, 400-pixel carving, 800-pixel reserved masks and seven-pixel rasterizer apply to each arm. The private Kaggle job will mount only the existing 12 input RGBA images and manifest; no reserved view enters inference. The primary outcome is alpha-white minus raw estimated-camera mean IoU over all eight reserved views, reported separately for every scene. Black-minus-raw and white-minus-black are secondary explanatory contrasts. Report worsening outcomes and all per-view numbers.

This was motivated by known four-photo failures, so it is a **post hoc development experiment**, not an untouched test. Compositing uses the dataset's oracle alpha mask. A phone implementation would need a reliable segmenter or a different preprocessing path; this experiment cannot validate that stage, appearance quality or an editable mesh.

**Path correction before scoring:** The new kernel reused the original camera runner's output filename, `synthetic_camera_transfer_report.json`. The two hull-spec paths initially named `synthetic_background_camera_report.json`; they were corrected to the actual filename after GPU inference but **before any reserved-view scoring**. No images, model settings, frozen IDs, outcome metrics or comparison rule changed.

## Completed private camera and held-out hull comparison

The two-variant private Kaggle job `hasnatkhan010/veriview3d-synthetic-background-camera` completed on a Tesla T4 in **74.60 s** total script time, mounting only the previously verified-private 12-input dataset. Its report lists `overall_status: ok`, both variants for all three scenes and no reserved images. The local hull scorer exactly reproduced the prior annotated-camera controls for each variant.

| Scene | Raw conversion held-out IoU | Alpha black | Alpha white | White minus raw | Input-center RMS raw → white |
|---|---:|---:|---:|---:|---:|
| Drums | 0.70157 | 0.44751 | 0.69717 | −0.00440 | 0.00316 → 0.00446 |
| Ficus | 0.43014 | 0.39349 | 0.41096 | −0.01918 | 0.04963 → 0.02599 |
| Ship | 0.93687 | 0.78202 | 0.80305 | −0.13382 | 0.00805 → 0.00697 |

The **predeclared primary contrast**, white minus raw, is negative in all three scenes; scene-balanced mean **−0.05247** IoU. White improved only **4/8 drums, 3/8 ficus and 0/8 ship** reserved views relative to raw. Black minus raw was also negative in all three, scene-balanced **−0.14852**. White exceeded black in all scenes, but neither composite repaired the original camera-to-hull transfer. A better four-input center fit on ficus and ship did **not** predict a better reserved-view silhouette.

The raw-to-black transform changed at least one RGB channel in only about **3.3% drums, 7.4% ficus and 2.4% ship** of input pixels on average, mostly where alpha is partial or hidden RGB exists. A pure fully transparent background pixel was nonblack in under **0.4%** of cases for every scene. The much larger hull changes show that small input pixel changes can matter to this camera pipeline; these counts do not identify a unique causal mechanism.

### Post hoc oracle-focal explanation

After the primary results, replacing only each white-variant predicted input focal length with the **annotated** focal length raised white-variant held-out IoU to **0.69841 drums, 0.57887 ficus, 0.94082 ship**. Predicted versus annotated horizontal focal at VGGT's 518-pixel scale was **822.05 vs 809.38** for drums, **583.28 vs 719.44** for ficus and **637.53 vs 719.44** for ship. Ficus and ship therefore have large white-variant focal errors; the oracle substitution is consistent with those errors explaining much of their silhouette loss under this hull method. The result is **explanatory and post hoc**: annotated focal is unavailable from ordinary uncalibrated photos, and changing focal in a pose-coupled model does not isolate all other parameters.

Reproduce the measured comparison after retrieving the private camera report:

```powershell
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_background_hull_black_v1.json --output results/synthetic_background_camera/hull_black
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_background_hull_white_v1.json --output results/synthetic_background_camera/hull_white
python scripts/compare_synthetic_background_camera.py
python scripts/evaluate_synthetic_estimated_hull.py --spec benchmarks/synthetic_background_hull_white_v1.json --output results/synthetic_background_camera/hull_white --gt-focal
```

Full per-view scores, camera arrays and overlays remain ignored under `results/synthetic_background_camera/`. The next research question is whether **independently calibrated** focal length improves a moving-phone test without using target-view labels; this experiment has not answered it.
