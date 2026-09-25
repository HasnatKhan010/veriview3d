# Registered-scan geometry check for the four-view rhino mesh

The current four-image generative mesh is sharp in the local viewer, yet its eight-view point-raster silhouette score is only **0.66508**, and it has nine connected components. A visual silhouette alone cannot establish that its back, legs and horns match the photographed object. NAVI provides a registered scan for this same fixed rhino object, so this follow-up compares surfaces directly.

## Protocol frozen before measuring distances

`benchmarks/navi_rhino_scan_geometry_v1.json` fixes the generated GLB hash, the **existing** four-input-silhouette alignment hash, the official NAVI v1.0 scan path, frame convention, sampling seeds, metrics and an input-camera registration sanity check. The prior alignment used only input IDs **6, 13, 14, 22** and annotated input masks/cameras. No scan-based rigid registration, ICP, rescaling, retuning or held-out view is allowed. The original eight held-out views **17, 18, 23, 25, 27, 28, 29, 30** were already scored separately; they are not inputs to this geometry check.

The official NAVI loader reads the scan OBJ without a custom transform and uses its annotations as object-camera matrices. Consistent with the frozen mesh alignment, divide both the camera translations and official scan vertices by 100. Before a surface score, project scan vertices into the four input masks at **128×128** with a **3×3** point dilation, matching the input alignment rasterizer. If mean input-mask IoU is below **0.5**, report the frame mismatch and withhold surface-distance numbers; do not repair it using the scan or reserved masks.

Sample **50,000 area-weighted surface points** independently from generated and reference meshes with seeds **2026** and **2027**. Keep every component and face. Use nearest neighbors in each direction, normalize all distances by the reference scan's axis-aligned bounding-box diagonal, and report bidirectional mean distance, directed 95th percentiles, precision (generated→scan), recall (scan→generated), and F-score at **1% and 2%** of that diagonal. These thresholds are scale-relative, not millimeters. The result is one-object, oracle-aligned development evidence; the registered scan may include a support base, and sampled surface distance cannot by itself establish usable topology, texture, or phone-camera performance.

The source scan and generated GLB remain ignored local files under `data/` and `results/`. Only the protocol, evaluation code and summary belong in Git.

## Completed result

`scripts/fetch_navi_rhino_scan.py` streamed only the rhino's official scan directory from NAVI v1.0. Its OBJ SHA-256 is `4decf4d5fe5ae90d1acd0d2da6ef8985b081285e64263148eff71bff684dc043`; the ignored fetch report lists every source file and checksum. The scan has **506,868 vertices and 992,734 faces**. The existing generated GLB has **376,028 vertices and 752,060 faces**. No scan geometry was used to fit or alter the GLB alignment.

The predeclared registration check passed: point-raster projection of the official scan into the four input masks scored **0.82562 mean IoU** (individual views **0.81771, 0.81363, 0.84368, 0.82745**), above the frozen 0.5 gate. This supports using the NAVI object frame and divide-by-100 unit conversion for the distance diagnostic. It does not prove perfect scan or mask alignment.

| Surface measure | Four-view generated mesh against official scan |
|---|---:|
| Mean generated→scan distance / reference diagonal | 0.024087 |
| Mean scan→generated distance / reference diagonal | 0.031852 |
| Mean of both directed distances / reference diagonal | **0.027969** |
| 95th percentile generated→scan / diagonal | 0.060469 |
| 95th percentile scan→generated / diagonal | 0.085262 |
| Precision / recall / F-score at 1% diagonal | 0.30514 / 0.24828 / **0.27379** |
| Precision / recall / F-score at 2% diagonal | 0.51270 / 0.42066 / **0.46214** |

The reference bounding-box diagonal after the fixed unit conversion is **1.562105** coordinate units. The lower scan→generated recall shows missing or displaced reference surface under this sampling definition; it does not identify which particular anatomical regions are wrong. The previous eight-view silhouette result **0.66508** is a different, projected point-raster measure and should not be compared numerically with surface F-score. This is one selected development object with annotated input cameras and masks, an oracle reference scan and an approximate 50,000-point surface sample. A sharp preview remains useful for explaining the concept, but the measured geometry is too weak for a faithful whole-body or fabrication claim.

Reproduce after fetching the private generated GLB and existing input-only alignment:

```powershell
python scripts/fetch_navi_rhino_scan.py
python scripts/evaluate_navi_scan_geometry.py
```

The detailed JSON is ignored at `results/navi_rhino/scan_geometry_v1/report.json`.
