# Registered-scan geometry check for the four-view rhino mesh

The current four-image generative mesh is sharp in the local viewer, yet its eight-view point-raster silhouette score is only **0.66508**, and it has nine connected components. A visual silhouette alone cannot establish that its back, legs and horns match the photographed object. NAVI provides a registered scan for this same fixed rhino object, so this follow-up compares surfaces directly.

## Protocol frozen before measuring distances

`benchmarks/navi_rhino_scan_geometry_v1.json` fixes the generated GLB hash, the **existing** four-input-silhouette alignment hash, the official NAVI v1.0 scan path, frame convention, sampling seeds, metrics and an input-camera registration sanity check. The prior alignment used only input IDs **6, 13, 14, 22** and annotated input masks/cameras. No scan-based rigid registration, ICP, rescaling, retuning or held-out view is allowed. The original eight held-out views **17, 18, 23, 25, 27, 28, 29, 30** were already scored separately; they are not inputs to this geometry check.

The official NAVI loader reads the scan OBJ without a custom transform and uses its annotations as object-camera matrices. Consistent with the frozen mesh alignment, divide both the camera translations and official scan vertices by 100. Before a surface score, project scan vertices into the four input masks at **128×128** with a **3×3** point dilation, matching the input alignment rasterizer. If mean input-mask IoU is below **0.5**, report the frame mismatch and withhold surface-distance numbers; do not repair it using the scan or reserved masks.

Sample **50,000 area-weighted surface points** independently from generated and reference meshes with seeds **2026** and **2027**. Keep every component and face. Use nearest neighbors in each direction, normalize all distances by the reference scan's axis-aligned bounding-box diagonal, and report bidirectional mean distance, directed 95th percentiles, precision (generated→scan), recall (scan→generated), and F-score at **1% and 2%** of that diagonal. These thresholds are scale-relative, not millimeters. The result is one-object, oracle-aligned development evidence; the registered scan may include a support base, and sampled surface distance cannot by itself establish usable topology, texture, or phone-camera performance.

The source scan and generated GLB remain ignored local files under `data/` and `results/`. Only the protocol, evaluation code and summary belong in Git.
