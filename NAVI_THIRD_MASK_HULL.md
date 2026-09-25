# Third NAVI object: mask-only four-view hull diagnostic

After the third object's box-prompt SAM 2 masks scored 0.970636 mean input IoU, I froze an [exploratory downstream protocol](./benchmarks/navi_third_mask_hull_v1.json) and its evaluator in commits `cc41891` and `7dad5b2` before running the hull score. This follow-up was chosen **after seeing segmentation results**, so it is a development diagnostic rather than an untouched confirmatory reconstruction test.

Both variants use the same four frozen input IDs **0, 10, 5, 4**, eight reserved IDs **17, 20, 18, 1, 7, 23, 13, 19**, official annotated cameras, 128³ voxel grid over ±1.5 per axis and 5×5 projected-point dilation. Original full-frame masks are fit into a 512×512 letterbox with nearest interpolation and a matching intrinsics transform. There is **no ground-truth-mask crop**. The only swapped input is the four masks: official NAVI annotations versus the frozen SAM 2 output. The eight held-out masks are used for scoring, not fitting.

| Four-view input masks | Surviving voxels | Mean held-out silhouette IoU |
|---|---:|---:|
| NAVI annotated masks | 186,841 | 0.83013 |
| SAM 2 box-prompt masks | 180,344 | **0.84206** |

SAM 2 minus annotated was **+0.01193** mean IoU; all eight paired deltas were positive, ranging **+0.00647 to +0.01797**. The independent arithmetic recheck reproduced both means and all eight deltas. Rerunning `python scripts/evaluate_navi_third_mask_hull.py` reproduced the same report. The numeric-only [snapshot](./evidence/navi_third_mask_hull_2026-09-25.json) includes every view and reference-mask hash; photos, masks and shape previews remain ignored/private.

This test says the generated masks did not break this particular four-view silhouette proxy under annotated cameras. The positive delta does **not** show that SAM 2 masks exceed official masks in true segmentation quality: voxelization, dilation, official silhouette conventions and small region differences can shift rendered IoU. The hull is a proxy, not an editable mesh or photorealistic appearance. It does not use estimated cameras or verify hidden surfaces, openings, hardware details, phone capture or category-wide robustness.
