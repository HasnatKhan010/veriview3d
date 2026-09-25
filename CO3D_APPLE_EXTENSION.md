# CO3D apple eight-view point-cloud diagnostic

The existing four-photo CO3D apple pilot produced a partial colored point cloud from input frames **40, 80, 120 and 160**. Before downloading or scoring more reference photos, `benchmarks/co3d_apple_eight_view_v1.json` fixes eight distinct reserved IDs: **1, 20, 60, 100, 140, 180, 190 and 200**. These are evenly spaced by file index as a simple coverage check; frame index is not a guarantee of angular separation. The same existing point cloud and predicted input cameras will be used without retraining or selecting a better-looking checkpoint.

The available mirror's compact camera annotation file lacks CO3D's foreground mask images. The current evaluator uses a red-pixel rule as a **heuristic proxy**, so its IoU cannot be described as an official CO3D silhouette score. We report every reserved view, projected point count and mask size, and visually inspect the full set. The source is an unofficial mirror pinned to a commit; images and output stay ignored locally. [Official CO3D documentation](https://github.com/facebookresearch/co3d) describes true foreground masks in the dataset distribution. Redistribution terms must be checked before any publication of photos or derived media.

The eight-view run used the original 6,958-point red-filtered VGGT cloud with no retraining. The evaluator checked the source revision, sequence, four input IDs and point count against that original GPU report. All eight reserved camera annotations existed and all eight images were scored:

| Reserved frame | Points projected in frame | Red-pixel proxy IoU |
|---:|---:|---:|
| 1 | 916 | 0.22976 |
| 20 | 2,819 | 0.27551 |
| 60 | 5,679 | 0.40040 |
| 100 | 6,958 | 0.46996 |
| 140 | 6,958 | 0.44305 |
| 180 | 6,958 | 0.43116 |
| 190 | 6,958 | 0.41757 |
| 200 | 6,957 | 0.35509 |

The descriptive mean proxy IoU is **0.37781**; range **0.22976–0.46996**. A local all-eight-view contact sheet shows a recognizable apple from several directions, but the cloud is sparse, leaves holes, and clips severely in frames 1 and 20. More point splatting could close apparent raster holes without recovering missing surface information, so the failure is not reducible to this renderer alone. The red threshold misses some genuine apple pixels and may include reddish background; these IoUs have no official benchmark standing. The first two frames and much smaller in-frame point counts are stronger evidence of incomplete coverage.

Reproduce after the original private point cloud is present:

```powershell
python scripts/fetch_co3d_pilot.py --spec benchmarks/co3d_apple_eight_view_v1.json
python scripts/evaluate_co3d_apple_points.py --spec benchmarks/co3d_apple_eight_view_v1.json --output results/co3d_apple_eight_view
```

Full per-view counts, point renders, red masks and the contact sheet remain ignored under `results/co3d_apple_eight_view/`. This is a point-projection diagnostic with four annotated input camera centers used for a Sim(3) gauge and annotated reserved cameras for scoring. It cannot establish a complete rotatable surface or an end-to-end phone workflow.
