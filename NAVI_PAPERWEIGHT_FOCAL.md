# Paperweight focal-length intervention

The four-view estimated-camera mask hull lost **0.17577** heldout silhouette IoU to the annotated-camera hull on the second NAVI object. Earlier synthetic object diagnostics showed that substituting annotated focal length can sometimes recover a large part of a white-background camera loss. This is a **hypothesis-driven follow-up after seeing the paperweight result**, not a fresh benchmark.

`benchmarks/navi_paperweight_focal_v1.json` freezes the baseline camera report and split, and preselects three focal-only interventions: exact annotated input focal, **0.9×** and **1.1×** annotated focal. The primary contrast is exact annotated focal minus the unchanged predicted-focal baseline. The two scaled values test how sensitive the result is to a plausible calibration error; they are not chosen after heldout scoring. Every variant keeps VGGT poses and principal points, the four-input-center Sim(3) gauge, oracle source masks, the 128³ grid, 5×5 heldout rasterizer and the same eight reserved evaluation cameras/masks. No GPU rerun or heldout photo enters camera estimation.

The annotated focal values are **oracles supplied by NAVI**, not a student phone calibration. A pose network estimates poses and intrinsics jointly, so swapping focal after inference changes a coupled solution and cannot prove that focal alone caused the original loss. The resulting silhouette proxy says nothing about realistic flowers/glitter appearance, hidden surface fidelity or an editable mesh. Camera arrays, photos, score JSON and overlays remain ignored/private.

## Completed result

The modified evaluator first reproduced the untouched predicted-focal baseline exactly (**0.73275** mean IoU) and the annotated-camera control (**0.90852**). It then ran the three preselected focal variants against all eight reserved views. Only VGGT's input focal values changed; poses, predicted principal points, four-center gauge, masks, grid and heldout scoring were fixed.

| Input focal for VGGT poses | Mean heldout silhouette IoU | Change from predicted focal | Gap to annotated-camera control |
|---|---:|---:|---:|
| VGGT prediction | 0.73275 | — | 0.17577 |
| 0.9× annotated focal | 0.70823 | −0.02452 | 0.20029 |
| Exact annotated focal | **0.74369** | **+0.01094** | **0.16483** |
| 1.1× annotated focal | 0.73919 | +0.00644 | 0.16933 |

Mean predicted horizontal focal was **764.109 px** at VGGT's 518-pixel scale, versus **666.214 px** from cropped NAVI annotations. Exact focal improved **5/8** reserved views, worsened three, and recovered only about **6%** of the original 0.17577 IoU gap. The exact-minus-predicted per-view deltas for IDs **10, 12, 4, 7, 9, 2, 19, 18** are **+0.04990, −0.04511, −0.02205, −0.00518, +0.00293, +0.04843, +0.02016, +0.03844**. The 0.9× and 1.1× outcomes are also mixed; neither closes the known-camera gap. For this paperweight and this mask hull, focal substitution is a minor partial remedy. Pose, principal point, mask-hull sensitivity or other factors may contribute, but this intervention does not identify their separate effects.

| Reserved view ID | Predicted focal | 0.9× annotated | Exact annotated | 1.1× annotated |
|---:|---:|---:|---:|---:|
| 10 | 0.70376 | 0.75027 | 0.75366 | 0.71688 |
| 12 | 0.76939 | 0.63097 | 0.72428 | 0.76627 |
| 4 | 0.72678 | 0.65533 | 0.70473 | 0.72348 |
| 7 | 0.74053 | 0.69369 | 0.73535 | 0.74511 |
| 9 | 0.78580 | 0.73423 | 0.78873 | 0.79748 |
| 2 | 0.69491 | 0.74329 | 0.74334 | 0.70570 |
| 19 | 0.72188 | 0.70544 | 0.74204 | 0.73701 |
| 18 | 0.71893 | 0.75264 | 0.75737 | 0.72156 |

**Report-path correction after scoring:** the evaluator saved the exact-factor report in `hull_oracle_focal_1/` using numeric formatting, while the summary script initially looked for `hull_oracle_focal_1p0/`. The comparator path was corrected to the already produced report; no camera, image, intervention, metric or reserved-view score changed.

Reproduce from the frozen second-object private camera report and local NAVI scene:

```powershell
python scripts/evaluate_navi_second_hull.py
python scripts/evaluate_navi_second_hull.py --oracle-focal-scale 0.9
python scripts/evaluate_navi_second_hull.py --oracle-focal-scale 1.0
python scripts/evaluate_navi_second_hull.py --oracle-focal-scale 1.1
python scripts/compare_navi_paperweight_focal.py
```

The complete per-view comparison and overlays are ignored under `results/navi_second/`.
