# Evidence audit — 25 September 2026

The audit passed the checks below. This is a bounded verification of saved evidence, not a statement that the project is complete or every output is accurate.

## Checks actually performed

| Evidence | Verification | Result |
|---|---|---|
| Drums, ficus, ship: annotated and estimated-camera Gaussian renders | Recompute full-frame PSNR, foreground PSNR and alpha IoU from all 48 saved PNG/reference pairs using separate PIL/NumPy code | All matched saved per-view scores within rounding tolerance |
| NAVI rhino: annotated, estimated and densified Gaussians, steps 500 and 3000 | Same independent pixel calculation on 48 pairs | All matched |
| Original Lego Gaussian | Same calculation on eight pairs | All matched |
| Synthetic hull camera, fifth-view, background and Materials diagnostics | Check frozen protocol inputs/heldout IDs, disjointness, per-view means, IoU range and paired mean deltas across 12 report files | Passed |
| Paperweight baseline and three focal interventions | Check split against frozen spec, all eight reserved rows and mean arithmetic | Passed |
| Earlier Lego hull/point, CO3D apple proxy and viewpoint-policy results | Check recorded mean arithmetic and splits where input IDs are present | Passed |
| Rhino generated mesh versus registered NAVI scan | Repeat original seeded CPU computation from frozen mesh/alignment, validate hashes and compare the complete report | Exact report match |

Total: **104 Gaussian render pairs**, **136 aggregate values**, no discrepancies in these checks. For SSIM, this audit checked the arithmetic mean of saved per-view scores; it did not independently reimplement SSIM. The scan rerun uses the original evaluator and seeds, so it establishes reproducibility rather than independent validation of the geometry method.

The machine-readable [audit snapshot](./evidence/audit_2026-09-25.json) records the auditor's code commit/hash, input report hashes, ordered pixel-source digest, verified aggregate values and failures. It contains no photos, camera arrays, personal paths or model checkpoints. Pixel assets and source reports remain ignored locally. A fresh clone cannot rerun this full audit without obtaining the recorded source assets and private outputs.

## What the results support

- The measured camera gap is real in these saved experiments. Across the three synthetic appearance scenes, all 24 paired heldout views were worse with estimated cameras. The independent pixel check confirms those scores.
- The paperweight focal intervention remains a small change: **0.73275 → 0.74369** silhouette IoU, versus **0.90852** with annotated cameras. It does not fix the camera pipeline.
- The rhino mesh remains geometrically incomplete or misplaced: **0.027969** mean bidirectional sampled distance normalized by scan bounding-box diagonal, and **0.27379 / 0.46214** F-score at 1% / 2% thresholds. A sharp-looking mesh is insufficient evidence of faithful geometry.
- The original guidance policies still have no demonstrated average benefit on their frozen evaluation set. No new success claim is introduced by this audit.

## Limits and unresolved work

This did not retrain GPU models, independently estimate cameras, establish that reported historical training flags are truthful, or verify every historical diagnostic and preview. Recorded no-heldout flags and disjoint IDs are useful checks, but they are not a forensic proof of no leakage. Oracle masks, annotated alignment, reused development scenes and the apple's heuristic mask retain their original limitations. The audit checks numerical evidence; human quality ratings, physical phone capture, user studies and generalization remain open.

There is no evidence here that arbitrary four-photo inputs yield a complete faithful object, that human bodies work, that guidance improves reconstruction, or that exported meshes are printable. The capture flow has separate software tests; those tests do not validate reconstruction quality.

## Reproduce

With local benchmark assets present and the project's research dependencies installed:

```powershell
python scripts/audit_evidence.py
python -m pytest -q
```

The audit writes a new ignored report under `results/evidence_audit/`; it does not overwrite the original benchmark reports. Missing required assets or mismatches produce a nonzero exit. The script also writes a separate ignored scan rerun report. The recorded run used commit `fca3df0`; the complete code hash is in the snapshot. Unit checks include corrupted metrics, nonfinite values, input/heldout overlap and the premultiplied-alpha convention. **40 tests passed** locally.
