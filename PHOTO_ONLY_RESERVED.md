# Photo-only reserved-view evaluation

The integrated four-photo pipeline produced a valid rotatable Gaussian asset, but its training renders cannot measure unseen-view quality. This follow-up renders its unchanged 3,000-step checkpoint at all eight reserved NAVI box views.

Inference used no annotated masks, cameras or geometry. Evaluation uses a single proper positive-scale Sim(3), fitted only to four predicted and annotated input camera centers. Reserved annotated cameras are inverse-transformed into the original checkpoint coordinates. This avoids modifying Gaussian positions, rotations, scales or checkpoint bytes. Reserved RGB photos and masks remain local and are absent from the GPU render package. No retraining, held-out alignment fit or per-view adjustment is permitted.

The protocol was committed as `cd64d16` before GPU submission. The saved inference report and checkpoint hashes were checked against frozen values; source annotations were checked against the original split. The private dataset status was verified through the Kaggle API. Version 1 has been submitted; its actual scores and visual review remain pending.

The input-center alignment RMS is 0.07178693 in the annotation camera helper's world units. It measures input center fit, not object geometry accuracy. The earlier 0.03423 camera score was normalized by input camera spread, so those numbers have different units and must not be compared directly. A local pixel-array check found all four 512-square RGB inputs identical to the earlier camera-only inputs despite different PNG byte hashes; raw predicted extrinsics and intrinsics also match exactly. The integrated checkpoint remains a separately frozen inference artifact.

Five new geometric tests passed: projection and depth-scale preservation under a nontrivial rotation/translation/scale, plus rejection of zero/negative scales, reflection and non-rotation. The full local suite has 62 passing tests.

After downloading GPU artifacts into `results/navi_third/photo_only_reserved_gpu_v1`, run:

```powershell
python scripts/evaluate_photo_only_reserved.py --source-workspace 'D:\final year project'
python scripts/audit_photo_only_reserved.py --source-workspace 'D:\final year project'
```

Evaluation checks all eight render hashes, source annotations and fixed alignment before scoring. The independent PIL/NumPy rescore checks PSNR, foreground PSNR and IoU; SSIM arithmetic only. Inspect every reserved direction in the generated contact sheet. Annotated evaluation alignment is disclosed assistance and cannot establish the team's independent real-phone quality gate.
