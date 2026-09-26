# Photo-only reserved-view evaluation

The integrated four-photo pipeline produced a valid rotatable Gaussian asset, but its training renders cannot measure unseen-view quality. This follow-up renders its unchanged 3,000-step checkpoint at all eight reserved NAVI box views.

Inference used no annotated masks, cameras or geometry. Evaluation uses a single proper positive-scale Sim(3), fitted only to four predicted and annotated input camera centers. Reserved annotated cameras are inverse-transformed into the original checkpoint coordinates. This avoids modifying Gaussian positions, rotations, scales or checkpoint bytes. Reserved RGB photos and masks remain local and are absent from the GPU render package. No retraining, held-out alignment fit or per-view adjustment is permitted.

The protocol was committed as `cd64d16` before GPU submission. The saved inference report and checkpoint hashes were checked against frozen values; source annotations were checked against the original split. The private dataset status was verified through the Kaggle API. Private version 1 completed on T4 in 1,273.035 seconds. All eight reserved render hashes passed verification.

The input-center alignment RMS is 0.07178693 in the annotation camera helper's world units. It measures input center fit, not object geometry accuracy. The earlier 0.03423 camera score was normalized by input camera spread, so those numbers have different units and must not be compared directly. A local pixel-array check found all four 512-square RGB inputs identical to the earlier camera-only inputs despite different PNG byte hashes; raw predicted extrinsics and intrinsics also match exactly. The integrated checkpoint remains a separately frozen inference artifact.

Five new geometric tests passed: projection and depth-scale preservation under a nontrivial rotation/translation/scale, plus rejection of zero/negative scales, reflection and non-rotation. The full local suite has 62 passing tests.

After downloading GPU artifacts into `results/navi_third/photo_only_reserved_gpu_v1`, run:

```powershell
python scripts/evaluate_photo_only_reserved.py --source-workspace 'D:\final year project'
python scripts/audit_photo_only_reserved.py --source-workspace 'D:\final year project'
```

Evaluation checks all eight render hashes, source annotations and fixed alignment before scoring. The independent PIL/NumPy rescore checks PSNR, foreground PSNR and IoU; SSIM arithmetic only. Inspect every reserved direction in the generated contact sheet. Annotated evaluation alignment is disclosed assistance and cannot establish the team's independent real-phone quality gate.

## Audited result: quality gate remains open

The eight-view means are **20.57340 dB full-frame PSNR, 12.43879 dB foreground PSNR, 0.89648 SSIM and 0.84331 silhouette IoU**. These are separately aligned evaluation measurements, not inference-time camera ground truth. All eight views and failures are included.

The four input training fits were about 31 dB full-frame PSNR. The reserved-view scores and complete contact sheet expose the gap: handles lose detail, latches smear across distorted faces, and edges develop overlapping/spiky fragments. Artifact integration works; faithful unseen appearance does not pass a quality gate. No human ratings or threshold pass are invented.

The independent pixel audit passed all eight render pairs and four means, with SSIM arithmetic only. Actual browser checks loaded all eight reference/prediction selections at 512-square resolution; the deformed front face was visually inspected. Missing-report states hide comparison controls. The combined main-plus-evaluation source passed 65 tests, compile/whitespace checks and Node syntax checks.

GPU, evaluation and audit JSON are committed under `evidence/navi_third_photo_only_reserved_*_2026-09-26.json`. The original inference report's `quality_status: unverified` remains an immutable inference-time statement; the separate evaluation now measures this development object and still provides no independent phone gate pass. Open `/experiments/photo-only-reserved/`.
