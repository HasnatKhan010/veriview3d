# Original-pixel training resolution comparison

## Decision: retain 512

The 1024 experiment completed on 27 September 2026. All 19 saved artifacts passed validation, but **visual quality failed**: blur and stretched geometry remain. Higher training resolution did not produce a convincing improvement, so the production default remains **512**. The 1024 path is an opt-in research capability, not an adopted quality fix.

![Five common-resolution reference, baseline and candidate views](./docs/assets/readme-results/training-resolution-comparison.png)

All rows are the same five training cameras, rendered at 512 for comparison. The original photographs and approximate approved masks are from the reused NAVI paperweight development case. This is not a held-out or independent phone-photo test. No sharpening or generated imagery is used; Gaussian RGB is composited correctly as premultiplied RGB plus the white background contribution.

## Controlled change

Baseline job: `7b9e08e9a6c349d091b6d77d29c90e80`. Candidate: `3d977112a3924219aa6ac7443de0c063`.

The opt-in path trains at 1024 square pixels using original RGB and approved mask pixels. Camera/depth inference and initialization retain the 512 baseline path. Rounded content bounds and padding are scaled by two with the intrinsics; they are not independently re-rounded. Saved comparison RGB and renders remain at 512. Native training array hashes and intrinsics were recomputed locally and matched the GPU report.

Capture ZIP bytes are identical. Every member of both capture and approved-mask ZIPs matches byte for byte; approved revisions are `2,2,2,2,4`. The protocols differ only in `training_resolution=1024`. Both runs use the same seed, 20,000 initial Gaussians, 360,384 hull voxels, 3,000 steps, loss and optimizer rates. No pose refinement or density control was added.

Both the comparison tool and a separate raw-byte/dtype/shape check found **exactly identical saved depth, confidence, camera extrinsics, intrinsics, initial means and initial colors**. Their SHA-256 hashes are recorded in the [completed evidence](./evidence/training_resolution_comparison_2026-09-27.json). This supports comparing resolution under the frozen settings; it does not establish that the shared estimated cameras or initial geometry are physically correct. A single seed does not establish robustness to stochastic variation.

## Measured results

Means of five common-512 training views:

| Measurement | Baseline 512 | Candidate 1024 |
| --- | ---: | ---: |
| Foreground PSNR (dB) | 22.2680 | 22.1492 |
| Full-frame PSNR (dB) | 32.2727 | 32.0164 |
| SSIM | 0.971384 | 0.970634 |
| Silhouette IoU | 0.984118 | 0.983882 |
| Total reconstruction script time (Tesla T4) | 1,392.79 s | 1,409.02 s |
| Gaussian training stage | 1,291.258 s | 1,293.437 s |

Runtime excludes queue, upload and base environment startup. Foreground PSNR declines in four of five views; view 1 gains only 0.0276 dB. Silhouette IoU improves only in view 4. White-background metrics and training fit cannot establish unseen surfaces or accurate geometry.

All five comparison rows were inspected. The actual saved baseline and candidate `.splat` assets were loaded in the WebGL viewer and rotated. Both retain smeared flower/lettering detail. Candidate side and rear directions expose stretched, overlapping translucent surfaces; the matched baseline side rotation shows similar distortion. The candidate therefore fails the useful-3D visual gate. This is an AI-assisted development assessment; the independent student evaluation remains outstanding.

Higher resolution alone is insufficient under this fixed-density, constant-color renderer and estimated geometry. The comparison does not isolate which remaining limitation dominates. The next adapter change must target structure/detail and pass the same fixed comparison before adoption.

## Submission history and resilience

The initial private dataset upload stalled, then a connection dropped during SaveKernel, leaving submission uncertain. An empty filtered listing and a 403 pull response were not treated as proof of absence. After the indexing wait, a complete authenticated account-wide listing of 45 notebooks, with the completed private baseline accessible, established absence. One retry used the saved job ID, notebook identity and exact original source; no new job or dataset was created. Recovery verified privacy, GPU configuration, attached dataset and source SHA-256 `41a691befeeebbb8a706f9ec9a0120f8e2d7da16bf3286e747df7771cdbcc92a`. The worker completed and validated the outputs at 07:05:29 UTC.

SDK requests now have bounded connect/read waits while preserving explicit timeouts. Staging retains verified existing upload bytes and mtime for resumable tokens. Retry requires a fresh complete account listing and accessible control notebook; existing notebooks must be recovered. [Submission audit](./evidence/training_resolution_submission_2026-09-27.json) is historical; [completed evidence](./evidence/training_resolution_comparison_2026-09-27.json) records the final verified state.

## Reproduce locally

With both private job snapshots downloaded and the project plus PyTorch installed:

```powershell
python scripts/compare_capture_resolution.py BASELINE_JOB_DIR CANDIDATE_JOB_DIR OUTPUT_DIR
python scripts/record_resolution_comparison.py JOB_ROOT OUTPUT_DIR
```

The comparison validates both artifact sets before scoring. The evidence recorder is specific to the two IDs above and records the documented visual assessment; it does not perform or replace browser inspection. The baseline-versus-itself execution was only a comparison-tool check. Local tests passed (107); CI checks Python 3.11 and 3.12, skipping only the optional Torch export test where Torch is unavailable.
