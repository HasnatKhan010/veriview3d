# Third NAVI object: four-RGB camera diagnostic

This is an exploratory follow-up to the frozen third-object segmentation and mask-only visual-hull runs. It does not demonstrate a complete 3D model or a deployable phone-photo pipeline.

## Frozen inputs and computation

- Source: NAVI v1.0 `box_multi_door_colored/multiview-02-pixel_6pro`; source split and annotation checksum are in `benchmarks/navi_third_split_v1.json`.
- Four input frames: `0, 10, 5, 4`; eight reserved evaluation frames: `17, 20, 18, 1, 7, 23, 13, 19`.
- `benchmarks/navi_third_vggt_camera_v1.json` was committed before the VGGT run. The GPU package manifest SHA-256 is `c7f286e645ccfce1d5c5380cee0ce7ae40a0bfc9542b5053b2ec1122f95f6f3a`.
- Only four full-frame RGBs were provided to VGGT. Each was EXIF-corrected, resized to 512 pixels on its longest side, and centered on a 512-square neutral gray canvas. No segmentation, camera annotation, object scan, or held-out photo entered the GPU package. The private Kaggle dataset is `hasnatkhan010/veriview3d-navi-third-vggt-rgb-v1`.
- VGGT source commit: `a288dd0f14786c93483e45524328726ab7b1b4ce`; model identifier: `facebook/VGGT-1B`. The Hugging Face weight revision was not pinned, so exact model-byte reproducibility is incomplete.
- The first Kaggle attempt failed because Kaggle consumed `dataset-metadata.json` at upload, leaving it absent from the mounted files. The runner was corrected to accept exactly the mounted manifest and four RGB files, and version 2 completed on a Tesla T4. The private kernel is `hasnatkhan010/veriview3d-third-navi-image-only-vggt`.
- Both local hull branches use the same four frozen SAM2 box masks. The estimated branch uses VGGT's four poses and intrinsics; the control uses NAVI annotated poses and intrinsics. The 128³ visual hull, world bounds, five-pixel held-out raster dilation, and all eight views follow the frozen protocol.
- For diagnostic scoring, a similarity transform is fitted from VGGT's four predicted camera centers to NAVI's four annotated **input** camera centers. This is oracle help unavailable from four photos alone. Held-out masks and cameras are used only to score the hulls.

## Observed result

| Measure | Annotated-camera control | VGGT-estimated camera |
| --- | ---: | ---: |
| Held-out mean silhouette IoU, eight views | 0.84206 | 0.86353 |
| Surviving hull voxels | 180,344 | 131,649 |

The estimated-minus-control mean is **+0.02147**, and six of eight held-out views improve. The estimated branch is worse on frames 23 and 13. After oracle center alignment, input-camera center RMS is 0.03423 relative to the annotated camera-radius RMS, and mean input forward-direction error is 1.505 degrees. VGGT's mean focal length is 382.719 pixels at 518-square input; NAVI's annotated focal length at that scale is 345.333 pixels. The annotated-camera control reproduces the earlier committed 0.84206 result exactly.

This result is a silhouette overlap on one selected object, using official held-out annotations, an oracle coordinate alignment, and segmentation masks frozen from a separate GPU model. It says nothing about surface detail, texture, editability, photorealism, or accuracy across arbitrary picture types. The protocol was frozen after prior third-object mask development, so this is an exploratory result rather than a blind generalization estimate. A real capture with no annotated cameras is still needed for the FYP product claim.

## Reproduction and evidence

1. `python scripts/package_navi_third_vggt.py`
2. Upload the package as a **private** Kaggle dataset; use `kaggle/navi_third_vggt/run.py` and its kernel metadata on a T4. Check the package manifest hash and that the dataset is private.
3. Put the resulting `navi_third_vggt_report.json` at `results/navi_third/vggt_gpu_v1/` and run `python scripts/evaluate_navi_third_vggt_camera.py`. The evaluator rejects a changed split, input package, SAM2 mask, GPU report contract, annotation, or earlier control result.

Raw GPU output: `evidence/navi_third_vggt_gpu_2026-09-25.json` (SHA-256 `9584278f1dff447e45851db6902c28e700813b30eafc03a252850490ea71b9eb`). It reports 2.72 seconds inference, 66.54 seconds total runtime, and 7.871 GiB peak PyTorch allocated VRAM. Full eight-view scores and hashes: `evidence/navi_third_vggt_camera_hull_2026-09-25.json`.
