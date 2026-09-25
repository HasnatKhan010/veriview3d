# Foreground selection: fixed-center SAM 2 pilot

## Frozen procedure

This development diagnostic tests the existing four reconstruction inputs per NAVI object without dataset masks, object crops or camera annotations. It is not a new-object test.

Protocol and scorer were committed in `b76f234` before inference. The private dataset contains eight full-frame RGB PNGs and a manifest. Photos were EXIF-oriented and resized to longest side 1024 with Lanczos; no mask informed preprocessing. No annotated masks, cameras or reserved images were mounted in the GPU job. `49973b4` shortened the dataset title after Kaggle rejected its length, without changing images/settings.

SAM 2.1 Tiny uses official source commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`. Each photo receives one positive center point. Of three candidates, the first maximum model-predicted IoU is selected; reference IoU never informs selection. Postprocessing is disabled; inference uses float32. Local scoring compares the predicted mask against the NAVI mask resized by nearest interpolation. The provisional gate required mean IoU ≥0.90 and every image ≥0.80; these are project thresholds, not validated user-success criteria.

## Completed result: gate failed

Private kernel `hasnatkhan010/veriview3d-navi-foreground-sam2`, version 1, completed on a Tesla T4 in **21.958 seconds** including setup/model download. Peak PyTorch allocated memory was **0.584 GiB**, not total GPU memory. Torch reported `2.10.0+cu128`. Checkpoint SHA-256: `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.

| Object / input frame | Whole-object mask IoU | Model-predicted IoU score | Center inside reference? |
|---|---:|---:|---|
| Rhino 6 | 0.002256 | 0.2665 | No |
| Rhino 13 | 0.967142 | 0.4272 | Yes |
| Rhino 14 | 0.024525 | 0.6794 | Yes |
| Rhino 22 | 0.000000 | 0.2988 | No |
| Paperweight 0 | 0.881342 | 0.7289 | Yes |
| Paperweight 11 | 0.577679 | 0.8701 | Yes |
| Paperweight 15 | 0.022020 | 0.7129 | Yes |
| Paperweight 13 | 0.019243 | 0.9325 | Yes |

Mean IoU: **0.248481 rhino**, **0.375071 paperweight**, **0.311776 overall**. Two of eight images exceed 0.80. A center prompt may miss the object or identify only a small part. In the inspected paperweight-13 comparison, the selected region covers a small decorative detail; most of the target is absent. The model's score concerns its prompted mask and must not be labeled whole-object accuracy or reconstruction confidence.

## Downstream shape consequence

Before opening predictions, `09ff547` froze a mask-only shape diagnostic: same 128³ grid, annotated cameras, existing oracle crop transforms, eight reserved masks and 5×5 point dilation. Predicted masks are resized to original dimensions, then processed through the unchanged crops. Empty hulls remain in the results.

| Object | Annotated-mask hull IoU | Center-SAM-mask hull IoU | Predicted-mask voxels |
|---|---:|---:|---:|
| Rhino | 0.78288 | **0.00000** | 0 |
| Paperweight | 0.90852 | **0.00000** | 0 |

Both annotated controls reproduced. These masks cannot replace the oracle masks in the current reconstruction. This controlled comparison retains annotated cameras and oracle crops; it is not an end-to-end phone result.

The next development step is explicit whole-object box prompting and visible mask review/correction. Follow-ups on these objects are post hoc development. This result does not establish that SAM 2 generally fails or that other prompting methods are ineffective.

## Reproduction and provenance

Run `scripts/package_navi_foreground.py`, execute `kaggle/navi_foreground/run.py` with the private input package, download to ignored `results/navi_foreground/gpu_v1/`, then run:

```powershell
python scripts/evaluate_navi_foreground.py
python scripts/evaluate_predicted_mask_hull.py
```

The downloaded report and all eight mask checksums passed before scoring. The Windows Kaggle download command returned a character-encoding error while retrieving the text log, after downloading the report and masks. JSON parsing and mask checksums passed. Numeric snapshots in `evidence/foreground_center_2026-09-25.json` and `evidence/foreground_center_hull_2026-09-25.json` preserve every case; photos, masks and comparison images remain ignored/private.

Model/API source: [official SAM 2 repository](https://github.com/facebookresearch/sam2). Cite Ravi et al., *SAM 2: Segment Anything in Images and Videos* (2024). NAVI data terms remain separate.
