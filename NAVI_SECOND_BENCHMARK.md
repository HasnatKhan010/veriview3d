# Second NAVI object: real-photo camera transfer

The first NAVI rhino trial showed a large known-to-estimated camera gap and weak surface fidelity. This next study probes transfer to **one different real object** from the [official NAVI v1.0 collection](https://github.com/google/navi). It is an exploratory replication after seeing the rhino result, not a final independent test or a claim about all object categories.

## Rules declared before choosing or scoring images

`scripts/fetch_navi_second_scene.py` selects the **first non-rhino multiview scene in the official archive's order**, then saves only its images, masks and annotations in ignored `data/`. This source-order rule avoids choosing an object based on model output or visual appeal. The stream has byte and path limits; if the first eligible scene is incomplete, the attempt fails and is reported rather than silently switching scenes.

`scripts/select_navi_second_views.py` uses **only official annotation metadata**. It starts with the lowest-ID non-occluded training frame and greedily adds three training frames maximizing the smallest angular distance between camera-center directions, breaking ties by lower ID. It reserves eight disjoint non-occluded frames with the same angular rule, starting from the four inputs. No RGB image, mask content or reconstruction score enters this selection. The exact source annotation hash and IDs will be committed before GPU inference or heldout scoring.

Use the rhino's existing oracle-mask square crop at **1.5× foreground bounds**, resized to **512×512**, with intrinsics adjusted for crop and scale. The source masks make this a controlled camera experiment; segmentation remains untested. A four-input-only private VGGT job will estimate cameras from the RGB crops. Fit Sim(3) to the **four annotated input centers** for common gauge, then compare annotated-input and estimated-input **128³ mask visual hulls** on all eight reserved 512-pixel silhouettes using the same **5×5** projected-voxel dilation. The primary outcome is estimated-minus-annotated mean heldout IoU, with every view reported. Annotated heldout cameras and masks are for scoring only. No heldout photo is mounted in the GPU job.

The benchmark will not measure realistic appearance, a watertight mesh, or an end-to-end phone workflow. A second object improves breadth slightly but cannot support an all-category claim. All photos and model outputs remain ignored/private; only protocol, code and summary enter Git.

## Frozen second scene and split

The bounded stream reached `paper_weight_flowers_showpiece/multiview-02-pixel_6pro` after **614,840,320** compressed bytes. It extracted **20** annotated photos and matching masks, and stopped after that first non-rhino multiview scene. The untouched annotations hash to SHA-256 `883e89a098cdc0bf46db59a7d6eeb40fdf6e34709696b9f2b56b2905510b0be1`. Running the camera-metadata-only selection rule produced input IDs **0, 11, 15, 13** (all official train) and reserved IDs **10, 12, 4, 7, 9, 2, 19, 18** (six train, two validation). `benchmarks/navi_second_v1.json` commits this exact split, source, crop, model and hull settings before any GPU inference or reserved-view score. The original photos have not been used to choose the split.

**Kernel slug correction before scoring:** Kaggle created the kernel under `hasnatkhan010/veriview3d-navi-second-object-vggt` from its title, despite the shorter requested ID in the initial metadata. The benchmark and local kernel metadata were corrected to that actual slug after the private camera job was submitted but before its output or any reserved view was scored. No source image, split, model or metric rule changed.

## Completed input-only camera and reserved-view hull result

The Kaggle dataset `hasnatkhan010/veriview3d-navi-second-four-view-v1` was verified **private** and listed only `manifest.json` and the four input crops `rgb_000.png`, `rgb_011.png`, `rgb_013.png`, `rgb_015.png`. No heldout photo or heldout camera annotation was uploaded. The private T4 camera kernel version 1 completed with `overall_status: ok`; model inference took **3.01 s** after setup, the full script **63.05 s**, and peak **PyTorch allocated** GPU memory was **7.871 GiB** (not total process VRAM). Its four-input-center normalized RMS after oracle Sim(3) was **0.06408**, and average input-forward error **5.23°**. These are in-sample camera diagnostics, not reserved-view reconstruction scores.

A later [focal-only oracle intervention](./NAVI_PAPERWEIGHT_FOCAL.md) raised the estimated-camera hull only **0.73275→0.74369** IoU with exact annotated input focal, still far below the **0.90852** annotated-camera control. This follow-up used no new GPU inference and does not provide a calibrated-phone solution.

The local evaluator checked the exact annotation hash, split, no-heldout promise and reproduction of those input camera diagnostics before touching the eight reserved masks. It used the frozen 128³ grid and 5×5 projected-voxel rasterizer in both branches.

| Input-camera branch | Mean eight-view silhouette IoU | Surviving voxels |
|---|---:|---:|
| Annotated poses and intrinsics | **0.90852** | 24,582 |
| VGGT estimated poses and intrinsics | 0.73275 | 16,109 |

The predeclared estimated-minus-annotated contrast is **−0.17577**, with **0/8** reserved views improving. Per-view differences for IDs **10, 12, 4, 7, 9, 2, 19, 18** are **−0.22180, −0.05284, −0.13372, −0.19372, −0.15247, −0.24692, −0.16903, −0.23565**. The view 18 overlay shows a broad missed region on the right of the object, while the annotated branch largely overlaps the reference. The estimated cameras also change hull carving, so this is a **combined camera/intrinsics/initialization effect**, not a pure pose error measurement.

This paperweight scene contains a painted flower relief and glittering central detail. It is a second real object category, but silhouette IoU cannot measure those visual details, a complete surface, or an editable mesh. Both branches use oracle input masks and annotated input camera centers for gauge alignment; reserved cameras/masks are oracle evaluation labels. The eight scores do not validate ordinary uncalibrated phone capture. Full JSON and overlays remain ignored in `results/navi_second/hull_v1/`.

After accessing the private camera output, reproduce with:

```powershell
python scripts/fetch_navi_second_scene.py
python scripts/select_navi_second_views.py
python scripts/prepare_navi_second.py
python scripts/package_navi_second_kaggle.py
python scripts/evaluate_navi_second_hull.py
```
