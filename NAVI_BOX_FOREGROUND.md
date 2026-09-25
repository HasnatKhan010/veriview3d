# Whole-object box prompts: exploratory foreground follow-up

The [fixed-center trial](./NAVI_FOREGROUND.md) failed: only 0.311776 mean mask IoU, and its two four-mask hulls were empty. This follow-up keeps the same eight original NAVI input photographs, SAM 2.1 Tiny checkpoint, float32 T4 inference, local reference masks, crops, cameras, grid and heldout scoring. It changes the prompt to a rough box around the whole object and asks SAM for one mask. Both prompt type and mask decoding change, so their separate effects are not identified.

The eight boxes in `benchmarks/navi_foreground_boxes_v1.json` were placed by the agent from displayed full RGB photographs **after** inspecting the center-prompt failures, including one reference comparison overlay. This is informed, post hoc development on the same two objects. It is not an untouched test, a model that finds the object automatically, or evidence that ordinary users will draw good boxes. No reference masks, camera annotations, crops or reserved photographs were included in the private GPU dataset. Protocol and box coordinates were committed as `2f0e578` before box inference. No prompt was adjusted after scoring.

The private Kaggle dataset `hasnatkhan010/veriview3d-navi-box-foreground-inputs-v1` was verified private. Kernel `hasnatkhan010/veriview3d-navi-box-foreground-sam2`, version 1, completed on a Tesla T4 in **21.841 seconds** including setup and download, with **0.584 GiB peak PyTorch allocated memory** (not total GPU memory). The official checkpoint SHA-256 matched the first trial: `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.

## Measured result

| Object / input frame | Box-prompt whole-object IoU | Center-prompt IoU |
|---|---:|---:|
| Rhino 6 | 0.955168 | 0.002256 |
| Rhino 13 | 0.972785 | 0.967142 |
| Rhino 14 | 0.974498 | 0.024525 |
| Rhino 22 | 0.959116 | 0.000000 |
| Paperweight 0 | 0.969083 | 0.881342 |
| Paperweight 11 | 0.969132 | 0.577679 |
| Paperweight 15 | 0.931644 | 0.022020 |
| Paperweight 13 | 0.976472 | 0.019243 |

Box-prompt mean IoU was **0.965392** on rhino, **0.961583** on paperweight, and **0.963487** across all eight. Minimum was **0.931644**. The predeclared provisional gate (mean ≥0.90, every image ≥0.80) passed on these development images. In inspected comparisons, a few small object patches are still missing, notably the paperweight's reflective flower center; the good aggregate should not erase those local errors.

In the previously frozen mask-only hull test, predicted masks produced nonempty hulls. The comparison uses annotated cameras, the same oracle crops and the same eight reserved views; it isolates replacement of input masks under those controls.

| Object | Annotated-mask hull mean IoU | Box-SAM-mask hull mean IoU | Predicted-mask voxels |
|---|---:|---:|---:|
| Rhino | 0.78288 | **0.78458** | 12,688 |
| Paperweight | 0.90852 | **0.91146** | 21,215 |

The tiny positive silhouette differences are renderer/rasterization outcomes, not evidence that predicted masks are more correct than annotations. This does not fix estimated-camera errors, blurry appearance, hidden surface geometry, or the need to select and review the object in each uploaded photo. A new-object and real-phone study must evaluate completion and mask failures without using reference data to place prompts.

## Reproduce and verify

Run `python scripts/package_navi_foreground.py --box-prompts`, execute the box Kaggle kernel with that private package, download all mask PNGs and its report to ignored `results/navi_foreground_box/gpu_v1/`, then:

```powershell
python scripts/evaluate_navi_foreground.py --box-prompts
python scripts/evaluate_predicted_mask_hull.py --box-prompts
```

The local scorer checks all eight source/package/prediction checksums, exact box prompts, single-mask choice, model and checkpoint provenance before computing IoU. The annotated-mask hull controls reproduced exactly. Every per-view result is in the numeric-only [mask snapshot](./evidence/foreground_box_2026-09-25.json) and [hull snapshot](./evidence/foreground_box_hull_2026-09-25.json). Photos, model weights, mask images and visual comparisons remain ignored/private. The Windows Kaggle download CLI again returned a text-log encoding error after writing the complete report and mask files; all masks passed checksum validation.
