# Thin legs and small lettering

**Try the lettering pass first.** It leaves the fitted surface in place. If legs still blend together, make a second export with the local shape fit. Rotate both models and check the feet against your photos before keeping the second one.

Use the [experimental DA3 workflow](MULTIVIEW_TRIAL.md) with a prepared capture, foreground masks and a CUDA runtime. The examples use original-resolution input frames. For a ray-mode capture without an `original` array, pass `--mode rays` to both commands.

```sh
python experiments/reconstruct_da3.py capture.npz lettering.splat --refinement split --texture strokes
python experiments/reconstruct_da3.py capture.npz legs.splat --refinement split --texture strokes --thin-parts
```

The default command, notebook and local app are unchanged. For a new four- or five-photo capture, include two oblique angles where the legs visibly separate. Keep the whole object in frame and check that the mask preserves the background between feet. Give the lettering at least one focused, nearly face-on view.

## What changed

**Small text.** Averaging slightly displaced strokes softens them. A second alignment pass can also resample very fine marks. Starting from the [split camera and edge texture fit](CENTER_AND_GAPS.md), we project the original 512-pixel RGB observations onto visible samples without a second warp. The solver favors the view with the strongest projected support, rejects incomplete neighborhood coverage and downweights color disagreements. Twelve iterations transfer brightness residuals using 7-pixel then 3-pixel filters. The correction is capped at ±0.18 on a 0–1 scale. There is no OCR or generated text.

The frequency experiments draw on progressive detail fitting in [FreGS](https://arxiv.org/abs/2403.06908) and texture representation in [FACT-GS](https://arxiv.org/abs/2511.23292). This implementation uses spatial filters and the existing Gaussian colors.

**Legs.** Occlusion can make several feet project onto the same silhouette. A fused surface can fit those views even when its depth is wrong. The shape option finds protrusions lost when a scaled disk opens the input mask. It moves nearby samples with a smooth 22 × 22 × 22 displacement grid while keeping cameras fixed. The 55 optimization steps use coarse and fine silhouette errors and penalize lost coverage 2.5 times as heavily. Maximum displacement is 0.05 in normalized scene units. A capture without qualifying protrusions keeps its original geometry.

We also tested fitting separate supports, inspired by the thin-structure problem studied by [CurveFusion](https://arxiv.org/abs/2107.05284). Four RGB images leave substantial uncertainty about hidden cross-sections and contact points. Guessed supports and larger displacements produced misplaced or stretched feet. These alternatives remain benchmark controls. The local fit cannot reliably split a fused surface or recover an unseen leg.

## What the T4 measured

The same three NAVI objects used four box inputs, five flower inputs and four rhino inputs. We scored eight reserved views per object across 22 settings, including the control, for 528 renders. The benchmark reused the PR #50 surface and poses. Separate end-to-end CLI runs on the free Colab Tesla T4 exported 120,340 samples for the four-photo rhino and 158,283 for the five-photo flower. The flower correctly skipped shape correction.

| Measure | PR #50 | Strokes | Strokes + thin parts |
|---|---:|---:|---:|
| Letter edge F1 ↑ | 0.779 | 0.811 | 0.811 |
| Letter detail contrast relative to photo (target 1) | 0.629 | 0.748 | 0.748 |
| Letter high-pass absolute error ↓ | 18.07 | 19.08 | 19.08 |
| Leg silhouette IoU ↑ | 0.7247 | 0.7247 | 0.7319 |
| Blocked pixels out of 2,903 gap pixels ↓ | 1,546 | 1,546 | 1,374 |
| Missing leg foreground pixels ↓ | 3,227 | 3,227 | 3,441 |
| Extra leg foreground pixels ↓ | 4,083 | 4,083 | 3,579 |
| Full-view edge F1 ↑ | 0.6729 | 0.7046 | 0.7044 |
| Foreground PSNR in dB ↑ | 13.812 | 13.760 | 13.844 |
| Full-view silhouette IoU ↑ | 0.87544 | 0.87544 | 0.87488 |
| Gradient absolute error ↓ | 0.04630 | 0.04784 | 0.04769 |
| SSIM ↑ | 0.92876 | 0.92827 | 0.92800 |

**Interpretation.** Strokes are easier to distinguish, but some are displaced. Sharper edges increased pixel error. The combined fit cleared 172 blocked pixels while losing 214 more foreground pixels. Nearly half the measured gap remains blocked. Inspect the [per-view leg and lettering results](evidence/balance_crops.json) before choosing a preset.

We manually selected four lettering crops and six leg crops in reserved photographs. Each variant uses the same rectangles. The [scorer](scripts/score_thin_parts.py) matches lettering edges within a two-pixel radius and compares high-pass grayscale values in the reference interior. It measures blocked background from a 49-pixel morphological closing outside a two-pixel boundary band. Pixel counts are totals, crop scores are means, and full-view scores average 24 views. These references did not enter the fit. We did use them to select settings, so this is a development comparison on three objects. Only one had the leg failure.

## Reproduce the comparison

1. Follow [the previous trial](CENTER_AND_GAPS.md#reproduction) through `trim`. Keep `results/joint/trim.json`, the capture and evaluation files in `results/multiview`, and the three `{case}_split_edge.splat` GPU exports locally as `results/carve/{case}_split.splat`.
2. Run `python scripts/prepare_thin_trial.py`. Extract `results/thin/frozen.zip` in the GPU working directory. For the frequency trial also supply `results/multiview/native.npz` as `native.npz`. Keep reference RGB photos local.
3. Run `python experiments/benchmark_thin.py strokes` on the GPU. Extract `strokes.zip` under `results/joint` locally. Run `python scripts/score_joint.py strokes` then `python scripts/score_thin_parts.py strokes`. Repeat with the other trial names below.

| Trial | Question |
|---|---|
| [strokes](evidence/strokes_trial.json) | Does a second alignment help? Compare `source_fit` with `unaligned` for the first two columns. |
| [frequency](evidence/frequency_trial.json) | Do smaller corrections or higher resolution help? |
| [limbs](evidence/limbs_trial.json) | How much movement can the feet tolerate? |
| [supports](evidence/supports_trial.json) | Can separate cross-sections recover missing supports? |
| [contact](evidence/contact_trial.json) | Does attaching the supports improve the fit? |
| [stance](evidence/stance_trial.json) | Does changing support spacing help? |
| [balance](evidence/balance_trial.json) | How much motion helps with an extra penalty for lost coverage? The third column uses `balanced_05`. |

The [baseline crops](evidence/strokes_crops.json) and all other crop files use the corresponding trial name with a `_crops.json` suffix. The public evidence contains measurements only. The [third-party terms](THIRD_PARTY.md) apply to the research inputs and models.
