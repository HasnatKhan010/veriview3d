# Separating camera drift from texture blur

A turn in the previous staged solver could move the camera center even with zero translation parameters. This matters most when a camera is far from the normalized object. A small rotation can then produce a large orbit. A better fit to an input mask alone cannot tell us whether the camera moved correctly or compensated for a misplaced surface.

The [follow-up experiment](CENTER_AND_GAPS.md) tests a separate camera-center fit and checks for incorrectly filled background gaps.

## Use the new options

Follow the [capture and DA3 setup](MULTIVIEW_TRIAL.md) and use the same input order, masks and focal prior for both runs. The DA3 checkpoint has noncommercial terms.

```sh
python experiments/reconstruct_da3.py capture.npz stable.splat --refinement stable --texture guided
python experiments/reconstruct_da3.py capture.npz edge.splat --refinement stable --texture edge
```

Use guided color fitting for the more conservative result. Compare the edge option on detailed surfaces. The existing CLI defaults and the pinned handoff notebook are unchanged. Use this branch's experiment files to run the new options.

## What went wrong

We use world-to-camera matrices with center `C = -Rᵀt`. The previous solver updated `R` while applying an independent change to `t`. The original camera metric also refits a similarity transform between the predicted and annotated camera centers on every evaluation. When the centers move, the alignment itself can rotate. We kept this metric and added two checks.

- **Fixed frame** uses the similarity rotation fitted to the initial camera centers once.
- **Pairwise** compares `Rᵢ Rⱼᵀ` with the annotated relative orientation for each unordered pair. It is independent of a common rotation of the world axes.

The following comparisons use the original guided model and the previous staged model.

- **Flower paperweight** saw center-aligned error rise from 2.23° to 2.77°. In the fixed frame it changed only from 2.23° to 2.24°. Pairwise error improved from 3.56° to 3.27°. The apparent regression largely reflects how the new camera centers change the fitted alignment.
- **Rhino** saw pairwise error rise from 4.28° to 5.39° and fixed-frame error rise from 2.69° to 3.30°. The earlier [camera-only control](evidence/joint_trial.json) already had 3.67° center-aligned error, before moving any surface points. This is a real orientation regression even though the input outline improved.

## What changed

The new `stable` setting keeps the same camera warmup, displacement field, color loss and optimizer. It caps rotation corrections at 0.035 radians (about 2°) and blends the old translation update with a turn about the camera center. The latter permits motion along the original optical axis. The interpolation weight is 0.65 for every camera and object. Only translations are interpolated. The rotation remains a single rigid rotation. The model summary records actual center displacement separately from the explicit translation parameters.

The `edge` texture option uses the same registered input photos and spatial neighbors as guided fitting. It reduces diffusion between neighbors that already disagree in color and have strong photo support. Weak support brings the weights back toward uniform smoothing. The color guide stays fixed throughout the fit. Incorrect colors and noise can survive this operation too.

[SPARF](https://arxiv.org/abs/2211.11738) studies multi-view correspondence constraints for sparse, noisy poses. [DET-GS](https://arxiv.org/abs/2508.04099) explores edge-aware regularization for Gaussian reconstructions. These motivated the separation of pose diagnostics and edge preservation here. We used the project's existing geometry and RGB observations without training another network or importing either pipeline.

## Results

We reran all four settings on the same frozen surfaces. Camera errors are averaged per object and then across objects. Image scores average the same 24 reserved views.

| Fit | Aligned angle ↓ | Pairwise angle ↓ | Foreground PSNR ↑ | IoU ↑ | Edge F1 ↑ | Gradient MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original guided | 2.118° | 3.287° | 13.518 dB | 0.8710 | 0.6351 | 0.04631 |
| Previous staged + guided | 2.477° | 3.545° | 13.818 dB | 0.8739 | 0.6590 | 0.04585 |
| Stable + guided | 1.774° | 2.652° | 13.774 dB | 0.8747 | 0.6678 | 0.04583 |
| Stable + edge | 1.775° | 2.653° | 13.750 dB | 0.8746 | 0.6777 | 0.04633 |

The next table compares the previous staged fit with stable + edge. Both texture options use the same pose settings. Small pose differences between repeat runs come from numerical variation.

| Capture | Aligned angle ↓ | Relative angle ↓ | Center RMS / rig radius ↓ | Edge F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Box, 4 photos | 1.14° → 1.20° | 1.97° → 1.73° | 2.58% → 2.09% | 0.611 → 0.639 |
| Flower, 5 photos | 2.77° → 2.00° | 3.27° → 2.88° | 3.32% → 4.16% | 0.787 → 0.782 |
| Rhino, 4 photos | 3.53° → 2.13° | 5.39° → 3.35° | 1.94% → 3.04% | 0.580 → 0.613 |

The middle pivot reduced pairwise angular error on all three objects. It also reduced aligned error on the flower and rhino, at the cost of higher center errors on both. In the [locked-rotation control](evidence/rotation_trial.json), the pairwise angles stayed unchanged while the aligned angles moved. This confirms why both diagnostics matter.

Stable + edge beat the previous staged fit on interior edge F1 in 14 of 24 views, silhouette overlap in 14 and foreground PSNR in 7. Gradient error increased in 19. The edge option recovers some boundaries and can amplify noise. The box latch still stretches, the paperweight lettering remains soft, and the rhino's legs can merge. The optimizer can adjust existing points only. It cannot reconstruct unseen surfaces or split fused geometry.

## Reproduction

Use the [frozen input preparation](JOINT_GEOMETRY.md#reproduction) and extract `captures.zip` on the GPU. For each trial name below run `python experiments/benchmark_joint.py TRIAL` from the directory containing the inputs. Download and extract `TRIAL.zip` into `results/joint/` locally, then run `python scripts/score_joint.py TRIAL` with the local annotations and reference images.

| Trial | What varies |
| --- | --- |
| [rotation](evidence/rotation_trial.json) | Lock rotation or restrict it to 0.009 or 0.020 radians |
| [anchor](evidence/anchor_trial.json) | Turn about the optical center with three angle limits. The recorded `anchor: true` is now expressed as `pivot: 1.0` |
| [affinity](evidence/affinity_trial.json) | Edge-aware diffusion, stronger photo agreement or both |
| [hybrid](evidence/hybrid_trial.json) | Interpolate between the original and camera-centered updates |
| [stability](evidence/stability_trial.json) | Repeat the guided and staged controls and compare both new texture fits through the reconstruction functions |

All five trials used a free Colab Tesla T4. The 16 configurations produced 384 renders, each using eight reserved views per object. The reserved camera matrices stayed fixed in the initial world frame. Only the local scoring step accessed reserved photographs, masks and annotated input poses. GPU reductions can vary slightly between runs.

We selected the settings after comparing these development captures. The images and camera metrics measure different properties. Neither establishes accurate physical dimensions or generalization to unseen captures. The three objects use the previously selected DA3 modes. These runs start from saved surfaces and do not repeat depth inference.
