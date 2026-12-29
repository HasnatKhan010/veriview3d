# Texture alignment from four or five photos

The most visible remaining defects have two different causes. A small offset between image observations can double an edge. Missing or misplaced geometry can put color on the wrong surface altogether. This experiment freezes the 3D model and cameras, then changes only color fitting.

## Try it on a capture

Use the [DA3 setup and capture packer](MULTIVIEW_TRIAL.md). The same noncommercial checkpoint terms apply. Run one of these commands on a CUDA machine in the prepared directory.

```sh
python experiments/reconstruct_da3.py capture.npz original.splat
python experiments/reconstruct_da3.py capture.npz aligned.splat --texture aligned
python experiments/reconstruct_da3.py capture.npz guided.splat --texture guided
python experiments/reconstruct_da3.py capture.npz detail.splat --texture both
```

- **Baseline** keeps the existing fit and remains the default.
- **Aligned** estimates small corrections between each input photograph and the current rendering from its input camera. This had the smallest average interior gradient error of the four options.
- **Guided** also reduces smoothing where the photographs show local contrast and the projected colors agree. Start here for a conservative comparison.
- **Both** combines registration with globally reduced smoothing. It recovers more edges but can strengthen streaks and double contours.

The JSON beside each model reports the texture option and per-input displacement statistics. A pixel counts as moved above 0.05 pixels. The reported mean is over moved pixels. This is an experimental command separate from the capture app.

## What changed in the images?

We tested 10 settings on three NAVI objects with a free Colab Tesla T4. Each setting used the same 24 reserved views, giving 240 renders. The table shows mean edge F1 for each object and mean foreground PSNR across all views.

| Fit | Box · 4 photos | Flower · 5 photos | Rhino · 4 photos | Foreground PSNR |
|---|---:|---:|---:|---:|
| Baseline | 0.551 | 0.762 | 0.554 | 13.540 dB |
| Aligned | 0.549 | 0.766 | 0.555 | 13.543 dB |
| Guided | 0.567 | 0.780 | 0.559 | 13.518 dB |
| Reduced smoothing alone | 0.589 | 0.799 | 0.556 | 13.477 dB |
| Both | 0.591 | 0.802 | 0.556 | 13.483 dB |

**Most of the edge gain came from reducing smoothing.** Alignment by itself reduced average gradient error for each object, with a small effect on edge F1. Guided improved F1 on 19 of 24 views and Both on 20 of 24. Compared with the baseline, both options slightly increased mean gradient error and decreased foreground PSNR. The high-resolution fit using 756-pixel input photos improved some box edges but hurt rhino F1. We kept the normal 512-pixel fit.

The text on the paperweight is still soft. The box latch stretches across the wrong surface and the rhino has malformed legs. Changing colors cannot repair those shapes. These are development examples, with settings compared after scoring. The results do not establish performance on new objects.

## How the experiment works

[Zhou and Koltun's color map optimization paper](https://3dvar.com/Zhou2014Color.pdf) motivates correcting how images map to a surface. Here the implementation uses OpenCV DIS optical flow in both directions with the original input poses fixed. Only pixels with high coverage inside an eroded mask qualify. A shift must be at most four pixels at 512 resolution, agree with the return path within 0.8 pixels and lower the local RGB residual. All others retain their original coordinates. The model then fits colors against the resampled input observations. A wrong initial rendering can still bias correspondence.

The guided fit estimates local luminance variation in a 5×5 window entirely inside the input mask. It accumulates contrast and color agreement per splat using the renderer's visibility weights. It reduces the existing diffusion coefficient by up to 80% with strong support. The `selective` comparison uses stronger diffusion for weakly supported points. Neither method fills in unseen detail from a generative model.

**Scoring.** Evaluate premultiplied renders over white. Exclude a five-pixel band around the reference silhouette and detect grayscale Canny edges after a small Gaussian blur. Precision measures how often a rendered edge is near a reference edge. Recall measures the reverse. We use a 5×5 elliptical neighborhood, take the harmonic mean per photo and then average across photos. This allows small displacement and does not enforce one-to-one matches. Dense texture can inflate the score. The existing RGB, contrast and gradient metrics provide additional checks. The benchmark asserts unchanged positions, rotations, scales and opacity. The scorer tolerates at most four one-level alpha rounding differences per view from GPU accumulation.

## Reproduce the study

1. Restore the [multiview trial](MULTIVIEW_TRIAL.md) outputs. Save `box_support_large.splat`, `flower_support_rays.splat` and `rhino_support.splat` in `results/multiview/`. These are the three earlier example models selected after scoring. This comparison uses a fixed model per object.
2. Locally run `python scripts/prepare_texture_trial.py`. Extract `results/texture/captures.zip` into the GPU working directory. Copy `results/multiview/native.npz` there for the high-resolution study. Only upload authorized inputs. The archive contains input pixels, fitted models and camera matrices. Reserved photographs and masks remain local.
3. From the GPU checkout run `python experiments/benchmark_texture.py`, then repeat with `--high` and `--guided` separately. The evaluation cameras are used only to render the fitted models. The T4 run used PyTorch 2.14.1+cu130 and OpenCV 4.14.0. Local edge scoring used OpenCV 5.0.0. Versions and GPU accumulation order can affect measurements.
4. Extract all three output archives into `results/texture/` locally. Run `python scripts/score_texture_trial.py`, then repeat with the positional arguments `texture_high` and `texture_guided` separately. Each report includes per-photo measurements and the input and reserved frame IDs.

[Base results](evidence/texture_trial.json) · [Higher-resolution inputs](evidence/texture_high_trial.json) · [Guided smoothing](evidence/texture_guided_trial.json)
