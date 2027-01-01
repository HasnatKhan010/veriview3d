# VeriView3D

**Reconstruct a stationary object from four or five photos, then check how well it holds up from another angle.**

[Open the 3D studio](https://hasnatkhan010.github.io/veriview3d/) · [Railway](https://hasnatkhan010.github.io/veriview3d/railway/) · [Bonsai](https://hasnatkhan010.github.io/veriview3d/bonsai/) · [Compare real results](https://hasnatkhan010.github.io/veriview3d/#results) · [Run locally](#run-locally) · [Reconstruct on Colab](#reconstruct-on-colab)

[![VeriView3D studio showing an orange camera and five selectable views](docs/assets/studio.png)](https://hasnatkhan010.github.io/veriview3d/)

Try **Build point cloud** in the studio, switch between four and five views, then rotate the camera to see missing surfaces. The demo uses synthetic depth. **Open .splat** previews positions and colors from your own file in the browser without uploading it.

For real photos, start with four or five overlapping views of a stationary object. The local app checks the photos and supports mask review. A separate GPU workflow produces a rotatable Gaussian model. **Research preview.** Thin parts may merge, lettering may blur and unseen surfaces may be incorrect. Do not use the output for measurements.

## Run locally

Use Python 3.11 or newer. From a terminal with Git installed, run

```sh
git clone https://github.com/HasnatKhan010/veriview3d.git
cd veriview3d
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -e ".[test,research]"
python scripts/run_local_app.py
```

If port 8000 is busy, run `python scripts/run_local_app.py --port 8011` and use [the alternate address](http://127.0.0.1:8011/).

Open [the capture app](http://127.0.0.1:8000/). Keep the object still, use the same lens and zoom, and move around it in even light. Keep enough detail in common between adjacent photos to recognize the same features.

| Step | What to check |
| --- | --- |
| [Capture](CAPTURE_OBJECT_BOX.md) | Draw a box around the whole object. Retake blurred or clipped views. |
| [Review masks](MASK_REVIEW.md) | Check narrow gaps, handles and protruding parts before approving the foreground. |
| [Kaggle worker](CAPTURE_JOB_WORKFLOW.md) | Configure the private segmentation worker if you need initial masks. The existing Kaggle reconstruction option remains available. |
| [Colab reconstruction](#reconstruct-on-colab) | Use approved masks or supply your own. The notebook runs staged camera and surface refinement with guided texture fitting. |

## Reconstruct on Colab

1. **Prepare one input file.** In the local mask review page, approve all four or five masks. Enter the original camera's 35 mm equivalent focal length, then choose **Download capture.npz**. Alternatively, if you already have binary masks, follow the [folder instructions](MULTIVIEW_TRIAL.md#try-four-or-five-photos) and run `python scripts/pack_da3.py capture results/capture.npz`. This route needs no Kaggle account.
2. **Run the [Colab notebook](https://colab.research.google.com/github/HasnatKhan010/veriview3d/blob/main/notebooks/reconstruct.ipynb).** Choose a fresh T4 runtime when available. Run the cells in order and select the NPZ file when prompted. The archive contains image pixels. Only upload authorized photos. The [DA3-Large 1.1 checkpoint](https://huggingface.co/depth-anything/DA3-LARGE-1.1) is licensed for noncommercial use under CC BY-NC 4.0.
3. **Inspect the model.** Extract `result.zip`, open `model.splat` in the studio for a local point preview and keep `model.json` with the model. The color support fraction counts directly observed Gaussians. It cannot establish geometry accuracy. Release the runtime after saving the download.

The [notebook source](notebooks/reconstruct.ipynb) pins the tested solver revision. To use the same settings in a prepared CUDA checkout, run

```sh
python experiments/reconstruct_da3.py capture.npz model.splat --mode original --refinement staged --texture guided
```

## How accurate is it?

The staged comparison uses **eight reserved photographs per object**. It starts from three previously selected depth models and compares guided texture fitting with the staged camera and surface update. The notebook uses a single input mode for new objects. These development results are not a guarantee for a new capture.

| Object | Input photos | Foreground PSNR ↑ | Silhouette IoU ↑ | Edge F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Lock box | 4 | 16.22 → **16.91 dB** | 0.928 → **0.931** | 0.567 → **0.612** |
| Flower paperweight | 5 | 12.63 → **12.79 dB** | 0.895 → **0.897** | 0.780 → **0.784** |
| Rhino | 4 | 11.70 → **11.75 dB** | 0.791 → **0.794** | 0.559 → **0.583** |

Foreground PSNR measures color agreement, IoU measures silhouette overlap and edge F1 checks whether interior edges occur near the photographed edges. Camera rotation estimates worsened for the flower and rhino in this staged run. The [follow-up experiment](POSE_STABILITY.md) explains the two different causes and tests a fix. [Read the limitations and all 11 configurations](JOINT_GEOMETRY.md) or [inspect the staged scores](evidence/staged_trial.json).

### Earlier matching and depth experiments

This earlier two-object study compared the original model with the matched, depth-optimized version.

| NAVI object | Input photos | Foreground PSNR | Silhouette IoU |
| --- | ---: | ---: | ---: |
| Box with a handle | 4 | 12.47 → **15.93 dB** | 0.843 → **0.912** |
| Flower paperweight | 5 | 9.82 → **12.26 dB** | 0.736 → **0.855** |

Compared with the [previous depth-carved model](FOCAL_TRIAL.md), the new method improved foreground PSNR in 15 of 16 reserved views and reduced edge error in 14. Some latch geometry still stretches, and the lettering remains soft. These tests used two development objects photographed with the same phone. Treat the output as a visual preview. Dimensions and hidden surfaces are unverified.

[Explore each view](https://hasnatkhan010.github.io/veriview3d/#results) · [Read the method](BUNDLE_TRIAL.md) · [Inspect the raw measurements](evidence/bundle_trial.json)

[Why do the latch and lettering still blur?](DETAIL_TRIAL.md) We tested 13 configurations. The optional compact output uses about 40% fewer points and reduced average edge error on both objects, with softer contrast. The sharper-looking filters also amplified misplaced detail.

[What happens when one photo cuts away a real surface?](MULTIVIEW_TRIAL.md) A new optional reconstruction command uses Depth Anything 3 and lets one view disagree slightly near a predicted surface. With the same settings on all three objects, silhouette overlap improved in all 24 reserved views. Latches, lettering and thin legs still show errors. This is a noncommercial research experiment, separate from the local app.

[Compare texture alignment and smoothing](TEXTURE_ALIGNMENT.md) on the same three objects. The optional `--texture guided` setting improved edge matching on 19 of 24 reserved views, with a slight drop in pixel accuracy. The default stays unchanged.

[Protect legs and sharpen dark lettering](PROTECTED_DETAIL.md) with `--refinement split --protect-legs --texture ridge`. In six reserved rhino crops, blocked gap pixels fell 20% and missing foreground fell 23% compared with the previous thin-part fit. Some feet still overlap. The lettering pass made strokes clearer but increased pixel error. Use `--texture strokes` if you prefer the previous texture.

[Compare lettering and thin legs](THIN_DETAIL.md) with `--refinement split --texture strokes`. Add `--thin-parts` for a second export. The letters looked clearer in four reserved crops. The rhino had 11% fewer blocked gap pixels across six crops, but some feet still overlap and more real foreground was lost. Both options are experimental.

[Check camera centers and gaps between parts](CENTER_AND_GAPS.md) with `--refinement split --texture edge`. This experimental preset estimates camera centers first and holds them fixed while refining orientations. Try `--gap-padding 4` on a second run to compare narrow openings. Inspect thin parts from several angles because an inaccurate mask can remove real geometry.

[Compare camera stability and edge detail](POSE_STABILITY.md) with `--refinement stable --texture guided` or `--refinement stable --texture edge`. The new solver limits how far the camera center moves when the viewing direction changes. It improved the flower and rhino rotation estimates over staged fitting. The box lost a little angular accuracy. Use the [16-setting comparison](POSE_STABILITY.md#results) to weigh the trade-offs.

## More examples

<details>
<summary>Five-photo paperweight · real sparse reconstruction</summary>

![Five views of the original paperweight run](docs/assets/readme-results/paperweight-approved-five-views.png)

These are training views from the earlier approved-mask model. See the [mask review](MASK_REVIEW.md) and [resolution comparison](TRAINING_RESOLUTION.md).

</details>

### Bonsai study · 292 photos

[![Pink tabletop bonsai reconstructed from the Mip-NeRF 360 capture](docs/assets/bonsai.png)](https://hasnatkhan010.github.io/veriview3d/bonsai/)

**[Open the Bonsai orbit](https://hasnatkhan010.github.io/veriview3d/bonsai/)** · 8.1 MB · WebGL 2

This project's [gsplat training loop](BONSAI.md) fitted 255 images and reserved 37 for comparison. The model reached 29.94 dB mean RGB PSNR before compression. Both many-photo examples use supplied camera calibration and points from the full capture. They demonstrate a separate workflow from the four- and five-photo experiments.

### Railway scene · 301 photos

**[Launch the live railway viewer](https://hasnatkhan010.github.io/veriview3d/railway/)** · 27.8 MB · WebGL 2

[![Open the Western Pacific 713 model in the interactive viewer](docs/assets/standard-gsplat/trained-train.gif)](https://hasnatkhan010.github.io/veriview3d/railway/)

Drag to orbit, play the camera tour or choose one of eight viewpoints. This separate [gsplat benchmark](STANDARD_GSPLAT_BASELINE.md) used 263 training views and 38 reserved RGB views with camera initialization from the full capture. The visualization is a research result derived from [Tanks and Temples](https://www.tanksandtemples.org/), Knapitsch et al. (2017). [Attribution and terms](THIRD_PARTY.md).

## Contribute

Run `python -m pytest -q` before opening a pull request. For reconstruction changes, report the input split, compute, per-view metrics and visible failures. Keep photos, credentials and checkpoints out of Git. For the website, see the [Three.js build instructions](site/README.md).

[Design](DESIGN.md) · [Research goals](RESEARCH.md) · [Experiment log](EXPERIMENT_LOG.md) · [Report an issue](https://github.com/HasnatKhan010/veriview3d/issues/new)

Original code is licensed under [Apache 2.0](LICENSE). Datasets, models, example media and dependencies retain their [own terms and credits](THIRD_PARTY.md).
