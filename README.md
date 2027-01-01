<a href="https://hasnatkhan010.github.io/veriview3d/"><img src="docs/assets/cover.svg" width="100%" alt="VeriView3D — Four or five photos. A new point of view. Open the 3D studio."></a>

<p align="center">
  <a href="https://hasnatkhan010.github.io/veriview3d/"><strong>Enter the 3D studio</strong></a>  ·
  <a href="https://hasnatkhan010.github.io/veriview3d/#results"><strong>Explore the results</strong></a>  ·
  <a href="https://colab.research.google.com/github/HasnatKhan010/veriview3d/blob/main/notebooks/reconstruct.ipynb"><strong>Open in Colab</strong></a>  ·
  <a href="#run-locally">Run locally</a>
</p>

# VeriView3D

**Turn four or five photos of a stationary object into a 3D preview you can rotate.** Check your photos, fix the foreground masks and fit a Gaussian model on a GPU. Then look at the object from somewhere the camera never stood.

A little rhino gave us our hardest puzzle. In one photo you could count all four feet. In the other three they overlapped. How much space could we put back between them without making a foot disappear?

## Take the camera for a spin

[![A live Three.js camera with five selectable capture viewpoints](docs/assets/studio.png)](https://hasnatkhan010.github.io/veriview3d/)

[**Open the studio**](https://hasnatkhan010.github.io/veriview3d/) and choose **Build point cloud**. Switch from five views to four. Drag around the camera to find the surfaces that vanished. The simulation uses synthetic depth and works without a GPU notebook. **Open .splat** lets you inspect your own file as points in the browser. The file stays on your device.

## What happened to the rhino?

We let each input account for a small alignment error while fitting the legs. Then we removed those temporary shifts and checked the model against every original mask. If even one view loses foreground coverage, the solver keeps the earlier shape. It also requires fewer blocked gap pixels and fewer total silhouette errors.

| Across six rhino crops | Previous fit | Protected legs + ridge |
| --- | ---: | ---: |
| Pixels blocking the gaps ↓ | 1,374 | **1,093** |
| Missing foreground pixels ↓ | 3,441 | **2,651** |
| Extra foreground pixels ↓ | 3,579 | **3,068** |
| Silhouette overlap ↑ | 0.732 | **0.774** |

All six views improved on all three pixel counts. **Some feet still touch from behind.** Coverage counts cannot tell us whether every hidden surface is correct.

The five-photo flower paperweight posed a different challenge. Could we bring out the word *Peace*? Giving dark strokes more weight raised lettering edge F1 from **0.811 to 0.831** across four crops. High-frequency pixel error also rose from 19.08 to 19.47. The letters stand out more, but some strokes are still misplaced.

[**Compare every reserved view**](https://hasnatkhan010.github.io/veriview3d/#results) · [How the fit works](PROTECTED_DETAIL.md) · [Crop measurements](evidence/finish_crops.json)

<details>
<summary><strong>Full results · 24 reserved views · 28 configurations · 672 T4 renders</strong></summary>

Each NAVI object had eight reserved photos. The table shows the combined protected-leg and ridge preset, averaged across those eight views. Higher values mean closer agreement for these three measures.

| Object | Inputs | Foreground PSNR | Silhouette IoU | Edge F1 |
| --- | ---: | ---: | ---: | ---: |
| Lock box | 4 | 16.75 dB | 0.930 | 0.660 |
| Flower paperweight | 5 | 12.41 dB | 0.900 | 0.832 |
| Rhino | 4 | 12.46 dB | 0.806 | 0.639 |

The box and flower skipped the leg adjustment. The original strokes texture preserved color better on both. Use the [full measurements](evidence/finish_trial.json) to compare the three presets. These same three objects helped us choose settings. This is a development comparison, and results on new captures will vary. Use the output for visual inspection only.

Earlier experiments cover [feature matching and bundle adjustment](BUNDLE_TRIAL.md), [depth recovery](MULTIVIEW_TRIAL.md), [texture registration](TEXTURE_ALIGNMENT.md), [joint fitting](JOINT_GEOMETRY.md), [camera stability](POSE_STABILITY.md), [gap carving](CENTER_AND_GAPS.md) and [thin parts](THIN_DETAIL.md).

</details>

## Run locally

Use Python 3.11 or newer and Git.

```sh
git clone https://github.com/HasnatKhan010/veriview3d.git
cd veriview3d
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -e ".[test,research]"
python scripts/run_local_app.py
```

Open the [capture app](http://127.0.0.1:8000/). If the port is busy, run `python scripts/run_local_app.py --port 8011` and open [port 8011](http://127.0.0.1:8011/).

1. **Walk around the object.** Keep the lens, zoom and lighting steady. Include two low angles that show gaps between legs, and one sharp, nearly straight-on view of any lettering.
2. **[Check each photo](CAPTURE_OBJECT_BOX.md).** Draw a box around the entire object. Retake clipped or blurry views.
3. **[Review the masks](MASK_REVIEW.md).** Keep the background between feet and inside handles. The optional [private Kaggle worker](CAPTURE_JOB_WORKFLOW.md) can supply initial masks.

## Reconstruct on Colab

1. Approve every mask, enter the camera’s 35 mm equivalent focal length and choose **Download capture.npz**. Already have binary masks? Use the [folder instructions](MULTIVIEW_TRIAL.md#try-four-or-five-photos) and run `python scripts/pack_da3.py capture results/capture.npz`.
2. [**Launch the notebook**](https://colab.research.google.com/github/HasnatKhan010/veriview3d/blob/main/notebooks/reconstruct.ipynb) and choose a free T4 if available. Run the cells in order. The NPZ contains real image pixels. Upload only photos you have permission to process on Colab.
3. Choose **Protected + ridge** to try the final lettering pass or **Protected + strokes** for gentler texture. **Staged** keeps the earlier workflow. The [notebook](notebooks/reconstruct.ipynb) pins the solver revision.
4. Save and extract `result.zip`, then release the runtime. Open `model.splat` in the [studio](https://hasnatkhan010.github.io/veriview3d/) and keep `model.json` for diagnostics. Color support measures how much of the model was directly observed.

In a [prepared CUDA environment](MULTIVIEW_TRIAL.md#try-four-or-five-photos), the final command is

```sh
python experiments/reconstruct_da3.py capture.npz model.splat --mode original --refinement split --protect-legs --texture ridge
```

The [DA3-Large 1.1 checkpoint](https://huggingface.co/depth-anything/DA3-LARGE-1.1) is for noncommercial use under CC BY-NC 4.0.

## Two worlds you can visit

The train and the bonsai use hundreds of calibrated photographs. VeriView3D trained these scenes with gsplat, using camera initialization and points from the full captures. They demonstrate a separate workflow from the four- and five-photo tests.

| [Ride the railway · 301 photos](https://hasnatkhan010.github.io/veriview3d/railway/) | [Orbit the bonsai · 292 photos](https://hasnatkhan010.github.io/veriview3d/bonsai/) |
| --- | --- |
| [![Moving view of Western Pacific 713](docs/assets/standard-gsplat/trained-train.gif)](https://hasnatkhan010.github.io/veriview3d/railway/) | [![A pink tabletop bonsai in a reconstructed room](docs/assets/bonsai.png)](https://hasnatkhan010.github.io/veriview3d/bonsai/) |
| 263 training views · 38 reserved · 27.8 MB. [Training report](STANDARD_GSPLAT_BASELINE.md) · [Lite viewer](https://hasnatkhan010.github.io/veriview3d/railway/?lite=1) | 255 training views · 37 reserved · 8.1 MB. [Training report](BONSAI.md) · [Lite viewer](https://hasnatkhan010.github.io/veriview3d/bonsai/?lite=1) |

Drag to orbit, play a tour or pick a camera position. The full viewers use WebGL 2. Lite uses a software point preview. Railway is based on [Tanks and Temples](https://www.tanksandtemples.org/), Knapitsch et al. (2017). Bonsai is based on Mip-NeRF 360, Barron et al. (2022). [Credits and terms](THIRD_PARTY.md).

## Contribute

Run `python -m pytest -q` before opening a pull request. For reconstruction changes, report the input split, compute, per-view metrics and visible failures. Keep photos, credentials and checkpoints out of Git.

[Build the website](site/README.md) · [Design](DESIGN.md) · [Research](RESEARCH.md) · [Experiment log](EXPERIMENT_LOG.md) · [Report an issue](https://github.com/HasnatKhan010/veriview3d/issues/new)

Original code is licensed under [Apache 2.0](LICENSE). Datasets, checkpoints, examples and dependencies retain their [own terms](THIRD_PARTY.md).
