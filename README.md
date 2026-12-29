# VeriView3D

**Reconstruct a stationary object from four or five photos, then check how well it holds up from another angle.**

[Open the 3D studio](https://hasnatkhan010.github.io/veriview3d/) · [Compare real results](https://hasnatkhan010.github.io/veriview3d/#results) · [Run locally](#run-locally) · [Experiment archive](EXPERIMENT_GUIDE.md)

[![VeriView3D studio showing an orange camera and five selectable views](docs/assets/studio.png)](https://hasnatkhan010.github.io/veriview3d/)

Try **Build point cloud** in the studio, switch between four and five views, then rotate the camera to see missing surfaces. The demo uses synthetic depth. **Open .splat** previews positions and colors from your own file in the browser without uploading it.

For real photos, the local app checks your shots, lets you correct object masks and runs a separate GPU workflow to produce a rotatable Gaussian model.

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

Open [the capture app](http://127.0.0.1:8000/). Keep the object still, use the same lens and zoom, and move around it in even light. Keep enough detail in common between adjacent photos to recognize the same features.

| Step | What to check |
| --- | --- |
| [Capture](CAPTURE_OBJECT_BOX.md) | Draw a box around the whole object. Retake blurred or clipped views. |
| [Review masks](MASK_REVIEW.md) | Check narrow gaps, handles and protruding parts before approving the foreground. |
| [Reconstruct](CAPTURE_JOB_WORKFLOW.md) | Configure the GPU worker separately. Review what will be sent to the provider before starting a cloud job. |
| [Refine on Colab](FOCAL_TRIAL.md#refine-an-existing-capture) | Keep the original model and compare optional focal correction and depth carving. |

## How accurate is it?

The table compares the original model with the depth-carved version on **eight reserved views per object**. Foreground PSNR measures color agreement inside the object. Silhouette IoU measures outline overlap. Higher is better for both.

| NAVI object | Input photos | Foreground PSNR | Silhouette IoU |
| --- | ---: | ---: | ---: |
| Box with a handle | 4 | 12.47 → **15.28 dB** | 0.843 → **0.884** |
| Flower paperweight | 5 | 9.82 → **11.65 dB** | 0.736 → **0.820** |

Both measures improved on all 16 reserved views. Structural similarity declined in all 16. Thin handles can break, lettering can blur and floating fragments can appear. These tests used two development objects photographed with the same phone. Treat the output as a visual preview. Dimensions and hidden surfaces are unverified.

[Explore each view](https://hasnatkhan010.github.io/veriview3d/#results) · [Read the method](FOCAL_TRIAL.md) · [Inspect the raw measurements](evidence/focal_trial.json)

## More examples

<details>
<summary>Five-photo paperweight · real sparse reconstruction</summary>

![Five views of the original paperweight run](docs/assets/readme-results/paperweight-approved-five-views.png)

These are training views from the earlier approved-mask model. See the [mask review](MASK_REVIEW.md) and [resolution comparison](TRAINING_RESOLUTION.md).

</details>

<details>
<summary>Railway scene · 301 photos</summary>

![Trained railway model rendered along a saved path](docs/assets/standard-gsplat/trained-train.gif)

This separate [gsplat benchmark](STANDARD_GSPLAT_BASELINE.md) uses 263 training views and 38 reserved RGB views. All-capture camera initialization makes it a different test from the sparse object workflow.

</details>

## Contribute

Run `python -m pytest -q` before opening a pull request. For reconstruction changes, report the input split, compute, per-view metrics and visible failures. Keep photos, credentials and checkpoints out of Git. For the website, see the [Three.js build instructions](site/README.md).

[Design](DESIGN.md) · [Research goals](RESEARCH.md) · [Experiment log](EXPERIMENT_LOG.md) · [Report an issue](https://github.com/HasnatKhan010/veriview3d/issues/new)

Original code is licensed under [Apache 2.0](LICENSE). Datasets, models, example media and dependencies retain their [own terms and credits](THIRD_PARTY.md).
