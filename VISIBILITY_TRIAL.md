# Where sparse reconstruction still loses detail

The new camera adjustment uses information from depth maps even where feature matching leaves a camera disconnected. On a free Colab Tesla T4 we tested 19 alternatives with the [same four and five photographs](BUNDLE_TRIAL.md) and rendered 304 comparisons. These are repeated development tests on two objects from one phone. The reserved images and masks stayed local. Their camera matrices were used only for rendering.

**Decision** — Keep the previous output as the default. Registration improved mean foreground PSNR for both objects but the average silhouette moved further from the photograph. Increasing edge contrast often emphasized the wrong details.

| Capture | Method | Foreground PSNR (dB) ↑ | Silhouette IoU ↑ | Edge error ↓ | Contrast ratio |
|---|---|---:|---:|---:|---:|
| Box | Previous | 15.934 | .91190 | .02789 | .729 |
| Box | Registered | 16.169 | .90458 | .02776 | .708 |
| Box | Registered + detail | 16.082 | .90458 | .02826 | .744 |
| Paperweight | Previous | 12.258 | .85495 | .06794 | .454 |
| Paperweight | Registered | 12.292 | .84823 | .06793 | .450 |
| Paperweight | Registered + detail | 12.158 | .84823 | .06881 | .476 |

The previous method is the 224-grid optimized result from [the detail study](DETAIL_TRIAL.md). The contrast ratio measures interior RGB gradient magnitude relative to the reference. It also responds to noise. Registration improved foreground PSNR on 10 of 16 views, but only four silhouettes improved. Adding mild detail raised contrast over the previous method on 15 views and reduced edge error on only two. A latch remains stretched and parts of the handle gap still fill in. The writing on the paperweight remains difficult to read.

## What the tests isolate

- **Visibility and gaps** — [Five comparisons](evidence/visibility.json) tested bounded depth completion, smoothing the carved field, and favoring more frontal observations. Smoothing increased box color support from 65% to 73% but reduced foreground PSNR. More coverage alone did not resolve the shape. The view-weighted fit approximates visibility by changing contribution weights during optimization. Final rendering uses the original physical weights.
- **Footprints** — [Five comparisons](evidence/optical.json) kept the surface coordinates fixed and varied projected width, thickness, opacity and diffusion. Wider translucent discs reduced edge error but softened texture. Some tests change multiple settings together, so they cannot identify an individual parameter as the cause.
- **Registration** — [Two comparisons](evidence/registration.json) used nearest surface points, color and normal rejection, a robust point-to-plane loss and a pose prior. Every camera can contribute. Unsupported cameras stay fixed. Six small linearized updates are bounded per parameter. No input-only test yet predicts whether a new camera fit will improve the silhouette. Depth and pose errors can compensate for one another.
- **Texture** — [Four comparisons](evidence/bands.json) separated local variation from differences between 13- and 128-point neighborhoods. Normal agreement reduces mixing across folds. The filter damps small fluctuations and boosts broader color differences. Labels ending in 28 or 52 specify the gain in hundredths. Stronger boosts also amplify errors where a color was projected onto the wrong surface.
- **Depth boundaries** — [Three comparisons](evidence/envelope.json) applied bounded morphological closing to measured depth valleys. Broad closing reduced box PSNR to 14.86 dB. A real thin handle and an erroneous protrusion can have similar depth profiles.

The design draws on [robust point-to-plane registration](https://www.open3d.org/docs/release/tutorial/t_pipelines/t_robust_kernel.html), [MCGS](https://arxiv.org/abs/2410.11394) and [FewViewGS](https://arxiv.org/abs/2411.02229). These experiments use original small-scale implementations and the existing renderer. They do not reproduce those complete systems.

## Try the optional export

Use the [matched capture setup](BUNDLE_TRIAL.md#run-on-your-own-capture) through the upload of `refine.npz`. Upload `experiments/registration.py` and `experiments/band_trial.py` to the same runtime folder as the existing experiment modules. Run `experiments/refine_registered.py` instead of the usual runner. Use a fresh output directory. The runner writes `registered_capture/registered.splat`, `registered_capture/registered_detail.splat` and the pose trace. The two models share geometry. Compare both against the standard export before choosing either.

The export function was run again from the frozen bundle results. Positions matched exactly and the mean absolute difference was below 0.00001 on a 0–255 RGBA scale. The [hashes](evidence/registration_exports.json) identify the measured outputs. The full matching stage was reused from the earlier trial.

## Repeat and inspect

Use the [prior benchmark setup](DETAIL_TRIAL.md#reproduce). Copy the current experiment modules into a single CUDA working directory. Run these scripts in order, keeping their intermediate splat files on the runtime. Extract the resulting archives into the named local subdirectories of `results/`.

| Script | Archive | Directory |
|---|---|---|
| visibility_trial.py | vis.zip | visibility |
| footprint_trial.py | optical.zip | optical |
| registration_trial.py | registration.zip | registration |
| band_trial.py | bands.zip | bands |
| envelope_trial.py | envelope.zip | envelope |

Run `python scripts/score_visibility.py visibility` locally and repeat with each directory name. With the earlier detail trial renders still present, run `python scripts/inspect_visibility.py` and open `results/Visibility-review.html` in a browser. The comparison file embeds the reference photographs and should stay local.
