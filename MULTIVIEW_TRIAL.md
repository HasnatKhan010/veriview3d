# Recovering surfaces lost to a single view

A four-photo rhino lost parts of its legs when the pipeline required every camera to agree on every point. Small errors in a mask, pose or depth can make one view cut away a real surface. We tested a limited exception with the same cameras, masks and depth estimates on each side of the comparison.

## Results on a free Colab Tesla T4

We ran eight configurations per object and rendered each from eight reserved cameras. The 192 renders use 24 distinct reference photographs. These are development cases. We inspected the results while designing the experiment.

The table compares the same two configurations across all objects. Both use 756-pixel inputs resized from the original photos, DA3 decoder poses and a 35 mm equivalent EXIF prior. Only the surface rule changes from strict to limited recovery.

| Object | Input photos | Silhouette IoU ↑ | Foreground PSNR ↑ | Interior gradient error ↓ | Contrast relative to reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lock box | 4 | 0.903 → 0.924 | 14.92 → 15.86 dB | 0.03033 → 0.02886 | 0.850 → 0.781 |
| Flower paperweight | 5 | 0.846 → 0.868 | 11.63 → 12.29 dB | 0.07014 → 0.06918 | 0.512 → 0.502 |
| Rhino | 4 | 0.684 → 0.791 | 8.76 → 11.70 dB | 0.04261 → 0.04062 | 1.231 → 1.220 |

Silhouette overlap increased in all 24 comparisons. The rhino kept more leg volume. The feet and horn still deform, the box lid has color streaks, and the lettering remains soft. On the box and paperweight the estimated contrast fell further below the reference. High contrast can also come from incorrect edges. Full-frame SSIM fell slightly on all three objects.

**What improved over previous work?** The [earlier optimized results](DETAIL_TRIAL.md) reached 15.93 dB on the box and 12.26 dB on the paperweight. The new fixed setting roughly matches these values. Selecting settings after scoring gave 16.25 dB on the box with `support_large` and 12.67 dB on the paperweight with `support_rays`. These are exploratory choices. The fixed configuration needs new captures for independent validation.

[Full measurements, frame IDs, camera errors and runtime](evidence/multiview.json)

## Why it works and where it fails

1. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/API.md) estimates cameras, depth and confidence jointly. We erode each foreground mask by two pixels and discard depths below its 20th confidence percentile. The cameras and foreground points share a common scale. Original phone focal length is an approximation and assumes no cropping or digital zoom.
2. The existing image-guided depth solver runs without sparse anchors. We carve a 224-cell longest-axis grid against the silhouettes and predicted free space. With strict carving, the most negative constraint wins.
3. Recovery tracks the two smallest constraints. One view can disagree by up to 12 pixel-equivalent units at 512 pixels, provided all others agree and a guided foreground depth is within 0.032 normalized scene units. A point must project in front of and inside every camera. This cannot fix several wrong poses.
4. The existing renderer fits colors for 100 iterations at 512 pixels. Recovery creates additional surface without additional photos. On the paperweight, the fraction of splats with direct color support fell from 60% to 51%. Unsupported colors start from the nearest supported point. This can smear textures even when the outline improves.

The archived VGGT rhino rig had 7.25° mean aligned rotation error. The new original-resolution estimate reached 2.69°. Preprocessing differs, so this is a diagnostic comparison. These runs do not add feature matching or bundle adjustment on top of DA3. The controlled comparison above isolates the recovery rule.

## Try four or five photos

This optional path uses the [DA3-LARGE-1.1 checkpoint](https://huggingface.co/depth-anything/DA3-LARGE-1.1) under CC BY-NC 4.0. Keep the model and private inputs outside Git. Use a stationary object, fixed lens and overlapping views. Put uncropped JPEGs or PNGs in `capture/images/` and matching binary PNG masks in `capture/masks/`. Use the same filename stem, upright dimensions and zero for background. Sort inputs by filename.

From the repository root on the local computer, run

```sh
python -m pip install -e ".[research]"
python scripts/pack_da3.py capture results/capture.npz
```

If EXIF is missing, supply the actual 35 mm equivalent with `--equivalent-mm`. The archive contains image pixels. Transfer only authorized inputs to the GPU.

In a fresh Colab GPU runtime with the repository checked out, place the archive in the repository root. Run the following commands from that directory. The setup downloads the upstream source and hash-checked checkpoint into the working directory. Use a disposable checkout.

```sh
python -m pip install scipy scikit-image opencv-python-headless Pillow
python experiments/setup_da3.py
python experiments/reconstruct_da3.py capture.npz model.splat
python experiments/reconstruct_da3.py capture.npz strict.splat --strict
```

Download the two splats and their JSON camera summaries before releasing the runtime. The studio's **Open .splat** control provides a point preview. The default for this experimental command is `--mode original`. Other modes include `decoder` and `rays` at 518 pixels, and `large` at 756 pixels upsampled from the 512-pixel input. Mode `rays` uses the model's ray pose solver. The local capture app is unchanged.

## Reproduce the benchmark

- Restore the [focal trial](FOCAL_TRIAL.md) packages and reference folders, the [rhino split](benchmarks/navi_rhino_v1.json) under `data/navi_rhino/`, and the archived VGGT report under `results/navi_rhino/vggt_kaggle/`. The rhino uses annotated input masks. The other captures reuse their existing masks. Images, masks and model outputs stay private.
- Locally run `python scripts/prepare_multiview.py` followed by `python scripts/prepare_native.py`. Copy only `inputs.zip` and `native.npz` from `results/multiview/` into the GPU working directory. Extract the zip there.
- After setup run `python experiments/infer_da3.py` then `python experiments/infer_native.py`. Download `predicted_native.json` locally as `results/multiview/predicted.json`.
- Run `python scripts/align_multiview.py` locally. This aligns each frozen rig to annotated input camera centers for scoring. Upload only `evaluation.json` from the output folder. Reserved RGB and masks remain local.
- Run `python experiments/benchmark_da3.py` and then `python experiments/benchmark_da3.py --extended` on the GPU. The first group includes a diagnostic named `native` that swaps in decoder intrinsics at rendering and carving time while retaining EXIF-normalized bounds. The extended group adds `original` and the three recovery variants. Only the renderer reads reserved camera matrices.
- Download both `renders.zip` and `support.zip` to `results/multiview/`. Keep both archives and extract the image folders there. Run `python scripts/score_multiview.py` locally. The scorer reads both manifests and checks the eight reserved filenames per method. GPU reductions can vary between runs.

The standalone rhino run also produced 120,340 splats with 73.1% direct color support. The benchmark was scored before adding an explicit camera visibility guard. Repeating the extended fits with the guard produced the same point counts and support fractions for all twelve fits.
