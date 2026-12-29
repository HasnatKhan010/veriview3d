# Bonsai study

VeriView3D trained a new Gaussian model from [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) Bonsai, a photographed tabletop tree. The [download script](experiments/get_bonsai.py) retrieves images and COLMAP calibration from a [pinned mirror](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/47327798ce937286baabff37929721c298d6348c/bonsai). No precomputed Gaussian asset is used.

## What the scores measure

We sorted the 292 filenames, reserved every eighth image starting at zero and fitted 255 RGB views. COLMAP camera estimates and 206,613 initial points and colors came from the complete capture. The 37 reserved views test appearance at known poses. They cannot establish how well the four-photo app estimates cameras.

The [training loop](experiments/train_bonsai.py) uses gsplat rasterization and adaptive densification, L1 color loss, degree-two spherical harmonics and 960 × 640 images. A free Colab Tesla T4 ran 7,000 iterations. Mean full-image RGB PSNR rose from 27.24 dB at step 2,000 to **29.94 dB** at step 7,000. The [final report](site/bonsai/provenance.json) records all 37 results before SPZ quantization. The [earlier snapshot](evidence/bonsai_2000.json) is included for comparison.

The browser loads 438,344 Gaussians in an 8.1 MB SPZ file. Compression, perspective and the WebGL rasterizer can change the image. The orbit is synthesized from camera directions. Close zooms and off-path views expose gaps, especially in the room beyond the table. This scene and the railway use different inputs, resolutions and evaluations. Their PSNR numbers do not rank the two engines.

## Repeat on a CUDA runtime

Start in an empty directory with the three experiment scripts below. Use a runtime with PyTorch, CUDA toolkit, NumPy, SciPy and OpenCV. The recorded run used PyTorch 2.14.1+cu130 and CUDA 13.0. Allow time for the initial CUDA build.

```sh
python -m pip install gsplat==1.5.3 pycolmap==4.2.1 plyfile==1.1.5 ninja
python get_bonsai.py
python train_bonsai.py
python export_bonsai.py
```

Copy `poses.npz`, `bonsai.ply` and `report7000.json` to `results/bonsai/` at the repository root. For a fresh build, write the conversion to a new file first and replace the scene file only when ready. Use SPZ version 3 for the bundled Spark decoder.

```sh
npx --yes @playcanvas/splat-transform@3.7.0 --spz-version 3 results/bonsai/bonsai.ply results/bonsai/new.spz
```

After placing that conversion at `site/bonsai/bonsai.spz`, run `python experiments/bonsai_tour.py`, then follow the [site instructions](site/README.md). Check the tour visually. GPU fitting and point counts can vary. Keep the source images, model checkpoint and PLY out of Git. See [credits](THIRD_PARTY.md).
