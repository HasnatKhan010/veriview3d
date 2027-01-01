# VeriView3D Studio

Use Node 22 or later. Run `npm ci`, `npm test`, `npm run build` and `python -m http.server 8080 --bind 127.0.0.1 --directory dist` in this directory. The Pages workflow publishes only the files built in dist. It bundles Three.js and Public Sans with their licenses and reads the measured scores from the repository.

The studio renders an original procedural camera. Each virtual view supplies a color buffer and an exact depth buffer. Inverting the view projection gives a point per visible pixel. The simulation demonstrates occlusion with known poses and depth. Real photo inference still requires the separate reconstruction pipeline.

The file picker decodes positions, opacity and color from 32-byte splat records in browser memory. It does not upload files or reproduce anisotropic splat rendering.

The separate /railway/ route uses Spark with Three.js to render the 27.8 MB SPZ derivative. The build verifies the model SHA-256. The studio entry bundle does not import Spark or request the train. Camera presets are normalized display transforms from the fitted scene. Source images and training checkpoints are excluded. See [attribution and limitations](../THIRD_PARTY.md#railway-viewer-and-feature-matching).

The /bonsai/ route shares the WebGL renderer but fetches its own tour and 8.1 MB SPZ v3 file. Both routes require WebGL 2. Run the build and serve dist over HTTP. [Training and conversion](../BONSAI.md) · [Credits](../THIRD_PARTY.md#bonsai-study).

If WebGL 2 fails or the full model cannot load, the viewer switches to a CPU point preview. Add `?lite=1` to either scene link to open that mode directly. Use Full 3D to try the Gaussian renderer again. The fallback uses the same cameras and approximates color and footprint from the SPZ model. It loses view-dependent lighting and fine detail.

## Final comparison

[Results](https://hasnatkhan010.github.io/veriview3d/#results) reads the checked-in [crop rows](../evidence/finish_crops.json) and [full-view report](../evidence/finish_trial.json). Pixel counts use totals. Continuous metrics use unweighted means over the selected crops. The first chart compares the previous fit with protected legs + ridge. The second includes protected legs + strokes and the earlier experiments.

The illustrated cover and railway horizon are original SVG animations. Both honor reduced motion. The studio camera is interactive, and the sparse results use measurements only. Original photos and sparse model files stay outside the website.
