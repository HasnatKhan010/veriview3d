# VeriView3D Studio

Run `npm ci`, `npm run build` and `python -m http.server 8080 --bind 127.0.0.1 --directory dist` in this directory. The Pages workflow publishes only the files built in dist. It bundles Three.js and Public Sans with their licenses and reads the measured scores from the repository.

The studio renders an original procedural camera. Each virtual view supplies a color buffer and an exact depth buffer. Inverting the view projection gives a point per visible pixel. The simulation demonstrates occlusion with known poses and depth. Real photo inference still requires the separate reconstruction pipeline.

The file picker decodes positions, opacity and color from 32-byte splat records in browser memory. It does not upload files or reproduce anisotropic splat rendering.
