# Multiview generative-mesh feasibility pilot

The first Gaussian models are soft and the estimated-camera branch contains duplicate structure. A separate pretrained mesh generator may produce a crisper rotatable **shape**, but its missing surfaces can be invented. This is a complementary feasibility pilot on the existing NAVI rhino development scene, not evidence that four phone photos recover true geometry.

## Frozen inputs and model

- Use only the frozen four input images **6, 13, 14, 22** as masked RGBA crops. Do not mount the eight held-out photos in the inference job. Keep the same source object and source-data privacy policy.
- Use Tencent's [Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) 1.1B multiview **shape** model, source commit `f8db63096c8282cb27354314d896feba5ba6ff8a` and weight revision `3a761b539b29fe4ff64714813aa9560fd66f5de0`; use fp16, 50 inference steps, octree resolution 380, 20,000 chunks and seed 12345, as in the [official shape example](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/examples/shape_gen_multiview.py).
- Approximate input roles from annotated camera-center azimuth: `front=22`, `left=14`, `back=6`, `right=13`. Their azimuth differences are roughly cardinal, but elevations differ substantially. The role mapping is a diagnostic oracle and may harm this model's assumptions. Record it rather than quietly swapping roles after seeing the mesh.
- Export the mesh as `.glb` with no texture-generation model in the first run. Record vertices, faces, connected components, bounds, watertightness, runtime and allocated VRAM. Examine all sides for horns, legs, topology and invented details. A sharp silhouette alone does not validate appearance or hidden geometry.

This model's [checkpoint card](https://huggingface.co/tencent/Hunyuan3D-2mv) labels its license `tencent-hunyuan-community`, and its source headers describe noncommercial terms. Academic evaluation is the present purpose. Resolve model, dataset and generated-asset rights before public or commercial release. Model weights and generated media stay out of Git.

The generated mesh has its own coordinate frame. Do **not** compare its render PSNR, silhouette IoU or surface error with NAVI until alignment has been determined using the four inputs alone and frozen before consulting held-out references. If the untextured shape is promising, texture generation and registered held-out evaluation are subsequent, separate experiments. Neither should be portrayed as a direct replacement for the observed-view Gaussian benchmark without that evaluation.
