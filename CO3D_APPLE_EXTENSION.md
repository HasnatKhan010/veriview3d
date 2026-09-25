# CO3D apple eight-view point-cloud diagnostic

The existing four-photo CO3D apple pilot produced a partial colored point cloud from input frames **40, 80, 120 and 160**. Before downloading or scoring more reference photos, `benchmarks/co3d_apple_eight_view_v1.json` fixes eight distinct reserved IDs: **1, 20, 60, 100, 140, 180, 190 and 200**. These are evenly spaced by file index as a simple coverage check; frame index is not a guarantee of angular separation. The same existing point cloud and predicted input cameras will be used without retraining or selecting a better-looking checkpoint.

The available mirror's compact camera annotation file lacks CO3D's foreground mask images. The current evaluator uses a red-pixel rule as a **heuristic proxy**, so its IoU cannot be described as an official CO3D silhouette score. We will report every reserved view, projected point count and mask size, and visually inspect the full set. The source is an unofficial mirror pinned to a commit; images and output stay ignored locally. Official CO3D documentation and redistribution terms must be checked before any publication of photos or derived media.

This is a point-projection diagnostic with four annotated input camera centers used for a Sim(3) gauge and annotated reserved cameras for scoring. It cannot establish a complete rotatable surface or an end-to-end phone workflow.
