# Second NAVI object: real-photo camera transfer

The first NAVI rhino trial showed a large known-to-estimated camera gap and weak surface fidelity. This next study probes transfer to **one different real object** from the [official NAVI v1.0 collection](https://github.com/google/navi). It is an exploratory replication after seeing the rhino result, not a final independent test or a claim about all object categories.

## Rules declared before choosing or scoring images

`scripts/fetch_navi_second_scene.py` selects the **first non-rhino multiview scene in the official archive's order**, then saves only its images, masks and annotations in ignored `data/`. This source-order rule avoids choosing an object based on model output or visual appeal. The stream has byte and path limits; if the first eligible scene is incomplete, the attempt fails and is reported rather than silently switching scenes.

`scripts/select_navi_second_views.py` uses **only official annotation metadata**. It starts with the lowest-ID non-occluded training frame and greedily adds three training frames maximizing the smallest angular distance between camera-center directions, breaking ties by lower ID. It reserves eight disjoint non-occluded frames with the same angular rule, starting from the four inputs. No RGB image, mask content or reconstruction score enters this selection. The exact source annotation hash and IDs will be committed before GPU inference or heldout scoring.

Use the rhino's existing oracle-mask square crop at **1.5× foreground bounds**, resized to **512×512**, with intrinsics adjusted for crop and scale. The source masks make this a controlled camera experiment; segmentation remains untested. A four-input-only private VGGT job will estimate cameras from the RGB crops. Fit Sim(3) to the **four annotated input centers** for common gauge, then compare annotated-input and estimated-input **128³ mask visual hulls** on all eight reserved 512-pixel silhouettes using the same **5×5** projected-voxel dilation. The primary outcome is estimated-minus-annotated mean heldout IoU, with every view reported. Annotated heldout cameras and masks are for scoring only. No heldout photo is mounted in the GPU job.

The benchmark will not measure realistic appearance, a watertight mesh, or an end-to-end phone workflow. A second object improves breadth slightly but cannot support an all-category claim. All photos and model outputs remain ignored/private; only protocol, code and summary enter Git.
