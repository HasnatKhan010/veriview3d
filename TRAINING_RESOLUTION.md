# Original-pixel training resolution comparison

This opt-in experiment changes Gaussian training to 1024 square pixels, reading original RGB and approved mask pixels. Camera/depth estimation, 512-pixel letterboxing, normalization, silhouette initialization, seed, 20,000 Gaussians, loss, optimizer rates and 3,000 steps retain the baseline settings. Cameras scale with the training image; rounded 512 content bounds and padding are scaled by an integer rather than independently re-rounded. The default remains 512.

Saved input RGB and comparison renders remain at 512, with the original comparison intrinsics. The report records native training dimensions, intrinsics and hashes of the original-pixel training arrays. Local validation recomputes those arrays and verifies the hashes. This is not upsampling the 512 training image.

Use the same five paperweight photos and approved revisions as completed job 7b9e08e9a6c349d091b6d77d29c90e80. Independently compare camera/depth and initial Gaussian arrays between runs before attributing any difference solely to resolution. Inspect both training renders and actual rotating assets. Do not treat training-view PSNR, white-background similarity or low loss as proof of accurate unseen geometry.

This change has no density control or pose refinement. Higher resolution is a hypothesis; sharper results remain unverified until the actual GPU comparison completes. Native output detail, stretching, blur and runtime all matter.

Submission job 3d977112a3924219aa6ac7443de0c063 uploaded the private dataset after a long connection stall, then lost the connection during SaveKernel. Its state is submission_unknown; no GPU execution is confirmed. Exact account listing found no matching notebook and the pull endpoint returned 403, so absence is not proven and the notebook has not been resubmitted. The SDK uploader had no explicit request timeout. Worker and recovery requests now bound connection/read waits; original upload bytes and mtime are retained when staging an existing package so SDK resumable-upload state remains usable.

The comparison script validates both jobs before scoring the same original-pixel reference masks, handles premultiplied RGB correctly, and checks exact saved camera/depth/initialization arrays. Its baseline-versus-itself execution is only a tool check, not 1024-result evidence.
