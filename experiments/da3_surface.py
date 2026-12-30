"""Build a rotatable Gaussian surface from DA3 multi-view geometry."""

from bundle_trial import refine_depth
from focal_trial import depth_surface
from surface_trial import fit, gpu, weights


def reconstruct(
    inputs, geometry, use_exif=True, resolution=224, tolerance=0.0, gap_radius=0, gap_padding=2
):
    views = gpu(geometry["views"])
    ks = gpu(inputs["prior"] if use_exif else geometry["k"])
    images, masks = gpu(inputs["rgb"]) / 255, gpu(inputs["masks"])
    depth = refine_depth(geometry["depth"], [], inputs["masks"], images)
    data = {"bounds": geometry["bounds"], "masks": inputs["masks"]}
    records = depth_surface(
        data, views, ks, depth, margin=0.025, resolution=resolution, tolerance=tolerance,
        gap_radius=gap_radius, gap_padding=gap_padding,
    )
    maps = [weights(records, v, k) for v, k in zip(views, ks)]
    support = fit(records, maps, images, masks, smooth=True)
    return records, support
