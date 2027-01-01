"""Check a proposed deformation in the original input cameras before accepting it."""

import numpy as np
from mask_gaps import gap_clearance


def improves(before, after):
    """Require every view to retain foreground count and reduce total gap and mask errors."""
    a, b = np.asarray(before), np.asarray(after)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError("Expected per-view missing, extra and blocked counts")
    return bool(
        np.all(b[:, 0] <= a[:, 0])
        and b[:, :2].sum() < a[:, :2].sum()
        and b[:, 2].sum() < a[:, 2].sum()
    )


def counts(records, inputs, views):
    from surface_trial import gpu, weights

    rows = []
    for view, k, mask in zip(views, inputs["prior"], inputs["masks"], strict=True):
        pixel, _, mass = weights(records, gpu(view), gpu(k))
        opacity = mass.new_zeros(mask.size).index_add_(0, pixel, mass)
        covered = (opacity.reshape(mask.shape) > 0.5).cpu().numpy()
        gap = gap_clearance(mask, 24, 2) < 0
        rows.append(
            [int((mask & ~covered).sum()), int((covered & ~mask).sum()), int((covered & gap).sum())]
        )
    return rows


def protected_fit(
    records,
    inputs,
    views,
    *,
    motion=0.10,
    recall=2.5,
    preserve=2.0,
    gap=1.5,
    shift=20.0,
    rigidity=6.0,
):
    from branch_fit import deform

    candidate = records.copy()
    candidate["xyz"], report = deform(
        records["xyz"],
        inputs,
        views,
        limit=motion,
        recall=recall,
        preserve=preserve,
        gap=gap,
        shift=shift,
        rigidity=rigidity,
    )
    if not report["max_motion"]:
        return candidate, {**report, "accepted": False, "reason": "no separated supports"}
    # Only the optimizer sees the nuisance translations. Compare the actual splats
    # without them so that a good shifted fit cannot mask a worse export.
    before = counts(records, inputs, views)
    after = counts(candidate, inputs, views)
    accepted = improves(before, after)
    report.update(accepted=accepted, before=before, proposed=after)
    return candidate if accepted else records.copy(), report
