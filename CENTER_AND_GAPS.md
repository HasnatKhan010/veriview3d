# Camera centers and fused geometry

## What changed

The [previous study](POSE_STABILITY.md) found that allowing cameras to turn near their optical centers improved relative orientation. The flower and rhino still had larger camera-position errors. With a single update, the optimizer could partly compensate for a misplaced center by turning the camera or displacing a surface.

The optional `split` preset separates those operations. It estimates camera positions on the fixed input surface for 64 steps, limiting the orbital rotation to 0.020 radians. A second 64-step fit turns the cameras by up to 0.025 radians about their recovered centers with translation locked. The smooth displacement field starts after 36 steps of that second fit. Both passes use the input masks and RGB agreement. The output JSON records first-pass diagnostics under `geometry_fit.orbit`. The top-level `geometry_fit.center_shift` measures drift during the locked pass only.

A different failure occurs when a surface closes over a gap. The existing recovery rule allows one input to disagree by as much as 12 pixels near an observed surface. A narrow strip of visible background can disappear in that band. A smooth displacement of existing samples has limited ability to open the gap again.

The optional `--gap-padding` setting uses a disk of radius 24 pixels to close the 512-pixel input masks temporarily. Background pixels covered by that closing identify possible holes and concavities. The solver keeps a boundary allowance of two or four pixels, then excludes the rest of those pockets from recovery before extracting the surface. This uses the original masks as evidence. Poor masks can still cut away real parts.

## Try it

Use the [CUDA setup and packed capture](MULTIVIEW_TRIAL.md) with the experiment files from this revision. The DA3 checkpoint has noncommercial terms. Compare the same capture and input order.

```sh
python experiments/reconstruct_da3.py capture.npz split.splat --refinement split --texture edge
python experiments/reconstruct_da3.py capture.npz protected.splat --refinement split --texture edge --gap-padding 4
```

The default CLI settings and the pinned Colab handoff notebook are unchanged. Gap padding affects the tolerant reconstruction path only. The strict path already rejects a point contradicted by even one silhouette.

## Results on reserved views

| Setting | Center error ↓ | Aligned angle ↓ | Pairwise angle ↓ | Foreground PSNR ↑ | IoU ↑ | Edge F1 ↑ | Filled gaps ↓ | Missing foreground ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous stable + edge | 3.10% | 1.775° | 2.653° | 13.750 dB | 0.8746 | 0.6777 | 2,387 | 24,267 |
| Split + edge | 2.66% | 1.743° | 2.734° | 13.812 dB | 0.8754 | 0.6729 | 2,397 | 23,356 |
| Split + edge, 2 px | 2.66% | 1.773° | 2.782° | 13.761 dB | 0.8749 | 0.6755 | 2,330 | 23,814 |
| Split + edge, 4 px | 2.65% | 1.735° | 2.724° | 13.793 dB | 0.8752 | 0.6706 | 2,389 | 23,546 |

For camera centers, four-pixel padding brought the flower from 4.16% to 3.82% and the rhino from 3.04% to 1.93%. The box went from 2.09% to 2.20%. Foreground PSNR rose on 15 of 24 views, though the average edge score and pairwise rotation accuracy declined.

For gaps, try `--gap-padding 2`. This setting reduced incorrectly filled pixels from 197 to 192 on the box and from 2,135 to 2,082 on the rhino. The flower went from 55 to 56. The overall reduction was small, and the rhino lost 179 more foreground pixels. Edge F1 improved on 15 of 24 views but declined on average. The box latch still stretches, lettering remains soft and the rhino's legs can merge.

**Why keep these options experimental?** Deleting obstructing samples after fitting cleared some gaps but lost support around the legs. Rebuilding after fitting with strict silhouette agreement left just 1,835 filled gap pixels across the study, while missing foreground rose to 28,238 pixels and portions of a rear leg disappeared. A lower gap count alone can hide worse geometry. The post-fit rebuild and trimming variants remain benchmark controls.

Separately, we ran the single-capture command from scratch with split fitting, edge texture and four-pixel padding on a free T4. Four original-resolution rhino images produced 120,394 Gaussians. Five paperweight images in ray mode produced 158,283. Both models passed point-count, finite-coordinate and positive-scale checks. These runs test export and do not add reserved-view scores.

## How the comparisons work

Center error is the RMS distance between aligned input camera centers and annotated centers, divided by the mean distance from the annotated rig centroid. Smaller is better. The alignment is diagnostic and never changes the scoring cameras. We report the mean of the three object scores.

For each reserved image, we threshold reference and rendered alpha at 0.5. We count background pixels inside a morphological closing of the reference mask with a 49-pixel ellipse, excluding a two-pixel boundary band. A rendered foreground pixel in this region counts as an incorrectly filled gap. We also count all missing foreground pixels and all excess foreground pixels. This is a silhouette proxy for fusion. It cannot detect hidden connectivity, and concave edges can contribute. The rhino accounts for 4,465 of the 5,043 measured gap pixels.

All 14 settings used the same 24 reserved photographs, eight per object, giving 336 new renders on a free Colab Tesla T4. The [earlier control](evidence/stability_trial.json) was rescored locally for the new pixel counts. We used the same development captures for choosing and reporting settings. The results do not establish performance on new captures.

## Reproduction

1. Restore the inputs and reference splits from the [joint trial](JOINT_GEOMETRY.md#reproduction). Extract the input-only `captures.zip` on the GPU. Supply the four original rhino images in `rhino_native.npz` under the key `rgb`, in the same order as the packed capture. Locally this can be prepared with `np.savez_compressed("rhino_native.npz", rgb=np.load("results/multiview/native.npz")["rhino"])` using NumPy.
2. Run `python experiments/setup_da3.py` and `python experiments/prepare_carving.py` once on the GPU. These regenerate depth with the original large, ray and native input modes. The saved starting cameras and evaluation frame stay fixed. The maximum absolute matrix difference for regenerated input poses was zero on the box and rhino and 0.00445 on the flower.
3. For each trial below, run `python experiments/benchmark_joint.py TRIAL`. Download and extract the resulting `TRIAL.zip` under `results/joint/`. Run `python scripts/score_joint.py TRIAL` locally with the original references and annotations. Run the scorer on the previous `stability` archive to reproduce the control. Exact scores vary slightly with GPU reductions.
4. Within each trial and object, the benchmark reuses the same pose fit across variants with identical pose settings and initial surfaces. The first three trials below start on frozen surfaces. The clearance trial also uses this starting fit. The final trial applies gap protection to regenerated depth before fitting.

| Trial | Question |
| --- | --- |
| [centers](evidence/centers_trial.json) | How far should the first pass be allowed to move cameras? |
| [trim](evidence/trim_trial.json) | What happens if we delete surface points that obstruct input gaps after camera refinement? |
| [carving](evidence/carving_trial.json) | Does rebuilding from the fitted cameras fix gaps without losing foreground? |
| [clearance](evidence/clearance_trial.json) | How much does reducing the recovery band after fitting help? |
| [initial_gaps](evidence/initial_gaps_trial.json) | Does protecting narrow openings before fitting work better? |
