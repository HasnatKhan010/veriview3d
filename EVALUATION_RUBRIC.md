# Two-person visual review rubric

Use this alongside the numeric held-out metrics in [`NEXT_EXPERIMENT.md`](NEXT_EXPERIMENT.md). It turns “recognizable and rotatable” into observations that a supervisor can inspect. The first real-phone gate uses **three preselected objects and eight reserved views each**; do not replace a failed object or view after seeing a render.

## Review packet for each object and method

Prepare the same eight held-out camera angles, 512-pixel crop, white background, and file naming for every method. Put a **render alone** on the first page for each angle, then the corresponding reference photo/mask and a silhouette overlay on the next page. Randomize method labels before the two students score. Keep the mapping key in the experiment record. Keep the original source photos in private storage; a defense deck can use team-owned photos or a dataset image only after its sharing terms are confirmed.

Each student scores independently **before discussion**. The author of a reconstruction may still score it, but record that relationship. Save the original individual forms, not just consensus. The model or the agent's visual impression is not a substitute for two human ratings.

| Field | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Object recognizability from render alone | Cannot identify the intended category | Plausible category only after seeing reference | Category clear, major shape imperfect | Category and major shape immediately clear |
| Main-part completeness versus reference | Main body absent or grossly wrong | At least one major part absent/distorted | All major parts visible, noticeable local error | Major parts and proportions match closely |
| Artifact severity | Severe floaters, holes or spikes dominate | Artifacts obscure a major part | Artifacts visible but do not hide major parts | No obvious artifact at normal viewing size |
| Surface detail | No useful detail | Blurred or visibly invented | Some real structure retained | Fine structure largely matches reference |

Record a separate **unobserved/back-side warning** (`yes/no`) when the render presents a surface not supported by input photos. That field is about evidence and should not be mistaken for ground-truth correctness. Mark `not assessable` if the held-out photo does not show that surface.

## Decision and reporting

For each view, the practical pass requires **recognizability ≥2, completeness ≥2, and artifact severity ≥2** from both students. Surface detail is reported but is not a hard gate for the first preview feasibility study. A disagreement remains a disagreement in the raw table; discuss it after independent scoring and publish both the original pair and any consensus. The object passes if at least six of its eight views pass and the local viewer opens a freely rotatable asset. The three-object phone gate passes if at least two objects pass. These thresholds are a project decision rule, **not** a statistical accuracy estimate or a promise of photorealism.

For every method report: the eight per-view ratings from both people, agreement count on each binary pass, the raw scores, the number of failed runs, and the paired PSNR/foreground PSNR/SSIM/IoU when reference cameras and masks justify them. Include representative failure frames and state whether cameras, masks, missing coverage, training artifacts, or unknown causes are suspected. Do not use reference photos to retune the same held-out gate and then call it untouched; establish a new evaluation set for a revised model.
