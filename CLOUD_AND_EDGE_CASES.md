# Cloud compute and edge-case strategy

Date checked: 23 September 2026. Availability may change; the hardware probe records the actual runtime on each experiment.

## Compute ladder

1. **Local CPU:** image checks, UI, dataset preparation, benchmark bookkeeping and geometry unit tests.
2. **Kaggle/Colab free GPU:** first five-view pose/depth and sparse reconstruction trials. Use short, restartable jobs and record actual GPU/VRAM. Kaggle documents a weekly quota; Colab says GPU type and usage limits vary.
3. **Paid Colab or rented GPU:** only after a pilot establishes that the chosen model needs specific memory or runtime. Obtain a GPU with enough VRAM for that model; buying more hours on an insufficient GPU does not solve out-of-memory failures.
4. **High-memory model comparison:** SAM 3D Objects officially specifies 32 GB VRAM. Treat it as an optional comparison unless such hardware is available.

Run `python scripts/probe_compute.py` inside every new environment and save its JSON output with experiment results. Do not store access tokens in notebooks or public repositories.

## Direct Kaggle execution from this workspace

The official Kaggle CLI is installed in the ignored `.venv` folder. The account owner must complete Kaggle OAuth once in a local terminal:

```powershell
& "D:\final year project\.venv\Scripts\kaggle.exe" auth login
```

After the owner completes sign-in, the project can submit a notebook using `kaggle kernels push`, check its status, and retrieve results through the CLI. Credentials remain in Kaggle's local CLI store, outside the repository; do not paste passwords or tokens into chat or notebooks. The account owner can revoke access later with `kaggle auth revoke`. No paid plan is needed to test the free GPU quota. The official Colab runtime API is beta and allowlisted, so the ordinary direct route for this project is browser interaction when available; direct CLI control is currently better supported by Kaggle.

## Input routing policy

| Input type | Expected handling | Primary claim? |
|---|---|---|
| Rigid opaque object with distinct texture and adequate views | Object reconstruction pipeline | Yes |
| Textureless object | Try mask/shape prior; report low geometric certainty | Stress test |
| Reflective, transparent, glossy, glass or metal | Diagnose likely failure; request diffuse lighting or extra capture | Stress test |
| Thin structures, holes, fur, hair | Report likely surface errors; do not promise watertight mesh | Stress test |
| Human body | Specialist body mesh branch with consent, separate validation | Optional branch |
| Clothing, faces, exact body measurements | Explain that a plausible body model is not an accurate scan | No |
| Animal, plant, vehicle, room, multi-object scene | Route only after a suitable backend and benchmark exist | Future branch |
| Four unrelated photos or moving object | Reject with specific reason | Quality gate |

For every category, measure completion rate and failure reason. A model that rejects an impossible five-photo case honestly can still provide a useful product outcome.

## Sources

- Colab FAQ: https://research.google.com/colaboratory/faq.html
- Kaggle GPU usage: https://www.kaggle.com/docs/efficient-gpu-usage
- SAM 3D Objects setup: https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md
- GaussianObject repository: https://github.com/chensjtu/GaussianObject
- SAM 3D Body repository: https://github.com/facebookresearch/sam-3d-body
- Kaggle CLI kernel commands: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- Kaggle CLI authentication: https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md
- Colab API availability: https://developers.google.com/colab/api/reference/rest
