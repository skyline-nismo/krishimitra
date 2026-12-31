# KrishiMitra (INR 0)

KrishiMitra screens photos of individual crop leaves and returns `healthy`, `possible_disease`, or `uncertain`. The PlantVillage model candidate covers **33 release-eligible classes across 9 crops**: apple, bell pepper, cherry, corn (maize), grape, peach, potato, strawberry, and tomato. Live scans require the approved model release.

The React, Vite, and TypeScript frontend uses a FastAPI backend with ONNX Runtime on CPU, one inference worker, and a bounded scan queue. The container serves the frontend and API from one origin. The project targets INR 0 with local tools and an optional Render free web service.

## Measured PlantVillage results

The [model card](docs/model-card.md) reports these calibrated results for the full 38-class candidate. It also includes per-crop precision and recall.

| Calibrated metric | Validation | Held-out test |
| --- | ---: | ---: |
| Macro F1 | 0.981907 | 0.989128 |
| Answered coverage | 99.2731% (5,326 / 5,365) | 99.6934% (10,406 / 10,438) |
| Error among answered | 0.8074% | 0.5478% |
| False-healthy count / labelled diseased | 2 / 3,876 | 0 / 7,641 |
| False-healthy rate | 0.000516 | 0.0 |
| False-healthy rate, Wilson 95% CI | [0.000142, 0.001880] | [0.0, 0.000502] |

These measurements apply to single leaves photographed under controlled PlantVillage studio conditions. Independent field evaluation is pending. Do not use KrishiMitra as a substitute for clinical or field diagnosis.

## Run locally on Windows

Use PowerShell 7, Git, uv, and Node.js 24 with npm. From the repository root, start the API.

```powershell
uv python install 3.14
uv sync --locked
uv run krishimitra serve
```

In a second terminal at the repository root, start the frontend. Open the URL Vite prints. The dev server proxies API requests to port 8000.

```powershell
npm --prefix web ci
npm --prefix web run dev
```

For Git hooks, install Gitleaks 8.30.1 on PATH and set up pre-commit.

```powershell
gitleaks version
uv python install 3.11
uv tool install --python 3.11 pre-commit
uv tool update-shell
```

Open a new PowerShell session if PATH changed, then install both hooks.

```powershell
pre-commit install --hook-type pre-commit --hook-type pre-push
pwsh -File scripts/check.ps1
```

The commit hook scans staged changes and the push hook scans local Git history. Before any authorized push, complete the pre-push audit in the [security policy](SECURITY.md).

## Run the single-origin container

```powershell
docker build -t krishimitra .
docker run --rm -p 127.0.0.1:8000:8000 krishimitra
```

Open `http://localhost:8000`. The default build leaves the model out. After Part B approves the manifest and publishes `model-v0.1.0`, opt in to downloading and verifying the release artifact at build time.

```powershell
docker build --build-arg FETCH_MODEL=true -t krishimitra .
```

`/healthz` checks service liveness. `/readyz` returns 503 until the approved model loads. The [Render Blueprint](render.yaml) includes `FETCH_MODEL=true` for Docker builds fetching the pinned `model-v0.1.0` release; verify the Free plan, Docker runtime, build argument, and `/healthz` health check in the Render dashboard.

## Trust boundaries

Guests can scan. The service keeps no uploaded images, supports no saving of scan results in this release, and performs no live KYC. Keep server secrets out of Git, Docker build contexts, web and mobile bundles, and `VITE_*` variables. Use generated fixtures for tests and `.env.example` as a variable reference.

## Licensing and attribution

The repository source code is licensed under [MIT](LICENSE). The color dataset and the derived `leaf.onnx` weights carry [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Dataset credit to [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage/tree/9e97599868962bd0079b8db4b7f1efa9185fa1e7), revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.

## Authors & Project Contact

- **Apoorva Chandra** — Primary Developer ([GitHub](https://github.com/skyline-nismo))

<!-- Add co-developer names, roles, and chosen contact details here when ready. -->
