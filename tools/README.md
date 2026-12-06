# Source, GPU and theory tools

Run these commands from the repository root.

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Explains the scripts, commands and generated artifacts. |
| [check_sources.py](check_sources.py) | Discovers files automatically, parses Python/notebooks and embedded examples, resolves literal notebook inputs, and checks LaTeX dependencies and labels. Can optionally write a report with file hashes. |
| [check_gpus.py](check_gpus.py) | Lists OpenCL GPUs or runs the physics module on each selected GPU. Records hardware/software identities, source hashes, numerical errors, logs and JUnit results, and verifies the device actually used. |
| [build_theory.py](build_theory.py) | Builds the four maintained theory PDFs through their parent LaTeX sources and shared discrete include. Uses Tectonic from PATH or a pinned official Windows compiler cached locally. |
| [build_workflow_diagrams.py](build_workflow_diagrams.py) | Draws the current FWI and propagation/derivative workflow diagrams as 300-dpi PNGs and editable SVGs. Checks card text bounds; uses no simulation data. |

```powershell
python tools/check_sources.py
python tools/check_gpus.py --list
python tools/check_gpus.py
python tools/build_workflow_diagrams.py
python tools/build_theory.py
```

The source checker walks the project tree; no manually maintained file list is
needed. It excludes generated build/cache directories and checks the remaining
sources and literal references independently of Git ignore rules. Independent
numerical checks are described in [the test guide](../tests/README.md).

The optional `--inventory-json build/source-report.json` argument writes discovered
paths, hashes and dependencies for a particular run. That report is generated
output and is not an input to later checks or package builds.

GPU validation runs `tests/test_physics.py`, rather than the entire pytest suite.
Each selected GPU must finish with zero failures, errors or skipped cases and a
matching recorded identity. Reports default to `build/gpu-validation/`; use
`--output` for another location. See [the GPU instructions](../tests/README.md#checking-different-gpus)
for selection and tolerances.

Theory build logs are under `build/theory/`. Completed PDFs are copied beside
their LaTeX sources in `theory/`. First-time compiler/bundle setup may use the
network; local tools and caches are under the ignored `.tools/` directory. The
[theory guide](../theory/README.md) gives the reading and build order.

The workflow builder updates the two PNG/SVG pairs beside the propagation guide.
Run it before `build_theory.py` when diagram labels or layout change. Its source
summarizes the implemented order; the shared discrete contract defines the full
mathematical operator.
