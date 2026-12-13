# Verification

## Files

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Test files, commands, device selection and verification limits. |
| [conftest.py](conftest.py) | Shared pytest configuration, optional/required OpenCL fixtures and explicit device selection. |
| [opencl_support.py](opencl_support.py) | Shared device enumeration and stable identity selection for the fixtures and installed-wheel probe. |
| [test_opencl_selection.py](test_opencl_selection.py) | Broken/empty runtime regressions, strict requested-hardware failures, fallback selection, and hardware-independent versus numerical wheel-probe behavior. |
| [test_physics.py](test_physics.py) | Independent propagation, conventional/gradient-norm derivative, tangent/Gauss-Newton, retained source/checkpoint state, PyTorch and simultaneous time-lapse checks. |
| [test_audit_regressions.py](test_audit_regressions.py) | Density interpolation and its transpose, manufactured solution, sponge pulse, sampling, loss layouts, scaling, stopping and damaged restart cases. |
| [test_utilities.py](test_utilities.py) | Padding/filter transposes, data losses, regularization, optimizer helpers, I/O, models and rock-physics limits. |
| [test_inversion_regressions.py](test_inversion_regressions.py) | Gain/envelope derivatives, filtering defaults, trial constraints, regularization, time-lapse, model/display and autograd contracts. |
| [test_ricker.py](test_ricker.py) | Source-wavelet checks. |
| [test_packaging.py](test_packaging.py) | Source/wheel contents and imports checked without an OpenCL device; propagation checked separately on selected hardware. Requires built artifacts. |
| [wheel_smoke.py](wheel_smoke.py) | Isolated extracted-wheel probe, with an always-on import/asset mode and a strict selected-device propagation mode. |
| [test_source_checks.py](test_source_checks.py) | Automatic source discovery, LaTeX references, notebook inputs, documentation exit status and GPU identity/report checks. |
| [diagnostics.py](diagnostics.py) | Shared small experiments and objective helpers for command-line diagnostics. |
| [adjoint_dot_test.py](adjoint_dot_test.py) | Discrete transpose/dot-product diagnostic. |
| [gradient_check.py](gradient_check.py) | Directional finite-difference sweeps for both objectives and supported stencil/acquisition choices. |
| [gradient_diagnose.py](gradient_diagnose.py) | Prints analytic/finite-difference comparisons at source, edge and interior pixels. |
| [framework_verification.ipynb](framework_verification.ipynb) | Interactive entry point to maintained verification scripts. |

## Run the suite

Run `python -m pytest -q`. The independent double-precision autograd comparisons in `test_physics.py` cover both staggered stencil orders, multiple shots, heterogeneous density, source cells, physical edges and padding, duplicate/co-located receivers, complete conventional and gradient-norm derivatives, filtered/gained objectives, physical joint Gauss-Newton actions, both PyTorch interfaces, and the simultaneous time-lapse objective.

CI checks Python 3.10-3.14 on Linux, macOS and Windows, with Python 3.8/3.9
compatibility jobs on Ubuntu 24.04. Python 3.10 uses an Intel macOS runner;
newer macOS jobs use Apple Silicon. JUnit reports use the `xunit1` format so
per-test numerical metrics recorded by `record_property` remain supported.

`test_utilities.py` checks padding/filter adjointness, all supported data-cost derivatives, regularizer derivatives, optimizer residuals and caches, MATLAB v7.3 loading, model cropping/layers, and rock-physics limits. Runtime-dependent tests skip when OpenCL or optional PyTorch is unavailable. A platform entry alone does not establish device availability: automatic selection tries platforms until one can enumerate devices. Empty or failing enumeration skips hardware-dependent cases when no device was requested; explicit indices or identities always fail if unavailable. `--require-opencl` also makes unavailable hardware a failure. Context, kernel-compilation and numerical errors are never treated as availability skips.

Linux CI installs CPU OpenCL and CPU PyTorch and runs with `--require-opencl`.
Other runners still run package, asset and hardware-independent tests; their
device-dependent cases run whenever OpenCL is available. In particular, a macOS
Apple Silicon runner may expose the Apple platform without an enumerable device.
The numerical wheel smoke test uses the same fixture and resolves its device by
identity inside the subprocess; the wheel import/asset test always runs.

Build artifacts normally come from `dist/`. For externally built artifacts, set
`PYFWI_TEST_WHEEL` and `PYFWI_TEST_SDIST` to their absolute paths.

## Checking different GPUs

Install the vendor's OpenCL driver/runtime, the development requirements, and the optional PyTorch extra (`pip install -e ".[torch]"`). From the repository root:

```bash
python tools/check_gpus.py --list
python tools/check_gpus.py
```

The runner executes the complete `test_physics.py` module separately on every detected OpenCL GPU. Each GPU is compared with the same independent CPU double-precision reference; two GPUs agreeing with each other would not establish that their shared implementation is correct. Current relative-error limits are 2e-5 for forward data, 5e-4 for conventional vp/rho gradients, and 2e-3 for Phi vp/rho gradients. The other physics cases retain their existing tolerances. Bitwise equality is not required.

`build/gpu-validation/report.json` records hardware/driver versions, Python/package versions, source hashes, test counts, and measured reference errors for both stencil orders. Per-device logs and JUnit XML sit alongside it. A run fails if any test fails, errors, or skips, or if no GPU matches. Each GPU run has a 30-minute timeout. Reports replace previous files in that output directory; use `--output` to preserve separate runs, for example `--output build/gpu-validation-run-2`. Validation duration is not a propagation benchmark.

To select one device, use the indices printed by `--list`:

```bash
python tools/check_gpus.py --platform 1 --device 0
python -m pytest tests/test_physics.py -q --opencl-platform 1 --opencl-device 0
```

Indices can change between processes on the same computer. The runner resolves each child selection by platform/device/driver identity and verifies the device names recorded by its tests. Missing or ambiguous identities fail validation. Separate identical cards need distinguishable hardware identifiers before they can be certified individually. The pytest device flags apply to `test_physics.py`, including its nested inversion/time-lapse solvers, and the numerical wheel smoke test. Explicitly selecting unavailable hardware fails rather than skipping. The list includes GPU devices only; pytest also accepts CPU OpenCL devices. Run the same source revision on other computers to extend the GPU/driver matrix. For large research runs, also compare residuals, J/Phi histories, model updates, and memory use on a representative fixed experiment.

Command-line diagnostics (exit nonzero on failed checks):

```bash
python tests/adjoint_dot_test.py
python tests/gradient_check.py --order 4 --geometry surface
python tests/gradient_check.py --order 8 --geometry crosswell
python tests/gradient_check.py --geometry combined
python tests/gradient_diagnose.py
```

The transpose test uses the active domain with a fixed zero outer halo. The directional tests sweep physical step sizes and include source/boundary sensitivities; no model-dependent PML anchor or source exclusion is required. Strong block-aligned directions avoid relying on a nearly vanishing directional derivative. Float32 quantization limits small-step finite differences, so independent autograd comparisons are the primary regression checks.
