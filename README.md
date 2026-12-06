# PyFWI-Acoustic

A Python research framework for 2D variable-density acoustic full waveform inversion (FWI), adapted from the elastic PyFWI architecture. 
OpenCL performs wave propagation, discrete-adjoint derivatives have been implemented, tangent-linear modeling, 
and the additional adjoint calculations for a compressibility-gradient-norm objective. Time-lapse (4D) inversion strategies and optional PyTorch interfaces are included.

## Research Objective

The conventional objective is ``J = 0.5 * sum((d_pred - d_obs)**2)``. The research objective is ``Phi = 0.5 * sum(g_m**2)``, 
where ``m = 1/(rho*vp**2)`` and ``g_m = dJ/dm`` at fixed density. Shot gradients are summed before taking this norm. 
It contains the compressibility block only and depends on parameterization and the chosen discrete norm. 
A zero value establishes compressibility-block stationarity; the independent density gradient can remain nonzero. 
Minimizing Phi does not by itself establish good data fit or eliminate cycle skipping.

The detailed mathematical derivations and the exact discrete contract are in [theory/README.md](theory/README.md). 
The latter specifies source quadrature, padding, state-adjoint signs, data filtering, and the explicit coefficient derivative in the second-order calculation.

File-purpose tables are available for the [examples](example/README.md),
[package](pyfwi_acoustic/README.md), [kernels](pyfwi_acoustic/kernel/README.md),
[tools](tools/README.md), [tests](tests/README.md) and [theory](theory/README.md).

## Installation

Python 3.8+ and an OpenCL runtime are required. Install a driver/runtime for your GPU or a CPU OpenCL implementation such as PoCL, then:

```bash
pip install -e .
pip install -r requirements-dev.txt  # tests and documentation
```

Optional extras: `.[torch]` for PyTorch; `.[marmousi]` for downloading/parsing Marmousi; `.[matlab]` for MATLAB v7.3 files. Marmousi downloads use a user cache or an explicit `data_dir`; failures raise an error rather than substituting a different geological model.

Packaging settings live in `pyproject.toml`. Normal `pip install` and
`python -m build` commands obtain the build backend automatically. Wheels contain
the Python package, OpenCL kernels and bundled reference data. Source archives
also include the tests, tools, examples, theory and documentation.

Use `.[matlab]` for MATLAB v7.3 support. Its dependency markers select a
NumPy-compatible reader on Python 3.8/3.9 and the modern reader on Python 3.10+.

## Minimal Example

```python
import numpy as np
from pyfwi_acoustic import FWI, WavePropagator, Source
from pyfwi_acoustic.acquisition import surface_seismic

inpa = dict(dt=0.002, t=0.4, dh=10., sdo=4, npml=15, max_velocity=4000., cost_function_type='l2')
shape = (50, 70)
sources, receivers = surface_seismic(2, 10., 700., 10., 4)
source = Source(sources, inpa['dh'], inpa['dt'])
source.Ricker(20., scale_factor=1e6)

initial_model = dict(vp=np.full(shape, 2000., np.float32),
               rho=np.full(shape, 1800., np.float32))
truth = {key: value.copy() for key, value in initial_model.items()}
truth['vp'][20:30, 30:40] = 2200.

wave = WavePropagator(inpa, source, receivers, shape, chpr=0)
observed = wave.forward_modeling(truth)
engine = FWI(observed, inpa, source, receivers, shape, chpr=10)
recovered, costs = engine(initial_model, method='lbfgs', iter=[5],
    freqs=[20.], n_params=1, k_0=1, k_end=2)
```

`objective_type='second_order'` selects Phi. Both public modules `fwi.py` and `fwi_second_order.py` export the same maintained FWI class. Optimizers are `lbfgs`, `cg`, and genuine steepest descent (`sd`). `GaussNewtonFWI` uses the joint physical velocity/density Jacobian. Returned histories contain terminal costs per band and optimized block. `n_params=2, k_0=1, k_end=3` updates both parameters together; `n_params=1, k_0=1, k_end=3` updates them sequentially.

## Numerical Conventions

- Models use `(nz, nx)` arrays, velocity in m/s, density in $$\text{kg m}^{-3}$$, and a square grid with spacing `dh`. Pressure data use `{'p': array}`; 2D gathers are `(nt, nr*ns)`, with each shot contiguous, and 3D gathers are `(nt, nr, ns)`.
- Exact fourth/eighth-order staggered spatial coefficients are supported. The undamped interior has leapfrog time staggering. Exponential sponge damping is first-order in damped cells. The `npml` parameter sets the sponge thickness; `pml_dir=3` disables top damping and does not impose a pressure-release free surface.
- Recording `dt` also samples the source. Source kicks use that recording interval, independently of internal subdivision. Injection and sampling are separate, and the final sample is recorded. Receiver ordering is explicit; irregular and duplicate locations are supported.
- Each forward run retains its source samples for checkpoint replay, gradients and tangent products. Source edits take effect on the next forward run; a failed forward attempt invalidates its derivative state. Physical inputs and pressure data must be real-valued.
- A fixed `max_velocity` bound (default 6000 m/s) sets damping and a conservative CFL subdivision. With the current unaveraged density discretization it must bound `sqrt(max(rho*vp**2)/min(rho))`. Both engines also enforce a damping-aware step bound; the undamped CFL alone can fail under strong sponge damping. Raise `max_velocity` explicitly for media exceeding its bound. Model perturbations do not change the numerical operator through an unmodeled velocity maximum.
- Gradients include source sensitivities and the transpose of edge padding. Checkpoints and interval caches reside in host RAM. `chpr=0` is forward-only; positive values store a percentage of steps. Mu checkpoints are allocated only for second-order work. Low checkpoint density increases the interval replay cache.
- Optimizers require raw derivatives: set `g_smooth=0` and `energy_balancing=False`. Positive `grad_coeff` values scale coordinates in L-BFGS, nonlinear CG, steepest descent and joint time lapse; Gauss-Newton uses physical-coordinate CG. Data gain `sd` is differentiated consistently. Default physical L-BFGS bounds preserve positive velocity/density; `bounds` can override them.
- The second-order and Gauss-Newton drivers currently support L2 data curvature. Frequency filtering and gain enter both derivatives. Gauss-Newton does not assemble regularizer curvature. `include_explicit=False` requires zero residuals and is for compressibility-space GN sensitivity plots; physical parameter-direction products use `born_modeling` and the adjoint.
- Native PyTorch forward modeling preserves tensor autograd and follows the same discretization. The custom OpenCL `torchfwi.Fwi` bridge preserves input device/dtype and supports first derivatives, including reused propagators; it does not support double backward.

## Time Lapse

`TimeLapse` supports independent (`pa`), cascaded (`cc`), double-difference (`dd`), simultaneous (`sim`), weighted cascaded (`wa`), cascaded joint (`cj`), central difference (`cd`), and cross-updating (`cu`) workflows. All strategies return `dm`; some also return intermediate models/differences. `tl_gamma` controls the two cross-vintage weights and `wa_weight` the cascaded averaging weight. See [here](https://doi.org/10.1190/geo2022-0090.1)

## Verification and Reproducibility

See [the test guide](tests/README.md) for verification commands and scope, and
[the theory guide](theory/README.md) for the mathematical specification and limits.

```bash
python tools/check_sources.py
python tools/build_workflow_diagrams.py
python -m pytest -q
python tools/check_gpus.py --list
python tools/check_gpus.py
python tests/adjoint_dot_test.py
python tests/gradient_check.py
python -m build
python -m sphinx -W -b html docs build/docs
python tools/build_theory.py
```

The independent double-precision autograd checks cover both stencil orders, multiple shots, source cells, padded edges, co-located receivers, complete first/second derivatives, filtered/gained objectives, joint GN actions, and both PyTorch interfaces. OpenCL tests skip when device enumeration is unavailable; explicit device requests fail instead. PyTorch comparisons skip when that optional dependency is unavailable. Linux CI installs CPU OpenCL and CPU PyTorch and uses `--require-opencl` to require numerical coverage. Package/asset checks also run on machines without an OpenCL device. Numerical tests are evidence for the stated configurations, not a universal guarantee for every model.

`tools/check_gpus.py` runs the complete physics module on each detected OpenCL GPU and requires zero failures, errors, or skips. It saves device/driver metadata, source hashes, logs, and measured reference errors under `build/gpu-validation/`. See [tests/README.md](tests/README.md) for device selection and running the same checks on other computers.

The source checker discovers files automatically, follows literal LaTeX dependencies, and checks notebook inputs and embedded Python examples. An optional JSON report records file hashes and explicit exclusions for generated directories.

Run notebooks from `example/` to generate current figures. The large Marmousi examples are research experiments rather than quick CI tests. The propagation guide includes current implementation flowcharts for the shared FWI driver, exact source/recording order, forward checkpoint replay and complete gradient-norm derivative chains. Rebuild their PNG/SVG assets with `python tools/build_workflow_diagrams.py` before rebuilding the theory PDF.

## Related Research Repositories

| Project | Purpose |
| --- | --- |
| [PyFWI-Acoustic](https://github.com/hoyekan/PyFWI-Acoustic) | Main acoustic modelling and inversion framework |
| [time-reversal-fwi](https://github.com/hoyekan/time-reversal-fwi)\* | Independent reconstruction of the scalar-wave paper experiment |
| [time-reversal-pyacoustic](https://github.com/hoyekan/time-reversal-pyacoustic)\* | Standalone OpenCL time-reversal concept test with a frozen backend |

\* currently under development

The two time-reversal projects are separate local repositories; their GitHub URLs
above are planned until publication. They have independent dependencies and tests.
PyFWI-Acoustic has no runtime dependency on either project but use as a backend in [time-reversal-pyacoustic](https://github.com/hoyekan/time-reversal-pyacoustic).

## Citation

See `CITATION.cff`. This framework builds on PyFWI, which should be cited alongside it:

> Mardan, A., Giroux, B., & Fabien-Ouellet, G. (2023). PyFWI: A Python package for full-waveform inversion and reservoir monitoring. *SoftwareX*, 22, 101384. doi:10.1016/j.softx.2023.101384

## License

GPL-3.0 (see `LICENSE`). PyFWI-Acoustic is a derivative of [PyFWI](https://github.com/AmirMardan/PyFWI), which is distributed under GPL-3.0; this package therefore carries the same license.
