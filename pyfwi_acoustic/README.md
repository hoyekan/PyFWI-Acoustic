# Acoustic modeling and inversion package

This package implements the main variable-density acoustic framework. Detailed
equations and the discrete contract are in [the theory guide](../theory/README.md);
API/workflow documentation begins at [docs/index.rst](../docs/index.rst).

| File or folder | Purpose |
| --- | --- |
| [README.md](README.md) | Maps package files to their numerical and public API roles. |
| [__init__.py](__init__.py) | Exposes the version, sources, model generator, wave propagator, FWI, Gauss-Newton and time-lapse interfaces. |
| [version.py](version.py) | Package version used by the public interface and distribution build. |
| [acquisition.py](acquisition.py) | Sources/wavelets, surface/crosswell geometry, grid mapping and seismic-array layouts. |
| [wave_propagation.py](wave_propagation.py) | OpenCL preparation, stable time stepping, source/receiver operations, forward propagation, checkpoints, tangent modeling and discrete-adjoint derivatives. |
| [_numerics.py](_numerics.py) | Shared validation, internal stability bounds, transpose padding and cached objective/gradient support. |
| [_inversion.py](_inversion.py) | Shared driver for conventional data and selected compressibility-gradient-norm objectives, including parameter blocks, bands, bounds and supported optimizers. |
| [fwi.py](fwi.py) | Public imports for the shared `FWI` driver and objective/gradient cache helper. |
| [fwi_second_order.py](fwi_second_order.py) | Public entry point to the shared driver; `objective_type` selects the objective. |
| [optimization.py](optimization.py) | Line-search support and the truncated Gauss-Newton driver exported as `GaussNewtonFWI`, using physical velocity/density tangent and adjoint actions. |
| [tlfwi.py](tlfwi.py) | Baseline/monitor strategies, including independent, cascaded, double-difference, simultaneous and weighted/joint inversion. |
| [fwi_tools.py](fwi_tools.py) | Finite differences, regularization, padding/conversions, sponge construction, filtering, data losses, source weighting and solver utilities. |
| [model_dataset.py](model_dataset.py) | Synthetic models/anomalies, layers, smoothing, cropping/resampling and optional Marmousi loading. |
| [processing.py](processing.py) | Trace/gather gains and residual preparation. |
| [rock_physics.py](rock_physics.py) | Velocity/density relations, elastic-modulus conversions, porosity relations and fluid substitution. |
| [seiplot.py](seiplot.py) | Model, gather, gradient and inversion-history plotting. |
| [seismic_io.py](seismic_io.py) | SEG-Y, MATLAB and pickle I/O, including optional MATLAB v7.3 handling. |
| [torchfwi.py](torchfwi.py) | Optional PyTorch bridge to OpenCL with first-derivative support; double backward is explicitly unsupported. |
| [wave_propagation_torch.py](wave_propagation_torch.py) | Optional native tensor propagation following the acoustic discretization and preserving PyTorch autograd. |
| [kernel/](kernel/README.md) | Shared OpenCL program and acquisition-geometry notes. |
| [data/](data/README.md) | Bundled inputs, checksums and known provenance/format limitations. |

Models use `(nz,nx)` arrays, velocity in m/s, density in kg/m3 and square spacing
`dh`. Acquisition coordinates are `(x,z)`. Pressure data use a `{'p': array}`
dictionary; supported gathers are `(nt,nr*ns)` or `(nt,nr,ns)`.

`objective_type='conventional'` selects the data objective;
`objective_type='second_order'` selects the norm of the compressibility gradient.
The inner derivative holds density fixed; the outer objective can still be
differentiated with respect to velocity and density. Use raw gradients for objective
derivatives. Assumptions and checks are specified in [theory/README.md](../theory/README.md) and
[tests/README.md](../tests/README.md).
