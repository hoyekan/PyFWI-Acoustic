# OpenCL kernel Files

The host compiles the shared `acoustic.cl` program. Surface, crosswell and combined
acquisition use explicit receiver indices for recording and scattering.

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Explains the shared source, acquisition-geometry notes and host bindings. |
| [acoustic.cl](acoustic.cl) | Field initialization, pressure-source injection, receiver recording/scatter, staggered stepping, tangent/adjoint propagation, compressibility/density gradients and additional gradient-norm derivative terms. |
| [acoustic_surface.cl](acoustic_surface.cl) | Documents how surface acquisition uses the shared kernels in `acoustic.cl`. |
| [acoustic_crosswell.cl](acoustic_crosswell.cl) | Documents how crosswell acquisition uses the shared kernels in `acoustic.cl`. |

[wave_propagation.py](../wave_propagation.py) supplies grid, stencil and time-step
definitions, creates buffers and binds kernel arguments. Fourth- and eighth-order
spatial stencils are supported. Source quadrature, damping, recording endpoints
and transpose-adjoint ordering are specified in the
[shared discrete contract](../../theory/discrete_implementation.tex).

The [kernel theory guide](../../theory/README___Acoustic_Kernel_File/main.tex)
derives the operators. Independent comparisons, dot products and derivative
checks are described in [the test guide](../../tests/README.md).
