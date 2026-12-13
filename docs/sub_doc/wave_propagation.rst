Wave propagation
================

The engine solves the variable-density first-order acoustic pressure/velocity
system. Models have shape ``(nz, nx)`` with velocity in m/s, density in kg/m^3,
and square grid spacing ``dh``. Fourth- and eighth-order staggered spatial
derivatives are supported. The undamped interior uses leapfrog staggering;
the exponential sponge is first-order in damped cells. ``npml`` sets the sponge
thickness; the absorbing layers implement sponge damping rather than PML or CPML.

Numerical inputs
----------------

``dt``, ``t``, and ``dh`` are required. ``dt`` samples both recordings and the
source wavelet. A ``Source`` must have the same ``dh`` and ``dt`` as the
simulation; mismatched source grids are rejected. Source kicks use recording ``dt``, independently of internal
CFL subdivision. Separate injection and recording kernels avoid co-location
races; the final sample is recorded. Receiver coordinates are mapped explicitly,
preserving order and supporting irregular or duplicate locations.

``max_velocity`` defaults to 6000 m/s and remains fixed throughout inversion.
It bounds ``sqrt(max(rho*vp**2)/min(rho))`` for both density sampling conventions. The internal interval is at most the stencil-dependent CFL bound
with ``cfl_safety=0.9`` and at most 0.0006 s. Both engines further restrict
the step using the damping factors: the undamped interior CFL alone can fail
under strong sponge damping. Models exceeding the fixed bound
are rejected. Time ratios within input rounding precision of a complete
recording interval are snapped to that endpoint. Other partial intervals
are truncated.

The default ``density_sampling="node"`` uses the pressure-node density
at the same array index as each velocity component.
Set ``density_sampling="face"`` to average density between the two pressure
nodes that share a velocity face. The tangent uses that same average, and
the reverse pass distributes the sensitivity back to both nodes before
folding padding. Averaging is second order for a smooth coefficient.
The stencil order alone does not specify the accuracy at sharp interfaces.

``sdo`` is 4 or 8. ``npml`` defaults to 0; ``pmlR`` defaults to 1e-5.
``pml_dir`` is 0 (z), 1 (x), 2 (all sides), or 3 (all except top).
Disabling top damping does not impose a pressure-release free surface.
``platform`` and ``device`` select indices from PyOpenCL's native platform
and device lists, without modifying process-wide environment variables.

Data and gradients
------------------

Pressure uses key ``p``. ``seismogram_shape='2d'`` returns ``(nt, nr*ns)``
with contiguous traces per shot; ``'3d'`` returns ``(nt, nr, ns)``.
Only pressure components (0 or 1) are supported. Returned arrays are copies.
The algebraic transpose reverses the pressure/velocity substeps. Gradients
include source-amplitude derivatives and the transpose of edge padding.
The density correlation uses the intermediate velocity covector before damping.

Checkpoints and replay caches live in host RAM. ``chpr=0`` is forward-only;
positive ``chpr`` stores a percentage of states. Conventional calls use three
checkpoint fields, and second-order calls lazily add three mu fields.
Reducing checkpoint density enlarges temporary replay intervals.
Each forward run retains its source samples for derivatives and checkpoint replay.
Editing the source affects the next forward run. A failed forward attempt
invalidates the derivative state, including failures during output formatting.
``g_smooth`` and ``energy_balancing`` are available for manually inspecting
search directions; objective-based optimizers require them to be disabled.

.. autoclass:: pyfwi_acoustic.wave_propagation.WavePropagator
   :members: forward_modeling, gradient, gradient_second_order, born_modeling
   :no-index:
