Inversion drivers
=================

``from pyfwi_acoustic import FWI`` exports the shared implementation used by
both ``fwi.py`` and ``fwi_second_order.py``. ``objective_type`` selects
``'conventional'`` or ``'second_order'``. ``lbfgs``, ``cg``, and ``sd`` are
L-BFGS-B, nonlinear CG, and genuine steepest descent respectively.
Time-lapse strategies request L-BFGS explicitly.

``freqs`` selects low-pass corners and ``iter`` gives an iteration count per
band. ``None`` selects unfiltered data. ``k_0`` and ``k_end`` are one-based,
end-exclusive block indices. Use ``n_params=1, k_0=1, k_end=2`` for velocity
only, or ``n_params=2, k_0=1, k_end=3`` for joint velocity/density inversion.
Histories contain terminal costs per band and optimized block.

Data gain ``sd`` is differentiated consistently. Positive ``grad_coeff``
values specify coordinate preconditioners for L-BFGS, nonlinear CG and steepest
descent; the Gauss-Newton driver uses physical-coordinate CG. They do not multiply
the reported physical gradient independently of its cost. ``bounds`` can specify
``vp`` and ``rho`` bounds; the defaults preserve positivity and the velocity
bound. ``tv``, ``tikhonov``, ``tikhonov0``, ``param_relation``, and
``prior_model`` add penalties outside the unregularized objective.
Model-relation derivatives include both predictor and dependent blocks.
Optimizers require ``energy_balancing=False`` and ``g_smooth=0``.
Initial models must satisfy both the simulation's fixed stability bound and
the configured parameter bounds, including runs with zero iterations. Invalid
initial models raise an error; invalid line-search trials are rejected.

The optional ``source_weight`` path in ``cost_seismic`` fits one gain per shot.
Its derivative includes the gain's dependence on the predicted traces before
the transpose of data processing is applied. That term cancels for fitted L2
data but must be retained for envelope and intensity losses.

``GaussNewtonFWI`` supports both physical parameters. It applies the data
Jacobian to a physical direction with ``born_modeling`` and then applies the
adjoint, including frequency filtering and gain. Truncated CG updates its
residual at every inner step; Armijo backtracking rejects invalid or
non-decreasing trials. ``cg_maxiter`` and non-negative ``gn_damping`` control
the inner solve. Configured parameter bounds apply to Gauss-Newton trials as
well as the other optimizers. The GN curvature approximates the data term;
additional regularizer curvature is not assembled. Both second-order drivers currently
support L2 data curvature only.

The native PyTorch engine preserves autograd on tensor input. The separate
``torchfwi.Fwi`` OpenCL bridge preserves device/dtype and first derivatives,
restoring checkpoints when an engine is reused; it rejects double backward.
The bridge also rejects gradient smoothing and illumination balancing, since
autograd requires the derivative of the forward operation.

.. autoclass:: pyfwi_acoustic.fwi.FWI
   :members: __call__, fprime
   :no-index:

.. autoclass:: pyfwi_acoustic.optimization.FWI
   :members: hessian_vector_product, truncated_cg
   :no-index:
