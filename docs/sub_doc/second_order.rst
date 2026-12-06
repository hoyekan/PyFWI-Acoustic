Compressibility-gradient-norm objective
=======================================

The research objective uses the compressibility derivative at fixed density:

.. math::

   m=(\rho v_p^2)^{-1},\qquad g=\nabla_m J|_\rho,\qquad
   \Phi(v_p,\rho)=\tfrac12 g^\top g.

Shot gradients are summed before taking the norm. J denotes the unregularized
data misfit; driver regularizers are added outside Phi. The norm contains only
the compressibility block. Density still influences it
through both wave equations. Discrete costs use Euclidean sums without implicit
time or cell-area weights. The norm depends on model coordinates and metric.
For exact derivatives, the compressibility derivative is :math:`H_{mm}^\top g`;
the density derivative includes the cross block and the physical chain rule.

Every stationary point of J, including a maximum or saddle, gives Phi=0.
The converse establishes only compressibility-block stationarity: the independent
density gradient need not vanish. Let B be the Jacobian of g with respect to
the physical model. Stationarity of Phi means B.T g=0 and need not imply g=0
if B.T has a nontrivial nullspace. The method does not guarantee data fit or
elimination of cycle skipping, and decreasing Phi need not decrease J.

At g=0 the joint curvature is B.T B, with rank at most N_m for 2N_m independently
varying physical unknowns. It is therefore singular without additional
constraints or regularization. The squared-condition-number statement applies
to H_mm.T H_mm with density fixed and H_mm nonsingular. In those fixed
coordinates, -H_mm g differs from Newton's -H_mm^-1 g. With bounded B,
grad Phi is first-order in the norm of g; Phi itself is quadratic.

Discrete second-order calculation
---------------------------------

Mu runs forward, including differentiated propagation and source terms.
Eta runs backward via the transpose, with a distributed velocity source and
the full receiver data Hessian applied to mu traces. For filtered, gained
L2 data the latter is ``sd**2 * F.T * F``; raw receiver reinjection is enough
only for unfiltered unit-gain L2.

Differentiating the explicit kappa-squared coefficient adds ``-2*kappa*g**2``
after physical padding sensitivities have been folded. This is part of the
exact derivative, not an optional higher-order remainder. Removing it at
nonzero residuals can change the derivative and stationary points.
``include_explicit=False`` therefore requires zero residuals and serves
compressibility-space GN sensitivity plots. Arbitrary physical parameter
directions must instead use ``born_modeling`` followed by the adjoint, as the
GN driver does.

Four distinct wavefield systems are involved, but measured cost also includes
repeated forward/adjoint solves, interval replay, transfers, and line searches.
The current raw-gradient implementation is checked against independent
double-precision autograd, including filtered/gained objectives and source and
padding contributions. See :doc:`verification` and the maintained LaTeX
sources in ``theory/`` for the complete discrete contract.

.. code-block:: python

   from pyfwi_acoustic import FWI
   engine = FWI(d_obs, inpa, src, rec_loc, model_shape,
                chpr=10, objective_type='second_order')
   result, costs = engine(m_initial, method='lbfgs', iter=[5],
       freqs=[15.], n_params=1, k_0=1, k_end=2)
