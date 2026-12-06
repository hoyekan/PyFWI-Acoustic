Time-lapse inversion
====================

``TimeLapse`` shares one propagator across sequential vintage evaluations.
The supported strategies are independent (``pa``), cascaded (``cc``),
double-difference (``dd``), simultaneous (``sim``), weighted cascaded (``wa``),
cascaded joint (``cj``), central difference (``cd``), and cross-updating (``cu``).
Each returns ``dm`` as well as its recovered/intermediate models.

The double-difference strategy models the recovered baseline and adds the
observed monitor-minus-baseline difference; composite inversion starts from
that recovered baseline. Simultaneous inversion includes both data objectives,
configured per-vintage penalties, and a cross-model Tikhonov term with
per-parameter non-negative ``tl_gamma`` weights. Its cost and gradient use the
same data gain and filtering. ``wa_weight`` in [0, 1] combines the two cascaded
difference estimates; it defaults to 0.5. All wrapper inversions explicitly
select L-BFGS. The current time-lapse parameterization is vp/rho.

The simultaneous optimizer validates both initial vintages and rejects trial
models that violate the fixed simulation bound, including density-contrast
violations that individual parameter bounds cannot detect.

.. code-block:: python

   from pyfwi_acoustic import TimeLapse
   tl = TimeLapse(baseline, monitor, inpa, src, rec_loc, model_shape,
                  components=0, chpr=10, n_well_rec=n_well_rec)
   result, costs = tl(initial, iter=[5], freqs=[15.], tl_method='cc',
                     n_params=1, k_0=1, k_end=2)
   change = result['dm']['vp']

.. autoclass:: pyfwi_acoustic.tlfwi.TimeLapse
   :members: __call__
   :no-index:
