Quick start
===========

The complete runnable example is in ``example/quick start.txt`` and the
repository README. It defines true and initial positive velocity/density
models, samples a Ricker source at recording dt, models observed pressure,
and performs a small L-BFGS inversion.

.. literalinclude:: ../../example/quick start.txt
   :language: python

``max_velocity`` fixes the CFL/damping bound, including density contrast.
``chpr=0`` is forward-only; use positive checkpoint density for gradients.
Use raw gradients for optimization. Parameter indices are one-based and
end-exclusive: ``k_0=1, k_end=2`` selects vp; ``k_end=3`` includes rho.
