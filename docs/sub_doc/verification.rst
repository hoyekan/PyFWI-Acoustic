Verification
============

Run ``python -m pytest -q``. ``tests/test_physics.py`` compares the discrete
forward model and its derivatives to independent double-precision PyTorch
autograd calculations. Both fourth- and eighth-order stencils are exercised,
with heterogeneous density, multiple shots, source cells, physical edges,
absorbing padding, and duplicate/co-located receivers.

Checks include full conventional and gradient-norm derivatives; filtered and
gained costs; tangent Jacobian products and joint physical Gauss-Newton
actions; native tensor propagation and the custom OpenCL autograd bridge;
and the simultaneous time-lapse objective. Utility tests cover data-loss and
regularization derivatives, filter adjointness, padding adjointness, optimizer
residuals and caches, MATLAB loading, model construction, and rock-physics limits.

OpenCL tests skip when no platform exists. Autograd comparisons skip without
PyTorch. Linux CI installs CPU OpenCL and CPU PyTorch so these checks execute.
Numerical checks establish agreement for
the configurations tested; they do not prove every possible model correct.

Testing different GPUs
----------------------

Install an OpenCL driver/runtime for each GPU and the optional PyTorch extra.
List local GPUs, then run the physics suite independently on each one:

.. code-block:: bash

   python tools/check_gpus.py --list
   python tools/check_gpus.py

The runner compares each GPU to the independent CPU double-precision reference,
using the same small experiments and existing tolerances. All cases in the physics module
must execute successfully; skipped checks fail validation. The JSON report in
``build/gpu-validation/report.json`` includes device/driver and package versions,
source hashes, test counts, and forward/gradient reference errors. Logs and JUnit
reports are saved beside it. Each GPU has a 30-minute timeout; reports in that
directory are replaced on the next run. Use ``--output`` for separate run folders.

Select an individual GPU using the local indices from the list:

.. code-block:: bash

   python tools/check_gpus.py --platform 1 --device 0
   python -m pytest tests/test_physics.py -q --opencl-platform 1 --opencl-device 0

OpenCL indices can change between processes. The runner passes the requested
platform/device/driver identity to its child tests, requires a unique match and
checks their recorded device names. Ambiguous identical cards fail validation
until distinguishable hardware identifiers are available.

The pytest selection applies to the physics suite and all solvers it creates.
Unavailable explicit selections fail. Other test modules retain their own device
settings. Run this validation on the same source revision on other computers to
extend coverage. Large research experiments also need comparisons of residuals,
objective histories, model updates, and memory use. Test duration is not a GPU
performance benchmark.

Additional diagnostics
----------------------

.. code-block:: bash

   python tests/adjoint_dot_test.py
   python tests/gradient_check.py
   python tests/gradient_diagnose.py

The transpose test checks the active grid, whose outer stencil halo is fixed
at zero. The directional script sweeps finite-difference step sizes for each
objective and physical parameter, including source cells and absorbing padding.
The damping bound is model-independent. Float32
quantization can limit small-step finite differences; independent autograd
checks avoid relying on a fortunate finite-difference step.
