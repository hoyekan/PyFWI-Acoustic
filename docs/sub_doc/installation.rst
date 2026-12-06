Installation
============

Use Python 3.8+ and a working OpenCL GPU driver or CPU runtime such as PoCL.
Install the source checkout with ``pip install -e .``. Core dependencies are
NumPy, SciPy, Matplotlib, and PyOpenCL. Optional extras are ``.[torch]``,
``.[marmousi]``, and ``.[matlab]``. Development/documentation dependencies
are in ``requirements-dev.txt``.

Run ``python -m pytest -q`` and ``python tests/adjoint_dot_test.py`` to verify
the checkout. ``platform`` and ``device`` index PyOpenCL's native platform
and device lists. A missing OpenCL runtime prevents propagation even when
the Python wrapper is installed. Core utility tests can still run.

Marmousi downloads are explicit model-generator operations using a user cache
or the supplied ``data_dir``. A failed download/read raises an error and never
silently returns a different earth model.
