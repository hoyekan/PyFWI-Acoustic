Examples and theory
===================

Run the examples from the project root or ``example/`` with the dependencies
installed in the Jupyter kernel. The first code cell selects the local package
and locates the example files. Restart the kernel if it has already imported
the package from another folder.
Large Marmousi experiments are not quick CI tests and should be rerun
locally before using their figures.

* ``gradient_example.ipynb``: conventional gradient workflow.
* ``quick test.ipynb``: gradient comparisons and diagnostic entry points.
* ``fwi_example_surface.ipynb`` and ``fwi_example_crosswell.ipynb``: inversion.
* ``sensitivity.ipynb`` and ``annotated.ipynb``: full derivatives, GN actions,
  point-spread functions, and reflector/homogeneous controls, with explicit
  data-curvature weighting for the muted residuals.
* ``marmousi_test.ipynb``: gradients and exploratory comparisons on local binaries.
* ``marmousi_inversion.ipynb``: iterative velocity inversion on the same models,
  comparing waveform and gradient-norm objectives, velocity errors, residuals,
  timing and sensitivity to the starting model. See ``example/README.md`` for
  the compute and review modes.
* ``grad_pytorch.ipynb``: the OpenCL autograd bridge.
* ``tlfwi_example_crosswell.ipynb``: cascaded time-lapse inversion.

``theory/README.md`` gives the derivation reading order.
``discrete_implementation.tex`` is included in both derivation papers and
both technical guides. ``python tools/build_theory.py`` rebuilds their PDFs. 
The propagation guide embeds current FWI and discrete propagation/derivative diagrams. 
Rebuild their PNG/SVG assets first with ``python tools/build_workflow_diagrams.py`` 
when their labels or layout change.
