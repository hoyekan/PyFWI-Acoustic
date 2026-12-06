# Example notebooks and inputs

Run these notebooks with `example/` as the working directory. See the
[Sphinx example guide](../docs/sub_doc/examples.rst) for the broader workflow and
[the test guide](../tests/README.md) for independent verification.

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Explains the example files, required inputs and execution conventions. |
| [gradient_example.ipynb](gradient_example.ipynb) | Forward modeling and conventional objective gradients. |
| [quick test.ipynb](quick%20test.ipynb) | Interactive gradient comparisons and entry points to the maintained derivative diagnostics. |
| [fwi_example_surface.ipynb](fwi_example_surface.ipynb) | Surface-acquisition inversion using `vp.npy` and `vp_init.npy`. |
| [fwi_example_crosswell.ipynb](fwi_example_crosswell.ipynb) | Synthetic crosswell acquisition, modeling and inversion. |
| [sensitivity.ipynb](sensitivity.ipynb) | Conventional and compressibility-gradient-norm sensitivities, full versus Gauss-Newton actions, point-spread functions and homogeneous/reflector controls. |
| [annotated.ipynb](annotated.ipynb) | Annotated sensitivity, point-spread and sponge/acquisition comparisons with their objective definitions. |
| [marmousi_test.ipynb](marmousi_test.ipynb) | Larger Marmousi modeling, gradients and exploratory comparisons using the bundled raw velocity pair. |
| [grad_pytorch.ipynb](grad_pytorch.ipynb) | The OpenCL propagation bridge within PyTorch and its first-derivative workflow. |
| [deepwave_gradient_comparison.ipynb](deepwave_gradient_comparison.ipynb) | For each Louboutin and Deepwave two-layer velocity model, compare two first-order gradients (PyAcoustic/Deepwave dJ/dvp) and two second-order gradients (PyAcoustic/Deepwave dPhi/dvp) in four panels. Includes source-time alignment, explicit observation policies and finite-difference checks; conventional Hessian diagnostics are a separate optional appendix. |
| [tlfwi_example_crosswell.ipynb](tlfwi_example_crosswell.ipynb) | Crosswell baseline/monitor modeling and cascaded time-lapse inversion. |
| [quick start.txt](quick%20start.txt) | Minimal modeling/inversion code intended to run from the repository root. |
| [vp.npy](vp.npy) | Generating velocity-model input for the surface inversion example. |
| [vp_init.npy](vp_init.npy) | Initial velocity-model input for the surface inversion example. |
| [models/vTrue_176x851_float32.bin](models/vTrue_176x851_float32.bin) | Generating Marmousi velocity array: 176 by 851 float32 values, reshaped in Fortran order by the notebook. |
| [models/vInit_176x851_float32.bin](models/vInit_176x851_float32.bin) | Corresponding initial Marmousi velocity array with the same shape, type and storage order. |

Use raw derivatives (`g_smooth=0`, `energy_balancing=False`) when checking objective
gradients. The [theory guide](../theory/README.md) specifies the parameterization,
source timing, damping and discrete derivative conventions.

The Deepwave comparison additionally requires PyTorch >=2.4 and Deepwave 0.1.x
(tested with 0.1.0). These are optional notebook dependencies. It holds density
fixed, documents the distinct source and absorbing-boundary conventions, and
keeps generated results in notebook memory. Cross-code similarity is a diagnostic;
the included finite differences test each solver's own objective derivatives.
Both solvers differentiate discrete propagators. Matching derivative names alone
does not make their boundary operators or synthetic observations identical. The
notebook states the selected data policy and checks both gradient pairs per solver.

Model inputs above remain maintained research assets. 
Large Marmousi experiments are separate from the small automated tests.
Bundled-input hashes and provenance limitations are documented in
[the data guide](../pyfwi_acoustic/data/README.md).
