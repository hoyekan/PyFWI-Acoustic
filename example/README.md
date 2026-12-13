# Example notebooks and inputs

## Running the supplied notebooks

Start Jupyter in the project root or `example/` and run the cells in order.
The first code cell runs [`_notebook_setup.py`](_notebook_setup.py) to select
this project's `pyfwi_acoustic` package and sets `HERE` to the `example/`
directory so the notebooks can find their inputs. Run this cell once each
time you start a kernel. **Run All** includes it automatically.

Notebooks that save figures create
`example/plots/` automatically. Rerunning a plot cell replaces the PNG with
the same name in that folder.

The kernel must have the [required dependencies](../README.md#installation)
installed. If it has already imported the package from another folder,
restart the kernel and run all cells.

## Writing your own notebook

From the project root (the folder containing `pyproject.toml`), run
`python -m pip install .` once in the Python environment used by your Jupyter
kernel. You can then create a notebook in any folder, select that kernel
and import the classes directly.

```python
from pyfwi_acoustic import FWI, WavePropagator, Source
```

You can skip the example setup cell, `_notebook_setup.py` and any changes to
`sys.path`. If you reuse a cell that reads data from `HERE`, supply the path
to your own input files. See the [installation guide](../README.md#using-the-package-in-your-own-notebook)
for installation from Jupyter and a way to check the import, or try the
[minimal modelling and inversion example](../README.md#minimal-example).

## Files and inputs

See the [Sphinx example guide](../docs/sub_doc/examples.rst) for the broader workflow and
[the test guide](../tests/README.md) for independent verification.

| File or folder | Purpose |
| --- | --- |
| [README.md](README.md) | Explains the example files, required inputs and execution conventions. |
| [_notebook_setup.py](_notebook_setup.py) | Selects local imports and checks for modules loaded from another folder. |
| `plots/` | PNG figures from `annotated.ipynb`, `marmousi_test.ipynb` and `sensitivity.ipynb`. |
| [gradient_example.ipynb](gradient_example.ipynb) | Forward modelling and conventional objective gradients. |
| [quick test.ipynb](quick%20test.ipynb) | Interactive gradient comparisons and entry points to the maintained derivative diagnostics. |
| [fwi_example_surface.ipynb](fwi_example_surface.ipynb) | Surface-acquisition inversion using `vp.npy` and `vp_init.npy`. |
| [fwi_example_crosswell.ipynb](fwi_example_crosswell.ipynb) | Synthetic crosswell acquisition, modelling and inversion. |
| [sensitivity.ipynb](sensitivity.ipynb) | Conventional and compressibility-gradient-norm sensitivities, full versus Gauss-Newton actions, point-spread functions and homogeneous/reflector controls. |
| [annotated.ipynb](annotated.ipynb) | Annotated sensitivity, point-spread and sponge/acquisition comparisons with their objective definitions. |
| [marmousi_test.ipynb](marmousi_test.ipynb) | Larger Marmousi modelling, gradients and exploratory comparisons using the bundled raw velocity pair. |
| [marmousi_inversion.ipynb](marmousi_inversion.ipynb) | Controlled inversion, configurable update target, convergence plots, timing, depth errors and biased starting models. |
| [marmousi_benchmark.py](marmousi_benchmark.py) | Reproducible survey, optimiser, restart states, per-step diagnostics and CSV export. |
| [device_replay.py](device_replay.py) | Optional device-side interval storage for this example, with a comparison against host replay. |
| [grad_pytorch.ipynb](grad_pytorch.ipynb) | The OpenCL propagation bridge within PyTorch and its first-derivative workflow. |
| [deepwave_gradient_comparison.ipynb](deepwave_gradient_comparison.ipynb) | For each Louboutin and Deepwave two-layer velocity model, compare two first-order gradients (PyAcoustic/Deepwave dJ/dvp) and two second-order gradients (PyAcoustic/Deepwave dPhi/dvp) in four panels. Includes source-time alignment, explicit observation policies and finite-difference checks; conventional Hessian diagnostics are a separate optional appendix. |
| [tlfwi_example_crosswell.ipynb](tlfwi_example_crosswell.ipynb) | Crosswell baseline/monitor modelling and cascaded time-lapse inversion. |
| [quick start.txt](quick%20start.txt) | Minimal modelling/inversion code intended to run from the repository root. |
| [vp.npy](vp.npy) | Generating velocity-model input for the surface inversion example. |
| [vp_init.npy](vp_init.npy) | Initial velocity-model input for the surface inversion example. |
| [models/vTrue_176x851_float32.bin](models/vTrue_176x851_float32.bin) | Generating Marmousi velocity array: 176 by 851 float32 values, reshaped in Fortran order by the notebook. |
| [models/vInit_176x851_float32.bin](models/vInit_176x851_float32.bin) | Corresponding initial Marmousi velocity array with the same shape, type and storage order. |

Use raw derivatives (`g_smooth=0`, `energy_balancing=False`) when checking objective
gradients. The [theory guide](../theory/README.md) specifies the parameterisation,
source timing, damping and discrete derivative conventions.

The Deepwave comparison additionally requires PyTorch >=2.4 and Deepwave 0.1.x
(tested with 0.1.0). These are optional notebook dependencies. It holds density
fixed, documents the distinct source and absorbing-boundary conventions, and
keeps generated results in notebook memory. Cross-code similarity is a diagnostic;
the included finite differences test each solver's own objective derivatives.
Both solvers differentiate discrete propagators. Matching derivative names alone
does not make their boundary operators or synthetic observations identical. The
notebook states the selected data policy and checks both gradient pairs per solver.

The model inputs listed above are research assets.
Large Marmousi experiments are separate from the small automated tests.
Bundled-input hashes and provenance limitations are documented in
[the data guide](../pyfwi_acoustic/data/README.md).

## Iterative Marmousi comparison

Open `marmousi_inversion.ipynb` with the local package, Jupyter, NumPy,
SciPy, Matplotlib 3.6 or later and psutil. The default `auto` mode checks
the requested settings, file digests and step count before showing a saved
summary. `compute` verifies raw states and resumes a matching run. `review`
reads completed results. Set `PYFWI_MARMOUSI_DIR` to choose a directory.
The default folder is `build/marmousi-inversion` relative to the project root.
For review, set `UPDATES` to the target recorded for the run. To resume,
the survey, source files, device and optimiser settings must match.
Each saved step must identify its parent state.

### Controls

| Setting | Interpretation |
| --- | --- |
| `UPDATES` | Target accepted updates per method. Increase it in the same raw directory to extend a run. |
| `DENSITY` | `matched` uses true density in both models. `initial` fixes Gardner density calculated before smoothing the initial velocity. |
| `SAMPLING` | `face` averages extended density to staggered velocity sites. `node` uses the pressure-node density at the same array index. |
| `NORM` | `full` norms all summed compressibility gradients. `active` excludes frozen rows inside the norm and auxiliary solves. Both freeze the outer velocity updates. |
| `START_BIAS` | Applies the chosen percentage below the frozen rows and clips to 1,000–4,900 m/s. Both methods invert this model. The two extra stress evaluations use the reference start at ±10% independently. |
| `DURATION` | Record length in seconds. Compare late arrivals and deep model error after extending the record. |
| `CAP` | Maximum nominal change per cell in m/s before backtracking. The notebook gives a lower bound on attainable velocity RMSE. |
| `FAST_REPLAY` | Runs ten replay comparisons before using device replay. False selects the standard path. |

The notebook defaults to matched density, face interpolation, full norm,
zero bias, a 2.5 s record and a 5 m/s cap. When called directly, the Python `Survey` class
defaults to `density="initial"` and `density_sampling="node"`.
Use one folder per configuration and one writer per folder.
Keep all accepted states if you plan to resume the run.

For externally modelled data, pass `observation_file=path` to `Survey`.
Provide a NumPy NPZ with real pressure `p` of shape `(nt_ext, ns*nr)` ordered
by shot, the sampling interval `dt` in seconds, and arrays `shots` and
`receivers` of effective grid coordinates in metres. The method `geometry()`
returns those three metadata fields. Resample independently generated data
to the same times and sites and match the physical source convention and
units. The file digest becomes part of the survey manifest.

### Interpreting results

`summary.json` records termination reasons, accepted counts, the reachable
RMSE bound and summary hashes. `history.csv` includes both objectives,
full and active gradient norms, depth errors and separate early and late lag
counts. `line_search.csv` records trials leading to accepted steps.
Failed attempts at termination remain in the path status. `comparison.npz`
stores the effective and requested acquisition geometry and velocity fields.
Trace lags are diagnostic. A small gradient norm alone does not establish
a correct model. Compare data fit, velocity error and elapsed evaluation
time. A large experiment can take hours and the raw files for 50 updates
per method can require more than 9 GB.
