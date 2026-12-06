# Theory and numerical contract

## Files

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Theory asset map and reading/build order. |
| [Gradient_Norm_Based_Objective_Functional_for_Seismic_Inversion.tex](Gradient_Norm_Based_Objective_Functional_for_Seismic_Inversion.tex) | Constant-density scalar derivation using squared slowness. |
| [Gradient_Norm_Based_Objective_Functional_for_Seismic_Inversion.pdf](Gradient_Norm_Based_Objective_Functional_for_Seismic_Inversion.pdf) | Compiled scalar derivation. |
| [Gradient_Norm_Objective_Functional_for_Acoustic_FWI_First_Order_Derivation.tex](Gradient_Norm_Objective_Functional_for_Acoustic_FWI_First_Order_Derivation.tex) | Variable-density first-order derivation in compressibility coordinates. |
| [Gradient_Norm_Objective_Functional_for_Acoustic_FWI_First_Order_Derivation.pdf](Gradient_Norm_Objective_Functional_for_Acoustic_FWI_First_Order_Derivation.pdf) | Compiled first-order derivation. |
| [discrete_implementation.tex](discrete_implementation.tex) | Shared discrete specification included by four parent documents; not a standalone build. |
| [theory.ipynb](theory.ipynb) | Explanatory continuous derivation aligned with the maintained contract. |
| [theory - continuous.ipynb](theory%20-%20continuous.ipynb) | Points to the maintained derivation sources. |
| [README___Acoustic_Kernel_File/main.tex](README___Acoustic_Kernel_File/main.tex) | Kernel inventory and staggered finite-difference derivation. |
| [README___Acoustic_Kernel_File/main.pdf](README___Acoustic_Kernel_File/main.pdf) | Compiled kernel guide. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/main.tex](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/main.tex) | Propagation, adjoint derivatives, API and reproducible workflows. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/main.pdf](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/main.pdf) | Compiled propagation/gradient guide. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/ref.bib](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/ref.bib) | Guide bibliography. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_1.png](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_1.png) | Current shared-FWI workflow: trial preparation, forward/adjoint evaluation, objective selection and constrained optimization. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_1.svg](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_1.svg) | Editable vector version of the FWI workflow diagram. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_2.png](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_2.png) | Current source/recording/checkpoint schedule and the complete gradient-norm derivative passes. |
| [README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_2.svg](README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/waveprop_flowchart_2.svg) | Editable vector version of the propagation/derivative schedule. |

## Reading and build order

Read the derivations in this order:

1. `Gradient_Norm_Based_Objective_Functional_for_Seismic_Inversion.tex`: the constant-density scalar formulation with squared slowness.
2. `Gradient_Norm_Objective_Functional_for_Acoustic_FWI_First_Order_Derivation.tex`: the first-order pressure/velocity formulation with variable density and compressibility.
3. `discrete_implementation.tex`: the authoritative connection to the actual discrete engine, included in both papers and both guides.
4. `README___Acoustic_Kernel_File/main.tex`: the active kernel inventory and staggered finite-difference coefficient derivation.
5. `README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation/main.tex`: the public API and reproducible workflow.

`theory.ipynb` provides an explanatory continuous derivation. `theory - continuous.ipynb` links the continuous derivations to the discrete specification.

The Euclidean gradient norm is computed from the sum of shot gradients in compressibility coordinates only. The shared include states its joint-model rank deficiency at zero selected gradient, the fixed-density limits of the squared-conditioning statement, complete indexed adjoint/meta-adjoint correlations, and the damping-aware CFL restriction. Convergence improvement and resistance to cycle skipping remain experimental questions.

`discrete_implementation.tex` is an include, not a standalone LaTeX document. It is compiled through the four parent documents listed above; use the repository build command rather than compiling that include directly.

Build all four PDFs with `python tools/build_theory.py` from the repository root. The script uses Tectonic from PATH or obtains a pinned official Windows compiler inside the ignored `.tools/` directory. Logs are under `build/theory/`. Initial builds require network access for the LaTeX bundle.

The two implementation flowcharts are generated by `python tools/build_workflow_diagrams.py`.
Their PNG versions are embedded in the propagation guide; companion SVGs preserve
editable vector artwork. They distinguish forward interval replay from the
transpose adjoint, show source/recording endpoint order, and retain data curvature,
source terms, padding folds and the explicit coefficient derivative in the
gradient-norm path. The shared discrete include remains the detailed specification.
