# Configuration file for the Sphinx documentation builder.

import os
import sys

# Point to the root directory where pyfwi_acoustic folder lives
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# -- Project information -----------------------------------------------------
project = "PyFWI-Acoustic"
copyright = "2026, Oyekan Hammed"
author = "Oyekan Hammed"

# Single source of truth: pyfwi_acoustic/version.py (fallback if not importable)
import runpy

release = runpy.run_path(
    os.path.join(os.path.dirname(__file__), "..", "pyfwi_acoustic", "version.py")
)["version"]

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Supports Google/NumPy style docstrings
    "sphinx.ext.viewcode",  # Adds links to your source code
    "nbsphinx",  # Supports Jupyter Notebooks
    "myst_parser",  # Supports Markdown files like README.md
]

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# Numerical examples are run explicitly by researchers, not during doc builds.
# Full FWI examples can exhaust a documentation worker's runtime or memory.
nbsphinx_execute = "never"

# -- Options for HTML output -------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path = []

# Napoleon settings to make your docstrings look great
napoleon_google_docstring = True
napoleon_numpy_docstring = True

# Optional dependencies that are NOT installed on Read the Docs; autodoc
# replaces them with mocks so importing torchfwi / wave_propagation_torch /
# seismic_io does not kill the build. pyopencl itself is real (pocl driver
# installed via readthedocs.yaml apt_packages).
autodoc_mock_imports = ["torch", "segyio", "hdf5storage"]
