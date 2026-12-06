"""
PyFWI-Acoustic
A GPU-accelerated framework for Acoustic Full Waveform Inversion and Time-Lapse Monitoring.
"""

# 1. Import the version from your local version.py file
from .version import version as __version__

# 2. Expose the Core Engines
#    FWI covers both objectives via objective_type='conventional'|'second_order';
#    GaussNewtonFWI is the truncated-Newton driver (Hessian-vector products).
from .fwi import FWI
from .optimization import FWI as GaussNewtonFWI
from .tlfwi import TimeLapse
from .wave_propagation import WavePropagator

# 3. Expose the Data and Acquisition Generators
from .model_dataset import ModelGenerator
from .acquisition import Source

# 4. Define what gets imported when a user types `from pyfwi_acoustic import *`
__all__ = [
    "__version__",
    "FWI",
    "GaussNewtonFWI",
    "TimeLapse",
    "WavePropagator",
    "ModelGenerator",
    "Source",
]
