PyFWI-Acoustic
==============

A 2D variable-density acoustic research framework for waveform inversion,
compressibility-gradient-norm minimization, and time-lapse monitoring.
OpenCL implements forward, transpose, tangent-linear, and additional
adjoint calculations. See the numerical contract and verification scope
before interpreting inversion or sensitivity results.

.. toctree::
   :maxdepth: 1

   sub_doc/installation
   sub_doc/quickstart
   sub_doc/wave_propagation
   sub_doc/fwi_engine
   sub_doc/second_order
   sub_doc/tl_fwi
   sub_doc/examples
   sub_doc/verification
   modules

Citation and license
--------------------

See ``CITATION.cff`` and ``LICENSE``. This GPL-3.0 derivative builds on
Mardan, Giroux, and Fabien-Ouellet (2023), SoftwareX 22, 101384,
doi:10.1016/j.softx.2023.101384.
