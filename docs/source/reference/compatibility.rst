.. _compatibility:

Version compatibility
=====================

Use the Python, NumPy and CuPy versions declared by the installed HTTomo
release. These packages affect the runtime interface and should not be upgraded
independently without testing the complete environment.

.. list-table:: Current and historical runtime requirements
   :header-rows: 1
   :widths: 18 20 22 20 20

   * - HTTomo release
     - Python
     - NumPy
     - CuPy
     - Pipeline archive
   * - Current development branch
     - 3.12 or later
     - >=2.4,<3
     - >=14.2
     - Current generated examples
   * - 3.3.2
     - 3.12 or later
     - 2.4.x
     - 14.2.x
     - 3.3
   * - 3.3.0--3.3.1
     - 3.12 or later
     - 2.4.x
     - 14.0.x
     - 3.3
   * - 3.2.x
     - 3.12 or later
     - 2.4.x
     - 14.0.x
     - 3.2
   * - 3.1.x
     - 3.12 or later
     - 2.4.x
     - 14.0.x
     - 3.1

The current installation recipe uses OpenMPI 4.1.6, a parallel build of h5py,
and TomoPy 1.15.3 when TomoPy methods are required. ``mpi4py`` and h5py must be
built against compatible MPI libraries. CuPy's CUDA runtime must also be
supported by the installed NVIDIA driver.

Backend packages
----------------

HTTomo does not pin every companion package to one exact version. Minimum
requirements alone do not guarantee API compatibility: processing-library
interfaces, backend metadata and generated templates evolve together. Treat
them as one tested environment:

* use :ref:`versioned_downloads` for templates and pipelines matching a tagged
  HTTomo release;
* do not combine generated templates from ``main`` with an older release;
* rerun ``python -m httomo check PIPELINE INPUT`` after changing a backend;
* test a representative small dataset before a production run; and
* report the versions of HTTomo, ``httomo-backends`` and all processing
  libraries when requesting support.

The documentation build for this branch uses the ``httomo-backends`` version
pinned in ``docs/source/doc-pip-requirements.txt`` to generate the complete
pipeline examples. The current method reference is published separately by
``httomo-backends``. Neither resource is a universal runtime compatibility
guarantee.

The current documentation examples use ``httomo-backends==2.0.0``. GPU
reconstruction requires the refactored ToMoBAR >=2026.4.0, ASTRA >=2.5 and a
compatible HTTomolibGPU release. ToMoBAR 2026.4 removes older reconstruction
classes and parameter-dictionary APIs; standalone ToMoBAR scripts need migration.
HTTomo pipelines continue to call the public ``httomolibgpu`` functions, using
their YAML parameters rather than ToMoBAR's Python settings objects.

Release information
-------------------

Consult the `HTTomo releases page
<https://github.com/DiamondLightSource/httomo/releases>`_ for changes and
upgrade notes. The authoritative requirements for any tag are its
``pyproject.toml`` and installation documentation.
