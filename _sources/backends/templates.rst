.. _reference_templates:

Available methods
=================

HTTomo processing methods are provided by the :ref:`backends_list`. Each
available method has a YAML template containing its module path, parameters
and default values. Copy these templates when :ref:`configuring a pipeline
<how_to_configure_pipeline>`.

The current catalogue reflects the processing-library versions used by the
HTTomo-backends documentation build. It is published independently of HTTomo;
check the versions installed in your environment before copying parameters.
For a tagged HTTomo release, use :ref:`versioned_downloads`.

.. _latest_templates:

Current method reference
------------------------

The method templates are generated and published by `HTTomo-backends
<https://diamondlightsource.github.io/httomo-backends/>`_. Select the library
used by your pipeline:

* `HTTomolibGPU methods (GPU)
  <https://diamondlightsource.github.io/httomo-backends/api/backend-httomolibgpu.html>`_
* `HTTomolib methods (CPU)
  <https://diamondlightsource.github.io/httomo-backends/api/backend-httomolib.html>`_
* `TomoPy methods (CPU)
  <https://diamondlightsource.github.io/httomo-backends/api/backend-tomopy.html>`_

Download the `complete current template catalogue
<https://diamondlightsource.github.io/httomo-backends/api/template_downloads.html>`_
as a ZIP, or download an individual YAML file from its module page.

If the published catalogue differs from your installed libraries, generate and
validate templates locally using the `generator and API-checking guide
<https://diamondlightsource.github.io/httomo-backends/utilities/yaml_generator.html>`_.
The backend metadata package alone does not install the processing libraries;
HTTomo's CPU/GPU extras and the selected pipeline determine which are required.
