.. _piflib-documentation:

PIFlib documentation
====================

PIFlib is a Python library for reading
plankton-imaging datasets, converting them to the Plankton Imaging Format (PIF),
and accessing the processed data. It provides a common interface to supported
source formats and their image data and metadata.

Get started
-----------

- :doc:`installation` explains how to install the library from a source checkout.
- :doc:`example-read-write` walks through reading an IFCB dataset, accessing an
   image and its metadata, converting the dataset to PIF, and reading the result.
   The example uses data included in the repository.

Working with datasets
---------------------

- :doc:`supported_formats` describes the supported readers, their input layouts,
   and their limitations. It also introduces the common reading API.
- :doc:`generic` explains how to configure the generic reader for datasets without a
   dedicated reader.
- :doc:`plankton_imaging_format` describes the raw dataset configuration and the
   unified PIF layout, including image data and metadata.
- :doc:`conversion` explains how to convert a supported dataset to PIF.
- :doc:`ecotaxa_export` explains how to export a converted image set to EcoTaxa.
- :doc:`readers` explains how to implement a reader for a new source format and how
   to provide readers and preprocessing functions from another package.

Reference
---------

- :doc:`api` documents the source data interfaces and dataset-specific readers.

Known limitations
-----------------

- PIFlib is not yet available from a public package index.
- Reader support and metadata availability vary by format. See
   :doc:`supported_formats` for details and other format-specific limitations.
- The PIF schema may change as the format evolves.

.. toctree::
   :maxdepth: 2
   :caption: Contents:
   :hidden:

   installation
   example-read-write
   supported_formats
   api
   generic
   plankton_imaging_format
   conversion
   ecotaxa_export
   readers
