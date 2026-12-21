=========================
Supported dataset formats
=========================

PIFlib currently supports the four raw-data readers in the matrix below.
The reader is selected by ``meta.repository-type`` in ``repository.toml``, or by
the ``reader`` given to :py:func:`~piflib.core.open_image_set` for a single
image set.

.. list-table::
   :header-rows: 1
   :widths: 14 31 30 25

   * - Reader
     - Input layout and required files
     - Images and metadata
     - Dependencies and limitations
   * - ``ecotaxa``
     - An image set containing one ``export_*.zip`` archive, a TSV export
       with images from the EcoTaxa web interface, split (e.g. by sample) or
       not.
     - Metadata is read from the ``ecotaxa_*.tsv`` files of the archive and
       images from the folders next to them, one image per object. Date and
       time are taken as UTC, depth becomes ``image-depth-meters``, and
       validated classifications become annotations. Pixel size and sampled
       volume are derived by :ref:`rules per sensor family
       <ecotaxa-instrument-rules>` (``meta.image-set-sensor-family``).
     - Uses the project's standard dependencies. Export the project with its
       sample, acquisition and process columns, as most rules read them; what
       no rule finds has to come from ``[image-defaults]``.
   * - ``ifcb``
     - IFCB Dashboard bins may be plain ``.roi``/``.adc``/``.hdr`` filesets or
       ``.zip`` bins. With ``ifcb.nested-bins = true``, bins can be read from
       ZIP archives; ``ifcb.workunit-depth`` can select nested work units.
     - Images and bin metadata are read through ``pyifcb``. Additional fields
       can be mapped from configured header, CSV, SeaBASS, or time-series data.
       Plain filesets require matching ``.adc`` and ``.hdr`` files with the
       ``.roi`` file.
     - ``pyifcb`` is installed with the project.
   * - ``cpics``
     - ``.roicoords.txt`` files provide image records; images are stored in
       ``.tar`` or ``.tar.gz`` archives. A configured
       ``CPICSExtraVariables.csv`` and syslog files can supply extra metadata.
     - Image records provide filenames, timestamps, and ROI coordinates; the
       CTD columns of ``.roicoords.txt`` are not read. Images must decode as
       RGB.
     - Uses the project's standard dependencies. Configure the timezone for
       the source timestamps.
   * - ``generic``
     - The layout is configured in ``image-set.toml`` as ``single``
       (one bundle), ``filesystem`` (multiple work units on disk), or
       ``archive`` (work units inside one archive).
     - Image extensions, metadata location, source columns, and field mapping
       are configured per image set. Metadata can be read from CSV, JSON,
       Parquet, Excel, Feather, fixed-width text, text, TSV, or HDF5. Images
       use Pillow by default; ``tifffile`` can be selected for TIFF arrays.
     - Requires per-dataset configuration. Reading nested CytoSense ``.cyz``
       archives requires the optional ``cyz`` extra
       (``uv sync --extra cyz``). See :doc:`generic` for layout examples and
       configuration details.

Terminology
-----------

.. list-table:: Mapping between different terminologies
   :header-rows: 1

   * - Repository
     - ImageSet
     - ImageBundle
   * - **Ecotaxa**
     - Project
     -
   * - **IFCB Dashboard**
     - Dataset (per year)
     - Bin
   * - **CPICS**
     -
     - :code:`*.roicoords.txt`

Common API
----------

Raw readers use the same catalog, repository, image-set, work-unit, and
image-bundle interfaces. Readers with metadata support map fields to the common
image-level schema; see :doc:`plankton_imaging_format`. This example opens the first image
bundle in a catalog and reads its metadata and first image:

.. code-block:: python

   from piflib.core import RepositoryCatalog

   catalog = RepositoryCatalog("/path/to/catalog/raw")
   with catalog:
       repository = next(iter(catalog))
       with repository:
           image_set = next(iter(repository))
           with image_set:
               work_unit = next(iter(image_set.work_units()))
               with work_unit:
                   bundle = next(iter(work_unit))
                   with bundle:
                       metadata = bundle.metadata
                       image = bundle.images[metadata.index[0]]
                       print(metadata.head())
                       print(image.shape)  # channels x height x width

The :doc:`example-read-write` provides a complete runnable example using the test data.

Processed and special reader types
----------------------------------

The ``pif`` reader opens processed Plankton Imaging Format (PIF) data; it is
not a raw-source format. See :doc:`plankton_imaging_format` for the processed layout.
``null`` is a special/test reader, not a source format.

PlanktonImager and ImageStreamX data have no reader of their own in the library;
the ``generic`` reader reads them (see :doc:`generic`).
