Exporting to EcoTaxa
====================

`piflib` writes a converted (PIF) image set as archives that the "Import" task of
`EcoTaxa <https://ecotaxa.obs-vlfr.fr>`_ accepts. The export works on one image set at
a time and needs no repository or catalog.

What the export produces
------------------------

An image set in ``path/to/pif/my-image-set`` becomes ``my-image-set.zip`` (the
directory name, slugified) in the output directory. The archive contains
``ecotaxa_my-image-set.tsv`` and one PNG per image. An image set with more images
than the maximum per archive (default 20,000) is split into ``my-image-set-1.zip``,
``my-image-set-2.zip``, … Every archive is checked with pyecotaxa's
``Archive.validate()`` before the export finishes.

Images with one channel become a grayscale PNG and images with three channels an RGB
PNG. Any other number of channels gives one grayscale PNG per channel
(``img_rank`` 0, 1, …). Images that are not 8-bit are rescaled per image to the full
8-bit range.

Metadata mapping
----------------

.. list-table::
   :header-rows: 1

   * - EcoTaxa column
     - From PIF
   * - ``img_file_name``
     - ``<image-lmdb-key>.png``
   * - ``img_rank``
     - ``0`` (see the images above)
   * - ``object_id``
     - ``image-uuid``
   * - ``object_lat`` / ``object_lon``
     - ``image-latitude`` / ``image-longitude``
   * - ``object_date`` / ``object_time``
     - ``image-datetime`` (UTC) as ``YYYYMMDD`` / ``HHMMSS``
   * - ``object_depth_min`` / ``object_depth_max``
     - ``image-depth-meters`` (both)
   * - ``object_annotation_category``
     - first label of the first whole-image annotation
   * - ``object_annotation_status``
     - the chosen annotation status, only where there is a category
   * - ``sample_id``, ``acq_id``, ``process_id``
     - ``image-bin-id``, or the slugified ``image-set-name`` where it is missing

Every other metadata column with at least one value is exported as
``object_<name>``: the column name without ``image-``, with ``-`` replaced by ``_``.
For example, ``image-pixel-size-um`` becomes ``object_pixel_size_um`` and
``image-name`` becomes ``object_name``. The image set's name, uuid, handle and
copyright are added as ``sample_set_*`` columns and its sensor as
``acq_set_sensor``; any of them missing from the image set's metadata are left out.
Mask and polygon annotations are not exported. Label names are written as they are
in the PIF; EcoTaxa asks you to match them to its taxonomy during import.

Annotation status
-----------------

The PIF does not record whether a label was made or checked by a human, so the
export cannot tell. The annotation status applies to every exported label of an
image set:

- ``predicted`` (default): for labels of unknown origin. They show up in EcoTaxa as
  unvalidated.
- ``validated``: only for image sets whose labels are known to be human-checked,
  e.g. sets that came from EcoTaxa with only validated objects.

Export on the command line
--------------------------

.. code-block:: bash

   uv run piflib export-ecotaxa path/to/pif/my-image-set --out path/to/archives

``--max-objects`` sets the most images per archive, ``--annotation-status`` the
status of the exported labels, and ``--verbose`` adds debug logging and tracebacks.
The command prints the path of every written archive. Run
``uv run piflib export-ecotaxa --help`` for all options.

Export from Python
------------------

.. code-block:: python

   from piflib.exporters.ecotaxa import export_ecotaxa

   archives = export_ecotaxa("path/to/pif/my-image-set", "path/to/archives")

``export_ecotaxa`` also accepts an image set that is already open, e.g. from
``open_image_set(path, "pif")`` or from a catalog of converted repositories.

.. autofunction:: piflib.exporters.ecotaxa.export_ecotaxa
