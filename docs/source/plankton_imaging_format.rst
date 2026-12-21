The Plankton Imaging Format (PIF)
=================================

PIF is the processed dataset layout produced and consumed by PIFlib. This page
describes that layout, its metadata, and the raw/configuration structure used to
produce it. Metadata describes the data **as it is read**; it is descriptive, not prescriptive of how the data should be processed or used.

.. warning::

  The PIF schema is subject to change as the format evolves.

Dataset workflow
----------------

Raw data is obtained from its source repositories, either manually or using
source-specific tools. It is organized into repositories and image sets alongside
TOML metadata files. These files can be created or edited manually and contain
both descriptive metadata, such as names and identifiers, and configuration for
reading and conversion. The raw data and its metadata are
the source of truth for subsequent processing.

During conversion, the raw data and metadata are validated and written to PIF.
The resulting image data and metadata can be accessed with the PIF reader; see
:doc:`example-read-write` for a runnable example and :doc:`conversion` for
conversion guidance.

Folder Structure
----------------

A PIF dataset has the following structure:

-  ``raw``
   The data as we received it from the data owners + additional metadata

   -  ``repository-catalog.toml``
      Dataset metadata
   -  ``<Repository>/``
      One repository per collection of image sets with uniform data layout (e.g., *EcoTaxa*, *IFCB*). All image-sets within one repository use the same data reader. Note that there can be multiple repositories that use the same reader (e.g., *Generic* and *IFCB-generic*).
   -  ``repository.toml``
      Repository metadata.
   -  ``<Image Set>/``
      One folder per image set (e.g., EcoTaxa project or IFCB Bin).

      -  ``image-set.toml``
         Image set metadata.
      -  ``raw/``
         A folder containing the raw files from the repository for the image set.

-  ``processed``
   The image data and metadata after conversion to PIF. Metadata of processed data is stored as JSON (the raw metadata is hand-written TOML; conversion writes its JSON counterpart, see :ref:`settings-files`).

   -  ``repository-catalog.json``
   -  ``<Repository>/``
   -  ``repository.json``
   -  ``<Image Set>/``

      -  ``image-set.json``
      -  ``<repository slug>-<image-set-sensor slug>-<image-set-name slug>-images-<lmdb key offset>.lmdb``
         LMDB mapping ``image-lmdb-key`` to image data in blosc2 format, for the images
         without ``image-source-dataset-split``.
      -  ``<repository slug>-<image-set-sensor slug>-<image-set-name slug>-images-<lmdb key offset>-<split>.lmdb``
         The same for the images whose ``image-source-dataset-split`` is ``<split>``
         (``train``, ``validation`` or ``test``). See :ref:`images-lmdb`.
      -  ``<repository slug>-<image-set-sensor slug>-<image-set-name slug>-meta-<lmdb key offset>.parquet``
         Converted image metadata.
      -  ``<repository slug>-<image-set-sensor slug>-<image-set-name slug>-annotations-<lmdb key offset>.parquet``
         Per-image annotations, joined to the metadata on ``image-lmdb-key``. See
         :ref:`image-annotations`. **Absent** when the WorkUnit stored no annotations,
         which includes every image set whose annotations are redacted.
      -  ``<repository slug>-<image-set-sensor slug>-<image-set-name slug>-meta-<lmdb key offset>.status.json``
         WorkUnit status sidecar. Written atomically after the parquet and lmdb files are
         committed. Records the outcome of the last write attempt for this WorkUnit
         (``success``, ``incomplete``, ``failed``, or ``empty``) along with the sample count
         and, for ``incomplete`` results, the list of metadata columns that had missing values.
         Acts as the skip/retry gate for subsequent conversion runs: if absent, the WorkUnit
         is treated as uncommitted and re-run from scratch. See :doc:`conversion` for
         restart and retry behavior.
      -  ``reports/``
         Append-only audit log of all WorkUnit write attempts. Each ``.jsonl`` file
         corresponds to one conversion run and contains one JSON line per WorkUnit.
         Unlike the status sidecar (which reflects only the *current* committed state),
         the reports directory preserves the full history of retries across runs.

Provenance Metadata
-------------------

PIF metadata describes the data **as it is returned by the respective reader implementation**.
In some cases, however, it is also useful to preserve information about how the data was represented in the source dataset before ingestion.
Such information is considered **provenance metadata**.

Provenance metadata should be used for source-specific or pre-ingestion properties that may be helpful for traceability, reproducibility, or later reprocessing.

Provenance properties inherited from the source data include ``source`` in their names, for example ``image-source-dataset-split`` or ``source-channel-index``.

.. _settings-files:

Settings files
--------------

The sections below describe the hand-written TOML files of the raw data. Conversion
writes the same tables as JSON objects to ``repository-catalog.json``,
``repository.json`` and ``image-set.json``, with the following differences:

- The image set's reader sections (such as ``[generic]`` or ``[ifcb]``) and the channels'
  ``reader`` tables are left out, as they describe the raw data.
- ``[image-defaults]`` is left out, of the repository and of the image set alike, as
  conversion fills the defaults into the image metadata.
- ``image-set-redacted-fields`` is left out, as the redacted columns are absent from the
  output altogether.
- ``image-set-sensor-family`` is written as its canonical sensor family.
- ``[conversion]`` and ``image-set-num-items`` are added.
- Comments of the TOML files are not carried over.
- TOML dates, times and datetimes become ISO 8601 strings.
- JSON has no NaN or infinity, so a settings value that is one fails the conversion
  before any image is converted.

Raw data is read from the TOML files only and processed data from the JSON files only.
A catalog with a ``repository-catalog.json`` is processed and reads the
``repository.json`` of its repositories, which find and read their image sets by their
``image-set.json``, whatever reader their ``repository-type`` names; a catalog with a
``repository-catalog.toml`` is raw and reads the TOML files throughout. A catalog with
both settings files is refused. An image set opened on its own, without a repository, is
read from ``image-set.json`` by the ``pif`` reader and from ``image-set.toml`` by the
readers of raw data.

repository-catalog.toml
-----------------------

``[repository-ids]``
~~~~~~~~~~~~~~~~~~~~

Mapping of `repository-uuid` to an integer ID. The ID is used to assign a unique lmdb key range based on `image-set-id` and `repository-id`. `repository-id`-s should start at zero. ``piflib assign-ids`` sets the IDs in this section (see :doc:`conversion`); a single image set converted on its own needs none.


repository.toml
---------------

.. _repository-meta:

``[meta]``
~~~~~~~~~~

.. toml-section:: piflib.core.settings_schema.RepositoryMeta

.. _repository-image-set-defaults:

``[image-set-defaults]``
~~~~~~~~~~~~~~~~~~~~~~~~

*(optional)*

Meta fields on image set level may be listed in this section to provide default values across all image sets of a given repository, for example if all sets share the same copyright (``image-set-copyright``).

.. _repository-image-defaults:

``[image-defaults]``
~~~~~~~~~~~~~~~~~~~~

*(optional; used for conversion and left out of processed data)*

Item-level meta fields may be listed in this section to provide default values across all images of the repository. (See :ref:`image-set-image-defaults`.)

.. _repository-additional-sections:

``[image-set-ids]``
~~~~~~~~~~~~~~~~~~~

Mapping of `image-set-uuid` to an integer ID. The ID is used to assign a unique lmdb key range based on `image-set-id` and `repository-id`. `image-set-id`-s should start at zero and have to be unique per repository. ``piflib assign-ids`` sets the IDs in this section (see :doc:`conversion`); a single image set converted on its own needs none.


image-set.toml
--------------

-  :bold-code:`data-path`: The path relative to the root of the image set pointing to the image and metadata data, ``raw`` is used by default if not set. *(Optional.)*

During staged metadata authoring, partial validation can be useful before all required
fields are available. Use ``piflib.core.settings_schema.validate_image_set_metadata`` with
``ignore_required_fields=True`` to ignore missing-field errors while still reporting
invalid values/types and forbidden extra fields.

An image set read by a reader with its own section in ``image-set.toml`` is validated
against that reader's settings model; pass ``model=image_set.SETTINGS_MODEL`` to do the
same.

.. _image-set-conversion:

``[conversion]``
~~~~~~~~~~~~~~~~

Set automatically during writing. Contains the outcome of the last conversion run and any associated flags.

.. toml-section:: piflib.core.settings_schema.ConversionInfo

.. _image-set-meta:

``[meta]``
~~~~~~~~~~

Some image-set metadata fields are defined by `iFDO Core <https://www.ifdo-schema.org/overview/iFDO-core/>`__ and `iFDO Capture <https://www.ifdo-schema.org/overview/iFDO-capture/>`__.

.. toml-section:: piflib.core.settings_schema.ImageSetMeta

The compatibility column compares fields with `iFDO 2.1.0
<https://www.ifdo-schema.org/schemas/v2.1.0/ifdo.json>`__. A checkmark denotes a
compatible field. A blank cell indicates a PIF-specific field, and text
explains any qualification or mapping to a differently named iFDO field.

.. _image-set-culture:

``[meta.image-set-culture]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the data is from a culture, at least the responsible lab is to be stated. `image-set-region` is to be interpreted as the region, from which
the original sample was extracted, if known. Furthermore, if the data is from a monoculture, the species should be indicated as a singular value under `image-annotations` in :ref:`image-set-image-defaults`!

.. toml-section:: piflib.core.settings_schema.ImageSetCulture

.. _image-set-channel:

``[[meta.image-set-channel]]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One entry in `image-set-channel` describes exactly one output channel in the converted PIF data.
This info will (in part) flow into the meta header of each individual image so that the model knows how to interpret each channel.
Note that the fields are ``descriptive``, not ``prescriptive``, thus they reflect what is contained in the image channels, not what should be done with them.

.. toml-section:: piflib.core.settings_schema.Channel

Note: the ``reader`` field, if present, must either be present in *all* channels or in *none*.
The ``statistics.*`` fields are computed across the whole image set after conversion.

.. _image-set-image-defaults:

``[image-defaults]``
~~~~~~~~~~~~~~~~~~~~

*(optional; used for conversion and left out of processed data)*

Item-level meta fields may be listed in this section to provide default values across all images of the image set.
Conversion fills them into the image metadata (the parquet files), which is where the
processed data has them from.

These could include for example:

.. toml-section:: piflib.core.settings_schema.ImageDefaults

For ``image-annotations``, a scalar string value or an array of such may be specified as labels.

This section is also how an image set states that a numeric field genuinely has no
value -- a culture with no position, for instance, sets ``image-latitude = nan``.
Conversion does not infer that on a reader's behalf: a numeric column that arrives
without a single value in it is rejected, naming the column, rather than read as
"every image is missing this". The converted column keeps its numeric type, so
processed data converts again without the default.

.. _image-set-ifcb:

``[ifcb]``
~~~~~~~~~~~~~

*(optional; used for conversion and left out of processed data)*

Configuration specific to IFCB processing can be added to the ``image-set.toml``.

.. toml-section:: piflib.core.settings_schema.Ifcb

``[ifcb.mapping.fields.<field>]`` entry fields:

.. toml-section:: piflib.core.settings_schema.IfcbMappingFieldEntry

Example:

.. code-block:: toml

    [ifcb.mapping]
    csv-file = "metadata.csv"
    bin-col = "pid"
    seabass-metadata = "XYZ_flow_thru_IFCB_plankton_and_particles.zip"
    skip = "skip"

    [ifcb.mapping.fields.image-latitude]
    source-type = "csv"
    source-name = "latitude"

    [ifcb.mapping.fields.image-longitude]
    source-type = "hdr"
    source-name = "longitude"

    [ifcb.mapping.fields.image-depth-meters]
    source-type = "sb"
    source-name = "measurement_depth"

.. _images:

<repository slug>-<instrument slug>-<image-set-name slug>-meta.parquet
----------------------------------------------------------------------

Columnar Metadata, one row per image (automatically resolved (created) in ``processed``).

Every image set is written with the same fixed parquet schema, missing columns are written as ``null``.
The schema, including types, is :py:data:`piflib.core.metadata_schema.METADATA_SCHEMA`.
Note that measured quantities are often stored as ``float32``, well inside the accuracy
of the instruments the values come from. Every datetime column has to be supplied as UTC.
``image-annotations`` follows iFDO with adaptations and is documented separately below.

The ``Required`` column means the bundle's metadata must provide the field, either from
the input data or by reader-side computation. Fields added only during conversion are
not reader requirements. A checkmark in the iFDO compatibility column indicates compatible
fields.

.. toml-section:: piflib.core.settings_schema.ImageMetadata
   :exclude: image-bin-*, image-individual-volume-liter

.. _image-bin:

Volume bin metadata for geospatial exploration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A volume bin is a sampling unit that groups images and has a known sampled water volume.
Each image belongs to exactly one bin. Volume bins enable volume-normalized analysis
such as abundance and biomass. For example:

.. math::

   \text{class concentration} = \frac{\text{count in bin}}{\text{bin volume}}

At the image set level, ``image-set-bin-strategy`` describes the binning strategy,
for example by latitude and longitude or a combination of spatial and temporal
categories. The following table lists the bin-related image metadata fields.

.. toml-section:: piflib.core.settings_schema.ImageMetadata
   :include: image-bin-*, image-individual-volume-liter

.. _image-annotations:

``image-annotations``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Array with one mapping per annotated shape, which indicates its shape and associated labels.
Readers are expected to emit exactly this form.

- :bold-code:`shape`: Type of shape. See :class:`~piflib.core.enums.Shape` for possible values. *(Required.)*
- :bold-code:`labels`: Non-empty array of string labels. *(Required, except on a*
  ``mask`` *entry, where it may be null — see below.)*
- :bold-code:`object-id`: Pixel value identifying this object in the sibling mask
  array (see the ``mask_data`` sub-database below). Unique across that array's planes
  and never ``0``, which is background. Which plane holds it is a packing detail and
  is deliberately not recorded.
  *(Required if — and only meaningful when —* :bold-code:`shape` *is* ``mask``\ *.)*

.. code:: python

   [
      {
         "shape": "polygon",
         "labels": ["egg sack"]
      },
      {
         "shape": "whole_image",
         "labels": ["blurry", "Copepoda"]
      }
   ]

.. _annotations-table:

<repository slug>-<instrument slug>-<image-set-name slug>-annotations-<lmdb-key-offset>.parquet
------------------------------------------------------------------------------------------------

The columnar form of the above: one row per **label**, joined to the metadata parquet
on ``image-lmdb-key``.

=========================  ==========  ===============================================
Column                     Type        Meaning
=========================  ==========  ===============================================
``image-lmdb-key``         int64       Join key, the same value as in the metadata.
``annotation-index``       int32       Which annotation of that image the row belongs
                                       to. Two rows sharing it are two labels of *one*
                                       annotation, which would otherwise be
                                       indistinguishable from two annotations carrying
                                       one label each.
``shape``                  string      See :class:`~piflib.core.enums.Shape`.
``object-id``              int32       Null unless ``shape`` is ``mask``.
``label``                  string      Null for an annotated object whose class is not
                                       known. The row still exists, so an image's mask
                                       objects stay derivable from this table alone.
=========================  ==========  ===============================================

The two representations serve different consumers and are expected to differ in shape:

============================  ==========================  ==========================
Where                         Consumer                    Shape
============================  ==========================  ==========================
blosc2 metalayer              training                    per-image, nested
this table                    query, analysis, curation   columnar, flat, joinable
============================  ==========================  ==========================

The file is **absent** when the WorkUnit stored no annotations — including when they
are redacted (see :bold-code:`image-set-redacted-fields`). Read that as "no annotations"
rather than as an error.

The invariants stated above become ordinary predicates on this table: ``object-id``
is non-null exactly when ``shape = 'mask'``, and for one ``image-lmdb-key`` the
distinct ``object-id`` values of its mask rows are exactly the non-zero values present
in that image's mask array, numbered from 1 without gaps.


.. _images-lmdb:

<repository slug>-<instrument slug>-<image-set-name slug>-images-<lmdb-key-offset>.lmdb
---------------------------------------------------------------------------------------

LMDB file containing a large number of images in **blosc2** format.
It maps ``image-lmdb-key`` to image data (automatically resolved (created) in ``processed``)

A WorkUnit stores the images of each value of ``image-source-dataset-split`` in a
file of its own, named with the split appended (``...-images-<lmdb-key-offset>-train.lmdb``),
and the images without a split in the file without suffix. The keys of a WorkUnit are
unique across these files. Files that would hold no image are not written, so a
WorkUnit whose images all have a split has no file without suffix.

The file holds the ``image_data`` sub-database and, once a mask has been written to
it, a sibling ``mask_data``. Both use integer keys:

- ``image_data``: maps ``image-lmdb-key`` to the image, ``C x H x W``.
- ``mask_data``: maps the *same* ``image-lmdb-key`` to per-object segmentation
  masks, ``N x H x W`` ``uint16``, where ``H``, ``W`` match the image. Each object is
  a distinct non-zero pixel value, unique across the planes and numbered from 1; ``0``
  is background. Objects that do not overlap share a plane, so ``N`` is the deepest
  overlap in the image and *not* its object count — an image with three hundred
  well-separated objects is one plane. The class of an object is not encoded in its
  id but in the ``labels`` of the annotation entry carrying that ``object-id``.

  Only images that actually have mask annotations have an entry here, and the
  sub-database itself is created by the first mask written — so a file for an image
  set with no masks does not carry an empty ``mask_data``, it carries none at all,
  and is indistinguishable from a file written before mask support existed. That is
  what lets a reader answer "no masks here" from the file itself rather than from a
  version flag. Masks are not written when ``image-annotations`` is redacted (see
  :bold-code:`image-set-redacted-fields`).
