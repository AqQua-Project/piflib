Generic Reader
==============

The generic reader handles datasets that don't have a dedicated reader. It is configured
entirely through ``image-set.toml`` and supports a wide range of data layouts, archive
formats, metadata file formats, and field mappings.

Data layout formats
-------------------

The top-level ``format`` key in ``[generic]`` tells the reader how the data is organized on
disk. There are three options.

``single`` — one bundle, no nesting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use this for small datasets that are a single archive or directory containing all images,
with metadata either inside it or at the image set root.

.. code-block:: text

   <image-set-root>/
     IFCB_images.zip        ← the bundle (set via generic.bundle.file)
     metadata.csv           ← metadata at root (metadata-location = "root")

.. code-block:: toml

   [generic]
   format = "single"

   [generic.bundle]
   file = "IFCB_images.zip"

   [generic.bundle.meta]
   metadata-file = "metadata.csv"
   metadata-location = "root"
   timezone = "UTC"

``filesystem`` — multiple workunits on disk
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use this when there are multiple archives or directories on the filesystem, each
representing a workunit. The ``[generic.workunits]`` glob is evaluated at the image set
root; each match becomes a ``GenericWorkUnit``. Within each workunit the ``[generic.bundle]``
glob finds the bundles.

.. code-block:: text

   <image-set-root>/
     cruise_01.zip          ─┐
       Zooscan_01/          ← bundle (matched by generic.bundle.glob)
         metadata.csv
         image_01.jpg
       Zooscan_02/
         ...
     cruise_02.zip          ─┘

.. code-block:: toml

   [generic]
   format = "filesystem"

   [generic.workunits]
   glob = "*.zip"

   [generic.bundle]
   glob = "Zooscan*/*"

   [generic.bundle.meta]
   metadata-file = "metadata.csv"
   metadata-location = "preprocessed"   # see metadata-location below
   timezone = "UTC"

``archive`` — workunits inside a single zip
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use this when all workunits are packed inside one top-level zip archive. The reader opens
the zip with ``zipfile.Path`` (no extraction to disk) and finds workunits by glob. Workunits
may themselves be nested archives (e.g. ``.tar.gz``) or directories inside the outer zip.

.. code-block:: text

   <image-set-root>/
     camera_crops.zip                 ← single zip, found automatically
       01-EX01/
         Crops-CAM01.tar.gz       ─┐    ← workunits (matched by generic.workunits.glob)
           Crops/        ← bundle (matched by generic.bundle.glob)
             image_001.tiff
             image_002.tiff
         Crops-CAM02.tar.gz       ─┘

.. code-block:: toml

   [generic]
   format = "archive"
   archive-file = "camera_crops.zip"

   [generic.workunits]
   glob = "01*"

   [generic.bundle]
   glob = "Crops*"

   [generic.bundle.meta]
   metadata-from-filename = '...'   # extract metadata, e.g., datetime or label from filenames


Configuration reference
-----------------------

``[generic]``
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``format``
     - string
     - yes
     - Layout format: ``single``, ``filesystem``, or ``archive``
   * - ``archive-file``
     - string
     - no
     - if ``format`` is ``archive``, supply the filename of the archive here

``[generic.preprocessing]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Optional preprocessing step that runs at image set load time and transforms raw source
files into the form expected by the reader (e.g. building a metadata CSV from a binary
or proprietary format). ``func`` names a function that piflib provides (see
:ref:`generic-preprocessing-functions`), that an installed package provides, or
that was registered in the running Python process.
It should not change the image data, only produce preprocessed metadata. It should output
one metadata file per bundle. It can optionally supply an additional file that contains
image-level default metadata per bundle.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``func``
     - string
     - yes
     - Name of the preprocessing function
   * - ``in-files``
     - table
     - yes
     - Named input paths relative to image set root
   * - ``args``
     - table
     - no
     - Arbitrary extra arguments passed to the function

.. code-block:: toml

   [generic.preprocessing]
   func = "preprocess_class_roi_station_csv"
   in-files = { csv-file = "list_of_images.csv" }
   args = { stations = { "Station A" = [44.12, -30.25], "Station B" = [44.05, -30.4] } }

Preprocessing cache
^^^^^^^^^^^^^^^^^^^

Preprocessing is skipped on subsequent opens of an image set when the function has not
changed. A hash of the function source and ``args`` is stored in
``<data-path>/.preprocessed/.cache/<func-name>.hash`` after a successful run.
On the next open the stored hash is compared to the current one; if they match,
preprocessing is skipped.

**What invalidates the cache** (causes preprocessing to re-run):

- The body of the preprocessing function itself is edited.
- Any module-level helper function it calls directly (by name) is edited — the cache
  computes the hash recursively over all same-module helpers reachable by name calls.
- An ``args`` value in ``[generic.preprocessing]`` is changed.

**What does not invalidate the cache:**

- Changes to helpers called indirectly (e.g. via a variable, ``getattr``, or an imported
  helper from another module).
- Changes to the input files declared in ``in-files``.

If the source of the function cannot be read, e.g. because it was typed into an
interactive Python prompt, there is no hash: the function runs every time the image
set is read, and a warning says so.

To force preprocessing to re-run, delete the cache directory::

   rm -rf <data-path>/.preprocessed/.cache/

Writing a preprocessing function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A preprocessing function has this signature:

.. code-block:: python

   def preprocess_myformat(
       in_files: dict[str, Path],
       args: dict,
       output_dir: Path,
   ) -> None:
       ...

- ``in_files`` — ``{key: absolute Path}`` for each entry in ``[generic.preprocessing.in-files]``
- ``args`` — the ``[generic.preprocessing.args]`` table as a plain dict
  (empty dict if the key is absent)
- ``output_dir`` — the directory to write all output to,
  ``<data-path>/.preprocessed/``, which is where the reader looks for it. It exists
  when the function is called.

The function must write all output files itself; the caller does not do any I/O beyond
storing the cache hash on success.

**Single flat output** (``format = "single"``) — write one file directly into
``output_dir``::

   metadata_df.to_csv(output_dir / "preprocessed_metadata.csv", index=False)

The bundle config should then declare ``metadata-file = "preprocessed_metadata.csv"``
with ``metadata-location = "preprocessed"``.

**One metadata file per bundle** (``metadata-location = "preprocessed"``) — write into
``output_dir/<workunit>/<bundle>/``. Use the provided helpers, so the names match what
the reader derives from the source files:

.. code-block:: python

   from pathlib import Path
   from piflib.readers.common.utils import (
       bundle_name_from_path,
       preprocessed_metadata_path,
       workunit_name_from_path,
   )

   def preprocess_myformat(in_files, args, output_dir):
       pattern = in_files["glob"]
       for archive in sorted(pattern.parent.glob(pattern.name)):
           workunit_name = workunit_name_from_path(archive)
           # ... iterate bundles inside the archive ...
           bundle_name = bundle_name_from_path(bundle_path)
           out_path = preprocessed_metadata_path(
               output_dir, workunit_name, bundle_name, "metadata.csv"
           )
           out_path.parent.mkdir(parents=True, exist_ok=True)
           metadata_df.to_csv(out_path, index=False)

A complete example, with the configuration it is used with:

.. literalinclude:: ../../examples/example_preprocessing.py

.. _generic-preprocessing-functions:

Where preprocessing functions come from
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``func`` is looked up by name in three places:

- **piflib**: every public function in ``src/piflib/readers/common/preprocessing.py``.
  Helpers in that module have to be private (start with ``_``). A function that is
  useful for others can be added there by a merge request.
- **Installed packages**: a package lists its functions in the
  ``piflib.preprocessing`` entry point group of its ``pyproject.toml``. They are
  available as soon as the package is installed, including to ``piflib convert``:

  .. code-block:: toml

     [project.entry-points."piflib.preprocessing"]
     preprocess_myformat = "mypackage.preprocessing:preprocess_myformat"

- **The running Python process**: for trying out a function, e.g. in a notebook,
  without packaging it, register it before reading the image set:

  .. code-block:: python

     from piflib.readers.generic import register_preprocessing

     register_preprocessing("preprocess_myformat", preprocess_myformat)

  Registering a name again replaces the earlier function, so a cell that redefines
  it can be re-run. ``piflib convert`` runs in its own process and does not see such
  a function.

An installed or registered function may not use the name of one of piflib's, so that
the name in an image set's configuration always means the same function: registering
it is an error, and an installed one is ignored with a warning. A name that several
installed packages provide cannot be used, and neither can a function whose package
cannot be imported; both are reported when an image set uses the name.
``preprocessing_names()`` from ``piflib.readers.generic`` lists the available names.

.. _generic-glob-patterns:

Glob patterns
~~~~~~~~~~~~~

The ``glob`` of ``[generic.workunits]`` and ``[generic.bundle]`` follows ``Path.glob``,
whether it searches a directory or the listing of a zip or tar archive, and with the
same result in both:

- The pattern is relative to the directory it searches: it cannot start with ``/`` or
  contain ``..``. ``.`` and repeated ``/`` are ignored. A trailing ``/`` only matches
  directories. ``recursive = true`` prepends ``**/``, so the pattern also matches at
  any depth below.
- Archive member names are taken as extraction places them: a leading ``./`` or ``/``
  is dropped, directories count whether or not the archive lists them, and members
  with ``..`` in their path are skipped with a warning.
- Each match is read once. The searched directory itself is never a match, nor is a
  match that lies inside another match (skipped with a warning, as the outer match
  already includes it), nor macOS Finder metadata (``__MACOSX``, ``._*`` and
  ``.DS_Store``).
- A workunit or bundle is a directory or a zip, tar or cyz archive (for bundles, the
  ``format`` below can say which). Any other matched file is skipped with a warning.
- A bundle glob that matches nothing in a workunit is reported with a warning.

``[generic.workunits]``
~~~~~~~~~~~~~~~~~~~~~~~

Required for ``filesystem`` and ``archive`` formats. Not used for ``single``.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``glob``
     - string
     - yes
     - Pattern evaluated at the image set root (``filesystem``) or inside the outer zip
       (``archive``), see :ref:`generic-glob-patterns`. A match in the outer zip that is
       itself an archive is extracted from it as a whole, then read like any archive
       workunit.
   * - ``recursive``
     - bool
     - no
     - Prepend ``**/`` to the glob pattern

``[generic.bundle]``
~~~~~~~~~~~~~~~~~~~~

Describes the bundles within each workunit.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``glob``
     - string
     - no
     - Pattern to find bundles within the workunit, see :ref:`generic-glob-patterns`. If
       absent, the workunit itself is the bundle. In a zip or tar workunit, a bundle is
       extracted when it is first read and removed again before the next bundle, so only
       its own subtree is on disk: a symbolic link or a relative ``metadata-file`` path
       out of the bundle does not resolve.
   * - ``file``
     - string
     - no
     - If there is a single bundle, it should contain its filename, then use this instead of glob.
   * - ``recursive``
     - bool
     - no
     - Prepend ``**/`` to the glob pattern
   * - ``format``
     - string
     - no
     - Override archive format detection: ``zip``, ``tar``, ``cyz``, or ``directory``
   * - ``split-from-preprocessed``
     - bool
     - no
     - Discover bundles from the sub-directories written by preprocessing that contain
       ``meta.metadata-file`` (default ``metadata.csv``), instead of via ``glob`` (see below).
       Only for tar and zip workunits, where only one bundle is extracted at a time.
   * - ``bundle-name-depth``
     - int
     - no
     - Number of trailing path components (relative to the workunit path) used to derive a
       unique bundle name. Default: ``1``
   * - ``extract-recursive``
     - bool
     - no
     - After extraction, recursively extract any nested archives found in the output

``[generic.bundle.images]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``extension``
     - string
     - yes
     - Image file extension including leading dot, e.g. ``.png``, ``.tiff``, ``.jpg``
   * - ``use-tifffile``
     - bool
     - no
     - Load images with ``tifffile.imread`` (channel-first, for multichannel TIFFs) instead of PIL
   * - ``glob``
     - string
     - no
     - Glob pattern, relative to the bundle root, selecting the image files when metadata
       is generated from them (``metadata-from-filename``, ``parent-as-label``,
       ``metadata-from-image-tags``). Default: every file with ``extension``, at any
       depth. Needed when other files share the extension, e.g. ``RawImages/*.tif``.
   * - ``recursive``
     - bool
     - no
     - Prepend ``**/`` to ``glob``. Default: ``true`` without ``glob``, ``false`` with it

.. _generic-bundle-masks:

``[generic.bundle.masks]``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-object segmentation masks paired with the images of a bundle.

The mask file belonging to each image is named in the ``_image-mask-source`` metadata
column, written, e.g., by a preprocessing step that paired the two *by filename*.
Preprocessing should never decode a mask: the reduction below runs during conversion,
and the object ids it assigns become the ``object-id`` values of the row's
``image-annotations``. Reading them out of the array that actually gets stored is what
keeps the two from disagreeing — the crop, in particular, is applied before the
objects are numbered.

The reduction always yields the same shape of thing: an ``N x H x W`` ``uint16`` array
in which every object is a distinct non-zero value, unique across the planes and
numbered from 1 by descending area. Objects that do not overlap share a plane, so
``N`` is the deepest overlap in the image rather than its object count.

For now most objects are stored with a null ``labels`` (i.e., only instance masks,
no semantic class. The one current exception is the use of ``class-ids`` (see below)
for an instrument whose raw mask encodes an object's class in its id.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``norm-type``
     - string
     - yes
     - Layout of the raw mask as the instrument stores it, naming the reduction to
       the PIF format (packed ``uint16`` object ids). One of
       ``instance-labels`` (a single plane of integer object ids, ``0`` being
       background) or
       ``one-plane-per-object`` (one binary plane per object, which is the packing
       undone: the planes already say which pixels belong together, so they are only
       validated and renumbered).
   * - ``extension``
     - string
     - no
     - Defaults to the ``extension`` of ``[generic.bundle.images]``.
   * - ``use-tifffile``
     - bool
     - no
     - Defaults to the ``use-tifffile`` of ``[generic.bundle.images]``. A mask is
       decoded exactly like its image unless told otherwise, which is what keeps the
       two pixel-aligned.
   * - ``class-ids``
     - table of int
     - no
     - Only with ``norm-type = "instance-labels"``. Names the class of a raw id
       value, keyed by the label to give it; an id matching no entry is stored
       unlabelled, same as without this option. Applied before ids are renumbered by
       area, so the ids named here are the *raw* mask's, not the stored ones.

Example:

.. code-block:: toml

   [generic.bundle.masks]
   norm-type = "instance-labels"

A mask whose raw ids each name a fixed class:

.. code-block:: toml

   [generic.bundle.masks]
   norm-type = "instance-labels"
   class-ids = {Copepoda = 1, Diatom = 2}

``[generic.bundle.meta]``
~~~~~~~~~~~~~~~~~~~~~~~~~

Controls how per-image metadata is loaded.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``metadata-file``
     - string
     - no
     - Filename of the metadata file, relative to the base path determined by ``metadata-location``
   * - ``glob``
     - string
     - no
     - Glob pattern to find the metadata file — must match exactly one file
   * - ``format``
     - string
     - no
     - Metadata file format. Inferred from the file extension if not set. See supported formats below.
   * - ``recursive``
     - bool
     - no
     - Prepend ``**/`` to the ``glob`` pattern
   * - ``metadata-location``
     - string
     - no
     - Where to look for the metadata file. Default: ``contained``, other options: ``root`` and ``preprocessed``.
   * - ``timezone``
     - string
     - no
     - Timezone name (e.g. ``"UTC"``, ``"Europe/Berlin"``) applied to timezone-naive datetimes.
       Datetimes that carry their own timezone (e.g. ``+02:00``) are taken by that.
       For datetimes from ``metadata-from-image-tags``, ``timezone`` may then only
       repeat it (e.g. ``"UTC"`` for GPS time stamps); an image it would give
       another UTC offset is an error. For a clock on GPS time use ``"UTC"``: GPS time
       is ahead of UTC by the leap seconds since 1980 (18 s since 2017), which is
       accepted.
   * - ``glob-exclude``
     - list of strings
     - no
     - ``fnmatch`` patterns; files matched by ``glob`` whose name matches any of them are excluded
   * - ``metadata-from-filename``
     - string
     - no
     - Named-group regex applied to image filenames. Recognised groups: ``year``, ``month``,
       ``day``, ``hour``, ``minute``, ``second``, ``microsecond``, ``nanosecond``,
       ``timestamp`` and ``image_classification`` (a whole-image label)
   * - ``timestamp-unit``
     - string
     - no
     - Pandas time unit (e.g. ``"s"``, ``"ms"``) used to convert a ``timestamp`` group into ``image-datetime``
   * - ``datetime-allow-date-only``
     - bool
     - no
     - Only require the ``year``, ``month`` and ``day`` groups in ``metadata-from-filename``
   * - ``lookup-key-from-image-name``
     - string
     - no
     - Regex with one capture group applied to ``image-name`` of the filename-derived metadata to
       extract a key for joining against the tabular metadata on ``lookup-column``
   * - ``lookup-column``
     - string
     - no
     - Column of the tabular metadata matched against the lookup key. Default: ``image-name``
   * - ``parent-as-label``
     - bool
     - no
     - Use the name of the parent directory of each image to fill ``image-annotations.labels`` 
   * - ``metadata-from-image-tags``
     - bool
     - no
     - Read ``image-datetime``, ``image-latitude`` and ``image-longitude`` from the EXIF
       tags of each image (``DateTimeOriginal``, falling back to ``DateTime``, and the
       GPS position). Only the tags are parsed, not the pixel data. The sub-second tag
       of the datetime is applied, and so is its time offset tag (EXIF 2.31), which
       puts it on UTC. Without an offset, the GPS time stamp (``GPSDateStamp`` and
       ``GPSTimeStamp``, on UTC by the standard) is taken instead if the image
       carries one; it is the time of the GPS fix, often to the second only. Without
       either, nothing says which clock the datetime is on, so ``timezone`` is
       needed (see there for datetimes with either). A field no image
       of the bundle has a tag for is not set, like a column missing from a metadata
       file, so it has to
       come from ``[image-defaults]``. An image that lacks a tag others carry, or has
       it in an unusable form (e.g. a blank date, or no GPS fix), gets an empty value,
       with a warning, and so does an image whose tags cannot be read. These fields
       cannot also come from ``metadata-from-filename``, the tabular metadata or a
       mapping in ``[generic.bundle.meta.fields]``.

If ``image-annotations.labels`` is derived from the path, ``"whole_image"`` is assumed for ``image-annotations.shape``. 

Tabular metadata is located via ``metadata-file`` or ``glob`` (``metadata-file`` wins if both are
set). If neither is set, metadata is generated from the image filenames, optionally combined with
tabular metadata (see ``lookup-key-from-image-name``).

``metadata-location`` values:

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Value
     - Base path for ``metadata-file``
   * - ``contained`` (default)
     - Inside the extracted bundle directory
   * - ``root``
     - The image set root directory
   * - ``preprocessed``
     - ``<image-set-root>/.preprocessed/<workunit-name>/<bundle-name>/``

For ``preprocessed``, the directory structure is fixed: the reader looks for
``<image-set-root>/.preprocessed/<workunit-name>/<bundle-name>/<metadata-file>``.
The names are derived by two helpers from ``piflib.readers.common.utils``:

- ``workunit_name_from_path(path)`` — strips all suffixes and returns the stem
  (e.g. ``cruise_01.zip`` → ``cruise_01``)
- ``bundle_name_from_path(path)`` — strips all suffixes and returns the stem
  (e.g. ``Zooscan_01`` → ``Zooscan_01``)

Preprocessing functions that produce preprocessed metadata **must** derive names
using the same helpers and write to the path returned by ``preprocessed_metadata_path()``
so that the reader can find them:

.. code-block:: python

   from piflib.readers.common.utils import (
       bundle_name_from_path,
       preprocessed_metadata_path,
       workunit_name_from_path,
   )

   workunit_name = workunit_name_from_path(archive)       # e.g. "cruise_01"
   bundle_name   = bundle_name_from_path(bundle_path)     # e.g. "Zooscan_01"
   out_file = preprocessed_metadata_path(
       image_set_root, workunit_name, bundle_name, "metadata.csv"
   )

Supported metadata formats:

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Format string
     - Reader
   * - ``csv``
     - ``pd.read_csv``
   * - ``json``
     - ``pd.read_json``
   * - ``parquet``
     - ``pd.read_parquet``
   * - ``excel``
     - ``pd.read_excel``
   * - ``feather``
     - ``pd.read_feather``
   * - ``fwf``
     - ``pd.read_fwf`` (fixed-width)
   * - ``hdf5``
     - ``pd.read_hdf``
   * - ``text``
     - ``pd.read_csv`` (use with ``reader.text`` for custom delimiter/encoding)
   * - ``tsv``
     - ``pyecotaxa.archive.read_tsv`` (EcoTaxa TSV files)

``[generic.bundle.meta.reader.<format>]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass keyword arguments directly to the pandas reader. The table key must match the
``format`` value.

.. code-block:: toml

   [generic.bundle.meta.reader.text]
   delimiter = '\s+'    # note single quotes for regex literals in TOML
   encoding  = "utf-8"

   [generic.bundle.meta.reader.csv]
   sep = ";"

``[generic.bundle.meta.annotations]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Optional. Merges a second, annotation-only table into the bundle metadata, for
datasets that ship manually reviewed labels alongside the primary metadata (e.g.
FlowCam's LabelChecker export next to its VisualSpreadsheet export). The table is
reduced to its key and label column, de-duplicated on the key, and left-joined
into the bundle metadata; map the resulting label column to ``image-annotations``
in ``[generic.bundle.meta.fields]`` to turn it into a whole-image annotation.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Required
     - Description
   * - ``join-column``
     - string
     - yes
     - Column in the **bundle** metadata to join on
   * - ``annotation-join-column``
     - string
     - no
     - Column in the **annotation** file holding the same key. Default: ``join-column``
   * - ``label-column``
     - string
     - yes
     - Column in the annotation file holding the class label. Must not already exist in the bundle metadata
   * - ``metadata-file``, ``glob``, ``glob-exclude``, ``format``, ``recursive``, ``metadata-location``, ``[...annotations.reader.<format>]``
     - —
     - —
     - Resolved and read exactly like the primary ``[generic.bundle.meta]`` entries above

Only some bundles of a dataset are typically annotated, so a missing annotation
file is not an error — the label column is added empty instead, which keeps the
``[generic.bundle.meta.fields]`` mapping above resolving for every bundle of the
set rather than only for the annotated ones. Rows in the annotation file whose
label is blank are dropped. The reader logs how many images each merge actually
annotated and how many entries of the file matched no image, and warns when a file
was found but none of its entries matched (usually a key-format mismatch).

.. code-block:: toml

   # labels live in a LabelChecker*.csv inside the bundle, keyed by "Id",
   # while the primary metadata calls the same key "Particle ID"
   [generic.bundle.meta.annotations]
   glob = "LabelChecker*.csv"
   join-column = "Particle ID"
   annotation-join-column = "Id"
   label-column = "LabelTrue"

   [generic.bundle.meta.fields]
   image-annotations = "LabelTrue"

With ``metadata-location = "preprocessed"`` the annotation file is read from the
workunit/bundle-specific preprocessed path instead, for datasets where a single
shared annotation table covers all bundles and a preprocessing function has to
split it per bundle first:

.. code-block:: toml

   [generic.bundle.meta.annotations]
   metadata-location = "preprocessed"
   metadata-file = "annotations.csv"
   join-column = "image-name"
   label-column = "Class"

``[generic.bundle.meta.fields]``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Maps raw metadata columns to PIF field names.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Key
     - Type
     - Description
   * - ``select``
     - list of strings
     - Columns to carry through unchanged (must already have PIF names)
   * - ``select-from-bundle-defaults``
     - list of strings
     - Fields to pull from ``bundle_defaults_metadata.toml``; only the listed field names are merged into per-image metadata
   * - ``<pif-field>``
     - string
     - Simple mapping: ``image-latitude = "Lat"`` renames column ``Lat`` to ``image-latitude``
   * - ``[...fields.image-name]``
     - table
     - Complex mapping: combine two columns into a unique image name
   * - ``[...fields.image-datetime]``
     - table
     - Complex mapping: parse datetime with explicit format (the result is localized with ``meta.timezone`` if naive)
   * - ``[...fields.image-depth-meters]``
     - table
     - Complex mapping: scale a column by a factor

Simple mapping:

.. code-block:: toml

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime", "image-latitude", "image-longitude"]
   image-depth-meters = "Depth_m"   # rename column directly

``image-name`` complex mapping — combine a label column with an index column:

.. code-block:: toml

   [generic.bundle.meta.fields.image-name]
   name = "Label"
   idx  = "index"   # use "index" for the DataFrame row index, or a column name

``image-datetime`` complex mapping — parse a string column with explicit format:

.. code-block:: toml

   [generic.bundle.meta.fields.image-datetime]
   name   = "DateTime"
   format = "%Y-%m-%d %H:%M:%S"

``image-depth-meters`` complex mapping — scale a depth column by a factor, e.g. to
convert units (``image-depth-meters`` is in metres, positive downwards):

.. code-block:: toml

   [generic.bundle.meta.fields.image-depth-meters]
   name   = "depth_ft"
   factor = 0.3048    # depth in feet → metres

Segmentation masks
~~~~~~~~~~~~~~~~~~

Configuring :ref:`generic-bundle-masks` makes the reader expose per-object
segmentation masks alongside the images, and the converter writes them to the
``mask_data`` sub-database (see :ref:`image-annotations` and the lmdb layout in
:doc:`plankton_imaging_format`).

Which mask file belongs to which image is read from the ``_image-mask-source``
metadata column, whose name is fixed rather than configurable — nothing but our own
preprocessing produces it. It is a reader-internal column and is dropped again before the
metadata is written, so it never reaches the parquet file. A bundle whose metadata
carries no such column simply has no masks.

The mask file is decoded exactly like its image — same reader, same per-particle
crop — and then normalized to packed ``uint16`` object ids. The ``object-id`` field of
each ``mask``-shaped ``image-annotations`` entry names one of those ids; if the two
disagree, the bundle fails to convert rather than storing an inconsistent mapping.
Those entries reach two places on conversion: each image's blosc2 metalayer, and the
:ref:`annotations table <annotations-table>` written beside the metadata parquet.

Bundle defaults metadata
~~~~~~~~~~~~~~~~~~~~~~~~

If a preprocessing function produces a file named ``bundle_defaults_metadata.toml`` at the
image set root, it provides per-bundle default values for PIF metadata fields (e.g.
position, pixel size). The file is keyed by bundle name. To use it, set
``select-from-bundle-defaults`` in ``[generic.bundle.meta.fields]`` to the list of field
names that should be pulled from the file and merged into per-image metadata. Only the
listed fields are applied; fields present in the file but not listed are ignored.

.. code-block:: toml

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime"]
   select-from-bundle-defaults = ["image-latitude", "image-longitude"]


Examples
--------

IFCB class directories — ``single``, filename-based datetime, preprocessed metadata at root
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Images are in a single zip. Datetimes are parsed from filenames; geospatial metadata
comes from a preprocessed CSV placed at the image set root.

.. code-block:: toml

   [generic]
   format = "single"

   [generic.bundle]
   file = "IFCB_images.zip"

   [generic.bundle.meta]
   metadata-from-filename = 'D(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})T(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})_IFCB'
   metadata-file = "metadata.csv"
   metadata-location = "root"
   timezone = "UTC"

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime", "image-latitude", "image-longitude"]

   [generic.bundle.images]
   extension = ".png"

   [generic.preprocessing]
   func = "preprocess_class_roi_station_csv"
   in-files = { csv-file = "list_of_images.csv" }
   args = { stations = { "Station A" = [44.12, -30.25], "Station B" = [44.05, -30.4] } }

Camera crops — ``archive``, tar.gz workunits inside a zip, datetime from filenames, bundle defaults
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Workunits are ``.tar.gz`` files inside a single outer zip. Preprocessing builds a
``bundle_defaults_metadata.toml`` from a text file containing per-bundle positions in degrees
and decimal minutes (``79°00,463'N``).
Per-image datetimes are extracted from filenames.

.. code-block:: toml

   [generic]
   format = "archive"
   archive-file = "camera_crops.zip"

   [generic.workunits]
   glob = "01*"

   [generic.bundle]
   glob = "Crops*"

   [generic.bundle.meta]
   metadata-from-filename = '(?<=file.._|Test.._)(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})_(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})\.(?P<millisecond>\d{3})'

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime"]
   select-from-bundle-defaults = ["image-latitude", "image-longitude"]

   [generic.bundle.images]
   extension = ".tiff"

   [generic.preprocessing]
   func     = "preprocess_dms_position_table"
   in-files = { zip-file = "camera_crops.zip" }
   args = { metadata-file = "01-EX01/CAM-EX01-20240315.txt", skiprows = 5, skipfooter = 6 }

FlowCam image library — ``single``, CSV metadata at root, recursive extraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single zip contains nested zip archives that must be recursively extracted. The
metadata CSV is preprocessed and placed at the image set root.

.. code-block:: toml

   [generic]
   format = "single"

   [generic.bundle]
   file = "image_lib_v1.0.zip"
   recursive = true
   extract-recursive = true

   [generic.bundle.meta]
   format = "csv"
   metadata-file = "image_metadata.csv"
   metadata-location = "root"
   timezone = "UTC"

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime"]

   [generic.bundle.images]
   extension = ".png"

   [generic.preprocessing]
   func = "preprocess_labelled_image_zip_with_stations"
   in-files = { zip-file = "image_lib_v1.0.zip" }

Zooscan — ``filesystem``, preprocessed metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Multiple zip archives on the filesystem, each with internal subdirectories as bundles.
Preprocessing produces a metadata CSV per bundle arranged under ``.preprocessed/``
at the image set root; the reader finds it via ``metadata-location = "preprocessed"``.

.. code-block:: text

   <image-set-root>/
     cruise_01.zip
       Zooscan_01/          ← bundle
       Zooscan_02/
     cruise_02.zip
       Zooscan_03/
     .preprocessed/         ← all preprocessing outputs (gitignored)
       cruise_01/
         Zooscan_01/
           metadata.csv
         Zooscan_02/
           metadata.csv
       cruise_02/
         Zooscan_03/
           metadata.csv

.. code-block:: toml

   [generic]
   format = "filesystem"

   [generic.workunits]
   glob = "*.zip"

   [generic.bundle]
   glob = "Zooscan*/*"

   [generic.bundle.meta]
   metadata-file = "metadata.csv"
   metadata-location = "preprocessed"
   timezone = "UTC"

   [generic.bundle.meta.fields]
   select = [
     "image-name", "image-datetime",
     "image-latitude", "image-longitude",
     "image-depth-meters", "image-pixel-size-um",
   ]

   [generic.bundle.images]
   extension = ".jpg"

   [generic.preprocessing]
   func = "preprocess_zooscan"
   in-files = { glob = "*.zip" }
   args = { delimiter = '\s+' }

ISIIS camera crops — ``filesystem``, large tar.gz workunits split into bundles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each workunit is a large ``.tar.gz`` containing thousands of images. Extracting the
full archive at once would exhaust inode quotas on HPC systems, so
``split-from-preprocessed`` is used instead: preprocessing assigns images to bundles
(via ``bundles-per-archive``) and writes one metadata CSV per bundle. The reader then
streams the archive, extracting and processing one bundle at a time.

.. code-block:: text

   <image-set-root>/
     raw/
       Camera_Bottom-01-15-2024-001.tar.gz   ─┐  workunits
       Camera_Bottom-01-15-2024-002.tar.gz   ─┘
       nav.csv                                    geo data
     .preprocessed/                               written by preprocessing
       Camera_Bottom-01-15-2024-001/
         0000-0011/                           ─┐  #``bundles-per-archive`` bundles
           metadata.csv                        │
         0012-0023/                            │
           metadata.csv                       ─┘
         ...
       Camera_Bottom-01-15-2024-002/
         ...

.. code-block:: toml

   [generic]
   format = "filesystem"

   [generic.workunits]
   glob = "*.tar.gz"

   [generic.bundle]
   split-from-preprocessed = true

   [generic.bundle.meta]
   metadata-location = "preprocessed"
   metadata-file = "metadata.csv"
   timezone = "UTC"

   [generic.bundle.meta.fields]
   select = [
     "image-name", "image-datetime",
     "image-latitude", "image-longitude",
     "image-depth-meters",
   ]

   [generic.bundle.images]
   extension = ".png"

   [generic.preprocessing]
   func = "preprocess_isiis"
   in-files = { glob = "*.tar.gz", csv-file = "nav.csv" }
   args = { variant = "png-frame-crops", bundles-per-archive = 16 }

``bundles-per-archive`` tells ``preprocess_isiis`` into how many bundles to split
each archive. Bundle names are derived automatically from the key range,
e.g. ``0000-0011``, ``0012-0023``. The reader discovers these sub-directories at
iteration time and maps each one back to the corresponding tar members, so no full
extraction ever happens.

CytoSense — ``archive``, nested ``.cyz`` containers, datetime from filenames
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A CytoSense ``.cyz`` file records every particle a run detected, but only the few
that the camera photographed carry an image. The reader treats ``.cyz`` as an
archive format alongside ``zip`` and ``tar``: unpacking it writes out those JPEGs,
named ``particle-<id>_<YYYYmmdd>T<HHMMSS>_<microseconds>.jpg``. The particle's time
of arrival therefore reaches the metadata through ``metadata-from-filename``, and
needs no separate metadata source. It is the instrument clock, so ``timezone`` has
to say which one that is.

Because ``.cyz`` is just another archive format, it nests: the delivery is a zip of
run folders, each holding that run's ``.cyz``, and the reader descends through both
without any special casing. The zip is the ``archive-file``, each run folder a
workunit, and the ``.cyz`` inside it the bundle::

   20241119_cytosense.zip
   ├── 20241119_0212/
   │   └── 20241119_0212.cyz     -> 6 imaged particles
   └── 20241119_0214/
       └── 20241119_0214.cyz     -> 6 imaged particles

Reading ``.cyz`` requires the optional ``cyz`` extra (``uv sync --extra cyz``),
which pulls in `pycyz <https://github.com/abred/pycyz>`_.

.. code-block:: toml

   [image-defaults]
   image-latitude = 43.70315
   image-longitude = 8.94862
   image-depth-meters = 20.0
   image-pixel-size-um = 3555.55

   [generic]
   format = "archive"
   archive-file = "20241119_cytosense.zip"

   [generic.workunits]
   glob = "*"

   [generic.bundle]
   glob = "*.cyz"

   [generic.bundle.images]
   extension = ".jpg"

   [generic.bundle.meta]
   metadata-from-filename = '_(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})T(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})_(?P<microsecond>\d{6})'
   timezone = "UTC"

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime"]

For ship-based deployments the ``.cyz`` carries its own GPS track and pixel scale;
those are best pulled out by a ``[generic.preprocessing]`` function writing a metadata CSV,
in which case ``metadata-from-filename`` is replaced by ``metadata-location = "preprocessed"``.

If the ``.cyz`` files arrive loose on disk rather than packed in a zip, make each one
a workunit of its own. There is then nothing left inside the workunit to match, so
``[generic.bundle] glob`` goes away and the unpacked ``.cyz`` is the single bundle;
the rest of the configuration is unchanged:

.. code-block:: toml

   [generic]
   format = "filesystem"

   [generic.workunits]
   glob = "*.cyz"

PlanktonImager — ``filesystem``, metadata from EXIF tags on GPS time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The PlanktonImager writes no metadata file. Each particle is a TIFF whose EXIF
tags carry its capture time and GPS position, so ``metadata-from-image-tags`` reads
them while the bundle is converted. The instrument clock runs on GPS time, which is
taken as UTC.

The delivery is one zip per day, holding one tar per 10 minutes of recording. Each zip
is a workunit and each tar inside it a bundle, extracted one at a time. Besides the
particles, a tar holds TIFFs of the background and the flow cell edges, which the
images ``glob`` leaves out::

   2024-10-15.zip
   └── 2024-10-15/
       ├── 0030.tar
       │   ├── Background.tif
       │   ├── FlowCellEdges.tif
       │   └── RawImages/
       │       └── pi2.2024-10-15.0030+N00000000.tif
       └── 0040.tar

.. code-block:: toml

   [image-defaults]
   image-depth-meters = 0
   image-pixel-size-um = 10

   [generic]
   format = "filesystem"

   [generic.workunits]
   glob = "*.zip"

   [generic.bundle]
   glob = "*/*.tar"

   [generic.bundle.images]
   extension = ".tif"
   glob = "RawImages/*.tif"

   [generic.bundle.meta]
   metadata-from-image-tags = true
   timezone = "UTC"

   [generic.bundle.meta.fields]
   select = ["image-name", "image-datetime", "image-latitude", "image-longitude"]
