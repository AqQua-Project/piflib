Source data API
===============
   
Converting a single image set
-----------------------------

A repository or a catalog is not needed to convert data. A directory with an ``image-set.toml``
(and the data in ``raw/``, unless ``data-path`` says otherwise) is enough:

.. literalinclude:: ../../examples/convert_image_set.py

:py:func:`~piflib.core.open_image_set` takes the name of the reader that interprets the image set;
it is the value ``repository-type`` would have in a repository (``generic``, ``ifcb``, ``ecotaxa``, ...).
The image set then inherits no repository defaults, so its ``image-set.toml`` has to be complete on its own
(fields that a repository would otherwise supply, e.g. ``meta.image-set-copyright``, are reported as missing
by the validation that runs before writing), and its output files carry no repository name.
``lmdb_key_initial`` of :py:meth:`~piflib.core.ImageSet.write_to` only matters if you later want to combine
the output with other image sets, because LMDB keys have to be unique across them.

The same is available on the command line:

.. code-block:: bash

    piflib convert path/to/my-image-set --reader generic --out path/to/output

The command exits with status 0 if the image set was converted (or had been converted before) and with 1 otherwise,
e.g. if the settings are invalid or some images could not be converted.
``piflib convert --help`` lists the available readers and options (parallel workers, ``--dry-run``, retrying).

Repositories and catalogs are the layer for large collections: they share defaults between image sets,
assign each image set its own LMDB key range and convert everything in one go
(see :ref:`assigning the IDs <convert-a-repository-catalog>` first):

.. literalinclude:: ../../examples/data_conversion.py

.. currentmodule:: piflib.core

Member iteration
----------------

:py:class:`RepositoryCatalog` and :py:class:`Repository` can be iterated
directly. To access a lazy, sized member view, use
:py:meth:`RepositoryCatalog.members` or :py:meth:`Repository.members`.

Base classes for reading and processing data from different sources
-------------------------------------------------------------------

.. automodule:: piflib.core
   :members:
   :imported-members:
   :exclude-members: MemberImpl
   :inherited-members: Representable, CachedPropContextManager, Mapping, MutableMapping

Dataset-specific readers
------------------------

Processed PIF
.............

The PIF reader is selected by repository type ``pif``. Its
:py:class:`~piflib.readers.pif.PifImageSet` can also be opened
directly, e.g. with ``open_image_set(path, "pif")``; it then reads the image set's
``image-set.json``. In a repository, an image set's settings are read in the format of
the repository's catalog: ``image-set.json`` in a processed catalog, ``image-set.toml``
in a raw one (see :doc:`plankton_imaging_format`).

.. automodule:: piflib.readers.pif
   :members:

EcoTaxa (exported via UI)
.........................

.. automodule:: piflib.readers.ecotaxa
   :members:
   :exclude-members: MemberImpl

.. _ecotaxa-instrument-rules:

Position, time, depth and validated classification come from fixed EcoTaxa object
fields. Pixel size and sampled volume sit in free columns of the objects and of
their processes, samples and acquisitions, under names and units that depend on the
instrument and its processing software. They are therefore derived by rules chosen
by ``meta.image-set-sensor-family``, which may be given in any form that
:py:class:`~piflib.core.enums.SensorFamily` recognises (e.g. ``zooscan`` or
``UVP5HD``); there is nothing to configure. Some families also have a rule for the
depth of objects whose fixed fields are empty. Where a rule lists several sources,
the first one with a value is taken:

.. list-table::
   :header-rows: 1

   * - Sensor family
     - Derived fields
   * - ZooScan
     - ``image-pixel-size-um`` (ZooProcess), ``image-source-area-um``,
       ``image-bin-*`` (volume from ``tot_vol`` of the sample and ``sub_part`` of
       the acquisition)
   * - ZooCam
     - ``image-pixel-size-um`` (``resolution_camera_micron_par_pixel`` of the
       process)
   * - UVP5
     - ``image-pixel-size-um`` (ZooProcess, ``pixel`` in mm)
   * - Generic Scanner
     - ``image-pixel-size-um`` (ZooProcess)
   * - UVP6
     - ``image-pixel-size-um`` (``pixel`` of the acquisition, in µm, or in mm if
       below 1)
   * - FlowCam
     - ``image-pixel-size-um`` (FlowCam calibration of each object, ``cal_const``,
       else ZooProcess, else the process of a VisualSpreadsheet export)
   * - PlanktoScope
     - ``image-pixel-size-um`` (PlanktoScope processes)
   * - IFCB
     - ``image-pixel-size-um`` (``resolution_pixels_per_micron`` of the
       acquisition, in pixels per µm), ``image-bin-*`` (volume from run and
       inhibit time of the acquisition)
   * - LOKI
     - depth (``pressure`` of the object, in 0.1 dbar, with 1 dbar taken as 1 m)
   * - PIScO
     - depth (``pressure`` of the object, in dbar taken as m)

The pixel size written by ZooProcess is taken only from processes that name
ZooProcess as their ``software``. It is read from ``particle_pixel_size_mm``, also
under the names with a garbled ``µm`` that some ZooProcess versions write (still in
mm), or from ``pixel``, whose unit depends on the instrument. A PlanktoScope process
is recognised by its ``source`` or, for early versions that write none, by the
acquisition's instrument. A VisualSpreadsheet process is one without ``software``
whose acquisition names VisualSpreadsheet as its software.

An object takes its position and its depth range each from a single source, never
one coordinate or bound from one source and the other from the next: first its fixed
fields, then the depth rule of its sensor family (depth only).

- Latitude and longitude come from the first source that has both.
- Both depth bounds come from the first source that has at least one of them. The
  depth is the mean of ``depth_min`` and ``depth_max``; a source with only one of
  them gives that depth for both.

``object_date`` is read as ``YYYY-MM-DD`` or ``YYYYMMDD``, ``object_time`` as
``HH:MM:SS`` (also with fractional seconds), ``HH:MM``, ``HHMMSS`` or ``HHMM``; EcoTaxa
writes both forms, also mixed within one export. An object without a readable date has no datetime, one
without a readable time is taken to be at noon; other objects are not affected.

A bin is an acquisition (``image-bin-id`` is ``<sample>/<acquisition>``, as an
acquisition's own ID is only unique within its sample). A field that no rule
yields for a project has to be given in ``[image-defaults]``, or conversion fails for
a required field such as ``image-pixel-size-um``. Which values the rules take as
missing, and when a field is left unset, is described with examples in
:py:mod:`piflib.readers.common.ecotaxa` below.

Projects that keep a value elsewhere than the rules of their sensor family expect,
or that write their own values for "unknown", can bring their own rules in a reader
of their own: subclass the reader, override ``instrument_rules`` and make the
subclass available under a new reader name, as an entry point of the package it is
in or with ``register_reader`` (see :ref:`readers in other packages
<readers-in-other-packages>`). The sensor family stays what it is, and the image sets
that use the subclass say so by their reader. Own rules are combined with the
built-in ones by :py:meth:`~piflib.readers.common.ecotaxa.rules.InstrumentRules.then`:
``own.then(built_in)`` tries the own rules first, ``built_in.then(own)`` only where
the built-in ones give no value. Here, the pixel size of FlowCam projects is read
from the acquisition column ``my_pixel_um`` first, and depths of -1 are unknown:

.. code-block:: python

   import functools

   from piflib.readers.common.ecotaxa import (
       InstrumentRules,
       number_in,
       rules_for_sensor_family,
   )
   from piflib.readers.ecotaxa import EcoTaxaImageSet


   def drop_minus_one(depth_min, depth_max, source):
       unknown = (depth_min == -1) | (depth_max == -1)
       return depth_min.mask(unknown), depth_max.mask(unknown)


   class MyLabEcoTaxaImageSet(EcoTaxaImageSet):
       @functools.cached_property
       def instrument_rules(self) -> InstrumentRules:
           own = InstrumentRules(
               pixel_size_um=number_in("acq_my_pixel_um"),
               drop_unknown_depths=drop_minus_one,
           )
           return own.then(rules_for_sensor_family("FlowCam"))

If this is ``my_lab/readers.py`` of the package ``my_lab``, its ``pyproject.toml``
offers the reader as ``ecotaxa_mylab``, the ``repository-type`` of the projects that
use these rules:

.. code-block:: toml

   [project.entry-points."piflib.readers"]
   ecotaxa_mylab = "my_lab.readers:MyLabEcoTaxaImageSet"

To try the rules in a script or notebook first, register the subclass for the running
Python process instead (``piflib convert`` does not see it then):

.. code-block:: python

   from piflib.core import register_reader

   register_reader("ecotaxa_mylab", MyLabEcoTaxaImageSet)

The rules of the other fields (area, volume, depth) are kept. How columns are named
and rules are written is described in :py:mod:`piflib.readers.common.ecotaxa` below.
A rule that is right for every project of a sensor family belongs in piflib instead:
please contribute it.

Rules of the EcoTaxa readers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piflib.readers.common.ecotaxa

Rules and their building blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piflib.readers.common.ecotaxa.rules
   :members:

Rules per sensor family
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piflib.readers.common.ecotaxa.instruments
   :members:

Mapping to PIF metadata
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piflib.readers.common.ecotaxa.metadata
   :members:

IFCB
....

.. automodule:: piflib.readers.ifcb
   :members:
   :exclude-members: MemberImpl

CPICS
.....

.. automodule:: piflib.readers.cpics
   :members:
   :exclude-members: MemberImpl

Metadata is read from the ``*.roicoords.txt`` files next to the image tarballs.
The ``[cpics]`` section of the ``image-set.toml`` adds the two sources that live
beside them:

.. code-block:: toml

   [cpics.image-set-metadata]
   # per-image environmental readings, joined on the image filename
   csv-file = "CPICSExtraVariables.csv"
   csv-fields = ["lat", "lon", "temp", "salinity", "depth"]
   timezone = "UTC"

   # optional: one class label per image for the whole image set
   annotation-file = "class_labels.csv"   # relative to the image set's data path
   annotation-image-column = "image"      # column holding the image filename
   annotation-label-column = "class"      # column holding the class label

   [cpics.bundle-metadata]
   syslog-file = "*.syslog.txt"
   syslog-fields = ["elapsed-time", "total-images"]

The three ``annotation-*`` keys have to be given together or not at all. The file
is read once per image set, reduced to its two columns, stripped of rows without
a label and de-duplicated on the filename (keeping the first occurrence, with a
warning); each matching image then gets a whole-image ``image-annotations`` entry
and the rest stay unset. Only part of a deployment is usually labelled, so a
bundle whose images are all absent from the table is normal and not reported as a
problem — every bundle logs how many of its images the join annotated, which is
what makes a key format that lines up nowhere ("annotated 0 of N" everywhere)
visible. Unlike the generic reader's per-bundle annotation file, a configured
image-set file that does not exist *is* an error.


Reporting
---------

Creating conversion reports:

.. automodule:: piflib.core.status
   :members:

.. automodule:: piflib.core.manifest
   :members:

.. automodule:: piflib.core.reporting
   :members:
   :exclude-members: MemberImpl, DoReport

Metadata schema
---------------

.. automodule:: piflib.core.metadata_schema
   :members:
   :no-value:

Enums
-----------

Metadata format specs for enum fields:

.. automodule:: piflib.core.enums
   :members:
   :undoc-members:
