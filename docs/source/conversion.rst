Converting datasets to PIF
==========================

`piflib` converts supported image datasets and their metadata to the
:doc:`Plankton Imaging Format <plankton_imaging_format>` (PIF). For a runnable
Python example that reads an IFCB dataset, converts it, and opens the result,
see :doc:`example-read-write`.

Prepare the image set
---------------------

An image set is a directory with an ``image-set.toml`` and the raw data in ``raw/``,
as described in :doc:`plankton_imaging_format`. Choose the reader for the source
layout; see :doc:`supported_formats` and, for configurable layouts, :doc:`generic`.

Convert on the command line
---------------------------

From the library's environment, first try a dry run, which goes through the data but
writes nothing:

.. code-block:: bash

   uv run piflib convert path/to/image-set --reader generic --out path/to/output --dry-run

After reviewing the output, run it again without ``--dry-run`` to write the converted
image set into ``path/to/output``. ``--workers`` converts work units in parallel, and
``--verbose`` adds debug logging and tracebacks. Run ``uv run piflib convert --help``
for all options.

The command converts one image set on its own: it inherits no repository defaults, and
it needs no repository or image set IDs. The start of its LMDB key range only matters if
the output is later combined with other image sets, whose LMDB keys must not overlap.
``--lmdb-key-initial`` sets it directly. If the image set belongs to a catalog that has
IDs (see :ref:`convert-a-repository-catalog`), ``--image-set-id`` and ``--repository-id``
start its keys where the catalog conversion would start them, in the key range the
catalog reserves for it, so that it can be combined with the catalog's other image sets
later; :py:func:`~piflib.core.lmdb_key_initial` computes
the same in Python.

Convert from Python
-------------------

The command line does the same as:

.. code-block:: python

   from piflib.core import open_image_set

   with open_image_set("path/to/image-set", reader="generic") as image_set:
       report = image_set.write_to("path/to/output", dry_run=True)
   print(report.status, report.num_samples_converted)

See :py:meth:`~piflib.core.ImageSet.write_to` for all options. A reader of an
installed package can be used both ways, but one registered with ``register_reader``
only this way, as it is unknown to the command line (see
:ref:`readers-in-other-packages`).

.. _convert-a-repository-catalog:

Convert a repository catalog
----------------------------

A repository catalog holds repositories, which hold image sets and share defaults among
them (see :doc:`plankton_imaging_format`). Converting it gives each image set its own
LMDB key range, which follows from an ID of its repository (``[repository-ids]`` in
``repository-catalog.toml``) and an ID of the image set (``[image-set-ids]`` in
``repository.toml``). Repositories and image sets without an ID are skipped. Assign the
IDs first, and see what would change with a dry run:

.. code-block:: bash

   uv run piflib assign-ids path/to/repository-catalog --dry-run
   uv run piflib assign-ids path/to/repository-catalog

The command keeps the IDs already assigned and gives each repository and image set
without one a new ID, counting on from the highest ID of its table without filling
gaps, as an ID that was taken out of a table may still be in converted data. Image sets
without an ``image-set-uuid`` get one in their ``image-set.toml``, as the IDs are keyed
by UUID. It refuses to assign anything if two repositories or two image sets of the
catalog share a name or UUID, if two have the same ID, or if an existing ID is not an
integer of at least 0. ``--include`` and ``--exclude`` select the repositories by glob
pattern (``repository/image-set`` patterns reach into the repositories), and the path
may also be a single repository.

.. important::

   The IDs determine the LMDB keys of the converted data and have to stay the same for
   good. Assign them in the original raw data, not in a copy, and keep the changed
   settings files, e.g. under version control.

The same from Python, followed by the conversion:

.. literalinclude:: ../../examples/data_conversion.py

See :py:func:`~piflib.core.assign_ids` and
:py:meth:`~piflib.core.RepositoryCatalog.write`.

Results and restarts
--------------------

The output contains image data in LMDB, metadata in Parquet and the image set's
settings in ``image-set.json``; see :doc:`plankton_imaging_format` for the layout and
schema. Conversion reports and status sidecars record the results. Running the
conversion again skips an image set whose ``image-set.json`` records a successful
conversion. Otherwise it re-runs failed work units and those without a status sidecar,
and skips the others. To also redo work units that
previously ended as ``incomplete`` or ``empty``, pass ``--retry-status incomplete``
(repeatable) on the command line or ``retry_statuses`` to ``write_to``.

A destination that holds an ``image-set.toml`` is refused: it is raw data.
