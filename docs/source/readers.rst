.. _implementing-source-reader:

Implementing a source data reader
=================================

.. currentmodule:: piflib.core

Reader contracts and expected behavior
--------------------------------------

.. rubric:: Rule: Constructors must not fail on malformed metadata.

Constructors of :py:class:`~piflib.core.Repository` and :py:class:`~piflib.core.ImageSet` (and their subclasses) must not
raise exceptions solely due to malformed or incomplete metadata.
Only hard-fail when data is accessed and is fundamentally unusable.

Rationale: When iterating over a catalog that contains faulty entries, a failing constructor
makes it impossible to recover gracefully in calling code, because no structured information
about the failure is available. By deferring strict validation to :py:meth:`~piflib.core.ImageSet.write`
or to other data-access operations, callers can decide how to handle problems.

Reader implementation example
-----------------------------

To implement a new source data reader, you need to create subclasses of :py:class:`~piflib.core.ImageAccessor`, :py:class:`~piflib.core.ImageBundle` and :py:class:`~piflib.core.ImageSet`
that are specific to the data source. This enables the library to handle different data formats and structures
while providing a consistent interface for processing images.
An `ImageBundle` represents the smallest sub-unit of an image set that can be processed independently,
while an `ImageSet` serves as an entry point for reading a certain type of data source.
A reader that is part of piflib is one module in ``piflib/readers/`` and is added, under its
name (the ``repository-type``), to the built-in readers of ``_READERS`` in
``piflib/core/base.py``; a reader in another package is made available as described
in `Readers in other packages`_. Code that several readers share, such as
file discovery in directories and archives or GPS and table parsing, goes in
``piflib/readers/common/``.

.. literalinclude:: ../../examples/example_reader.py

.. _readers-in-other-packages:

Readers in other packages
.........................

A reader does not have to live in piflib. A package offers its readers in the
``piflib.readers`` entry point group of its ``pyproject.toml``, each under its name
(the ``repository-type``):

.. code-block:: toml

   [project.entry-points."piflib.readers"]
   myformat = "my_package.readers:MyFormatImageSet"

Once the package is installed, ``repository-type = "myformat"`` works everywhere,
including ``piflib convert --reader myformat``. An installed reader with the name of a
built-in one is ignored with a warning, and a name that several installed packages
offer cannot be used.

A reader defined in a script or notebook is registered for the running Python process
instead, before opening the catalog, repository or image set that uses it:

.. code-block:: python

   from piflib.core import open_image_set, register_reader

   register_reader("myformat", MyFormatImageSet)
   image_set = open_image_set("path/to/image-set", "myformat")

Registering a name again replaces the earlier class, so a redefined class can simply be
registered anew. A registered reader is unknown to other processes, so ``piflib
convert`` cannot use it.

Preprocessing functions of the generic reader can also come from installed packages, see
:ref:`generic-preprocessing-functions`.

A reader that needs its own section in ``image-set.toml`` subclasses
``piflib.core.settings_schema.ImageSetSettings``, adds the section as a field,
and sets it as the ``SETTINGS_MODEL`` of its ``ImageSet``. Use
``piflib.core.settings_schema.MODEL_CONFIG`` for its models, so that keys are written
with dashes and unknown keys are rejected like everywhere else.

.. code-block:: python

   from pydantic import BaseModel, Field

   from piflib.core import ImageSet
   from piflib.core.settings_schema import MODEL_CONFIG, ImageSetSettings


   class MyFormat(BaseModel):
       model_config = MODEL_CONFIG
       frame_rate: float = Field(description="Frames per second of the camera.")


   class MyFormatSettings(ImageSetSettings):
       myformat: MyFormat | None = None


   class MyFormatImageSet(ImageSet):
       SETTINGS_MODEL = MyFormatSettings
       ...
