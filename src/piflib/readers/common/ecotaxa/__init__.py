"""
Derive PIF image metadata from EcoTaxa objects.

Every reader of EcoTaxa projects hands this package an *object table*: one row per
object, with the metadata of its sample, acquisition and process alongside. The
columns are named as in a TSV exported from the EcoTaxa web interface, which is what
:py:mod:`piflib.readers.ecotaxa` reads; a reader of another source (e.g. the EcoTaxa
API) renames its columns accordingly. One object of a ZooScan project, for example,
and what :py:func:`~.metadata.to_pif_metadata` makes of it::

    object table                          PIF image metadata
    ------------------------------------  ------------------------------------------
    img_file_name       "abc_1_12.jpg"    image-name                 "abc_1_12.jpg"
    object_lat          43.68             image-latitude             43.68
    object_lon          7.32              image-longitude            7.32
    object_date         "2020-06-01"      image-datetime             2020-06-01
    object_time         "10:30:00"                                   10:30 UTC
    object_depth_min    0                 image-depth-meters         37.5
    object_depth_max    75                  (the middle of the range)
    object_annotation_status "validated"  image-annotations          label
    object_annotation_category "Copepoda"                            "Copepoda"
    object_area         1234              image-source-area-um       138 652
                                            (1234 px, each 10.6 µm x 10.6 µm)
    sample_id           "abc"             image-bin-id               "abc/d1_abc"
    acq_id              "d1_abc"            (the acquisition, within its sample)
    sample_tot_vol      26.9              image-bin-volume-liters    6725
    acq_sub_part        4                   (26.9 m³ filtered, 1/4 of it imaged)
    process_software    "zooprocess_7.26" image-pixel-size-um        10.6
    process_particle_pixel_size_mm 0.0106   (written by ZooProcess, in mm)

The bin also gets bounds from the object's own values (``image-bin-datetime-start``,
``image-bin-depth-min`` and so on). The columns are:

- the object's fixed fields: ``object_id``, ``object_lat``, ``object_lon``,
  ``object_date``, ``object_time``, ``object_depth_min``, ``object_depth_max``,
  ``object_annotation_status`` (``validated``, ``predicted``, ``dubious``; only a
  validated classification becomes a label), ``object_annotation_category``, and its
  image ``img_file_name``;
- the object's free columns as ``object_<name>`` (e.g. ``object_area``);
- the sample, acquisition and process as ``sample_<name>``, ``acq_<name>`` and
  ``process_<name>``, with their own IDs (EcoTaxa's ``orig_id``) as ``sample_id``,
  ``acq_id`` and ``process_id``. A free column of the sample named like one of its
  fixed fields keeps its name: the sample's fixed position is ``sample_lat`` and
  ``sample_long``, while ``sample_latitude`` is a free column.

Position, time and depth come from the object's fixed fields and are mapped the same way
for every project. Pixel size and sampled volume, however, sit in free columns whose
names and units depend on the instrument and the software that processed its images:
ZooProcess writes the pixel size of a ZooScan scan as ``particle_pixel_size_mm``, the
FlowCam software as ``cal_const`` of each object, in µm, and the UVP6 as ``pixel`` of
the acquisition, also in µm. The rules for finding them are kept per sensor family
(``meta.image-set-sensor-family``) in :py:data:`~.instruments.RULES_BY_SENSOR_FAMILY`.
Some families also have rules for the depth of objects whose fixed fields are empty,
e.g. from the ``pressure`` that LOKI records with every object.

Columns may be missing. An export has the sample, acquisition and process columns only
if they were selected, and free columns differ from project to project. Rules read
columns through :py:func:`~.rules.column`, which gives an all-empty column for one the
table lacks. So for an export without the process columns, the ZooScan rule above finds
no pixel size, and neither the pixel size nor the area is set. An empty cell counts as
missing too: :py:func:`~.metadata.to_pif_metadata` turns empty and blank texts into NaN
before any rule sees them, because a TSV export gives an empty cell as ``""`` while the
API gives it as None, and rules test for missing values (e.g. a process that names no
software) with ``isna``.

Values are taken as the projects give them. Only values that cannot be right count
as missing: a latitude of 91, a longitude given without a latitude (the whole
position is dropped), or a pixel size or volume of 0 or -1. A depth of 99999 or a
position of (0, 0), which some projects write for "unknown", are taken as they are;
projects that write such values need rules that drop them, see `InstrumentRules`.

Whether a field is set is decided per bundle, i.e. for the objects that a reader
passes in one table. If only some objects get a value, the others are NaN and the
field is converted as partly missing. If none of them gets a value, the field is left
unset, as if there were no rule, and so are position, datetime and depth if none of
the bundle's objects has a known one. Conversion then takes the field from
``[image-defaults]`` (e.g. ``image-pixel-size-um = 10.6``) or, if the field is
required and has no default, fails.

Adding a rule
-------------

A rule is a function that takes the object table and returns one value per object,
NaN where it cannot derive one. Most rules read a number from a column, which
:py:func:`~.rules.number_in` builds, and fall back to other columns, which
:py:func:`~.rules.first_of` chains. The FlowCam pixel size, for example, is taken from
``cal_const`` of each object, else from a ZooProcess process, else from a
VisualSpreadsheet process::

    SensorFamily.FLOWCAM: InstrumentRules(
        pixel_size_um=first_of(
            number_in("object_cal_const", positive=True),
            zooprocess_pixel_size(pixel_unit="um"),
            visualspreadsheet_pixel_size_um,
        )
    ),

To derive a field the rules already cover (pixel size, object area, sampled volume,
depth) for a sensor family, register such a rule in
:py:data:`~.instruments.RULES_BY_SENSOR_FAMILY`. A rule that needs more than that (a
check of the software that wrote the value, a unit that depends on the value) is a
function of its own in :py:mod:`~.instruments`, such as
:py:func:`~.instruments.uvp6_pixel_size_um`, which reads ``acq_pixel`` as µm, or as mm
where it is below 1 (``73`` and ``0.073`` both give 73 µm). Test rules on a hand-built
object table, as in ``tests/readers/common/test_ecotaxa.py``.

A new kind of field also needs a slot in :py:class:`~.rules.InstrumentRules` and a
line in :py:func:`~.metadata.to_pif_metadata`. Rules apply to every project of a
sensor family; a project that deviates gives the value in ``[image-defaults]``.

Rules that only hold for some group of projects (e.g. those of one lab) are kept
outside this package, as :py:class:`~.rules.InstrumentRules` that extend those of the
sensor family with :py:meth:`~.rules.InstrumentRules.then`, and are applied by a
reader of their own (see :ref:`the rules of the EcoTaxa reader
<ecotaxa-instrument-rules>`).

A rule that a function builds (one that returns a function defined inside it) is shown
under the name of that inner function; give it a name that says what it reads with
:py:func:`~.rules.described`, as :py:func:`~.rules.number_in` does. A module with
rules that log warnings passes its logger to :py:func:`~.rules.prefix_source_in`, so
that they name the bundle as below.

Finding where a value comes from
--------------------------------

Printing the :py:class:`~.rules.InstrumentRules` of an image set
(``image_set.instrument_rules``) lists the rule of each field and the rules of a chain
in the order they are tried::

    pixel_size_um: first_of(
        number_in('object_cal_const', positive=True),
        particle_pixel_size_* (mm) of processes by_zooprocess_software,
        process_pixel (um) of processes by_zooprocess_software,
        visualspreadsheet_pixel_size_um,
    )

:py:func:`~.metadata.explain` applies such a chain to the object table of a bundle
(``bundle.object_table``) and shows what each of its rules gives each
object, which value the chain takes (``value``), and from which rule (``taken
from``). For three FlowCam objects, transposed to one column per object::

                                                    0     1     2
    number_in('object_cal_const', positive=True)  1.2   NaN   NaN
    particle_pixel_size_* (mm) of processes ...   NaN   NaN   NaN
    process_pixel (um) of processes ...           NaN   3.1   NaN
    visualspreadsheet_pixel_size_um               NaN   NaN   NaN
    value                                         1.2   3.1   NaN

``taken from`` names the first rule for object 0 and the third for object 1; object 2
has a ``cal_const`` of 0, which the first rule drops, and none of the other columns.

The warnings logged while the metadata of a bundle is derived (e.g. about values taken
as unknown, or a field that is not set) start with the bundle, e.g. the path of the
export, the TSV and the objects in it (see :py:func:`~.rules.deriving_from`).
"""

from piflib.readers.common.ecotaxa.rules import (
    InstrumentRules,
    PlaceholderFilter,
    Rule,
    column,
    describe,
    described,
    deriving_from,
    discard,
    first_of,
    number_in,
    numeric,
    prefix_source_in,
    wrap_each_rule,
)
from piflib.readers.common.ecotaxa.instruments import (
    IFCB_FLOW_RATE_ML_PER_MINUTE,
    RULES_BY_SENSOR_FAMILY,
    UVP6_MIN_PIXEL_SIZE_UM,
    ZOOPROCESS_PIXEL_SIZE_MM_PREFIX,
    by_zooprocess_software,
    ifcb_pixel_size_um,
    ifcb_volume_liters,
    net_volume_liters,
    planktoscope_pixel_size_um,
    rules_for_sensor_family,
    uvp6_pixel_size_um,
    visualspreadsheet_pixel_size_um,
    zooprocess_pixel_size,
)
from piflib.readers.common.ecotaxa.metadata import (
    DEFAULT_OBJECT_TIME,
    OBJECT_DATE_FORMATS,
    OBJECT_TIME_FORMATS,
    explain,
    object_datetime,
    object_depths,
    object_position,
    to_pif_metadata,
    validated_annotations,
    whole_image_annotations,
)

__all__ = [
    "DEFAULT_OBJECT_TIME",
    "IFCB_FLOW_RATE_ML_PER_MINUTE",
    "InstrumentRules",
    "OBJECT_DATE_FORMATS",
    "OBJECT_TIME_FORMATS",
    "PlaceholderFilter",
    "RULES_BY_SENSOR_FAMILY",
    "Rule",
    "UVP6_MIN_PIXEL_SIZE_UM",
    "ZOOPROCESS_PIXEL_SIZE_MM_PREFIX",
    "by_zooprocess_software",
    "column",
    "deriving_from",
    "describe",
    "described",
    "discard",
    "explain",
    "first_of",
    "ifcb_pixel_size_um",
    "ifcb_volume_liters",
    "net_volume_liters",
    "number_in",
    "numeric",
    "object_datetime",
    "object_depths",
    "object_position",
    "planktoscope_pixel_size_um",
    "prefix_source_in",
    "rules_for_sensor_family",
    "to_pif_metadata",
    "uvp6_pixel_size_um",
    "validated_annotations",
    "visualspreadsheet_pixel_size_um",
    "whole_image_annotations",
    "wrap_each_rule",
    "zooprocess_pixel_size",
]
