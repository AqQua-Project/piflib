"""
The rules of each sensor family (:py:data:`RULES_BY_SENSOR_FAMILY`), and the rules
for the pixel size and sampled volume of single instruments that they are made of.
"""

import logging
from collections.abc import Callable, Mapping
from typing import Final, Literal

import numpy as np
import pandas as pd

from piflib.core.enums import SensorFamily

from piflib.readers.common.ecotaxa.rules import (
    InstrumentRules,
    Rule,
    _contains,
    _text,
    column,
    described,
    discard,
    first_of,
    number_in,
    numeric,
    prefix_source_in,
)

logger = logging.getLogger(__name__)
prefix_source_in(logger)


# --- Pixel size ---------------------------------------------------------------


_UM_PER_UNIT: Final = {"mm": 1000.0, "um": 1.0}

#: Some ZooProcess versions name the column ``particle_pixel_size_µm``, often with
#: the µ garbled by an encoding error (``_êm``, ``_âµm``), yet still write mm (e.g.
#: 0.0106 for a scan at 2400 dpi). Every column with this prefix is therefore read
#: as mm.
ZOOPROCESS_PIXEL_SIZE_MM_PREFIX: Final = "process_particle_pixel_size_"


def by_zooprocess_software(table: pd.DataFrame) -> pd.Series:
    """Whether ZooProcess wrote an object's process, as it says in ``software``."""
    return _contains(column(table, "process_software"), "zooprocess")


def zooprocess_pixel_size(
    pixel_unit: Literal["mm", "um"] | None,
    *,
    is_zooprocess: Callable[[pd.DataFrame], pd.Series] = by_zooprocess_software,
) -> Rule:
    """Return the rule for the pixel size written by ZooProcess, in µm.

    ZooProcess stores the pixel size either as ``particle_pixel_size_mm`` (see
    `ZOOPROCESS_PIXEL_SIZE_MM_PREFIX` for its other names) or as ``pixel``, never
    both for one process. The unit of ``pixel`` depends on the instrument -- mm for
    UVP5 but µm for FlowCam and scanners, as the values in EcoTaxa projects show --
    so it is given as `pixel_unit`, or None for an instrument whose ZooProcess
    output has no ``pixel``.

    Only processes for which `is_zooprocess` is true count, by default those that
    name ZooProcess as their ``software``: the unit of other software's values is
    unknown. Values that are not positive are left empty too.
    """

    def of_zooprocess(size_um: pd.Series, table: pd.DataFrame) -> pd.Series:
        size_um = size_um.where(is_zooprocess(table))
        return discard(size_um, size_um <= 0, "ZooProcess pixel sizes are not positive")

    def particle_pixel_size_um(table: pd.DataFrame) -> pd.Series:
        size_um = pd.Series(np.nan, index=table.index)
        for name in table.columns:
            if name.startswith(ZOOPROCESS_PIXEL_SIZE_MM_PREFIX):
                size_um = size_um.fillna(numeric(table[name]) * _UM_PER_UNIT["mm"])
        return of_zooprocess(size_um, table)

    processes = f"of processes {is_zooprocess.__name__}"

    def pixel_in(unit: Literal["mm", "um"]) -> Rule:
        def pixel_um(table: pd.DataFrame) -> pd.Series:
            return of_zooprocess(
                numeric(column(table, "process_pixel")) * _UM_PER_UNIT[unit], table
            )

        return described(f"process_pixel ({unit}) {processes}", pixel_um)

    # Chained rather than one rule, so that a filter wrapped around each rule (see
    # `wrap_each_rule`) lets ``pixel`` apply where ``particle_pixel_size_mm`` holds
    # an implausible value.
    return first_of(
        described(f"particle_pixel_size_* (mm) {processes}", particle_pixel_size_um),
        pixel_in(pixel_unit) if pixel_unit is not None else None,
    )


def visualspreadsheet_pixel_size_um(table: pd.DataFrame) -> pd.Series:
    """The ``pixel`` of a process that names no software when the acquisition was
    made with VisualSpreadsheet, in µm.

    VisualSpreadsheet 5 can export to EcoTaxa without ZooProcess, and its processes
    then carry ``pixel`` in µm (0.73 at 10x), like ZooProcess does for FlowCam.
    """
    by_visualspreadsheet = column(table, "process_software").isna() & _text(
        column(table, "acq_software")
    ).str.contains("visualspreadsheet", case=False, na=False)
    size_um = numeric(column(table, "process_pixel")).where(by_visualspreadsheet)
    return discard(
        size_um, size_um <= 0, "VisualSpreadsheet pixel sizes are not positive"
    )


def planktoscope_pixel_size_um(table: pd.DataFrame) -> pd.Series:
    """Pixel size written by the PlanktoScope software, already in µm.

    A process is taken to come from the PlanktoScope software if it says so in
    ``source``, or, as early versions (v2.2) do not write ``source``, if it has no
    source and the acquisition's instrument is a PlanktoScope.

    Every positive value is kept. Uncalibrated PlanktoScopes report the factory
    value of their magnification (0.53, 0.75 or 1.34 in
    ``default-configs/calibration.json`` of the PlanktoScope repository), which is
    approximately right. A pixel of 1, written by v2.2 for the 16 mm objective with
    the HQ camera, looks like a placeholder but fits these optics: the same
    objective gives 0.7 µm with the Camera v2.1, whose sensor pixels are 1.12 µm
    instead of 1.55 µm, so about 0.97 µm with the HQ camera.
    """
    size_um = numeric(column(table, "process_pixel"))
    source = column(table, "process_source")
    instrument = _text(column(table, "acq_instrument"))
    by_planktoscope = _contains(source, "PlanktoScope") | (
        source.isna() & instrument.str.contains(r"plankton?scope", case=False, na=False)
    )
    size_um = size_um.where(by_planktoscope)
    return discard(size_um, size_um <= 0, "PlanktoScope pixel sizes are not positive")


#: UVP6 acquisitions give ``pixel`` in µm (73) or, in most projects, in mm (0.073);
#: no UVP6 has pixels smaller than this many µm, so a smaller value is mm.
UVP6_MIN_PIXEL_SIZE_UM: Final = 1.0


def uvp6_pixel_size_um(table: pd.DataFrame) -> pd.Series:
    """Pixel size the UVP6 writes to its acquisitions as ``pixel``, in µm (73 for
    the UVP6-HF), read as mm where it is below `UVP6_MIN_PIXEL_SIZE_UM`. Values that
    are not positive are placeholders."""
    pixel = number_in("acq_pixel", positive=True)(table)
    return pixel.where(pixel >= UVP6_MIN_PIXEL_SIZE_UM, pixel * _UM_PER_UNIT["mm"])


def ifcb_pixel_size_um(table: pd.DataFrame) -> pd.Series:
    """Pixel size of the IFCB, from its resolution in pixels per µm, which some
    projects note in their acquisitions as ``resolution_pixels_per_micron`` or
    ``resolution_pixel_per_micron`` (e.g. 3.4 or 2.77). Values that are not positive
    are placeholders."""
    pixels_per_um = first_of(
        number_in("acq_resolution_pixels_per_micron", positive=True),
        number_in("acq_resolution_pixel_per_micron", positive=True),
    )(table)
    return 1 / pixels_per_um


# --- Sampled volume -----------------------------------------------------------


def net_volume_liters(table: pd.DataFrame) -> pd.Series:
    """Water volume behind the objects of one acquisition of a net sample, in l.

    ``sample_tot_vol`` is the volume filtered by the net, in m³. The sample was
    split into ``acq_sub_part`` parts, one of which was imaged in the acquisition.
    Values that are not positive are unknown: they would give no, a negative or an
    infinite volume.
    """
    filtered_m3 = numeric(column(table, "sample_tot_vol"))
    parts = numeric(column(table, "acq_sub_part"))
    filtered_m3 = discard(
        filtered_m3, filtered_m3 <= 0, "values of sample_tot_vol are not positive"
    )
    parts = discard(parts, parts <= 0, "values of acq_sub_part are not positive")
    return 1000 * filtered_m3 / parts


#: Rate at which the IFCB draws sample water through its flow cell.
IFCB_FLOW_RATE_ML_PER_MINUTE: Final = 0.25


def ifcb_volume_liters(table: pd.DataFrame) -> pd.Series:
    """Water volume imaged during one IFCB acquisition, in l.

    ``acq_run_time`` and ``acq_inhibit_time`` are in seconds; while inhibited
    (busy processing a trigger) the IFCB does not look at the water flowing past.
    """
    sampling_s = numeric(column(table, "acq_run_time")) - numeric(
        column(table, "acq_inhibit_time")
    )
    sampling_s = discard(
        sampling_s, sampling_s <= 0, "IFCB acquisitions have no sampling time left"
    )
    return sampling_s / 60 * IFCB_FLOW_RATE_ML_PER_MINUTE / 1000


#: The rules of each sensor family (``meta.image-set-sensor-family``) that has any.
RULES_BY_SENSOR_FAMILY: Final[Mapping[SensorFamily, InstrumentRules]] = {
    SensorFamily.ZOOSCAN: InstrumentRules(
        pixel_size_um=zooprocess_pixel_size(pixel_unit=None),
        area_pixels=number_in("object_area"),
        bin_volume_liters=net_volume_liters,
    ),
    SensorFamily.ZOOCAM: InstrumentRules(
        pixel_size_um=number_in(
            "process_resolution_camera_micron_par_pixel", positive=True
        )
    ),
    SensorFamily.UVP5: InstrumentRules(pixel_size_um=zooprocess_pixel_size("mm")),
    SensorFamily.UVP6: InstrumentRules(pixel_size_um=uvp6_pixel_size_um),
    SensorFamily.FLOWCAM: InstrumentRules(
        # ``cal_const`` is the FlowCam software's calibration of each object, in µm
        # per pixel.
        pixel_size_um=first_of(
            number_in("object_cal_const", positive=True),
            zooprocess_pixel_size(pixel_unit="um"),
            visualspreadsheet_pixel_size_um,
        ),
        # No datetime rule: the ``timestamp`` of each object and the
        # ``start_time`` of an acquisition are when the FlowCam analysed the
        # sample, which is often in the lab, days to months after it was taken.
    ),
    SensorFamily.GENERIC_SCANNER: InstrumentRules(
        pixel_size_um=zooprocess_pixel_size(pixel_unit="um")
    ),
    SensorFamily.PLANKTOSCOPE: InstrumentRules(
        pixel_size_um=planktoscope_pixel_size_um
    ),
    SensorFamily.IFCB: InstrumentRules(
        pixel_size_um=ifcb_pixel_size_um, bin_volume_liters=ifcb_volume_liters
    ),
    # LOKI and PIScO record the pressure with every object; 1 dbar is taken as
    # 1 m, which is within 2 % down to several thousand metres. LOKI writes it in
    # 0.1 dbar: read as dbar, its casts would reach far below the bottom depth of
    # their samples, while in 0.1 dbar they end at about 1000 m, above the bottom.
    SensorFamily.LOKI: InstrumentRules(depth_m=number_in("object_pressure", scale=0.1)),
    SensorFamily.PISCO: InstrumentRules(depth_m=number_in("object_pressure")),
}


def rules_for_sensor_family(sensor_family: str | None) -> InstrumentRules:
    """Return the rules of a sensor family, given as free text that
    :py:meth:`~piflib.core.enums.SensorFamily.parse` recognises (e.g. ``"zooscan"``
    or ``"UVP5HD"``); a family without rules only gets the fixed object fields."""
    family = SensorFamily.parse(sensor_family)
    rules = RULES_BY_SENSOR_FAMILY.get(family) if family is not None else None
    if rules is None:
        logger.info(
            "No EcoTaxa rules for sensor family %r: pixel size and sampled volume "
            "are only taken from image-defaults",
            sensor_family,
        )
        return InstrumentRules()
    return rules
