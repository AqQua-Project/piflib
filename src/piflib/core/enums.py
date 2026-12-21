import re
from enum import StrEnum, auto


class Shape(StrEnum):
    """Possible values for `image-annotations.shape`"""

    POLYGON = auto()
    WHOLE_IMAGE = auto()
    MASK = auto()


class DataSplit(StrEnum):
    """Possible values for `image-source-dataset-split`"""

    TRAIN = auto()
    VALIDATION = auto()
    TEST = auto()


def _normalize_sensor_family(value: str) -> str:
    """Strip, drop a trailing parenthetical, casefold, and remove separators."""
    value = re.sub(r"\s*\([^)]*\)\s*$", "", value.strip())
    return re.sub(r"[\s_\-]+", "", value).casefold()


class SensorFamily(StrEnum):
    """
    Possible values for `image-set-sensor-family` in processed data.

    Source data may use free text. ``ImageSet.write`` maps it to one of these
    members automatically, so processed data only contains the canonical values.

    Construction is lenient: ``SensorFamily("zooscan")``, ``SensorFamily(" UVP5 ")``
    or ``SensorFamily("DSPC (Dual-magnification Scripps Plankton Camera)")`` resolve
    to the canonical member. Anything unrecognized becomes ``OTHER``. Use
    :meth:`parse` to get ``None`` instead of ``OTHER`` for unrecognized values.
    """

    CPICS = "CPICS"
    CYTOSENSE = "CytoSense"
    FLOWCAM = "FlowCam"
    IFCB = "IFCB"
    IMAGESTREAM = "ImageStream"
    ISIIS = "ISIIS"
    LISST = "LISST"
    LOKI = "LOKI"
    PISCO = "PIScO"
    PLANKTON_IMAGER = "PlanktonImager"
    PLANKTOSCOPE = "PlanktoScope"
    ROSINA = "ROSINA"
    SPC = "SPC"
    UVP5 = "UVP5"
    UVP6 = "UVP6"
    VPR = "VPR"
    ZOOCAM = "ZooCam"
    ZOOSCAN = "ZooScan"
    AUTOHOLO = "AutoHolo"
    GENERIC_SCANNER = "Generic Scanner"
    GENERIC_MICROSCOPE = "Generic Microscope"
    GENERIC_CAMERA = "Generic Camera"
    OTHER = "Other"

    @classmethod
    def parse(cls, value: object) -> "SensorFamily | None":
        """Return the matching member, or ``None`` if ``value`` is not recognized."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            return None
        key = _normalize_sensor_family(value)
        for pattern, member in _SENSOR_FAMILY_PATTERNS:
            if re.fullmatch(pattern, key):
                return member
        return None

    @classmethod
    def _missing_(cls, value: object) -> "SensorFamily | None":
        if not isinstance(value, str):
            return None
        return cls.parse(value) or cls.OTHER


# Patterns are matched against the normalized value (see _normalize_sensor_family).
_SENSOR_FAMILY_PATTERNS: list[tuple[str, SensorFamily]] = [
    (r"cpics", SensorFamily.CPICS),
    # The CytoSub is the submersible CytoSense.
    (r"cytosense|cytosub", SensorFamily.CYTOSENSE),
    (r"flowcam.*", SensorFamily.FLOWCAM),
    (r"ifcb\d*|imagingflowcytobot", SensorFamily.IFCB),
    (r"(amnis)?imagestream.*|cytekamnis", SensorFamily.IMAGESTREAM),
    (r"isiis\d*", SensorFamily.ISIIS),
    (r"lisst.*", SensorFamily.LISST),
    (r"loki", SensorFamily.LOKI),
    (r"pisco", SensorFamily.PISCO),
    (r"planktonimager", SensorFamily.PLANKTON_IMAGER),
    (r"plankton?scope", SensorFamily.PLANKTOSCOPE),
    (r"rosina", SensorFamily.ROSINA),
    (r"d?spc", SensorFamily.SPC),
    (r"uvp5.*", SensorFamily.UVP5),
    (r"uvp6.*", SensorFamily.UVP6),
    (r"vpr", SensorFamily.VPR),
    (r"zoocam", SensorFamily.ZOOCAM),
    (r"zooscan", SensorFamily.ZOOSCAN),
    (r"autoholo", SensorFamily.AUTOHOLO),
    (r"genericscanner", SensorFamily.GENERIC_SCANNER),
    (r"genericmicroscope", SensorFamily.GENERIC_MICROSCOPE),
    (r"genericcamera", SensorFamily.GENERIC_CAMERA),
    (r"other", SensorFamily.OTHER),
]
