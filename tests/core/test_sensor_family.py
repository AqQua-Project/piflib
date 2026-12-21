import pytest

from piflib.core.enums import SensorFamily


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ISIIS", SensorFamily.ISIIS),
        ("  zooscan ", SensorFamily.ZOOSCAN),
        ("ZooScan", SensorFamily.ZOOSCAN),
        ("PlanktonScope", SensorFamily.PLANKTOSCOPE),
        ("PlanktoScope", SensorFamily.PLANKTOSCOPE),
        ("UVP5", SensorFamily.UVP5),
        ("UVP5-HD", SensorFamily.UVP5),
        ("UVP6", SensorFamily.UVP6),
        ("LISST-Holo2", SensorFamily.LISST),
        ("AUTOHOLO", SensorFamily.AUTOHOLO),
        ("Cytek Amnis", SensorFamily.IMAGESTREAM),
        ("SPC (Scripps Plankton Camera)", SensorFamily.SPC),
        ("DSPC (Dual-magnification Scripps Plankton Camera)", SensorFamily.SPC),
        ("FlowCam 8100", SensorFamily.FLOWCAM),
        ("IFCB101", SensorFamily.IFCB),
        ("ISIIS-3", SensorFamily.ISIIS),
        ("Amnis Image Stream", SensorFamily.IMAGESTREAM),
        ("CytoSub", SensorFamily.CYTOSENSE),
        ("Generic Camera", SensorFamily.GENERIC_CAMERA),
        ("IFC", SensorFamily.OTHER),
        ("something new", SensorFamily.OTHER),
    ],
)
def test_sensor_family_normalization(raw, expected):
    assert SensorFamily(raw) is expected


@pytest.mark.parametrize("member", list(SensorFamily))
def test_parse_recognizes_each_canonical_value(member: SensorFamily):
    assert SensorFamily.parse(member.value) is member
    assert SensorFamily.parse(member.value.lower()) is member


def test_parse_returns_none_for_unknown():
    assert SensorFamily.parse("IFC") is None
    assert SensorFamily.parse("flowcam") is SensorFamily.FLOWCAM
