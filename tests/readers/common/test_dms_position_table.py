"""Positions from station tables in degrees and decimal minutes (preprocess_dms_position_table)."""

import tomllib
import zipfile

import pytest

from piflib.readers.common.preprocessing import preprocess_dms_position_table

_HEADER = "Name\tPos. Lat.\tPos. Lon.\tPdepth\n"


def _bundle_positions(tmp_path, rows: str) -> dict:
    archive = tmp_path / "stations.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("stations.txt", _HEADER + rows)
        for name in [line.split("\t")[0] for line in rows.splitlines()]:
            zf.writestr(f"Crops-{name}.tar.gz", b"")
    out = tmp_path / "out"
    preprocess_dms_position_table(
        {"zip-file": archive}, {"metadata-file": "stations.txt"}, out
    )
    [toml_file] = out.rglob("bundle_defaults_metadata.toml")
    return tomllib.loads(toml_file.read_text())


def test_minutes_after_the_decimal_comma_are_fractions_of_a_minute(tmp_path):
    positions = _bundle_positions(tmp_path, "CAM01\t79°00,463'N\t005°39,358'E\t10\n")

    assert positions["Crops-CAM01"]["image-latitude"] == pytest.approx(79 + 0.463 / 60)
    assert positions["Crops-CAM01"]["image-longitude"] == pytest.approx(5 + 39.358 / 60)
    assert positions["Crops-CAM01"]["image-depth-meters"] == 10


def test_south_and_west_are_negative(tmp_path):
    positions = _bundle_positions(tmp_path, "CAM01\t12°30,000'S\t045°15,000'W\t\n")

    assert positions["Crops-CAM01"]["image-latitude"] == pytest.approx(-12.5)
    assert positions["Crops-CAM01"]["image-longitude"] == pytest.approx(-45.25)


@pytest.mark.parametrize(
    "latitude", ["68°29,018°N", "68°29,018", "68°29.018'N", "68° 29,018′ N"]
)
def test_the_minute_mark_and_hemisphere_may_vary(tmp_path, latitude):
    positions = _bundle_positions(tmp_path, f"CAM01\t{latitude}\t002°30,441\t\n")

    assert positions["Crops-CAM01"]["image-latitude"] == pytest.approx(68 + 29.018 / 60)


@pytest.mark.parametrize("latitude", ["68,5", "68°61,000'N", "68°29'01\"N"])
def test_other_position_formats_are_refused(tmp_path, latitude):
    with pytest.raises(ValueError, match="position"):
        _bundle_positions(tmp_path, f"CAM01\t{latitude}\t002°30,441'E\t\n")
