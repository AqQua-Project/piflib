import logging
from pathlib import Path

import numpy as np
import pandas as pd
import PIL.Image
import pytest
from PIL import ExifTags
from PIL.TiffImagePlugin import IFDRational

from piflib.readers.common.exif import (
    exif_gps_to_decimal_degrees,
    metadata_from_image_tags,
)


@pytest.mark.parametrize(
    ("ref", "expected"),
    [("N", 53.2), ("E", 53.2), ("S", -53.2), ("W", -53.2), (" s ", -53.2)],
)
@pytest.mark.parametrize(
    "dms", [(53, 12, 0), (53, 1, 12, 1, 0, 1)], ids=["numbers", "rationals"]
)
def test_exif_gps_to_decimal_degrees_applies_hemisphere(dms, ref, expected):
    assert exif_gps_to_decimal_degrees(dms, ref) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("dms", "ref"),
    [
        # what receivers commonly write without a fix
        ((53, 12, 0), ""),
        ((0, 0, 0, 0, 0, 0), "N"),
        # malformed tags
        ((53, 12, 0), "X"),
        ((53, 12, 0), None),
        ((53, 12, 0), b"N"),
        ((53, 12), "N"),
        (None, "N"),
        ("53", "N"),
    ],
)
def test_exif_gps_to_decimal_degrees_gives_nan_unless_usable(dms, ref):
    assert np.isnan(exif_gps_to_decimal_degrees(dms, ref))


def _save_jpeg_with_exif(
    path: Path,
    datetime: str | None = None,
    gps: dict | None = None,
    exif_ifd: dict | None = None,
) -> None:
    exif = PIL.Image.Exif()
    if datetime:
        exif[ExifTags.Base.DateTime] = datetime
    exif.get_ifd(ExifTags.IFD.GPSInfo).update(gps or {})
    exif.get_ifd(ExifTags.IFD.Exif).update(exif_ifd or {})
    PIL.Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(path, exif=exif)


_DMS = (IFDRational(53), IFDRational(12), IFDRational(0))


def test_metadata_from_image_tags_signs_and_missing_tags(tmp_path, caplog):
    _save_jpeg_with_exif(
        tmp_path / "south_west.jpg",
        "2020:01:02 03:04:05",
        {
            ExifTags.GPS.GPSLatitudeRef: "S",
            ExifTags.GPS.GPSLatitude: (
                IFDRational(12),
                IFDRational(30),
                IFDRational(0),
            ),
            ExifTags.GPS.GPSLongitudeRef: "W",
            ExifTags.GPS.GPSLongitude: (
                IFDRational(4),
                IFDRational(15),
                IFDRational(0),
            ),
        },
    )
    _save_jpeg_with_exif(tmp_path / "untagged.jpg")

    with caplog.at_level(logging.WARNING):
        metadata = metadata_from_image_tags(
            [tmp_path / "south_west.jpg", tmp_path / "untagged.jpg"]
        )

    assert metadata.loc[0, "image-datetime"] == pd.Timestamp("2020-01-02 03:04:05")
    assert metadata.loc[0, "image-latitude"] == pytest.approx(-12.5)
    assert metadata.loc[0, "image-longitude"] == pytest.approx(-4.25)
    assert metadata.loc[[1]].isna().all(axis=None)
    assert "no usable EXIF tags" in caplog.text
    assert "untagged.jpg" in caplog.text


@pytest.mark.parametrize(
    ("datetime", "gps", "field"),
    [
        # the placeholder the EXIF standard allows for an unknown date
        ("    :  :     :  :  ", {}, "image-datetime"),
        ("0000:00:00 00:00:00", {}, "image-datetime"),
        # what receivers commonly write without a fix
        (
            None,
            {ExifTags.GPS.GPSLatitudeRef: "", ExifTags.GPS.GPSLatitude: _DMS},
            "image-latitude",
        ),
        (
            None,
            {
                ExifTags.GPS.GPSLatitudeRef: "N",
                ExifTags.GPS.GPSLatitude: (IFDRational(0, 0),) * 3,
            },
            "image-latitude",
        ),
    ],
)
def test_metadata_from_image_tags_leaves_unusable_values_na(
    tmp_path, datetime, gps, field
):
    _save_jpeg_with_exif(tmp_path / "image.jpg", datetime, gps)
    metadata = metadata_from_image_tags([tmp_path / "image.jpg"])
    assert metadata[field].isna().all()


def test_metadata_from_image_tags_leaves_fields_no_image_carries_unset(tmp_path):
    _save_jpeg_with_exif(tmp_path / "a.jpg", "2020:01:02 03:04:05")
    _save_jpeg_with_exif(tmp_path / "b.jpg")
    metadata = metadata_from_image_tags([tmp_path / "a.jpg", tmp_path / "b.jpg"])
    assert metadata.columns.tolist() == ["image-datetime"]
    assert metadata.index.tolist() == [0, 1]


def test_metadata_from_image_tags_applies_subsec_and_offset_of_original(tmp_path):
    _save_jpeg_with_exif(
        tmp_path / "image.jpg",
        "2021:01:01 00:00:00",
        exif_ifd={
            ExifTags.Base.DateTimeOriginal: "2020:01:02 03:04:05",
            ExifTags.Base.SubsecTimeOriginal: "25",
            ExifTags.Base.OffsetTimeOriginal: "+02:00",
        },
    )
    metadata = metadata_from_image_tags([tmp_path / "image.jpg"])
    assert metadata.loc[0, "image-datetime"] == pd.Timestamp(
        "2020-01-02 01:04:05.25", tz="UTC"
    )


_GPS_STAMP = {
    ExifTags.GPS.GPSDateStamp: "2020:01:02",
    ExifTags.GPS.GPSTimeStamp: (IFDRational(1), IFDRational(4), IFDRational(5, 2)),
}


@pytest.mark.parametrize("datetime", ["2020:01:02 03:04:05", None])
def test_metadata_from_image_tags_takes_the_gps_time_stamp_as_utc(tmp_path, datetime):
    _save_jpeg_with_exif(tmp_path / "image.jpg", datetime, gps=_GPS_STAMP)
    metadata = metadata_from_image_tags([tmp_path / "image.jpg"])
    assert metadata.loc[0, "image-datetime"] == pd.Timestamp(
        "2020-01-02 01:04:02.5", tz="UTC"
    )


def test_metadata_from_image_tags_prefers_the_offset_to_the_gps_time_stamp(
    tmp_path,
):
    _save_jpeg_with_exif(
        tmp_path / "image.jpg",
        "2020:01:02 03:04:05",
        gps=_GPS_STAMP,
        exif_ifd={ExifTags.Base.OffsetTime: "+02:00"},
    )
    metadata = metadata_from_image_tags([tmp_path / "image.jpg"])
    assert metadata.loc[0, "image-datetime"] == pd.Timestamp(
        "2020-01-02 01:04:05", tz="UTC"
    )


def test_metadata_from_image_tags_rejects_offsets_on_only_some_images(tmp_path):
    _save_jpeg_with_exif(tmp_path / "naive.jpg", "2020:01:02 03:04:05")
    _save_jpeg_with_exif(tmp_path / "gps.jpg", None, gps=_GPS_STAMP)
    with pytest.raises(ValueError, match="only some images"):
        metadata_from_image_tags([tmp_path / "naive.jpg", tmp_path / "gps.jpg"])


def _save_summer_and_winter_images(tmp_path):
    for name, date, offset in (
        ("summer.jpg", "2025:07:01 12:00:00", "+02:00"),
        ("winter.jpg", "2025:01:01 12:00:00", "+01:00"),
    ):
        _save_jpeg_with_exif(
            tmp_path / name, date, exif_ifd={ExifTags.Base.OffsetTime: offset}
        )
    return [tmp_path / "summer.jpg", tmp_path / "winter.jpg"]


def test_metadata_from_image_tags_accepts_a_timezone_that_agrees(tmp_path):
    images = _save_summer_and_winter_images(tmp_path)
    metadata = metadata_from_image_tags(images, "Europe/Berlin")
    assert metadata["image-datetime"].tolist() == [
        pd.Timestamp("2025-07-01 10:00", tz="UTC"),
        pd.Timestamp("2025-01-01 11:00", tz="UTC"),
    ]
    _save_jpeg_with_exif(tmp_path / "gps.jpg", None, gps=_GPS_STAMP)
    metadata_from_image_tags([tmp_path / "gps.jpg"], "UTC")


def test_metadata_from_image_tags_rejects_a_timezone_that_disagrees(tmp_path):
    images = _save_summer_and_winter_images(tmp_path)
    with pytest.raises(ValueError, match=r"summer\.jpg .* \(2 of 2 images disagree\)"):
        metadata_from_image_tags(images, "Europe/Helsinki")


@pytest.mark.parametrize(
    "stamp",
    [
        {ExifTags.GPS.GPSDateStamp: "2020:01:02"},
        {**_GPS_STAMP, ExifTags.GPS.GPSDateStamp: "    :  :  "},
        {**_GPS_STAMP, ExifTags.GPS.GPSTimeStamp: (IFDRational(0, 0),) * 3},
    ],
)
def test_metadata_from_image_tags_passes_over_an_unusable_gps_time_stamp(
    tmp_path, stamp
):
    _save_jpeg_with_exif(tmp_path / "image.jpg", "2020:01:02 03:04:05", gps=stamp)
    metadata = metadata_from_image_tags([tmp_path / "image.jpg"])
    assert metadata.loc[0, "image-datetime"] == pd.Timestamp("2020-01-02 03:04:05")


def test_metadata_from_image_tags_passes_over_images_it_cannot_read(tmp_path, caplog):
    _save_jpeg_with_exif(tmp_path / "a.jpg", "2020:01:02 03:04:05")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    with caplog.at_level(logging.WARNING):
        metadata = metadata_from_image_tags(
            [tmp_path / "a.jpg", tmp_path / "broken.jpg"]
        )
    assert metadata.loc[0, "image-datetime"] == pd.Timestamp("2020-01-02 03:04:05")
    assert pd.isna(metadata.loc[1, "image-datetime"])
    assert "cannot read the EXIF tags of 1 of 2 images" in caplog.text
