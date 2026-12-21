"""Metadata from the EXIF tags of image files."""

import contextlib
import datetime
import logging
import math
import os
import zoneinfo
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import PIL.ExifTags
import PIL.Image

from piflib.readers.common.utils import dms_to_dd_lat_lon

logger = logging.getLogger(__name__)


def exif_gps_to_decimal_degrees(dms: Iterable[Any], ref: object) -> float:
    """Convert an EXIF GPS coordinate to signed decimal degrees, or NaN unless
    it is usable: without a fix, receivers commonly leave the reference empty
    or write 0/0.

    ``dms`` is the unsigned degrees, minutes and seconds, either as three
    numbers (as PIL reads them) or as six integers, the numerator and
    denominator of each (as tifffile reads them). The hemisphere is only given
    by the reference ``ref``: 'N'/'S' for latitude, 'E'/'W' for longitude.
    """
    sign = {"N": 1, "E": 1, "S": -1, "W": -1}.get(
        ref.strip().upper() if isinstance(ref, str) else ""
    )
    try:
        values = [float(v) for v in dms]
        if len(values) == 6:
            values = [n / d if d else np.nan for n, d in zip(values[::2], values[1::2])]
        degrees, minutes, seconds = values
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan
    if sign is None:
        return np.nan
    return sign * dms_to_dd_lat_lon(degrees, minutes, seconds)


def _exif_datetime(
    exif: PIL.Image.Exif, exif_ifd: dict[int, Any], gps: dict[int, Any]
) -> datetime.datetime | None:
    """The capture time of an image from its EXIF tags, on UTC where the tags
    say which clock it is on.

    The first usable of ``DateTimeOriginal`` and ``DateTime`` is taken, with
    the sub-second and time offset tags that belong to it. ``DateTime`` is by
    the EXIF standard when the file was last changed, but is the only one some
    instruments write. An unusable value, like the blank placeholder the
    standard allows for an unknown date, is passed over.

    With its offset tag (EXIF 2.31), the datetime is returned with that
    offset. Without one, the GPS time stamp is returned instead if the image
    carries a usable one, as it is on UTC by the standard; it is the time of
    the GPS fix, to the precision the receiver gives. Otherwise nothing says
    which clock the datetime is on, so it is returned timezone-naive.
    """
    base = PIL.ExifTags.Base
    for value, subsec, offset in (
        (
            exif_ifd.get(base.DateTimeOriginal),
            exif_ifd.get(base.SubsecTimeOriginal),
            exif_ifd.get(base.OffsetTimeOriginal),
        ),
        (
            exif.get(base.DateTime),
            exif_ifd.get(base.SubsecTime),
            exif_ifd.get(base.OffsetTime),
        ),
    ):
        if not isinstance(value, str):
            continue
        try:
            parsed = datetime.datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
        # sub-second digits are a decimal fraction: "5" is half a second
        if isinstance(subsec, str) and (digits := subsec.strip()).isdigit():
            parsed = parsed.replace(microsecond=int(digits[:6].ljust(6, "0")))
        if isinstance(offset, str):
            with contextlib.suppress(ValueError):
                return parsed.replace(
                    tzinfo=datetime.datetime.strptime(offset.strip(), "%z").tzinfo
                )
        return _exif_gps_datetime(gps) or parsed
    return _exif_gps_datetime(gps)


def _exif_gps_datetime(gps: dict[int, Any]) -> datetime.datetime | None:
    """The UTC time of the GPS fix from ``GPSDateStamp`` and ``GPSTimeStamp``,
    or None if either is missing or unusable."""
    date, time = (
        gps.get(PIL.ExifTags.GPS.GPSDateStamp),
        gps.get(PIL.ExifTags.GPS.GPSTimeStamp),
    )
    if not isinstance(date, str) or not isinstance(time, tuple) or len(time) != 3:
        return None
    try:
        day = datetime.datetime.strptime(date.strip(), "%Y:%m:%d")
        hours, minutes, seconds = (float(v) for v in time)
    except (ValueError, ZeroDivisionError):
        return None
    if not all(math.isfinite(v) for v in (hours, minutes, seconds)):
        return None
    return day.replace(tzinfo=datetime.UTC) + datetime.timedelta(
        hours=hours, minutes=minutes, seconds=seconds
    )


def _check_timezone_agrees(
    datetimes: dict[Path, datetime.datetime], timezone: str
) -> None:
    """Raise if ``timezone`` puts any of the timezone-aware EXIF datetimes, by
    image, at another UTC offset than the one the image carries.

    One of the two is wrong then, and the user has to say which. A timezone
    that agrees, like ``"UTC"`` for GPS time stamps, is merely redundant.
    """
    zone = zoneinfo.ZoneInfo(timezone)
    disagree = [
        (path, d)
        for path, d in datetimes.items()
        if d.astimezone(zone).utcoffset() != d.utcoffset()
    ]
    if disagree:
        path, first = disagree[0]
        raise ValueError(
            f"{path} carries its own time offset (EXIF offset tag or GPS time "
            f"stamp): {first.isoformat()}, but the configured timezone "
            f"{timezone!r} has offset "
            f"{first.astimezone(zone).strftime('%:z')} at that moment "
            f"({len(disagree)} of {len(datetimes)} images disagree). Remove "
            "timezone if the images' own offset is right, or correct the images."
        )


IMAGE_TAG_FIELDS = ("image-datetime", "image-latitude", "image-longitude")


def metadata_from_image_tags(
    image_files: Sequence[Path], timezone: str | None = None
) -> pd.DataFrame:
    """Read capture time and GPS position from the EXIF tags of each image.

    Only the tags are parsed, the pixel data is never decoded. As for a column
    missing from a tabular source, a field no image carries a tag for is not set
    at all. An image that lacks the tag while others carry it, or carries it in
    an unusable form, gets NA, like a blank cell. Returns the rows in the order
    of ``image_files``.

    Datetimes that carry their own clock (an EXIF offset tag or GPS time stamp)
    are returned on UTC, after checking that ``timezone``, if one is configured
    for the images, agrees with it. Other datetimes are returned
    timezone-naive. Only some images of ``image_files`` carrying their own clock
    is an error.
    """
    base, gps_tags = PIL.ExifTags.Base, PIL.ExifTags.GPS
    records, unreadable = [], []
    for path in image_files:
        record = {}
        records.append(record)
        try:
            with PIL.Image.open(path) as image:
                exif = image.getexif()
                exif_ifd = exif.get_ifd(PIL.ExifTags.IFD.Exif)
                gps = exif.get_ifd(PIL.ExifTags.IFD.GPSInfo)
        except OSError:
            # Left without tags, like an image carrying none: the image
            # accessor drops an image it cannot read, so only this image goes,
            # not its whole bundle.
            unreadable.append(path)
            continue
        if (
            base.DateTimeOriginal in exif_ifd
            or base.DateTime in exif
            or gps_tags.GPSDateStamp in gps
        ):
            record["image-datetime"] = _exif_datetime(exif, exif_ifd, gps)
        for field, value_tag, ref_tag in (
            ("image-latitude", gps_tags.GPSLatitude, gps_tags.GPSLatitudeRef),
            ("image-longitude", gps_tags.GPSLongitude, gps_tags.GPSLongitudeRef),
        ):
            if value_tag in gps:
                record[field] = exif_gps_to_decimal_degrees(
                    gps[value_tag], gps.get(ref_tag)
                )
    if unreadable:
        logger.warning(
            "cannot read the EXIF tags of %d of %d images, e.g. %s",
            len(unreadable),
            len(image_files),
            unreadable[0],
        )
    metadata = pd.DataFrame(records, index=range(len(records)))

    if not_carried := [f for f in IMAGE_TAG_FIELDS if f not in metadata.columns]:
        logger.info(
            "no image below %s carries EXIF tags for %s, leaving them unset",
            os.path.commonpath(image_files),
            not_carried,
        )
    if "image-datetime" in metadata.columns:
        datetimes = {
            path: d
            for path, d in zip(image_files, metadata["image-datetime"], strict=True)
            if isinstance(d, datetime.datetime)
        }
        has_offset = {d.tzinfo is not None for d in datetimes.values()}
        if len(has_offset) > 1:
            raise ValueError(
                "only some images below "
                f"{os.path.commonpath(image_files)} carry an EXIF time offset or "
                "GPS time stamp, so their datetimes are not on one clock"
            )
        if timezone and True in has_offset:
            _check_timezone_agrees(datetimes, timezone)
        metadata["image-datetime"] = pd.to_datetime(
            metadata["image-datetime"], utc=True in has_offset
        )
    if missing := metadata.columns[metadata.isna().any()].tolist():
        logger.warning(
            "no usable EXIF tags for %s in some of %d images, e.g. %s: %s",
            missing,
            len(metadata),
            image_files[int(metadata.isna().any(axis=1).argmax())],
            metadata.isna().sum()[missing].to_dict(),
        )
    return metadata
