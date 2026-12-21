"""
Mapping of an object table to PIF image metadata (:py:func:`to_pif_metadata`).
"""

import logging
from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pandas as pd

from piflib.core.enums import Shape

from piflib.readers.common.ecotaxa.rules import (
    InstrumentRules,
    Rule,
    _FirstOf,
    _Pair,
    _text,
    column,
    describe,
    deriving_from,
    discard,
    numeric,
    prefix_source_in,
)

logger = logging.getLogger(__name__)
prefix_source_in(logger)


#: Objects without a (readable) time of day get noon, so that their date still
#: yields a datetime.
DEFAULT_OBJECT_TIME: Final = pd.Timedelta(hours=12)

#: Formats of ``object_date``, each with the pattern a value has to match in full
#: to be parsed by it: EcoTaxa's API and some exports give ISO dates, other exports
#: and the TSVs that are imported into EcoTaxa have ``YYYYMMDD``.
OBJECT_DATE_FORMATS: Final[Mapping[str, str]] = {
    "%Y-%m-%d": r"\d{4}-\d{2}-\d{2}",
    "%Y%m%d": r"\d{8}",
}

#: Formats of ``object_time``, as `OBJECT_DATE_FORMATS`: ``HH:MM:SS`` from the API
#: and some exports, with fractional seconds where the time has them, and the
#: compact ``HHMMSS`` or ``HHMM`` of other exports and of imported TSVs.
OBJECT_TIME_FORMATS: Final[Mapping[str, str]] = {
    "%H:%M:%S": r"\d{1,2}:\d{2}:\d{2}",
    "%H:%M:%S.%f": r"\d{1,2}:\d{2}:\d{2}\.\d+",
    "%H:%M": r"\d{1,2}:\d{2}",
    "%H%M%S": r"\d{6}",
    "%H%M": r"\d{4}",
}

#: How exports and readers write an empty date or time.
_EMPTY_TEXTS: Final = ("", "None")


def _parse_datetimes(text: pd.Series, formats: Mapping[str, str]) -> pd.Series:
    """Parse each date or time in `text` as a datetime, by the format whose pattern
    it matches, NaT if none does. A time alone is read as on 1900-01-01.

    The format is given rather than guessed, because pandas guesses it from the first
    value and then fails on every value written differently. Each format only gets
    the values that match its pattern in full, because a format alone is lenient:
    ``%H%M%S`` reads ``0930`` as 09:03:00.
    """
    parsed = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    for fmt, pattern in formats.items():
        matches = text.str.fullmatch(pattern).fillna(False).astype(bool)
        if matches.any():
            parsed = parsed.mask(
                matches, pd.to_datetime(text[matches], format=fmt, errors="coerce")
            )
    return parsed


def object_datetime(table: pd.DataFrame) -> pd.Series:
    """Datetime of each object in UTC, which EcoTaxa uses for ``object_date`` and
    ``object_time`` (see `OBJECT_DATE_FORMATS` and `OBJECT_TIME_FORMATS`).

    An object without a readable date has no datetime; one without a readable time
    is taken to be at noon (`DEFAULT_OBJECT_TIME`). Unreadable values only affect
    their own object and are counted in a warning.
    """
    date_text = _text(table["object_date"]).str.strip()
    time_text = _text(table["object_time"]).str.strip()
    date = _parse_datetimes(date_text, OBJECT_DATE_FORMATS)
    time = _parse_datetimes(time_text, OBJECT_TIME_FORMATS)

    unreadable_date = date.isna() & date_text.notna() & ~date_text.isin(_EMPTY_TEXTS)
    if count := int(unreadable_date.sum()):
        logger.warning(
            "%d values of object_date have none of the formats %s; these objects "
            "have no datetime (e.g. %r)",
            count,
            list(OBJECT_DATE_FORMATS),
            date_text[unreadable_date].iloc[0],
        )
    unreadable_time = time.isna() & time_text.notna() & ~time_text.isin(_EMPTY_TEXTS)
    if count := int(unreadable_time.sum()):
        logger.warning(
            "%d values of object_time have none of the formats %s; these objects "
            "are taken to be at noon (e.g. %r)",
            count,
            list(OBJECT_TIME_FORMATS),
            time_text[unreadable_time].iloc[0],
        )

    time_of_day = (time - time.dt.normalize()).fillna(DEFAULT_OBJECT_TIME)
    return (date + time_of_day).dt.tz_localize("UTC")


def whole_image_annotations(labels: pd.Series) -> pd.Series:
    """``image-annotations`` that label each whole image with `labels`; objects
    without a label get none."""
    return labels.map(
        lambda label: (
            [{"labels": [label], "shape": Shape.WHOLE_IMAGE.value}]
            if isinstance(label, str) and label
            else None
        )
    )


def validated_annotations(table: pd.DataFrame) -> pd.Series:
    """Whole-image annotation from the object's classification, for objects whose
    classification an expert validated (predicted ones are no labels)."""
    return whole_image_annotations(
        table["object_annotation_category"].where(
            table["object_annotation_status"] == "validated"
        )
    )


def _derive_field(
    rule: Rule | None, table: pd.DataFrame, field: str, *, positive: bool = False
) -> pd.Series | None:
    """Derive `field` by `rule`; None if there is no rule or it gives none of the
    objects a value.

    With `positive`, values that are not above 0 count as missing. The built-in
    rules already drop them, so that a fallback can provide the value instead; this
    catches those of rules from elsewhere.
    """
    if rule is None:
        return None
    values = rule(table)
    if positive:
        values = discard(values, values <= 0, f"values of {field} are not positive")
    return _unless_all_missing(values, field)


def _unless_all_missing(values: pd.Series, field: str) -> pd.Series | None:
    """`values`, or None (with a warning) if no object has a value for `field`."""
    if values.isna().all():
        logger.warning("%s is not set: no object has a value for it", field)
        return None
    return values


def _known_position(
    latitude: pd.Series, longitude: pd.Series, source: str
) -> tuple[pd.Series, pd.Series]:
    """Latitude and longitude, where both are known: coordinates out of range and
    either coordinate without the other drop the whole position. `source` names
    the position in the warning."""
    position_reasons = [
        (
            (latitude.abs() > 90) | (longitude.abs() > 180),
            "coordinates out of range",
        ),
        (latitude.isna() != longitude.isna(), "coordinates without the other one"),
    ]
    unknown = pd.Series(False, index=latitude.index)
    for discarded, reason in position_reasons:
        # Counted once, under the first reason, where several apply.
        discarded = discarded & ~unknown
        latitude = discard(latitude, discarded, f"{reason} in {source}")
        unknown |= discarded
    return latitude, longitude.mask(unknown)


def object_position(
    table: pd.DataFrame, rules: InstrumentRules
) -> tuple[pd.Series, pd.Series]:
    """Latitude and longitude of each object, from its fixed fields or else from
    the first of the rules' `~InstrumentRules.position_columns` that has both.

    Both coordinates come from the same source, the first that has both after
    the positions that stand for "unknown" are dropped. Further columns are only
    looked up where an object lacks its position: most projects have no such
    columns, and `column` logs each missing one.
    """
    sources = [("object_lat", "object_lon"), *rules.position_columns]
    latitude = pd.Series(np.nan, index=table.index)
    longitude = pd.Series(np.nan, index=table.index)
    for latitude_name, longitude_name in sources:
        lacking = latitude.isna()
        if not lacking.any():
            break
        name = f"{latitude_name}/{longitude_name}"
        source_latitude = numeric(column(table, latitude_name))
        source_longitude = numeric(column(table, longitude_name))
        if rules.drop_unknown_positions is not None:
            source_latitude, source_longitude = rules.drop_unknown_positions(
                source_latitude, source_longitude, name
            )
        source_latitude, source_longitude = _known_position(
            source_latitude, source_longitude, name
        )
        latitude = latitude.mask(lacking, source_latitude)
        longitude = longitude.mask(lacking, source_longitude)
    return latitude, longitude


def object_depths(
    table: pd.DataFrame, rules: InstrumentRules
) -> tuple[pd.Series, pd.Series]:
    """Minimum and maximum depth of each object in m.

    Each object takes both bounds from the first of these sources that has at least
    one of them: its fixed fields, the family's depth rule (one depth for both
    bounds), or the rules' `~InstrumentRules.depth_range_columns`. A source with
    only one bound gives that depth for both (some projects fill only
    ``depth_min``), so that an object that gives only its own minimum depth does
    not get the maximum of a later source. A source is only consulted while some
    objects still lack a depth, so that its columns are looked up (and logged if
    missing) only when needed.
    """

    def of_columns(min_name: str, max_name: str) -> Callable[[], _Pair]:
        def depths() -> _Pair:
            return numeric(column(table, min_name)), numeric(column(table, max_name))

        return depths

    def of_rule(rule: Rule) -> Callable[[], _Pair]:
        def depths() -> _Pair:
            depth_m = rule(table)
            return depth_m, depth_m

        return depths

    sources: list[tuple[str, Callable[[], _Pair]]] = [
        (
            "object_depth_min/max",
            of_columns("object_depth_min", "object_depth_max"),
        ),
        *(
            [("the depth rule of the sensor family", of_rule(rules.depth_m))]
            if rules.depth_m
            else []
        ),
        *(
            (f"{min_name}/{max_name}", of_columns(min_name, max_name))
            for min_name, max_name in rules.depth_range_columns
        ),
    ]

    depth_min = pd.Series(np.nan, index=table.index)
    depth_max = pd.Series(np.nan, index=table.index)
    lacking = pd.Series(True, index=table.index)
    for name, source in sources:
        if not lacking.any():
            break
        source_min, source_max = source()
        if rules.drop_unknown_depths is not None:
            source_min, source_max = rules.drop_unknown_depths(
                source_min, source_max, name
            )
        source_min, source_max = (
            source_min.fillna(source_max),
            source_max.fillna(source_min),
        )
        taken = lacking & source_min.notna()
        depth_min = depth_min.mask(taken, source_min)
        depth_max = depth_max.mask(taken, source_max)
        lacking &= ~taken
    return depth_min, depth_max


def _acquisition_ids(table: pd.DataFrame) -> pd.Series:
    """ID of each object's acquisition, as ``<sample>/<acquisition>``.

    An acquisition's own ID is only unique within its sample: some projects reuse it
    in other samples, for acquisitions with other volumes. Where the sample is
    unknown (e.g. an export without the sample columns), the acquisition's own ID is
    taken.
    """
    acquisition = _text(column(table, "acq_id"))
    sample = _text(column(table, "sample_id"))
    ids = (sample + "/" + acquisition).fillna(acquisition)
    return ids.astype(object).mask(ids.isna())


def _bin_columns(
    rules: InstrumentRules,
    table: pd.DataFrame,
    datetime: pd.Series,
    latitude: pd.Series,
    longitude: pd.Series,
    depth_min: pd.Series,
    depth_max: pd.Series,
) -> dict[str, pd.Series] | None:
    """The ``image-bin-*`` columns where a rule gives the sampled volume of an
    acquisition."""
    volume_liters = _derive_field(
        rules.bin_volume_liters, table, "image-bin-*", positive=True
    )
    if volume_liters is None:
        return None
    # A bin's bounds are those of the object itself, not aggregated over the
    # acquisition: an acquisition can span several bundles.
    return {
        "image-bin-id": _acquisition_ids(table),
        "image-bin-volume-liters": volume_liters,
        "image-bin-datetime-start": datetime,
        "image-bin-datetime-end": datetime,
        "image-bin-lat-min": latitude,
        "image-bin-lat-max": latitude,
        "image-bin-lon-min": longitude,
        "image-bin-lon-max": longitude,
        "image-bin-depth-min": depth_min,
        "image-bin-depth-max": depth_max,
    }


def _blank_as_missing(table: pd.DataFrame) -> pd.DataFrame:
    """`table` with empty and blank texts as NaN, as rules expect them (see the
    module documentation)."""
    text_columns = table.select_dtypes(include=["object", "string"]).columns
    blank = {
        name: _text(table[name]).str.strip().eq("").fillna(False).astype(bool)
        for name in text_columns
    }
    return table.assign(
        **{name: table[name].mask(is_blank) for name, is_blank in blank.items()}
    )


def to_pif_metadata(
    table: pd.DataFrame, rules: InstrumentRules, *, source: str | None = None
) -> pd.DataFrame:
    """Map an object table to PIF image metadata, one row per object, labelled
    with the validated classification. The messages logged meanwhile name `source`
    (e.g. the path of the bundle), see
    :py:func:`~piflib.readers.common.ecotaxa.rules.deriving_from`."""
    if source is None:
        return _to_pif_metadata(table, rules)
    with deriving_from(source):
        return _to_pif_metadata(table, rules)


def _to_pif_metadata(table: pd.DataFrame, rules: InstrumentRules) -> pd.DataFrame:
    table = _blank_as_missing(table)
    datetime = object_datetime(table)
    latitude, longitude = object_position(table, rules)
    depth_min, depth_max = object_depths(table, rules)

    metadata = {
        "image-name": table["img_file_name"],
        "image-annotations": validated_annotations(table),
    }
    fixed_fields = {
        "image-latitude": latitude,
        "image-longitude": longitude,
        "image-datetime": datetime,
        "image-depth-meters": (depth_min + depth_max) / 2,
    }
    for field, values in fixed_fields.items():
        if (known := _unless_all_missing(values, field)) is not None:
            metadata[field] = known

    pixel_size_um = _derive_field(
        rules.pixel_size_um, table, "image-pixel-size-um", positive=True
    )
    if pixel_size_um is not None:
        metadata["image-pixel-size-um"] = pixel_size_um
        area_pixels = _derive_field(rules.area_pixels, table, "image-source-area-um")
        if area_pixels is not None:
            metadata["image-source-area-um"] = area_pixels * pixel_size_um**2

    bins = _bin_columns(
        rules, table, datetime, latitude, longitude, depth_min, depth_max
    )
    if bins is not None:
        metadata |= bins

    return pd.DataFrame(metadata, index=table.index)


def explain(rule: Rule, table: pd.DataFrame) -> pd.DataFrame:
    """What each rule of the chain `rule` (see
    :py:func:`~piflib.readers.common.ecotaxa.rules.first_of`) gives each object of
    the object table `table`, to find where a value comes from or why an object has
    none.

    The result has a column for each rule of the chain, named as
    :py:func:`~piflib.readers.common.ecotaxa.rules.describe` shows it and holding
    what the rule gives every object (each rule is applied to all of them), then
    ``value``, which the chain gives, and ``taken from``, the rule that gave it. A
    rule that is no chain gets one column. As in `to_pif_metadata`, empty texts are
    missing; unlike there, values that are not positive are kept, and a field
    without any value is not left out. For example, with the rules of an image
    set and one of its bundles::

        explain(image_set.instrument_rules.pixel_size_um, bundle.object_table)
    """
    table = _blank_as_missing(table)
    links = rule.rules if isinstance(rule, _FirstOf) else (rule,)
    columns: dict[str, pd.Series] = {}
    for link in links:
        name = describe(link)
        while name in columns:
            name += "'"
        columns[name] = link(table)
    explained = pd.DataFrame(columns, index=table.index)
    has_value = explained.notna()
    first = has_value.idxmax(axis=1).where(has_value.any(axis=1))
    explained["value"] = rule(table)
    explained["taken from"] = first
    return explained
