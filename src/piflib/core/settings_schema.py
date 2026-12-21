import datetime
import uuid
from collections.abc import Iterator
from typing import Annotated, Any, Literal, Optional, Self

import pandas as pd
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    RootModel,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)

from pydantic_core import PydanticCustomError

from piflib.core.status import Status


def _dash_alias(field_name: str) -> str:
    return field_name.replace("_", "-")


# Shared by all settings models, including those of readers outside piflib.
MODEL_CONFIG = ConfigDict(
    alias_generator=_dash_alias, populate_by_name=True, extra="forbid"
)


def _validate_pd_datetime(v: Any) -> Any:
    if v is not None:
        try:
            pd.to_datetime(v)
        except Exception as e:
            raise ValueError(f"Cannot parse as datetime: {v!r}") from e
    return v


def _reject_image_altitude_meters(data: Any, list_keys: tuple[str, ...] = ()) -> Any:
    """Point configs still using the removed ``image-altitude-meters`` to its successor.

    Besides the keys of *data*, the entries of its lists under *list_keys* are checked.
    """
    if not isinstance(data, dict):
        return data
    names = set(data)
    for key in list_keys:
        if isinstance(entries := data.get(key), list):
            names.update(entries)
    if names & {"image-altitude-meters", "image_altitude_meters"}:
        raise ValueError(
            "'image-altitude-meters' was replaced by 'image-depth-meters', which is "
            "positive downwards: rename the key and flip the sign (e.g. -10 -> 10)."
        )
    return data


_PdDatetime = Annotated[Any, BeforeValidator(_validate_pd_datetime)]


# --- Channel models ---


class ChannelReader(BaseModel):
    model_config = MODEL_CONFIG
    source_channel_index: int = Field(
        description=(
            "Index of the channel in the raw data "
            "(e.g., when not all channels should be read). Either all channels or "
            "none must set it, and indices must be unique. Only used during "
            "conversion, removed from the converted image set."
        )
    )


class ChannelDisplay(BaseModel):
    model_config = MODEL_CONFIG
    color: str = Field(
        description=(
            "A string representing the color to use when displaying this channel "
            '(e.g., ``"red"``, ``"#FF0000"``, etc.). '
            "See :py:func:`matplotlib.colors.to_rgb`."
        )
    )


class ChannelIllumination(BaseModel):
    model_config = MODEL_CONFIG
    wavelength_nm: int | float | None = Field(
        None, description="Wavelength of the illumination in nanometers."
    )
    power_w: int | float | None = Field(
        None, description="Power of the illumination in Watts."
    )


class ChannelDetector(BaseModel):
    model_config = MODEL_CONFIG
    wavelength_nm: int | float | None = Field(
        None, description="Wavelength of the detector in nanometers."
    )
    gain_db: int | float | None = Field(
        None, description="Gain of the detector in decibels."
    )
    exposure_time_ms: int | float | None = Field(
        None, description="Exposure time of the detector in milliseconds."
    )
    response_curve: Literal["linear", "logarithmic"] | None = Field(
        None,
        description=(
            'Response curve of the detector, one of ``"linear"`` or ``"logarithmic"``.'
        ),
    )


class ChannelStatistics(BaseModel):
    model_config = MODEL_CONFIG
    min: int | float = Field(description="Minimum value in the channel data.")
    max: int | float = Field(description="Maximum value in the channel data.")
    mean: int | float = Field(description="Mean value of the channel data.")
    std: int | float = Field(description="Standard deviation of the channel data.")
    bg: int | float | None = Field(
        None, description="Estimated background value of the channel data."
    )
    percentile_0_1: int | float | None = Field(
        None,
        alias="percentile-0-1",
        description="``0.1`` percentile of the channel pixel values.",
    )
    percentile_1: int | float | None = Field(
        None,
        alias="percentile-1",
        description="``1`` percentile of the channel pixel values.",
    )
    percentile_99: int | float | None = Field(
        None,
        alias="percentile-99",
        description="``99`` percentile of the channel pixel values.",
    )
    percentile_99_9: int | float | None = Field(
        None,
        alias="percentile-99-9",
        description="``99.9`` percentile of the channel pixel values.",
    )


class Channel(BaseModel):
    model_config = MODEL_CONFIG
    name: str = Field(
        description=(
            "Human-readable name of the channel "
            '(e.g., ``"R[ed]"``, ``"G[reen]"``, ``"B[lue]"``, ``"Grayscale"``, '
            '``"NIR"``, etc.).'
        )
    )
    kind: Literal["brightfield", "darkfield", "phase-contrast", "fluorescence"] = Field(
        description="Semantic type of the channel."
    )
    inverted: bool | None = Field(
        None,
        description=(
            "Boolean indicating whether the channel is inverted, i.e., higher raw "
            "sensor values correspond to lower intensity. "
            "(This is for example the case for UVP images.) Defaults to ``False``."
        ),
    )
    reader: ChannelReader | None = Field(
        None,
        description="Reader-specific parameters to read this channel from the raw data.",
    )
    display: ChannelDisplay | None = Field(
        None, description="Display parameters for this channel."
    )
    illumination: ChannelIllumination | None = Field(
        None,
        description="Parameters describing the illumination used for this channel.",
    )
    detector: ChannelDetector | None = Field(
        None, description="Parameters describing the detector used for this channel."
    )
    statistics: ChannelStatistics | None = Field(
        None, description="Statistics describing the channel data distribution."
    )


# --- Image set meta ---


class ImageSetCulture(BaseModel):
    model_config = MODEL_CONFIG
    lab: str = Field(
        description=(
            "Name of the lab, possibly the institute it belongs to, as well as its "
            'country (e.g., ``"EPSAG, Georg-August-Universität Göttingen, Germany"``).'
        )
    )
    strain_number: str | None = Field(
        None, description='Number of the strain (e.g., ``"KR 1996/4"``).'
    )
    medium: str | None = Field(
        None, description='Medium the culture lives in (e.g., ``"+V Ag"``).'
    )
    origin_datetime: datetime.datetime | datetime.date | None = Field(
        None,
        description=(
            "Extraction date or timestamp, ``%Y-%m-%d`` at least (e.g., "
            "``1996-01-01``)."
        ),
    )
    origin_latitude: float | None = Field(
        None, description="Latitude of extraction locality (e.g., ``51.86``)."
    )
    origin_longitude: float | None = Field(
        None, description="Longitude of extraction locality (e.g., ``12.06``)."
    )


#: The optional image metadata columns (`OPTIONAL_COLS`), which an image set may
#: withhold; required columns cannot be dropped. Spelled out so that the schema and
#: its documentation list them.
RedactableColumn = Literal[
    "image-annotations",
    "image-bin-datetime-end",
    "image-bin-datetime-start",
    "image-bin-depth-max",
    "image-bin-depth-min",
    "image-bin-id",
    "image-bin-lat-max",
    "image-bin-lat-min",
    "image-bin-lon-max",
    "image-bin-lon-min",
    "image-bin-volume-liters",
    "image-individual-volume-liter",
    "image-realtime-fps",
    "image-source-area-um",
    "image-source-dataset-split",
    "image-x",
    "image-y",
]


class ImageSetMeta(BaseModel):
    model_config = MODEL_CONFIG
    image_set_name: str = Field(
        description="A unique name for the image set (e.g., *UVP5 Example Cruise 2021*).",
        json_schema_extra={"ifdo_compatible": True},
    )
    image_set_uuid: uuid.UUID = Field(
        description=(
            "A UUID for the entire image set (created automatically when using "
            "``ImageSet.create_at``, otherwise has to be added manually)."
        ),
        json_schema_extra={"ifdo_compatible": "iFDO requires a UUID4."},
    )
    image_set_handle: str = Field(
        description=(
            "A URL handle that uniquely identifies this image set. "
            "If the URL points to a shared collection, use a fragment identifier "
            "to disambiguate (e.g., https://ecotaxa.obs-vlfr.fr/prj/5693 or "
            "https://host.org/collection#partA)."
        ),
        json_schema_extra={"ifdo_compatible": "iFDO specifies a Handle URL."},
    )
    image_set_copyright: str = Field(
        description="Copyright sentence (e.g., *Example Institute, Jane Doe*).",
        json_schema_extra={"ifdo_compatible": "iFDO: ``image-copyright``."},
    )
    image_set_sensor: str = Field(
        description=(
            "Name of the specific device used to record the images "
            '(e.g., ``"CPICS-6MP"``, ``"UVP5-HD"``).'
        ),
        json_schema_extra={"ifdo_compatible": "iFDO: ``image-sensor.name``."},
    )
    image_set_spectral_resolution: Literal[
        "grayscale", "rgb", "multi-spectral", "hyper-spectral"
    ] = Field(
        description=(
            "``grayscale``: single channel imagery, "
            "``rgb``: three channel imagery, "
            "``multi-spectral``: 4–10 channel imagery, "
            "``hyper-spectral``: 10+ channel imagery."
        ),
        json_schema_extra={"ifdo_compatible": "iFDO: ``image-spectral-resolution``."},
    )
    image_set_sensor_family: str = Field(
        description=(
            "Name of the more general device type used to record the images "
            '(e.g., ``"CPICS"``, ``"UVP5"``). Free text in source data. '
            "On conversion to ``processed``, it is mapped automatically to a "
            "canonical :class:`~piflib.core.enums.SensorFamily` value "
            "(case-insensitive, surrounding whitespace ignored, known aliases "
            "resolved; unrecognized values become ``Other``)."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_num_items: int | None = Field(
        None,
        description=(
            "Number of images in this image set (for reporting purposes, "
            "automatically resolved (computed) in ``processed``)."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_redacted_fields: list[RedactableColumn] | None = Field(
        None,
        description=(
            "Optional image metadata columns that are dropped from the converted "
            "metadata, so they never appear in the published and training data "
            "(automatically resolved (removed) in ``processed``)."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_aquatic_system: Literal["marine", "limnic"] | None = Field(
        None,
        description=(
            "Aquatic system where the data comes from: "
            "``marine`` (saltwater, default) or ``limnic`` (freshwater)."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_region: str | None = Field(
        None,
        description=(
            "Region where the data comes from (as provided by the data owner, optional)."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_contact: str | None = Field(
        None,
        description="Contact person and information for this image set.",
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_download_date: datetime.date | None = Field(
        None,
        description="Date the raw data was downloaded from the source repository.",
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_channel: list[Channel] = Field(
        description=(
            "List of channels, one entry per output channel in the converted PIF data. "
            "See :ref:`image-set-channel` for more details."
        ),
        json_schema_extra={"no_inline": True, "ifdo_compatible": False},
    )
    image_set_culture: ImageSetCulture | None = Field(
        None,
        description=(
            "Only include if the images are of specimens from a culture. "
            "See :ref:`image-set-culture` for more details."
        ),
        json_schema_extra={"no_inline": True, "ifdo_compatible": False},
    )
    image_set_bin_strategy: str | None = Field(
        None,
        description=(
            "Human-readable description of the binning strategy, "
            "for example binning by a certain number of lat/lon degrees or "
            "a combination of spatial and temporal categorization."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )
    image_set_with_source_dataset_split: bool | None = Field(
        None,
        description=(
            "Boolean indicating whether the image set carries information on a data "
            "split (e.g., train/val/test). Automatically set to ``True`` if "
            "``image-source-dataset-split`` is present in the image-level metadata."
        ),
        json_schema_extra={"ifdo_compatible": False},
    )


_IMAGE_SET_DEFAULTS_FIELDS = (
    "image_set_handle",
    "image_set_copyright",
    "image_set_sensor",
    "image_set_sensor_family",
    "image_set_spectral_resolution",
    "image_set_aquatic_system",
    "image_set_redacted_fields",
    "image_set_region",
    "image_set_contact",
    "image_set_download_date",
    "image_set_channel",
)


def _image_set_default_field(name: str) -> Any:
    annotation = ImageSetMeta.model_fields[name].annotation
    key = name.replace("_", "-")
    description = (
        f"Repository-wide default for ``meta.{key}``, applied to each image set "
        "that does not set its own value."
    )
    return (Optional[annotation], Field(None, description=description))  # noqa: UP045 (annotation is a runtime value)


class ImageSetDefaults(
    create_model(
        "_ImageSetDefaultsBase",
        __config__=MODEL_CONFIG,
        **{name: _image_set_default_field(name) for name in _IMAGE_SET_DEFAULTS_FIELDS},
    )
):
    pass


class ImageDefaults(BaseModel):
    model_config = MODEL_CONFIG

    @model_validator(mode="before")
    @classmethod
    def reject_image_altitude_meters(cls, data: Any) -> Any:
        return _reject_image_altitude_meters(data)

    image_region: str | None = Field(
        None, description="Default region for all images in the set."
    )
    image_datetime: _PdDatetime | None = Field(
        None,
        description=(
            "Default datetime for all images in the set, anything parseable by "
            ":py:func:`pandas.to_datetime`; has to be in UTC."
        ),
    )
    image_latitude: float | None = Field(
        None,
        description="Default latitude in decimal degrees for all images in the set "
        "(``nan`` if unknown).",
    )
    image_longitude: float | None = Field(
        None,
        description="Default longitude in decimal degrees for all images in the set "
        "(``nan`` if unknown).",
    )
    image_depth_meters: int | float | None = Field(
        None,
        description="Default depth below the water surface in meters, positive "
        "downwards, for all images in the set (``nan`` if unknown).",
    )
    image_pixel_size_um: int | float | None = Field(
        None,
        description="Default pixel side length in micrometers for all images in the "
        "set (``nan`` if unknown).",
    )
    image_annotations: str | list[str] | None = Field(
        None,
        description=(
            "Default label (or non-empty list of labels) applied to every image as "
            "a whole-image annotation. One main use case is cultures, where all "
            "images show the same species. Mask and polygon annotations cannot be "
            "defaulted."
        ),
    )


def _image_metadata_field(
    description: str,
    default: Any = ...,
    *,
    pipeline_required: bool,
    metadata_origin: Literal["reader", "calculated", "conversion"] = "reader",
    ifdo_compatible: bool | str = False,
) -> Any:
    """Create an image metadata field with documentation metadata.

    Args:
        description: Human-readable field description used in generated docs.
        default: Pydantic field default; ``...`` makes the field required, while
            ``None`` makes it optional.
        pipeline_required: Whether each bundle's metadata must contain the field
            after reader-side derivation. This is independent of ``default`` and
            excludes fields automatically added only during conversion.
        metadata_origin: How the value enters the metadata: ``reader`` means read
            from source data, ``calculated`` means derived during bundle metadata
            preparation, and ``conversion`` means added during image-set conversion.
        ifdo_compatible: iFDO status: ``True`` means compatible, ``False`` means
            PIF-specific, and a string supplies a compatibility qualification.
            Defaults to ``False``.

    Returns:
        A Pydantic ``FieldInfo`` carrying the description and custom metadata.
    """
    extra: dict[str, Any] = {
        "ifdo_compatible": ifdo_compatible,
        "pipeline_required": pipeline_required,
        "metadata_origin": metadata_origin,
    }
    return Field(default, description=description, json_schema_extra=extra)


class ImageMetadata(BaseModel):
    """One image's metadata fields in the fixed PIF Parquet schema."""

    model_config = MODEL_CONFIG

    image_name: str = _image_metadata_field(
        "A unique name for the image (e.g., ``image <datetime> <location>_1.png``), "
        "taken from the ``raw`` folder.",
        pipeline_required=True,
        ifdo_compatible="iFDO uses filenames as item keys.",
    )
    image_uuid: str = _image_metadata_field(
        "UUID of the image (automatically added in "
        ":py:attr:`piflib.core.ImageBundle.metadata`).",
        pipeline_required=True,
        metadata_origin="calculated",
        ifdo_compatible=True,
    )
    image_region: str = _image_metadata_field(
        "Region where the data comes from (e.g. *NECS* (Longhurst) or *404* (Abell)); "
        "can be calculated from latitude and longitude and is automatically resolved "
        "(computed) in ``processed``.",
        pipeline_required=True,
        metadata_origin="calculated",
        ifdo_compatible=False,
    )
    image_datetime: datetime.datetime = _image_metadata_field(
        "Full UTC datetime of image acquisition (or start time of a video) as in "
        "ISO8601. The default format is ``YYYY-MM-DD hh:mm:ss.sss`` with a space "
        "between date and time, as in ISO 8601:2004.",
        pipeline_required=True,
        ifdo_compatible=True,
    )
    image_solartime: datetime.time = _image_metadata_field(
        "Local solar time of image acquisition with ``[ms]`` precision (Parquet "
        "has no seconds-resolution time type), automatically resolved (computed) "
        "based on ``image-longitude`` and ``image-datetime``.",
        pipeline_required=True,
        metadata_origin="calculated",
        ifdo_compatible=False,
    )
    image_latitude: float = _image_metadata_field(
        "Y-coordinate of the camera center in decimal degrees, from -90 to 90.",
        pipeline_required=True,
        ifdo_compatible=True,
    )
    image_longitude: float = _image_metadata_field(
        "X-coordinate of the camera center in decimal degrees, from -180 to 180.",
        pipeline_required=True,
        ifdo_compatible=True,
    )
    image_depth_meters: float = _image_metadata_field(
        "Depth of the camera center below the water surface in meters, positive "
        "downwards (``0`` at the surface, ``10`` for 10 m below it). Relative to the "
        "water surface rather than sea level, so it also suits lakes above sea level.",
        pipeline_required=True,
        ifdo_compatible=(
            "iFDO uses ``image-altitude-meters`` (negative below sea level); for "
            "marine data at sea level, depth = -altitude."
        ),
    )
    image_pixel_size_um: float = _image_metadata_field(
        "Average side-length of one pixel (assuming squares) of an image in "
        "micro-meters.",
        pipeline_required=True,
        ifdo_compatible="iFDO uses a categorical unit, not a numeric size.",
    )
    image_realtime_fps: float | None = _image_metadata_field(
        "Frames per second of the imaging system at acquisition time "
        "(e.g., from CPICS syslog).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_x: int | None = _image_metadata_field(
        "X-coordinate of ROI top-left corner in pixels (for cropped/ROI images).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_y: int | None = _image_metadata_field(
        "Y-coordinate of ROI top-left corner in pixels (for cropped/ROI images).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_lmdb_key: int | None = _image_metadata_field(
        "Key in the LMDB file (automatically added during conversion).",
        None,
        pipeline_required=False,
        metadata_origin="conversion",
        ifdo_compatible=False,
    )
    image_height: int | None = _image_metadata_field(
        "Image height in number of pixels (automatically added during conversion).",
        None,
        pipeline_required=False,
        metadata_origin="conversion",
        ifdo_compatible=False,
    )
    image_width: int | None = _image_metadata_field(
        "Image width in number of pixels (automatically added during conversion).",
        None,
        pipeline_required=False,
        metadata_origin="conversion",
        ifdo_compatible=False,
    )
    image_hash_sha256: str | None = _image_metadata_field(
        "SHA-256 hash (hex) of the image as stored in the LMDB: the blosc2 frame, "
        "whose header also carries the image's metadata, including its UUID "
        "(automatically added during conversion).",
        None,
        pipeline_required=False,
        metadata_origin="conversion",
        ifdo_compatible="iFDO hashes the image file; PIF hashes the stored blosc2 "
        "frame, which plays that role.",
    )
    image_source_dataset_split: Literal["train", "validation", "test"] | None = (
        _image_metadata_field(
            "Which data split the image was assigned to in its origin dataset.",
            None,
            pipeline_required=False,
            ifdo_compatible=False,
        )
    )
    image_source_area_um: float | None = _image_metadata_field(
        "Area of the object in square micrometers, as reported by instruments / "
        "preprocessing.",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_id: str | None = _image_metadata_field(
        "Identifier of the bin for this image.",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_volume_liters: float | None = _image_metadata_field(
        "Total volume (L) for the bin.",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_lat_min: float | None = _image_metadata_field(
        "Southern latitude boundary (degrees, WGS84).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_lat_max: float | None = _image_metadata_field(
        "Northern latitude boundary (degrees, WGS84).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_lon_min: float | None = _image_metadata_field(
        "Western longitude boundary (degrees, WGS84).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_lon_max: float | None = _image_metadata_field(
        "Eastern longitude boundary (degrees, WGS84).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_depth_min: float | None = _image_metadata_field(
        "Shallower depth boundary (m below the water surface, positive downwards).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_depth_max: float | None = _image_metadata_field(
        "Deeper depth boundary (m below the water surface, positive downwards).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_datetime_start: datetime.datetime | None = _image_metadata_field(
        "Inclusive start datetime (ISO8601 UTC).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_bin_datetime_end: datetime.datetime | None = _image_metadata_field(
        "Inclusive end datetime (ISO8601 UTC).",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )
    image_individual_volume_liter: float | None = _image_metadata_field(
        "Per-image volume (L) for flow-through.",
        None,
        pipeline_required=False,
        ifdo_compatible=False,
    )


# --- IFCB ---


IFCB_DEFAULT_MAX_TIME_GAP_SECONDS = 10


class IfcbTimeseriesCsv(BaseModel):
    model_config = MODEL_CONFIG
    file: str = Field(
        description="Path to the timeseries CSV relative to ``data_path``."
    )
    time_col: str = Field(description="Name of the UTC timestamp column in the CSV.")
    max_time_gap_seconds: int | float = Field(
        IFCB_DEFAULT_MAX_TIME_GAP_SECONDS,
        ge=0,
        description=(
            "Maximum allowed gap in seconds between a bundle timestamp and its nearest "
            "CSV row. Bundles with no match within this tolerance fall back to "
            f"defaults. Defaults to ``{IFCB_DEFAULT_MAX_TIME_GAP_SECONDS}``."
        ),
    )


class IfcbMappingFieldEntry(BaseModel):
    model_config = MODEL_CONFIG
    source_type: Literal["hdr", "csv", "sb", "timeseries-csv"] = Field(
        description="Where the respective metadata field should be read from."
    )
    source_name: str = Field(description="Input field name from source metadata.")
    source_factor: int | float | None = Field(
        None,
        description=(
            "Optional factor for, e.g., sign (altitude to depth), "
            "unit (feet to meters) or scale (km to meters) conversion."
        ),
    )
    source_longitude_wrap: bool | None = Field(
        None,
        description=(
            "If true, normalises longitude from [0, 360] to [-180, 180] "
            "by applying ``(value + 180) % 360 - 180``."
        ),
    )


class IfcbMappingFields(BaseModel):
    model_config = MODEL_CONFIG

    @model_validator(mode="before")
    @classmethod
    def reject_image_altitude_meters(cls, data: Any) -> Any:
        return _reject_image_altitude_meters(data)

    image_latitude: IfcbMappingFieldEntry | None = Field(
        None, description="Source mapping for the ``image-latitude`` field."
    )
    image_longitude: IfcbMappingFieldEntry | None = Field(
        None, description="Source mapping for the ``image-longitude`` field."
    )
    image_depth_meters: IfcbMappingFieldEntry | None = Field(
        None, description="Source mapping for the ``image-depth-meters`` field."
    )
    image_datetime: IfcbMappingFieldEntry | None = Field(
        None,
        description=(
            "Source mapping for the ``image-datetime`` field. If unset, "
            "``image-datetime`` still defaults to the bin's own timestamp."
        ),
    )


class IfcbMapping(BaseModel):
    model_config = MODEL_CONFIG
    csv_file: str | None = Field(
        None,
        description="Path, relative to ``data_path``, to an optional CSV file that "
        "contains per-bin metadata.",
    )
    bin_col: str | None = Field(
        None,
        description=(
            "Column of ``csv-file`` holding the bin ID, used to match image bins to "
            "CSV rows. Required when ``csv-file`` is set."
        ),
    )
    skip: str | Literal[False] | None = Field(
        None,
        description=(
            "Name of the column in ``csv-file`` that flags bins to skip (truthy "
            "values: ``1``, ``true``, ``yes``, ``y``, ``t``). Defaults to ``skip``; "
            "set to ``false`` to disable skipping. Ignored without ``csv-file``."
        ),
    )
    seabass_metadata: str | None = Field(
        None,
        description=(
            "Path, relative to ``data_path``, to a zip file containing the "
            "individual SeaBASS ``.sb`` files, matched to bins by file name."
        ),
    )
    timeseries_csv: IfcbTimeseriesCsv | None = Field(
        None,
        description=(
            "Configuration for nearest-timestamp CSV lookup. Required when any field "
            "uses ``source-type = 'timeseries-csv'``."
        ),
    )
    fields: IfcbMappingFields | None = Field(
        None, description="Allows to define mapping for individual metadata fields."
    )

    @field_validator("fields", mode="before")
    @classmethod
    def fields_not_empty(cls, v: Any) -> Any:
        if isinstance(v, dict) and len(v) == 0:
            raise ValueError("'fields' must not be empty")
        return v

    @model_validator(mode="after")
    def check_source_type_dependencies(self) -> "IfcbMapping":
        if self.csv_file is not None and self.bin_col is None:
            raise ValueError("'bin-col' is required when 'csv-file' is set")
        if self.fields is not None:
            field_entries = [
                self.fields.image_latitude,
                self.fields.image_longitude,
                self.fields.image_depth_meters,
                self.fields.image_datetime,
            ]
            for entry in filter(None, field_entries):
                if entry.source_type == "csv" and self.csv_file is None:
                    raise ValueError(
                        "'csv-file' is required when a field uses source-type 'csv'"
                    )
                if entry.source_type == "sb" and self.seabass_metadata is None:
                    raise ValueError(
                        "'seabass-metadata' is required when a field uses source-type 'sb'"
                    )
                if (
                    entry.source_type == "timeseries-csv"
                    and self.timeseries_csv is None
                ):
                    raise ValueError(
                        "'timeseries-csv' config is required when a field uses "
                        "source-type 'timeseries-csv'"
                    )
        return self


class Ifcb(BaseModel):
    model_config = MODEL_CONFIG
    nested_bins: bool | None = Field(
        None,
        description=(
            "If true, bins are inside ``*.zip`` archives directly under "
            "``data_path`` and each archive becomes a work unit. Defaults to false."
        ),
    )
    workunit_depth: int | None = Field(
        None,
        ge=1,
        description=(
            "Split each zip archive into work units at this folder depth "
            "(1 = top-level folders, 2 = second-level folders, …). "
            "Only used when nested-bins is true."
        ),
    )
    mapping: IfcbMapping | None = Field(
        None,
        description="Allows to define sources and mappings for ``image``-level metadata.",
    )

    @model_validator(mode="after")
    def check_workunit_depth_requires_nested_bins(self) -> "Ifcb":
        if self.workunit_depth is not None and not self.nested_bins:
            raise ValueError("ifcb.workunit-depth requires nested-bins to be true.")
        return self


# --- Generic ---


class GenericPreprocessing(BaseModel):
    model_config = MODEL_CONFIG
    func: str = Field(
        description=(
            "Name of the preprocessing function to run as a one-time step before "
            "workunit discovery: one in ``piflib.readers.common.preprocessing``, one "
            "an installed package registers in the ``piflib.preprocessing`` entry "
            "point group, or one added with ``register_preprocessing``."
        )
    )
    in_files: dict[str, str] = Field(
        description=(
            "Mapping of logical names to input file paths (relative to the image set's "
            "``data_path``), resolved to absolute paths and passed to ``func``."
        )
    )
    args: dict[str, Any] | None = Field(
        None,
        description=(
            "Extra keyword-style parameters passed to ``func``. Also included when "
            "computing the preprocessing cache hash, so changed args trigger a re-run."
        ),
    )


class GenericWorkunits(BaseModel):
    model_config = MODEL_CONFIG
    glob: str = Field(
        description=(
            "Glob pattern used to discover workunit paths (archives or directories), "
            "either under the data path (``filesystem`` format) or inside the "
            "configured zip archive (``archive`` format)."
        ),
    )
    recursive: bool | None = Field(
        None,
        description="If true, workunit discovery also matches nested paths (``**/``).",
    )


class GenericBundleImages(BaseModel):
    model_config = MODEL_CONFIG
    extension: str = Field(
        description=(
            "File extension (e.g., ``.tiff``, ``.png``) of the images in the bundle, "
            "used to load images and, unless ``glob`` is set, to discover them when "
            "generating metadata from them."
        )
    )
    use_tifffile: bool | None = Field(
        None,
        description=(
            "If true, images are loaded with ``tifffile.imread`` (channel-first "
            "layout, for multichannel TIFFs) instead of the default PIL-based loader."
        ),
    )
    glob: str | None = Field(
        None,
        description=(
            "Glob pattern, relative to the bundle root, selecting the image files "
            "when metadata is generated from them. Defaults to every file with "
            "``extension``, at any depth."
        ),
    )
    recursive: bool | None = Field(None, description="Prepend ``**/`` to ``glob``.")


class GenericBundleMasks(BaseModel):
    """Per-object segmentation masks paired with the images of a bundle.

    Configuring this table at all is what makes the reader expose masks; there is no
    separate on/off switch. The mask file for each image is named in the
    ``_image-mask-source`` metadata column, written by the preprocessing step that
    paired the two by filename.
    """

    model_config = MODEL_CONFIG
    # Mirrors the keys of `piflib.core.masks.NORMALIZERS`.
    norm_type: Literal["instance-labels", "one-plane-per-object"] = Field(
        description=(
            "Layout of the raw mask as the instrument stores it, naming the "
            "reduction that turns it into the PIF format (packed uint16 object "
            "ids). One of the keys of "
            ":py:data:`piflib.core.masks.NORMALIZERS`."
        )
    )
    extension: str | None = Field(
        None,
        description="Defaults to the ``extension`` of ``[generic.bundle.images]``.",
    )
    use_tifffile: bool | None = Field(
        None,
        description="Defaults to the ``use-tifffile`` of ``[generic.bundle.images]``.",
    )
    class_ids: dict[str, int] | None = Field(
        None,
        description=(
            'Only for ``norm-type = "instance-labels"``: the raw mask id that names '
            "an object's class, keyed by the label to give it. An id matching no "
            "entry is stored unlabelled."
        ),
    )

    @model_validator(mode="after")
    def check_class_ids(self) -> "GenericBundleMasks":
        if self.class_ids is None:
            return self
        if self.norm_type != "instance-labels":
            raise ValueError(
                "'class-ids' is only meaningful for norm-type 'instance-labels', "
                f"not {self.norm_type!r}"
            )
        return self


class GenericBundleMetaReaderText(BaseModel):
    model_config = MODEL_CONFIG
    delimiter: str = Field(
        description="Field delimiter, passed through as the ``delimiter`` keyword "
        "argument to :py:func:`pandas.read_csv`."
    )
    encoding: str | None = Field(
        None,
        description="File encoding, passed through as the ``encoding`` keyword "
        "argument to :py:func:`pandas.read_csv`.",
    )


class GenericBundleMetaReader(BaseModel):
    model_config = MODEL_CONFIG
    text: GenericBundleMetaReaderText | None = Field(
        None,
        description="Reader parameters used when the bundle metadata format is "
        "``text``.",
    )
    csv: dict[str, Any] | None = Field(
        None,
        description=(
            "Freeform keyword arguments passed directly to :py:func:`pandas.read_csv` "
            "when the bundle metadata format is ``csv``."
        ),
    )
    tsv: dict[str, Any] | None = Field(
        None,
        description=(
            "Freeform keyword arguments passed directly to the EcoTaxa TSV reader "
            "when the bundle metadata format is ``tsv``."
        ),
    )
    json_: dict[str, Any] | None = Field(
        None,
        alias="json",
        description="Freeform keyword arguments passed directly to "
        ":py:func:`pandas.read_json` when the bundle metadata format is ``json``.",
    )
    parquet: dict[str, Any] | None = Field(
        None,
        description="Freeform keyword arguments passed directly to "
        ":py:func:`pandas.read_parquet` when the bundle metadata format is "
        "``parquet``.",
    )
    excel: dict[str, Any] | None = Field(
        None,
        description="Freeform keyword arguments passed directly to "
        ":py:func:`pandas.read_excel` when the bundle metadata format is ``excel``.",
    )
    feather: dict[str, Any] | None = Field(
        None,
        description="Freeform keyword arguments passed directly to "
        ":py:func:`pandas.read_feather` when the bundle metadata format is "
        "``feather``.",
    )
    fwf: dict[str, Any] | None = Field(
        None,
        description="Freeform keyword arguments passed directly to "
        ":py:func:`pandas.read_fwf` when the bundle metadata format is ``fwf``.",
    )
    hdf5: dict[str, Any] | None = Field(
        None,
        description="Freeform keyword arguments passed directly to "
        ":py:func:`pandas.read_hdf` when the bundle metadata format is ``hdf5``.",
    )


class _TabularFileLocation(BaseModel):
    """Where a tabular metadata file lives and how to read it, for the primary bundle
    metadata and its annotation table alike."""

    model_config = MODEL_CONFIG
    glob: str | None = Field(
        None,
        description=(
            "Glob pattern locating the tabular metadata file; must match exactly one "
            "file after ``glob-exclude``. Ignored if ``metadata-file`` is set or "
            '``metadata-location`` is ``"preprocessed"``. If neither ``glob`` nor '
            "``metadata-file`` is set, metadata is generated from image filenames."
        ),
    )
    glob_exclude: list[str] | None = Field(
        None,
        description=(
            "``fnmatch`` patterns; files matched by ``glob`` whose name matches any "
            "of these are excluded when resolving the single metadata file."
        ),
    )
    # Mirrors the keys of `piflib.readers.generic.FORMAT_READERS`.
    format: (
        Literal[
            "csv", "json", "parquet", "excel", "feather", "fwf", "hdf5", "text", "tsv"
        ]
        | None
    ) = Field(
        None,
        description=(
            "Metadata file format (e.g., ``csv``, ``json``, ``text``, ``tsv``), used "
            "to pick the reader function. Defaults to the metadata file's suffix if "
            "unset."
        ),
    )
    recursive: bool | None = Field(
        None,
        description="If true, searches recursively (``**/``) for the metadata "
        "file/glob pattern.",
    )
    metadata_file: str | None = Field(
        None,
        description="Explicit relative path to the metadata file, bypassing "
        "``glob`` discovery.",
    )
    metadata_location: Literal["contained", "root", "preprocessed"] | None = Field(
        None,
        description=(
            "Where to look for ``metadata-file``/``glob``: ``contained`` (inside "
            "the bundle, default), ``root`` (at the image-set data root), or "
            "``preprocessed`` (in the output directory written by a preprocessing "
            "function; requires ``metadata-file``)."
        ),
    )
    reader: GenericBundleMetaReader | None = Field(
        None,
        description="Format-specific reader keyword arguments, keyed by format type.",
    )

    @model_validator(mode="after")
    def check_preprocessed_needs_metadata_file(self) -> Self:
        if self.metadata_location == "preprocessed" and self.metadata_file is None:
            raise ValueError(
                "'metadata-file' is required when 'metadata-location' is 'preprocessed'"
            )
        return self


class GenericBundleMetaAnnotations(_TabularFileLocation):
    """Where a tabular annotation file lives, how to read it and how to join it."""

    join_column: str
    annotation_join_column: str | None = None
    label_column: str

    @model_validator(mode="after")
    def check_file_or_glob_configured(self) -> Self:
        # unlike the primary metadata, annotations are never derived from filenames
        if not self.glob and not self.metadata_file:
            raise ValueError("'glob' or 'metadata-file' is required")
        return self


class ImageNameMapping(BaseModel):
    model_config = MODEL_CONFIG
    name: str = Field(
        description="Raw metadata column holding the base name used to build "
        "``image-name``."
    )
    idx: str = Field(
        description=(
            "Either the literal ``'index'`` (use the DataFrame's row index) or the "
            "name of another raw column, appended (joined with ``'_'``) after "
            "``name`` to form the final ``image-name``."
        )
    )


class ImageDatetimeMapping(BaseModel):
    model_config = MODEL_CONFIG
    name: str = Field(
        description="Raw metadata column containing the datetime string to convert "
        "into ``image-datetime``."
    )
    format: str = Field(
        description=(
            "``strftime``-style format string used to parse the ``name`` column via "
            ":py:func:`pandas.to_datetime`."
        )
    )


class ImageDepthMapping(BaseModel):
    model_config = MODEL_CONFIG
    name: str = Field(
        description="Raw metadata column containing the depth value to convert "
        "into ``image-depth-meters``."
    )
    factor: int | float = Field(
        1,
        description=(
            "Numeric multiplier applied to the ``name`` column's values (e.g., for "
            "unit or sign conversion) to compute ``image-depth-meters``. "
            "Defaults to ``1``."
        ),
    )


class GenericBundleMetaFields(BaseModel):
    model_config = MODEL_CONFIG

    @model_validator(mode="before")
    @classmethod
    def reject_image_altitude_meters(cls, data: Any) -> Any:
        # A config whose defaults were already renamed but whose `select` still
        # names the old column would quietly fall back to the default depth,
        # because preprocessing now writes `image-depth-meters`.
        return _reject_image_altitude_meters(
            data,
            list_keys=(
                "select",
                "select-from-bundle-defaults",
                "select_from_bundle_defaults",
            ),
        )

    select: list[str] | None = Field(
        None,
        description=(
            "Raw metadata column names to keep as-is. If unset, defaults to the "
            "union of the required and optional PIF metadata columns."
        ),
    )
    select_from_bundle_defaults: list[str] | None = Field(
        None,
        description=(
            "Keys from the bundle-level defaults (produced by a preprocessing step) "
            "to apply as fallback values for missing/NaN metadata. If unset, defaults "
            "to the union of the required and optional PIF metadata columns."
        ),
    )
    image_name: ImageNameMapping | str | None = Field(
        None,
        description=(
            "Either a raw column name to copy directly into ``image-name``, or an "
            ":class:`ImageNameMapping` describing how to build it from a base name "
            "and an index/column."
        ),
    )
    image_datetime: ImageDatetimeMapping | str | None = Field(
        None,
        description=(
            "Either a raw column name for ``image-datetime``, or an "
            ":class:`ImageDatetimeMapping` describing how to parse it."
        ),
    )
    image_depth_meters: ImageDepthMapping | str | None = Field(
        None,
        description=(
            "Either a raw column name for ``image-depth-meters``, or an "
            ":class:`ImageDepthMapping` describing how to scale it."
        ),
    )
    image_source: str | None = Field(
        None,
        description=(
            "Raw column mapped to ``image-source``, the filename of the underlying "
            "(mosaic) image file to load, used instead of ``image-name`` when present."
        ),
    )
    image_crop_x: str | None = Field(
        None,
        description=(
            "Raw column mapped to the x-coordinate of the crop bounding box applied "
            "to the loaded image. Must be set together with ``image-crop-y``, "
            "``image-crop-width``, and ``image-crop-height``, or not at all."
        ),
    )
    image_crop_y: str | None = Field(
        None,
        description=(
            "Raw column mapped to the y-coordinate of the crop bounding box applied "
            "to the loaded image. Must be set together with ``image-crop-x``, "
            "``image-crop-width``, and ``image-crop-height``, or not at all."
        ),
    )
    image_crop_width: str | None = Field(
        None,
        description=(
            "Raw column mapped to the width of the crop bounding box applied to the "
            "loaded image. Must be set together with ``image-crop-x``, "
            "``image-crop-y``, and ``image-crop-height``, or not at all."
        ),
    )
    image_crop_height: str | None = Field(
        None,
        description=(
            "Raw column mapped to the height of the crop bounding box applied to the "
            "loaded image. Must be set together with ``image-crop-x``, "
            "``image-crop-y``, and ``image-crop-width``, or not at all."
        ),
    )
    image_uuid: str | None = Field(
        None,
        description=(
            "Raw column mapped to ``image-uuid``. Note that this is currently "
            "overwritten afterwards by the automatic UUID computed from "
            "``image-set-uuid`` and ``image-name``."
        ),
    )
    image_region: str | None = Field(
        None,
        description=(
            "Raw column mapped to ``image-region``. Setting this lets the raw data "
            "override/skip the automatic lookup from latitude/longitude."
        ),
    )
    image_solartime: str | None = Field(
        None,
        description=(
            "Raw column mapped to ``image-solartime``. Note that this is currently "
            "overwritten afterwards by the automatic solar time computation."
        ),
    )
    image_latitude: str | None = Field(
        None, description="Raw column mapped directly to ``image-latitude``."
    )
    image_longitude: str | None = Field(
        None, description="Raw column mapped directly to ``image-longitude``."
    )
    image_pixel_size_um: str | None = Field(
        None, description="Raw column mapped directly to ``image-pixel-size-um``."
    )
    image_annotations: str | None = Field(
        None,
        description=(
            "Raw column mapped to ``image-annotations`` (the label of each image)."
        ),
    )

    @model_validator(mode="after")
    def check_crop_fields_all_or_none(self) -> "GenericBundleMetaFields":
        crop = [
            self.image_crop_x,
            self.image_crop_y,
            self.image_crop_width,
            self.image_crop_height,
        ]
        n_set = sum(f is not None for f in crop)
        if 0 < n_set < 4:
            raise ValueError(
                "All four image-crop-* fields (image-crop-x, image-crop-y, "
                "image-crop-width, image-crop-height) must be set together or not at all"
            )
        return self


class GenericBundleMeta(_TabularFileLocation):
    timezone: str | None = Field(
        None,
        description=(
            "IANA timezone name used to localize a naive ``image-datetime`` column "
            "to UTC. Required when the parsed datetime has no timezone info. "
            "A GPS clock is taken as ``UTC``: it is ahead of UTC by the leap "
            "seconds since 1980 (18 s since 2017), which is accepted."
        ),
    )
    metadata_from_filename: str | None = Field(
        None,
        description=(
            "Regex with named capture groups, applied to discovered image "
            "filenames when generating metadata from filenames. Recognised groups "
            "are ``year``, ``month``, ``day``, ``hour``, ``minute``, ``second``, "
            "``microsecond``, ``nanosecond`` (building ``image-datetime``), "
            "``timestamp`` (see ``timestamp-unit``) and ``image_classification`` "
            "(a whole-image label)."
        ),
    )
    metadata_from_image_tags: bool | None = Field(
        None,
        description=(
            "Read ``image-datetime``, ``image-latitude`` and ``image-longitude`` "
            "from the EXIF tags of each image, including the sub-second and time "
            "offset tags of the datetime."
        ),
    )
    parent_as_label: bool | None = Field(
        None,
        description=(
            "If true, uses each image's parent directory name as its "
            "``image-annotations`` label when generating metadata from filenames."
        ),
    )
    timestamp_unit: str | None = Field(
        None,
        description=(
            "Pandas time unit (e.g., ``'s'``, ``'ms'``) used to convert a captured "
            "``timestamp`` regex group into ``image-datetime``."
        ),
    )
    datetime_allow_date_only: bool | None = Field(
        None,
        description=(
            "If true, relaxes the required datetime capture groups for "
            "``metadata-from-filename`` to just ``year``/``month``/``day``, "
            "instead of also requiring ``hour``/``minute``."
        ),
    )
    fields: GenericBundleMetaFields | None = Field(
        None,
        description="Field-mapping configuration describing how raw metadata "
        "columns map to PIF metadata fields.",
    )
    lookup_key_from_image_name: str | None = Field(
        None,
        description=(
            "Regex with exactly one capture group, applied to ``image-name`` "
            "of the filename-derived metadata, to extract a key used to join "
            "against the tabular metadata source on 'lookup-column'. If unset, "
            "rows are instead joined directly on a shared 'lookup-column' column."
        ),
    )
    lookup_column: str | None = Field(
        None,
        description=(
            "Name of the column in the tabular metadata source that is matched "
            "against. ``image-name`` is used by default."
        ),
    )
    annotations: GenericBundleMetaAnnotations | None = None


class GenericBundle(BaseModel):
    model_config = MODEL_CONFIG
    glob: str | None = Field(
        None,
        description=(
            "Glob pattern used within a workunit to discover bundle paths (archives "
            "or directories). If unset, the whole workunit is treated as a single "
            "bundle."
        ),
    )
    file: str | None = Field(
        None,
        description="Path (relative to ``data_path``) to the single bundle "
        "file/directory used when ``generic.format`` is ``single``.",
    )
    recursive: bool | None = Field(
        None,
        description="If true, bundle discovery within the workunit searches "
        "recursively.",
    )
    extract_recursive: bool | None = Field(
        None,
        description="If true, nested archives are extracted recursively when "
        "materializing a bundle to a temp directory.",
    )
    format: Literal["zip", "tar", "cyz", "directory"] | None = Field(
        None,
        description=(
            "Bundle container format (``zip``, ``tar``, ``cyz`` or ``directory``). "
            "Auto-detected from the path suffix if unset."
        ),
    )
    bundle_name_depth: int | None = Field(
        None,
        description=(
            "Number of trailing path components (relative to the workunit path) to "
            "include when deriving a unique bundle name, to disambiguate bundles "
            "that share a filename but live in different parent directories."
        ),
    )
    split_from_preprocessed: bool | None = Field(
        None,
        description=(
            "If true, bundles are the sub-directories of the preprocessing output "
            "that contain ``meta.metadata-file`` (default ``metadata.csv``), "
            "instead of being discovered via ``glob``. Only for tar and zip "
            "workunits."
        ),
    )
    meta: GenericBundleMeta | None = Field(
        None, description="Metadata-source configuration for the bundle."
    )
    images: GenericBundleImages = Field(
        description="Image-loading configuration for the bundle, in particular the "
        "image extension."
    )
    masks: GenericBundleMasks | None = Field(
        None,
        description="Segmentation-mask configuration for the bundle. Setting this "
        "table is what enables mask loading.",
    )


class Generic(BaseModel):
    model_config = MODEL_CONFIG
    format: Literal["archive", "filesystem", "single"] | None = Field(
        None,
        description=(
            "Top-level layout of the image set: ``archive`` (single zip containing "
            "multiple workunits), ``filesystem`` (multiple archives/directories on "
            "disk), or ``single`` (one workunit/one bundle)."
        ),
    )
    archive_file: str | None = Field(
        None,
        description="Path (relative to ``data_path``) to the single zip archive to "
        "open when ``format`` is ``archive``.",
    )
    workunits: GenericWorkunits | None = Field(
        None,
        description="Workunit discovery configuration. Required for ``archive`` "
        "and ``filesystem`` formats.",
    )
    bundle: GenericBundle | None = Field(
        None,
        description="Bundle configuration. Required for ``single`` format and "
        "used as the per-bundle config in all formats.",
    )
    preprocessing: GenericPreprocessing | None = Field(
        None,
        description="Optional one-time preprocessing step run before workunit "
        "discovery.",
    )

    @model_validator(mode="after")
    def check_format_dependencies(self) -> "Generic":
        if self.format == "archive":
            if self.archive_file is None:
                raise ValueError("'archive-file' is required when format is 'archive'")
            if self.workunits is None:
                raise ValueError("'workunits' is required when format is 'archive'")
        elif self.format == "filesystem":
            if self.workunits is None:
                raise ValueError("'workunits' is required when format is 'filesystem'")
        elif self.format == "single":
            if self.bundle is None:
                raise ValueError("'bundle' is required when format is 'single'")
            if self.bundle.file is None:
                raise ValueError("'bundle.file' is required when format is 'single'")
        return self


# --- CPICS ---


class CpicsImageSetMetadata(BaseModel):
    model_config = MODEL_CONFIG
    csv_file: str | None = Field(
        None,
        description=(
            "Filename (relative to ``data_path``) of an image-set-level CSV file "
            "providing extra per-image metadata (e.g., latitude/longitude, "
            "temperature, salinity). If unset, no image-set CSV metadata is loaded."
        ),
    )
    csv_fields: list[str] | None = Field(
        None,
        description="Column names to extract from ``csv-file``, in addition to "
        "the always-included ``filename`` join column. Has to be set together "
        "with ``csv-file``.",
    )
    timezone: str | None = Field(
        None,
        description="IANA timezone name used for localizing naive roicoords/syslog "
        "datetimes. No default is applied: conversion fails if the data has no "
        "timezone and this is unset.",
    )
    annotation_file: str | None = Field(
        None,
        description=(
            "Filename (relative to ``data_path``) of an image-set-level table "
            "mapping each image to its class label. If unset, no annotations are "
            "loaded. Has to be set together with ``annotation-image-column`` and "
            "``annotation-label-column``."
        ),
    )
    annotation_image_column: str | None = Field(
        None,
        description="Column of ``annotation-file`` holding the image filename "
        "used to join the labels onto the images.",
    )
    annotation_label_column: str | None = Field(
        None,
        description="Column of ``annotation-file`` holding the class label.",
    )

    @model_validator(mode="after")
    def check_csv_fields(self) -> "CpicsImageSetMetadata":
        if (self.csv_file is None and self.csv_fields is not None) or (
            self.csv_file is not None and self.csv_fields is None
        ):
            raise ValueError(
                "either both 'csv-file' and 'csv-fields' must be set or neither"
            )
        return self

    @model_validator(mode="after")
    def check_annotation_fields(self) -> "CpicsImageSetMetadata":
        annotation_fields = (
            self.annotation_file,
            self.annotation_image_column,
            self.annotation_label_column,
        )
        if any(annotation_fields) and not all(annotation_fields):
            raise ValueError(
                "'annotation-file', 'annotation-image-column' and "
                "'annotation-label-column' must either all be set or none"
            )
        return self


class CpicsBundleMetadata(BaseModel):
    model_config = MODEL_CONFIG
    syslog_file: str = Field(
        description=(
            "File name pattern, relative to the ``syslog`` directory under "
            "``data_path``, identifying the per-bundle syslog file (``*`` is "
            "replaced by the roicoords file's stem; without ``*`` the name is used "
            "as-is). Used e.g. to compute frames-per-second. If the file does not "
            "exist, a warning is logged and the syslog metadata is skipped."
        )
    )
    syslog_fields: list[str] = Field(
        description=(
            "Fields to parse from the syslog file. Must include ``elapsed-time`` "
            "and ``total-images``, which are required together for the "
            "frames-per-second calculation."
        )
    )

    @model_validator(mode="after")
    def check_syslog_fields(self) -> "CpicsBundleMetadata":
        required = {"elapsed-time", "total-images"}
        if not required.issubset(self.syslog_fields):
            raise ValueError(
                f"'syslog-fields' must contain both 'elapsed-time' and 'total-images', "
                f"got {self.syslog_fields}"
            )
        return self


class Cpics(BaseModel):
    model_config = MODEL_CONFIG
    image_set_metadata: CpicsImageSetMetadata | None = Field(
        None, description="Image-set-level CSV metadata configuration."
    )
    bundle_metadata: CpicsBundleMetadata | None = Field(
        None, description="Bundle-level syslog metadata configuration."
    )


# --- Data sharing ---


class DataSharing(BaseModel):
    model_config = MODEL_CONFIG
    dsf_response_id: int = Field(description="Response ID of the data sharing form.")
    dsf_dataset_id: str = Field(
        description=(
            "Dataset Identifier that the data contributor used in the data sharing form."
        )
    )
    allow_geospatial_exploration: bool = Field(
        description=(
            "Boolean indicating permission to use the additional metadata (beyond "
            "latitude, longitude, depth, date and time and pixel resolution, e.g., "
            "bin volume and bin geometry) for global modeling. If false, the "
            "columns in ``GEOSPATIAL_EXPLORATION_COLS`` are dropped from the "
            "final metadata."
        )
    )
    allow_annotations: bool = Field(
        description=(
            "Boolean indicating permission to use annotations (including masks) for "
            "model training, fine-tuning, benchmarking and other suitable use cases."
        )
    )
    confirmed_missing: list[str] = Field(
        default_factory=list,
        description=(
            "List of required leaf column names that are confirmed to be absent "
            "for this image set (e.g., 'image-depth-meters')."
        ),
    )


# --- Repository ---


class RepositoryMeta(BaseModel):
    model_config = MODEL_CONFIG
    repository_name: str = Field(
        description="Unique name of the repository (e.g., *EcoTaxa* or *IFCB-WHOI*)."
    )
    repository_type: str = Field(
        description=(
            "Type of reader used to read data contained in this repository, must be one of "
            "``pif``, ``ifcb``, ``cpics``, ``generic``, "
            "``ecotaxa``, ``null`` "
            '(the literal string ``"null"``, for data that is not readable yet), or a '
            "reader of an installed package (entry point group ``piflib.readers``) or "
            "added with ``piflib.core.register_reader``."
        )
    )
    repository_uuid: uuid.UUID | None = Field(
        None,
        description=(
            "A UUID for the repository (automatically added in "
            ":py:class:`piflib.core.Repository`)."
        ),
    )


# --- Top-level settings ---


class ImageSetIds(RootModel[dict[str, int]]):
    @model_validator(mode="after")
    def check_ids_unique(self) -> "ImageSetIds":
        ids = list(self.root.values())
        duplicated = sorted({i for i in ids if ids.count(i) > 1})
        if duplicated:
            raise ValueError(
                f"image-set IDs have to be unique, duplicated: {duplicated}"
            )
        return self


class ConversionInfo(BaseModel):
    model_config = MODEL_CONFIG
    status: Status | None = Field(
        default=None,
        description="Outcome of the last conversion run.",
    )
    completed: datetime.datetime | None = Field(
        default=None,
        description="Timestamp of when the conversion completed successfully. Absence indicates conversion did not (yet) succeed.",
    )
    flags: list[str] = Field(
        default_factory=list,
        description='Flags attached to the conversion result (e.g. ``"partly-missing"``).',
    )
    partly_missing_columns: list[str] = Field(
        default_factory=list,
        description="Metadata columns that contained missing values (NaN/NA/NaT) across any bundle in the image set.",
    )


#: Error type for what is only required if ``aqqua-internal`` is set, so that
#: ``ignore_required_fields`` treats it like any other missing field.
_MISSING_IF_AQQUA = "missing_if_aqqua_internal"


def _fields_marked(model: type[BaseModel], marker: str) -> list[str]:
    """Names of the fields of *model* whose ``json_schema_extra`` sets *marker*.

    ``aqqua_internal`` marks what only exists for AqQua-internal image sets
    (``aqqua-internal = true``):
    it is required for them and not allowed for any other image set.
    """
    return [
        name
        for name, field_info in model.model_fields.items()
        if isinstance(extra := field_info.json_schema_extra, dict) and extra.get(marker)
    ]


class ImageSetSettings(BaseModel):
    model_config = MODEL_CONFIG
    conversion: ConversionInfo | None = Field(
        None, description="Outcome/status info about the last conversion run."
    )
    data_path: str | None = Field(
        None,
        description="Path, relative to the image-set directory, where the image and "
        "metadata data live. Defaults to ``raw``.",
    )
    aqqua_internal: bool = Field(
        False,
        description=(
            "Marks an image set as AqQua-internal, i.e., registered through the AqQua data sharing form. If set, "
            "``[data-sharing]`` is required; otherwise it is not allowed."
        ),
    )
    meta: ImageSetMeta = Field(description="Core image-set metadata.")
    image_defaults: ImageDefaults | None = Field(
        None,
        description="Per-image default/fallback metadata values for this image set.",
    )
    data_sharing: DataSharing | None = Field(
        None,
        description="Data-sharing permissions controlling which metadata columns are "
        "dropped when producing the final metadata. Permissions that are missing "
        "or false mean the respective data is dropped. Other image sets can drop "
        "fields with ``image-set-redacted-fields``.",
        json_schema_extra={"aqqua_internal": True},
    )
    ifcb: Ifcb | None = Field(
        None,
        description="IFCB-specific reader configuration, used when "
        "the image set is read by the ``ifcb`` reader (``repository-type`` of its "
        "repository, or the ``reader`` given to ``open_image_set``).",
    )
    cpics: Cpics | None = Field(
        None,
        description="CPICS-specific reader configuration, used when "
        "the image set is read by the ``cpics`` reader (``repository-type`` of its "
        "repository, or the ``reader`` given to ``open_image_set``).",
    )
    generic: Generic | None = Field(
        None,
        description="Generic/configurable reader configuration, used when "
        "the image set is read by the ``generic`` reader (``repository-type`` of its "
        "repository, or the ``reader`` given to ``open_image_set``).",
    )

    @model_validator(mode="after")
    def check_aqqua_fields(self) -> Self:
        names = _fields_marked(type(self), "aqqua_internal")
        if self.aqqua_internal:
            missing = [_dash_alias(n) for n in names if getattr(self, n) is None]
            if missing:
                raise PydanticCustomError(
                    _MISSING_IF_AQQUA,
                    "{missing} required if 'aqqua-internal' is set",
                    {"missing": missing},
                )
        else:
            present = [_dash_alias(n) for n in names if getattr(self, n) is not None]
            if present:
                raise ValueError(f"{present} only allowed if 'aqqua-internal' is set")
        return self


_BUILTIN_READER_SECTIONS = ("ifcb", "cpics", "generic")


def reader_sections(model: type[ImageSetSettings]) -> list[str]:
    """Return the sections of ``model`` that tell a reader how to read the raw data.

    These are the sections of the built-in readers and those that ``model`` adds to
    :py:class:`ImageSetSettings`, e.g. ``my-format`` for a reader with its own section.
    """
    added = [
        field.alias or _dash_alias(name)
        for name, field in model.model_fields.items()
        if name not in ImageSetSettings.model_fields
    ]
    return [*_BUILTIN_READER_SECTIONS, *added]


class RepositorySettings(BaseModel):
    model_config = MODEL_CONFIG
    meta: RepositoryMeta = Field(description="Core repository metadata.")
    image_set_defaults: ImageSetDefaults | None = Field(
        None,
        description="Repository-wide default values for image-set metadata fields, "
        "applied to each image set that does not set its own value.",
    )
    image_defaults: ImageDefaults | None = Field(
        None,
        description="Repository-wide default values for per-image metadata fields, "
        "applied to each new image set's own image defaults.",
    )
    image_set_ids: ImageSetIds | None = Field(
        None,
        description=(
            "Mapping from image-set UUID to a stable, repository-unique numeric ID, "
            "as ``piflib assign-ids`` writes it. Has to be present before "
            "writing/converting a repository (writing fails otherwise); image sets "
            "with no assigned ID are skipped during conversion."
        ),
    )


# --- Public API ---


def _deep_remove_keys(data: dict[str, Any], locs: list[tuple]) -> dict[str, Any]:
    """Return a deep copy of *data* with each nested key path in *locs* removed."""
    import copy

    result = copy.deepcopy(data)
    for loc in locs:
        node = result
        for key in loc[:-1]:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                break
        else:
            if isinstance(node, dict):
                node.pop(loc[-1], None)
    return result


def collect_validation_errors(
    model: type[BaseModel],
    data: dict[str, Any],
    ignore_required_fields=False,
) -> list[str]:
    """Return a ``'loc: msg'`` string for each validation error, or an empty list.

    Runs two validation passes so that ``model_validator(mode='after')`` checks
    (e.g. inter-dependency rules) are not silenced by ``extra='forbid'`` errors:

    * **Pass 1** — standard validation; collects all errors including extra fields.
    * **Pass 2** — strips the extra fields found in pass 1 and re-validates so
      that model validators get a chance to run.  New errors are merged in.
    """
    try:
        model.model_validate(data)
        return []
    except ValidationError as e:
        errors = e.errors()

    extra_locs = [err["loc"] for err in errors if err["type"] == "extra_forbidden"]
    if extra_locs:
        cleaned = _deep_remove_keys(data, extra_locs)
        try:
            model.model_validate(cleaned)
        except ValidationError as e2:
            seen = {err["loc"] for err in errors}
            errors = errors + [err for err in e2.errors() if err["loc"] not in seen]

    if ignore_required_fields:
        errors = [
            err for err in errors if err["type"] not in ("missing", _MISSING_IF_AQQUA)
        ]

    return [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in errors]


def _validate_metadata(
    model: type[BaseModel],
    data: dict[str, Any],
    raise_exception: bool,
    ignore_required_fields=False,
) -> None:
    errors = collect_validation_errors(
        model, data, ignore_required_fields=ignore_required_fields
    )
    if not errors:
        return
    if raise_exception:
        raise ValueError(f"Could not validate settings: {data}!\nErrors: {errors}")
    else:
        print(f"Could not validate settings: {data}!\nErrors:")
        for msg in errors:
            print(msg)


def validate_image_set_metadata(
    data: dict[str, Any],
    raise_exception: bool = True,
    ignore_required_fields=False,
    model: type[ImageSetSettings] = ImageSetSettings,
) -> None:
    """Validate image-set settings against ``model``.

    Args:
        data: Parsed image-set settings dictionary.
        raise_exception: If ``True``, raise :class:`ValueError` on validation
            errors. If ``False``, print errors and return.
        ignore_required_fields: If ``True``, ignore missing required-field errors
            while still reporting type/value and extra-field errors. This is
            intended for staged metadata authoring.
        model: The settings model of the reader that reads the image set
            (``ImageSet.SETTINGS_MODEL``), if it adds its own section.
    """
    _validate_metadata(
        model,
        data,
        raise_exception,
        ignore_required_fields=ignore_required_fields,
    )


def validate_repository_metadata(
    data: dict[str, Any], raise_exception: bool = True
) -> None:
    """Validate repository settings against ``RepositorySettings``.

    Args:
        data: Parsed repository settings dictionary.
        raise_exception: If ``True``, raise :class:`ValueError` on validation
            errors. If ``False``, print errors and return.
    """
    _validate_metadata(RepositorySettings, data, raise_exception)


def extract_required_keys(model: type[BaseModel]) -> Iterator[tuple[str, ...]]:
    """
    Walk through a pydantic model to find all keys that are not optional.

    Args:
        model: A pydantic BaseModel class.

    Yields:
        A tuple representing the path of keys to a required field (using aliases).
    """
    import types
    import typing

    def _get_alias(model_cls: type, field_name: str, field_info: Any) -> str:
        if field_info.alias is not None:
            return str(field_info.alias)
        alias_gen = model_cls.model_config.get("alias_generator")
        if alias_gen is not None:
            return alias_gen(field_name)
        return field_name

    def _get_inner_model(annotation: Any) -> type[BaseModel] | None:
        origin = typing.get_origin(annotation)
        args = typing.get_args(annotation)
        if origin is typing.Union or isinstance(annotation, types.UnionType):
            for arg in args:
                if arg is type(None):
                    continue
                result = _get_inner_model(arg)
                if result is not None:
                    return result
        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return annotation
        return None

    def _extract(
        m: type[BaseModel], parent: tuple[str, ...]
    ) -> Iterator[tuple[str, ...]]:
        for field_name, field_info in m.model_fields.items():
            if not field_info.is_required():
                continue
            alias = _get_alias(m, field_name, field_info)
            inner_model = _get_inner_model(field_info.annotation)
            if inner_model is not None:
                yield from _extract(inner_model, parent + (alias,))
            else:
                yield parent + (alias,)

    yield from _extract(model, ())
