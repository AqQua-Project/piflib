"""The PIF metadata schema: which columns exist, and what a converted
dataset stores them as.
"""

import pyarrow as pa

#: Columns every bundle HAS TO supply, either from the source data or -- for the
#: three marked as calculated -- from `ImageBundle.metadata`.
REQUIRED_COLS: set[str] = {
    "image-name",
    "image-uuid",
    "image-region",
    "image-datetime",
    "image-solartime",
    "image-latitude",
    "image-longitude",
    "image-depth-meters",
    "image-pixel-size-um",
}

#: Required columns that are automatically derived, thus the readers do not have
#: to provide them.
CALCULATED_COLS: set[str] = {"image-uuid", "image-region", "image-solartime"}

#: Columns that should be dropped if `allow-anotations` is not set.
#: (included in the optional columns list below)
ANNOTATION_COLS: set[str] = {"image-annotations"}

#: Columns that should be dropped if `allow-geospatial-exploration` is not set.
#: (included in the optional columns list below)
GEOSPATIAL_EXPLORATION_COLS: set[str] = {
    "image-bin-volume-liters",
    "image-bin-id",
    "image-bin-depth-max",
    "image-bin-depth-min",
    "image-bin-lat-max",
    "image-bin-lat-min",
    "image-bin-lon-max",
    "image-bin-lon-min",
    "image-bin-datetime-start",
    "image-bin-datetime-end",
    "image-individual-volume-liter",
}

#: Columns a bundle may supply but does not have to; a column absent from a bundle
#: is written as null rather than omitted.
OPTIONAL_COLS: set[str] = (
    {
        "image-realtime-fps",
        "image-x",
        "image-y",
        "image-source-dataset-split",
        "image-source-area-um",
    }
    | ANNOTATION_COLS
    | GEOSPATIAL_EXPLORATION_COLS
)

#: Columns conversion adds itself, on top of what a reader supplies. Kept separate
#: so that `METADATA_SCHEMA` can be checked against the columns above, which are
#: what the readers are validated against.
CONVERSION_COLS: set[str] = {
    "image-lmdb-key",
    "image-height",
    "image-width",
    "image-hash-sha256",
}

#: Fixed metadata schema of every image set. A bundle that does not contain a given
#: column has to write it as null.
METADATA_SCHEMA = pa.schema(
    [
        ("image-name", pa.string()),
        ("image-uuid", pa.string()),
        ("image-region", pa.string()),
        ("image-datetime", pa.timestamp("ns", tz="UTC")),
        ("image-solartime", pa.time32("ms")),
        ("image-latitude", pa.float32()),
        ("image-longitude", pa.float32()),
        ("image-depth-meters", pa.float32()),
        ("image-pixel-size-um", pa.float32()),
        ("image-realtime-fps", pa.float32()),
        ("image-x", pa.int32()),
        ("image-y", pa.int32()),
        ("image-lmdb-key", pa.int64()),
        ("image-height", pa.int32()),
        ("image-width", pa.int32()),
        ("image-hash-sha256", pa.string()),
        ("image-source-dataset-split", pa.string()),
        ("image-source-area-um", pa.float32()),
        ("image-bin-id", pa.string()),
        ("image-bin-volume-liters", pa.float32()),
        ("image-bin-lat-min", pa.float32()),
        ("image-bin-lat-max", pa.float32()),
        ("image-bin-lon-min", pa.float32()),
        ("image-bin-lon-max", pa.float32()),
        ("image-bin-depth-min", pa.float32()),
        ("image-bin-depth-max", pa.float32()),
        ("image-bin-datetime-start", pa.timestamp("ns", tz="UTC")),
        ("image-bin-datetime-end", pa.timestamp("ns", tz="UTC")),
        ("image-individual-volume-liter", pa.float32()),
    ]
)
