"""Small helpers shared by readers and their preprocessing: GPS coordinates, names
derived from source paths, and tabular metadata files."""

import logging
import re
from collections.abc import (
    Callable,
    Iterable,
)
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def dms_to_dd_lat_lon(degrees: float, minutes: float, seconds: float) -> float:
    """Convert DMS (Degrees, Minutes, Seconds) to DD (Decimal Degrees)."""
    return degrees + (minutes / 60) + (seconds / 3600)


def parse_dms_coord(coord_str: str) -> float | None:
    """Parse a DMS or DDM coordinate string to decimal degrees.

    Handles formats like:
    - ``36°30'53"N`` (degrees, minutes, seconds + hemisphere suffix)
    - ``N 36° 27.8440'`` (hemisphere prefix + decimal minutes)
    - ``36°40′03.81″N`` (Unicode prime characters)
    - ``43°32'58.19"N`` (decimal seconds)

    Returns None if the string cannot be parsed as a coordinate.
    """
    if not isinstance(coord_str, str):
        return None
    s = (
        coord_str.strip()
        .replace("\u00ba", "\u00b0")  # ordinal indicator → degree sign
        .replace("\u2032", "'")  # prime → apostrophe
        .replace("\u2033", '"')  # double prime → quotation mark
    )
    # Determine and strip hemisphere indicator
    hemi = None
    if s and s[0].upper() in "NSEW":
        hemi = s[0].upper()
        s = s[1:].strip()
    elif s and s[-1].upper() in "NSEW":
        hemi = s[-1].upper()
        s = s[:-1].strip()

    # Try D°M'S" — require apostrophe between M and S to avoid ambiguous parses
    m = re.match(
        r"(\d+(?:\.\d+)?)\u00b0\s*(\d+(?:\.\d+)?)'\s*(\d+(?:\.\d+)?)[\"″]?$", s
    )

    if m:
        d, mi, sv = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if d > 180 or mi >= 60 or sv >= 60:
            return None
        dd = d + mi / 60 + sv / 3600
        return -dd if hemi in ("S", "W") else dd

    # Try D° M.mmm' (decimal minutes)
    m = re.match(r"(\d+(?:\.\d+)?)\u00b0\s*(\d+(?:\.\d+)?)'?$", s)
    if m:
        d, mi = float(m.group(1)), float(m.group(2))
        if d > 180 or mi >= 60:
            return None
        dd = d + mi / 60
        return -dd if hemi in ("S", "W") else dd

    return None


def remove_suffixes(path: Path) -> Path:
    # ".cyz" is here because the generic reader treats a CytoSense file as an archive
    # of its imaged particles, so a .cyz bundle should be named like a .zip one.
    ARCHIVE_SUFFIXES = [".zip", ".tar", ".tgz", ".gz", ".rar", ".7z", ".bz2", ".cyz"]
    while path.suffix in ARCHIVE_SUFFIXES:
        path = path.with_suffix("")
    return path


def workunit_name_from_path(path: Path) -> str:
    """Return the workunit name derived from its path.

    Strips all suffixes (e.g. ``.tar.gz``, ``.zip``) and returns the stem.
    Both the generic reader and preprocessing functions must use this function
    so that the preprocessed metadata directory structure is consistent.

    Examples::

        workunit_name_from_path(Path("cruise_01.zip"))  # -> "cruise_01"
        workunit_name_from_path(Path("Crops-CAM01.tar.gz"))  # -> "Crops-CAM01"
        workunit_name_from_path(Path("cruise_01"))  # -> "cruise_01"
    """
    return remove_suffixes(path).name


def bundle_name_from_path(path: Path, base: Path | None = None, depth: int = 1) -> str:
    """Return the bundle name derived from its path.

    Returns the path stem (all extensions stripped). For bundle directories,
    which have no extension, this is identical to ``.name``.
    Both the generic reader and preprocessing functions must use this function
    so that the preprocessed metadata directory structure is consistent.

    When ``base`` and ``depth > 1`` are provided, the bundle name includes
    ``depth`` path components relative to ``base``, enabling unique names for
    nested bundles that share the same filename (e.g. multiple
    ``0000000000.tar`` files under different parent directories).

    Examples::

        bundle_name_from_path(Path("Zooscan_01"))  # -> "Zooscan_01"
        bundle_name_from_path(Path("Crops-CAM01"))  # -> "Crops-CAM01"
        bundle_name_from_path(
            Path("/tmp/1604185271/0000000000.tar"),
            base=Path("/tmp"),
            depth=2,
        )  # -> "1604185271/0000000000"
    """
    if base is not None and depth > 1:
        rel = remove_suffixes(path.relative_to(base))
        parts = rel.parts
        return str(Path(*parts[-depth:])) if len(parts) >= depth else str(rel)
    return remove_suffixes(path).name


PREPROCESSING_OUTPUT_DIR = ".preprocessed"
"""Subdirectory within the image-set data path where all preprocessing outputs live.

Both preprocessed metadata CSVs and the hash cache are written here so that a single
gitignore entry covers all generated files.
"""


def preprocessed_metadata_path(
    output_dir: Path, workunit_name: str, bundle_name: str, filename: str = ""
) -> Path:
    """Return the path where preprocessed metadata should be read from and written to.

    Preprocessing functions must write files to this path so that the generic
    reader can find them. ``output_dir`` is the directory the reader passes to a
    preprocessing function, ``<image set data path>/.preprocessed``.

    The resulting path is ``<output_dir>/<workunit_name>/<bundle_name>/<filename>``.
    If bundle_name is empty (workunit has no sub-bundles), the bundle level is omitted.
    Omitting `filename` gives the directory the files live in.
    """
    return output_dir / workunit_name / bundle_name / filename


def require_columns(df: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    """Raise ValueError if any of `columns` is missing from `df`.

    `context` identifies the source in the error message, e.g. an f-string
    like ``f"Annotation file {path}"`` or ``f"CSV {csv_file}"``.
    """
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{context}: missing column(s) {sorted(missing)}")


def read_annotation_key_value_table(
    path: Path,
    key_column: str,
    value_column: str,
    *,
    reader: Callable[[Path], pd.DataFrame] = pd.read_csv,
    rename_key_to: str | None = None,
    rename_value_to: str | None = None,
) -> pd.DataFrame:
    """Read a tabular annotation file as a ``[key_column, value_column]`` table that
    joins 1:1 into image metadata.

    Rows without a label (empty or whitespace only) or without a key are dropped,
    and a duplicated key keeps its first row, with a warning.

    Unlabelled rows are dropped rather than joined as nulls: a LabelChecker export
    lists every particle and leaves the validated column blank until reviewed, and
    an unreviewed file would otherwise look like one whose keys match nothing -- the
    distinction :py:func:`log_annotation_join` reports.
    """
    df = reader(path)
    require_columns(df, [key_column, value_column], f"Annotation file {path}")

    labels = df[value_column]
    unlabelled = labels.isna() | labels.astype(str).str.strip().eq("")
    if unlabelled.any():
        logger.debug(
            "annotation file %s: %d of %d row(s) have no %r, dropping them",
            path,
            unlabelled.sum(),
            len(df),
            value_column,
        )
        df = df[~unlabelled]

    # pandas joins a missing key to a missing key, so a labelled row without one
    # would annotate every image whose own join key is missing
    keyless = df[key_column].isna()
    if keyless.any():
        logger.warning(
            "annotation file %s: %d labelled row(s) have no %r, dropping them",
            path,
            keyless.sum(),
            key_column,
        )
        df = df[~keyless]

    duplicates = df[key_column].duplicated()
    if duplicates.any():
        logger.warning(
            "annotation file %s: %d duplicate %r value(s), keeping first occurrence",
            path,
            duplicates.sum(),
            key_column,
        )
        df = df[~duplicates]

    df = df[[key_column, value_column]]
    candidate_renames = ((key_column, rename_key_to), (value_column, rename_value_to))
    rename = {column: new_name for column, new_name in candidate_renames if new_name}
    if rename:
        df = df.rename(columns=rename)
    return df


def log_annotation_join(
    context: object,
    merged: pd.DataFrame,
    annotations: pd.DataFrame,
    *,
    value_column: str,
    join_key: str,
    source: str,
) -> int:
    """Log what an annotation join on `join_key` matched, and return how many of
    the annotation entries found an image.

    A key format that does not line up (annotation keys without the directory prefix
    of `image-name`, say) joins nothing, which without these counts looks like an
    unannotated set of images.

    The count comes from the keys rather than the labels in `merged`: metadata with a
    repeated join key annotates more images than the table has entries.
    """
    n_matched_entries = int(annotations[join_key].isin(merged[join_key]).sum())
    logger.info(
        "%s: annotated %d of %d image(s) from %s (%d of its %d entries matched no "
        "image on %r)",
        context,
        int(merged[value_column].notna().sum()),
        len(merged),
        source,
        len(annotations) - n_matched_entries,
        len(annotations),
        join_key,
    )
    return n_matched_entries
