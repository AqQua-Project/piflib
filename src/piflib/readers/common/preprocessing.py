"""Preprocessing functions of the generic reader, see ``[generic.preprocessing]``.

Every public function defined here is available by its name in ``func``; helpers have
to be private (start with ``_``).
"""

import configparser
import io
import logging
import math
import os
import re
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, time
from functools import partial
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import tomlkit

from piflib.core.errors import TooManySuccessiveFailures
from piflib.readers.common.utils import (
    bundle_name_from_path,
    parse_dms_coord,
    preprocessed_metadata_path,
    require_columns,
    workunit_name_from_path,
)

logger = logging.getLogger(__name__)


def _validate_in_files(in_files: dict) -> None:
    """Raise FileNotFoundError if any in-file path does not exist.

    For glob entries, checks that the parent directory exists. The glob match
    count is checked separately by each preprocessing function after expansion.
    """
    for key, path in in_files.items():
        if key == "glob":
            if not path.parent.is_dir():
                raise FileNotFoundError(
                    f"in-files 'glob' parent directory not found: {path.parent}"
                )
            try:
                next(path.parent.glob(path.name))
            except StopIteration:
                raise FileNotFoundError(f"No files found with glob pattern {path}")
        elif not path.exists():
            raise FileNotFoundError(f"in-files '{key}' not found: {path}")


def preprocess_class_roi_station_csv(in_files, args, output_dir):
    """Turn a flat per-image csv of class, ROI and sampling station into metadata.

    Reads a single csv with the columns ``class``, ``ROI`` and ``sampling_station``.
    Builds the image-name from the class directory and the ROI identifier
    (``<image-dir>/<class>/<ROI>.png``), looks up latitude and longitude of the
    sampling station in ``stations``, and writes a single transformed csv ready
    for the generic reader.

    Parameters
    ----------
    in_files:
      csv-file: Original metadata csv file
    args:
      stations: ``{station name: [latitude, longitude]}``; every station in the csv
        must be listed
      image-dir: directory inside the bundle holding the class directories
        (default: ``"IFCB_images"``)
    """
    _validate_in_files(in_files)
    csv_file_in = in_files["csv-file"]
    csv_file_out = output_dir / "preprocessed_metadata.csv"
    csv_file_out.parent.mkdir(parents=True, exist_ok=True)
    sampling_stations = {
        name: (float(lat), float(lon)) for name, (lat, lon) in args["stations"].items()
    }
    image_dir = args.get("image-dir", "IFCB_images")
    metadata = pd.read_csv(csv_file_in)
    unknown = set(metadata["sampling_station"]) - set(sampling_stations)
    if unknown:
        raise ValueError(
            f"sampling station(s) {sorted(unknown)} of {csv_file_in} are not in "
            "the 'stations' argument"
        )
    metadata["image-name"] = (
        image_dir + "/" + metadata["class"] + "/" + metadata["ROI"] + ".png"
    )
    latitude = metadata["sampling_station"].map(
        lambda station: sampling_stations[station][0]
    )
    longitude = metadata["sampling_station"].map(
        lambda station: sampling_stations[station][1]
    )
    # the label comes from the class directory, via `parent-as-label`
    metadata = metadata.drop(columns=["sampling_station", "class", "ROI"])
    metadata["image-latitude"] = latitude
    metadata["image-longitude"] = longitude

    if metadata.empty:
        raise ValueError(f"preprocessing produced no output rows from {csv_file_in}")
    metadata.to_csv(csv_file_out)
    logger.debug("wrote %d image metadata rows to %s", len(metadata), csv_file_out)


def preprocess_planktoscope(in_files, args, output_dir):
    """Preprocess PlanktoScope exports for use with the generic reader.

    Opens a zip archive and iterates over per-date subdirectories. For each date,
    reads a CSV file with per-image GPS and timestamp data, then joins it against
    the discovered JPEG image files by matching on the image filename prefix. Writes
    one metadata CSV per date subdirectory (workunit) into the preprocessed metadata
    directory alongside the archive.

    Parameters
    ----------
    in_files:
      zip-file: zip archive containing PlanktoScope data
    args:
      glob: where to find per-date sub-folders
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]

    metadata = {}
    with zipfile.ZipFile(archive) as zf:
        p = zipfile.Path(zf)
        for date_path in p.glob(args["glob"]):
            if not date_path.is_dir():
                continue

            csv_path = list(date_path.glob("*.csv"))[0]
            with tempfile.TemporaryDirectory() as tempdir:
                metadata_date = pd.read_csv(
                    zf.extract(str(csv_path.at), path=tempdir), dtype={"ImageTime": str}
                )
                metadata_date = metadata_date.drop_duplicates(
                    subset="ImageTime", keep="first"
                )

            img_names = list(date_path.glob("**/*.jpeg"))
            prefixes_img_names = [img.name.split("_", 1)[0] for img in img_names]
            images = pd.DataFrame(
                {
                    "ImageTime": prefixes_img_names,
                    "image-name": [
                        str(Path(img.at).relative_to(date_path.at)) for img in img_names
                    ],
                }
            )

            metadata_date = images.merge(metadata_date, on="ImageTime", how="left")

            unmatched = metadata_date["Latitude"].isna().sum()
            if unmatched:
                logger.warning("Warning: %s images had no matching CSV row", unmatched)
            workunit_name = workunit_name_from_path(Path(date_path.at))
            metadata[workunit_name] = metadata_date

    if not metadata:
        raise ValueError(f"no date subdirectories found in {archive}")
    for workunit_name, metadata_date in metadata.items():
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, "", "metadata.csv"
        )
        Path(out_file.parent).mkdir(parents=True, exist_ok=True)
        logger.debug(
            "writing metadata to %s: %s", out_file, metadata_date.head().to_string()
        )
        metadata_date.to_csv(out_file)


# Station tables write positions as degrees and decimal minutes with a decimal comma,
# "79°00,463'N"; some rows close the minutes with "°" instead of "'".
_DEGREES_DECIMAL_MINUTES = re.compile(
    r"\s*(\d+)\s*°\s*(\d+(?:[.,]\d+)?)\s*['′°]?\s*([NSEW])?\s*"
)


def _degrees_decimal_minutes(value: str) -> float:
    match = _DEGREES_DECIMAL_MINUTES.fullmatch(value)
    if match is None:
        raise ValueError(f"not a position in degrees and decimal minutes: {value!r}")
    degrees, minutes, hemisphere = match.groups()
    decimal_minutes = float(minutes.replace(",", "."))
    if decimal_minutes >= 60:
        raise ValueError(f"minutes of 60 or more in position {value!r}")
    decimal_degrees = int(degrees) + decimal_minutes / 60
    return -decimal_degrees if hemisphere in ("S", "W") else decimal_degrees


def preprocess_dms_position_table(in_files, args, output_dir):
    """Write per-bundle positions and depths from a station table with positions in
    degrees and decimal minutes.

    Reads a delimited metadata file from inside the zip archive to extract
    per-bundle geographic coordinates (stored as degrees and decimal minutes with a
    hemisphere letter, e.g. ``79°00,463'N``). For each tar.gz
    bundle found in the zip, looks up its entry in the metadata table by bundle
    name (with optional name remapping), converts the positions to decimal
    degrees, and writes the resulting per-bundle defaults to a single TOML file
    (bundle_defaults_metadata.toml) consumed by the generic reader.

    Parameters
    ----------
    in_files:
      zip-file: zip archive holding the metadata file and one tar.gz per bundle
    args:
      metadata-file: location of metadata file within zip_file
      delimiter: delimiter used in metadata file
      skiprows: number of rows to skip at the beginning of the file
      skipfooter: number of rows to skip at the end of the file
      bundle-name-mappings: Bundle name mappings in format 'old:new'
                            (e.g., 'Test:CAM01' or 'CAM16b:CAM16')
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]
    metadata_file = args["metadata-file"]
    delimiter = args.get("delimiter", r"\t")
    skiprows = args.get("skiprows", 0)
    skipfooter = args.get("skipfooter", 0)
    bundle_name_mappings = args.get("bundle-name-mappings", [])

    with zipfile.ZipFile(archive) as zf:
        with zf.open(metadata_file) as f:
            metadata = pd.read_csv(
                f,
                sep=delimiter,
                skiprows=skiprows,
                skipfooter=skipfooter,
                engine="python",
            )
            names = zf.namelist()

    bundle_name_mapping = {
        old: new
        for old, new in [mapping.split(":") for mapping in bundle_name_mappings]
    }

    bundles = {}
    for bundle in [b for b in names if "tar.gz" in b and "._" not in b]:
        bundle_tag = bundle_name_from_path(Path(bundle))
        bundle_name = str(Path(bundle).with_suffix("").stem).split("-")[-1]

        if bundle_name in bundle_name_mapping:
            logger.info(
                f"Mapped bundle name '{bundle_name}' -> "
                + f"'{bundle_name_mapping[bundle_name]}'"
            )
            bundle_name = bundle_name_mapping[bundle_name]

        bundle_matches = metadata.loc[metadata["Name"] == bundle_name]
        if bundle_matches.empty:
            logger.warning(f"No metadata found for bundle {bundle_name}, skipping...")
            continue
        bundle_raw_metadata = bundle_matches.iloc[0]

        bundle_defaults_metadata = {}
        bundle_defaults_metadata["image-latitude"] = _degrees_decimal_minutes(
            bundle_raw_metadata["Pos. Lat."]
        )
        bundle_defaults_metadata["image-longitude"] = _degrees_decimal_minutes(
            bundle_raw_metadata["Pos. Lon."]
        )
        pdepth = pd.to_numeric(bundle_raw_metadata["Pdepth"], errors="coerce")
        if not pd.isna(pdepth):
            bundle_defaults_metadata["image-depth-meters"] = float(pdepth)

        bundles[bundle_tag] = bundle_defaults_metadata

    if not bundles:
        raise ValueError(f"preprocessing produced no bundle metadata from {archive}")

    out_file = preprocessed_metadata_path(
        output_dir, "", "", "bundle_defaults_metadata.toml"
    )
    Path(out_file.parent).mkdir(parents=True, exist_ok=True)
    out_file.write_text(tomlkit.dumps(bundles))
    logger.debug("wrote bundle metadata %s to %s", bundles, out_file)


def preprocess_labelled_image_zip_with_stations(in_files, args, output_dir):
    """Preprocess an image library export: labelled images and a per-image csv.

    Opens an outer zip that contains both a metadata CSV and a nested
    downloaded_images.zip. Reads the metadata CSV for per-image sample datetime
    and label, then cross-references the image list from the inner zip to filter
    out any entries whose image file is missing. Constructs image-name paths
    relative to the bundle prefix and writes a single output CSV.

    Parameters
    ----------
    in_files:
      zip-file: Zip archive holding metadata.csv and downloaded_images.zip
      csv-file: csv with ``station``, ``image-latitude`` and ``image-longitude``
        (DMS or decimal degrees) for each station named in metadata.csv
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]
    stations = pd.read_csv(
        in_files["csv-file"],
        converters={
            "image-latitude": parse_dms_coord,
            "image-longitude": parse_dms_coord,
        },
    )
    dest = output_dir / "preprocessed_metadata.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Collect image filenames from the nested downloaded_images.zip
    # and read metadata.csv, all from inside the archive without extracting
    with zipfile.ZipFile(archive) as outer_zf:
        # Find metadata.csv and downloaded_images.zip inside the outer archive
        metadata_csv_path = None
        downloaded_images_zip_path = None
        for name in outer_zf.namelist():
            if Path(name).name == "metadata.csv":
                metadata_csv_path = name
            elif Path(name).name == "downloaded_images.zip":
                downloaded_images_zip_path = name

        if metadata_csv_path is None:
            raise FileNotFoundError("metadata.csv not found inside the archive")
        if downloaded_images_zip_path is None:
            raise FileNotFoundError(
                "downloaded_images.zip not found inside the archive"
            )

        # Determine the bundle directory (parent of metadata.csv inside the ZIP)
        bundle_prefix = str(Path(metadata_csv_path).parent)
        logger.debug("bundle prefix inside archive: %s", bundle_prefix)

        # Read metadata CSV
        with outer_zf.open(metadata_csv_path) as f:
            df = pd.read_csv(f, dtype={"station": str})
        logger.debug("read %d metadata rows from %s", len(df), metadata_csv_path)

        # Read image filenames from the nested downloaded_images.zip
        with outer_zf.open(downloaded_images_zip_path) as f:
            inner_zf = zipfile.ZipFile(io.BytesIO(f.read()))
            image_names_in_zip = {
                name
                for name in inner_zf.namelist()
                if not name.endswith("/")  # skip directories
            }
        logger.info(
            "found %d image files in %s",
            len(image_names_in_zip),
            downloaded_images_zip_path,
        )

    # Build per-image metadata rows (vectorized)
    df["image-name"] = (
        "downloaded_images/"
        + df["accepted_label"]
        + "/"
        + df["original_reference_id"].astype(str)
        + ".png"
    )
    missing = ~df["image-name"].isin(image_names_in_zip)
    if missing.any():
        logger.debug("%d images not found in archive", missing.sum())
    df = df.loc[~missing, ["image-name", "sample_datetime", "station"]].rename(
        columns={"sample_datetime": "image-datetime"}
    )
    prefix = str(Path(downloaded_images_zip_path).parent)

    df["image-name"] = prefix + "/" + df["image-name"]
    df = pd.merge(df, stations, how="left", on="station")
    unmapped = df.loc[df["image-latitude"].isna(), "station"].unique()
    if len(unmapped):
        logger.warning("no coordinates for station(s): %s", list(unmapped))

    # Write output CSV to the destination directory matching the bundle structure
    if df.empty:
        raise ValueError(f"preprocessing produced no output rows from {archive}")
    df.to_csv(dest, index=False)
    logger.debug("wrote %d image metadata rows to %s", len(df), dest)


def preprocess_vpr(in_files, args, output_dir):
    """Preprocess VPR data for use with the generic reader.

    Opens a zip archive organised by cruise, where each cruise contains a
    metadata CSV (with per-hour position and datetime) and a set of per-hour
    image zips. Matches each image zip to its corresponding metadata row by
    parsing the hour index from the bundle name, then writes one metadata CSV
    per (workunit, bundle) pair into the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: zip archive containing VPR data
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]

    metadata: dict[tuple[str, str], pd.DataFrame] = {}
    with zipfile.ZipFile(archive) as zf:
        zf_names = zf.namelist()

        csv_by_cruise = {
            Path(n).parent.parent.name: Path(n)
            for n in zf_names
            if "/metadata/" in n and n.endswith(".csv")
        }
        zip_names = [
            Path(n) for n in zf_names if "/images/" in n and n.endswith(".zip")
        ]

        for zip_member in zip_names:
            cruise = zip_member.parent.parent.name
            workunit_name = workunit_name_from_path(Path(cruise))
            csv_path = csv_by_cruise.get(cruise)
            bundle_name = bundle_name_from_path(zip_member)
            hour = int(bundle_name[1:])

            with tempfile.TemporaryDirectory() as tempdir:
                metadata_cruise = pd.read_csv(
                    zf.extract(str(csv_path), path=tempdir),
                    sep=None,
                    engine="python",
                )
                metadata_bundle = metadata_cruise[
                    metadata_cruise["hour"] == hour
                ].copy()
                if metadata_bundle.empty:
                    logger.info(
                        "no metadata row for hour %d in bundle %s, skipping",
                        hour,
                        bundle_name,
                    )
                    continue

                metadata_bundle["image-name"] = (
                    bundle_name + "/" + metadata_bundle["filename"]
                )
                metadata[(workunit_name, bundle_name)] = metadata_bundle

    if not metadata:
        raise ValueError(f"preprocessing produced no output from {archive}")
    for (workunit_name, bundle_name), metadata_bundle in metadata.items():
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, bundle_name, "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        logger.debug(
            "writing metadata to %s: %s", out_file, metadata_bundle.head().to_string()
        )
        metadata_bundle.to_csv(out_file)

    logger.debug("wrote from %s to %s", archive, output_dir)


def preprocess_zooscan(in_files, args, output_dir):
    """Preprocess Zooscan data for use with the generic reader.

    Iterates over zip archives matched by a glob pattern. Inside each archive,
    descends two directory levels to find per-bundle subdirectories. For each
    bundle, reads a measurements file (meas.txt) for image labels and a log file
    (log.txt, INI format) for scan datetime, geographic coordinates, depth, and
    pixel size. Combines these into a metadata CSV written per (workunit, bundle)
    into the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      glob: glob to find the zip archives containing Zooscan data
    args:
      delimiter: column delimiter for the measurements file
      meas-glob: glob pattern to find the measurements file (default: *meas.txt)
      log-glob: glob pattern to find the log file (default: *log.txt)
    """
    _validate_in_files(in_files)
    path, glob = in_files["glob"].parent, in_files["glob"].name
    archives = list(Path(path).glob(glob))
    delimiter = args["delimiter"]
    meas_glob = args.get("meas-glob", "*meas.txt")
    log_glob = args.get("log-glob", "*log.txt")

    metadata: dict[tuple[str, str], pd.DataFrame] = {}
    for archive in archives:
        workunit_name = workunit_name_from_path(archive)
        with zipfile.ZipFile(archive) as zf:
            p = zipfile.Path(zf)
            for d in p.iterdir():
                if not d.is_dir():
                    continue
                for bundle_path in d.iterdir():
                    if not bundle_path.is_dir():
                        continue

                    meas_path = list(bundle_path.glob(meas_glob))[0]
                    log_path = list(bundle_path.glob(log_glob))[0]
                    with tempfile.TemporaryDirectory() as tempdir:
                        metadata_bundle = pd.read_csv(
                            zf.extract(
                                str(meas_path.at),
                                path=tempdir,
                            ),
                            delimiter=delimiter,
                        )
                        metadata_bundle["image-name"] = (
                            metadata_bundle["Label"]
                            + "_"
                            + (metadata_bundle.index).astype(str)
                        )
                        metadata_bundle = metadata_bundle[["image-name"]]

                        config = configparser.ConfigParser(
                            allow_unnamed_section=True,
                            allow_no_value=True,
                            strict=False,
                        )  # type: ignore[no-matching-overload]
                        config.read(
                            zf.extract(
                                str(log_path.at),
                                path=tempdir,
                            )
                        )
                        try:
                            # some files don't contain metadata, skip them
                            config["Sample"]
                        except KeyError:
                            logger.warning(
                                "%s: no [Sample] section, skipping bundle", meas_path
                            )
                            continue

                        image_datetime = pd.to_datetime(
                            config["Image"]["Scanning_date"], format="%Y%m%d_%H%M"
                        )
                        image_latitude = float(config["Sample"]["Latitude"])
                        image_longitude = float(config["Sample"]["Longitude"])
                        image_depth_meters = float(config["Sample"]["Depth"])
                        image_pixel_size_um = float(
                            config["Particules_Process"]["PixSize"]
                        )
                        metadata_bundle["image-datetime"] = image_datetime
                        metadata_bundle["image-latitude"] = image_latitude
                        metadata_bundle["image-longitude"] = image_longitude
                        metadata_bundle["image-depth-meters"] = image_depth_meters
                        metadata_bundle["image-pixel-size-um"] = image_pixel_size_um
                        metadata[
                            workunit_name, bundle_name_from_path(Path(bundle_path.at))
                        ] = metadata_bundle

    if not metadata:
        raise ValueError(f"preprocessing produced no output from {in_files['glob']}")
    for (workunit_name, bundle_name), metadata_bundle in metadata.items():
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, bundle_name, "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        logger.debug(
            "writing metadata to %s: %s", out_file, metadata_bundle.head().to_string()
        )
        metadata_bundle.to_csv(out_file)


def preprocess_isiis_raw_images_and_segments(in_files, args, output_dir):
    """Preprocess an ISIIS archive of raw images and classified segments.

    Processes two image collections from a single zip archive and merges them
    into one metadata CSV:

    - RawImages: per-day TIFF files matched to a LobSizeEnv CSV by converting
      the raw filename to a label format. Datetime, lat/lon, depth and optional
      environmental fields (temp, salinity, fluor, vertvel) are taken from the
      CSV using a Unix timestamp column.
    - Segments: ROI images reconstructed from a BackgroundConc CSV, with the
      image filename built from ID, label, slice and bounding-box columns.

    The raw image file names carry the full date of the 2015 deployment the
    format was written for, while the LobSizeEnv labels leave the year out.

    Parameters
    ----------
    in_files:
      zip-file: zip archive containing RawImages/, Sizes/, Segments/ and BackgroundConc/
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]
    dest = output_dir / "preprocessed_metadata.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)

    _obligatory_fields = (
        "image-datetime",
        "image-latitude",
        "image-longitude",
        "image-depth-meters",
    )
    _optional_fields = (
        ("temp", "temp"),
        ("salinity", "salinity"),
        ("fluor", "fluor"),
        ("vertvel", "vertvel"),
    )

    def image_basename_to_sizes_label(basename: str) -> str:
        """
        Convert RawImages filename to Sizes (LobSizeEnv) Label format.
        RawImages:  attached_Plankton_20151029114837.753.tif_405_442_1097_169_115.tif
        Sizes:      attached_Plankton_1029114837.753_405_442_1097_169_115
        """
        m = re.match(
            r"^(.+_Plankton_)2015(\d{4})(\d{6}\.\d+)\.tif_(\d+_\d+_\d+_\d+_\d+)\.tif$",
            basename,
        )
        if not m:
            raise ValueError(f"Unable to parse basename {basename}")

        prefix, mmdd, time_frac, bbox = m.group(1), m.group(2), m.group(3), m.group(4)
        return f"{prefix}{mmdd}{time_frac}_{bbox}"

    def build_row(image_name: str, row: pd.Series) -> dict:
        """Build one metadata row from a CSV row."""
        depth = float(row["depth"])
        row_dict = {
            "image-name": image_name,
            "image-datetime": pd.to_datetime(float(row["timestamp"]), unit="s"),
            "image-latitude": float(row["lat"]),
            "image-longitude": float(row["lon"]),
            "image-depth-meters": depth,
        }
        for src_col, out_col in _optional_fields:
            if src_col in row.index:
                row_dict[out_col] = float(row[src_col])
        return row_dict

    with zipfile.ZipFile(archive) as zf:
        # Process RawImages
        logger.info("Processing RawImages from ISIIS archive")

        raw_images_by_day: dict[str, list[tuple[str, str]]] = {}
        for day_dir in zipfile.Path(zf, "RawImages/").iterdir():
            if day_dir.is_dir():
                for img_path in day_dir.iterdir():
                    if img_path.name.endswith(".tif"):
                        raw_images_by_day.setdefault(day_dir.name, []).append(
                            (img_path.name, str(img_path.at)),
                        )

        logger.debug("Found RawImages in days: %s", list(raw_images_by_day.keys()))

        raw_image_rows = []
        for day, images in raw_images_by_day.items():
            day_csv = f"Sizes/LobSizeEnv{day}.csv"
            with zf.open(day_csv) as f:
                sizes_df = pd.read_csv(f)

            if sizes_df.empty:
                logger.debug("empty csv found (%s), skipping", day_csv)
                continue

            sizes_df["Label"] = sizes_df["Label"].str.strip()
            sizes_by_label = sizes_df.set_index("Label")

            for basename, full_path in images:
                label = image_basename_to_sizes_label(basename)
                if label not in sizes_by_label.index:
                    logger.debug(
                        "Skipping image (no Sizes metadata): %s (Label: %s)",
                        basename,
                        label,
                    )
                    continue
                raw_image_rows.append(
                    build_row(full_path, cast(pd.Series, sizes_by_label.loc[label]))
                )

        logger.info("Processed %d RawImages", len(raw_image_rows))

        # Process Segments (vectorized)
        logger.info("Processing Segments from ISIIS archive")

        with zf.open("BackgroundConc/1030ParticlesClassifiedEnv.csv") as f:
            bg_conc_df = pd.read_csv(f)

        height_col = (
            bg_conc_df["height"]
            .astype(str)
            .str.strip()
            .str.replace(".tif", "", regex=False)
        )
        seg_df = pd.DataFrame(
            {
                "image-name": (
                    "Segments/"
                    + bg_conc_df["ID"].astype(str)
                    + "_Plankton_"
                    + bg_conc_df["label"].astype(str)
                    + "_"
                    + bg_conc_df["slice"].astype(str)
                    + "_"
                    + bg_conc_df["xloc"].astype(str)
                    + "_"
                    + bg_conc_df["yloc"].astype(str)
                    + "_"
                    + bg_conc_df["width"].astype(str)
                    + "_"
                    + height_col
                    + ".tif"
                ),
                "image-datetime": pd.to_datetime(bg_conc_df["timestamp"], unit="s"),
                "image-latitude": bg_conc_df["lat"].astype(float).values,
                "image-longitude": bg_conc_df["lon"].astype(float).values,
                "image-depth-meters": bg_conc_df["depth"].astype(float).values,
            }
        )
        for src_col, out_col in _optional_fields:
            if src_col in bg_conc_df.columns:
                seg_df[out_col] = bg_conc_df[src_col].astype(float).values
        seg_df["image-annotations"] = bg_conc_df["ID"].values
        logger.info("Processed %d Segments", len(seg_df))

    metadata_df = pd.concat([pd.DataFrame(raw_image_rows), seg_df], ignore_index=True)
    obligatory_cols = ["image-name"] + list(_obligatory_fields)
    extra_cols = [c for c in metadata_df.columns if c not in obligatory_cols]
    metadata_df = metadata_df[obligatory_cols + sorted(extra_cols)]
    if metadata_df.empty:
        raise ValueError(f"preprocessing produced no output rows from {archive}")
    metadata_df.to_csv(dest, index=False)
    logger.info("Wrote %d image metadata rows to %s", len(metadata_df), dest)


def preprocess_date_prefixed_directories(in_files, args, output_dir):
    """Date the PNG images of each directory by the MMDDYY prefix of its name.

    Opens a zip archive whose top-level directories are named with a MMDDYY prefix
    (e.g. 011325_A1). Parses the date from the directory name and assigns it as
    the image datetime for all PNG images in that directory. Writes one metadata
    CSV per directory (workunit) into the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: zip archive containing MMDDYY_<site> subdirectories of PNG images
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]

    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()

    # Group images by workunit (directory)
    by_workunit: dict[str, list[str]] = {}
    for name in names:
        parts = Path(name).parts
        if len(parts) == 2 and parts[1].endswith(".png"):
            by_workunit.setdefault(parts[0], []).append(parts[1])

    if not by_workunit:
        raise ValueError(f"no PNG images found in {archive}")
    for workunit_dir, img_names in by_workunit.items():
        # Parse date from MMDDYY prefix (e.g. "011325" -> 2025-01-13)
        date_str = workunit_dir[:6]
        mm, dd, yy = date_str[:2], date_str[2:4], date_str[4:6]
        year = 2000 + int(yy)
        dt = pd.Timestamp(year=year, month=int(mm), day=int(dd))

        rows = [
            {"image-name": img_name, "image-datetime": dt} for img_name in img_names
        ]
        workunit_name = workunit_name_from_path(Path(workunit_dir))
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, "", "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("writing %d rows to %s", len(rows), out_file)
        pd.DataFrame(rows).to_csv(out_file, index=False)


def preprocess_timestamped_zips(in_files, args, output_dir):
    """Date the TIF images of each zip archive by the timestamp in its file name.

    Iterates over zip archives matched by a glob pattern. Extracts the deployment
    datetime from the archive filename using the pattern YYYYMMDDTHHMMSSz, then
    lists all TIF images inside the zip and assigns that single datetime to every
    image. Writes one metadata CSV per archive (workunit) into the preprocessed metadata
    directory.

    Parameters
    ----------
    in_files:
      glob: glob pattern to find zip archives (e.g. "*.zip")
    """
    _validate_in_files(in_files)
    path, glob_pat = in_files["glob"].parent, in_files["glob"].name
    archives = sorted(Path(path).glob(glob_pat))

    for archive in archives:
        # Extract datetime from filename: e.g. "trap_A_100m_crops-20230105T101500Z-1-001.zip"
        m = re.search(r"(\d{8}T\d{6})Z", archive.name)
        if not m:
            logger.warning("could not extract datetime from filename: %s", archive.name)
            continue
        dt = pd.Timestamp(m.group(1))

        with zipfile.ZipFile(archive) as zf:
            img_names = [n for n in zf.namelist() if n.endswith(".tif")]

        rows = [
            {"image-name": img_name, "image-datetime": dt} for img_name in img_names
        ]
        if not rows:
            raise ValueError(f"preprocessing produced no output rows from {archive}")
        workunit_name = workunit_name_from_path(archive)
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, "", "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("writing %d rows to %s", len(rows), out_file)
        pd.DataFrame(rows).to_csv(out_file, index=False)


def _isiis_parse_start_time_iso(workunit_name: str) -> pd.Timestamp | None:
    """Parse start time from an ISO-like tar name
    (e.g. 20190805T130646 or 20190303200458.484)."""
    try:
        return pd.to_datetime(workunit_name, format="%Y%m%d%H%M%S.%f")
    except Exception:
        pass
    try:
        return pd.Timestamp(workunit_name)
    except Exception:
        return None


_ISIIS_CAMERA_PAT4 = re.compile(
    r"Cam\w+-(\d{2})-(\d{2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})"
)
_ISIIS_CAMERA_PAT2 = re.compile(
    r"Camera_Bottom-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})"
)


def _isiis_parse_start_time_camera(workunit_name: str) -> pd.Timestamp | None:
    """Parse start time from a camera tar name (CamBottom-MM-DD-YYYY-... or Camera_Bottom-MM-DD-YY-...)."""
    m4 = _ISIIS_CAMERA_PAT4.match(workunit_name)
    m2 = _ISIIS_CAMERA_PAT2.match(workunit_name)
    if m4:
        mm, dd, yyyy, hh, mn, ss = m4.groups()
    elif m2:
        mm, dd, yy, hh, mn, ss = m2.groups()
        yyyy = str(2000 + int(yy))
    else:
        return None
    try:
        return pd.Timestamp(f"{yyyy}-{mm}-{dd} {hh}:{mn}:{ss}")
    except Exception:
        return None


_ISIIS_FRAME_DIR_MEMBER = re.compile(r"^(?:\d+\.\d+_)?(\d+)_\d+/.+/.+\.jpg$")
_ISIIS_FRAME_CROP_MEMBER = re.compile(r"_(\d+)_crop_\d+\.png$")
_ISIIS_LABELLED_MEMBER = re.compile(
    r"Cam\w+-(\d{2})-(\d{2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})\.(\d+)_(\d+)_crop_\d+\.png$"
)


def _isiis_extract_frame_dir(
    member_name: str,
) -> tuple[int, str, pd.Timestamp | None] | None:
    """Return (group_key, image_name, None) from a frame-directory tar member path, or None to skip."""
    name = member_name.lstrip("./")
    m = _ISIIS_FRAME_DIR_MEMBER.match(name)
    if not m:
        return None
    return int(m.group(1)), name, None


def _isiis_extract_frame_crop(
    member_name: str,
) -> tuple[int, str, pd.Timestamp | None] | None:
    """Return (group_key, image_name, None) from a frame-crop tar member path, or None to skip."""
    name = member_name.lstrip("./")
    m = _ISIIS_FRAME_CROP_MEMBER.search(name)
    if not m:
        return None
    return int(m.group(1)), name, None


def _isiis_extract_labelled(
    member_name: str,
) -> tuple[int, str, pd.Timestamp | None] | None:
    """Return (group_key, image_name, timestamp) from a labelled tar member path, or None to skip.

    Timestamps are embedded in each image filename rather than in the archive name.
    Pattern: CamTop/CamBottom-MM-DD-YYYY-HH-MM-SS.mmm_NNNN_crop_NNNN.png
    """
    name = member_name.lstrip("./")
    m = _ISIIS_LABELLED_MEMBER.search(name)
    if not m:
        return None
    mm, dd, yyyy, hh, mn, ss, ms, frame = m.groups()
    try:
        ts = pd.Timestamp(f"{yyyy}-{mm}-{dd} {hh}:{mn}:{ss}.{ms}")
    except Exception:
        return None
    return int(frame), name, ts


def _geo_gap_assign(
    df: pd.DataFrame,
    geo_df: pd.DataFrame,
    max_gap_s: float,
    lat_col: str = "lat",
    lon_col: str = "lon",
    depth_col: str = "depth",
    context: str = "",
) -> None:
    """Vectorized nearest-neighbour geo assignment into *df* in-place.

    Performs a single ``get_indexer`` call over all rows of *df* and writes
    ``image-latitude``, ``image-longitude``, and ``image-depth-meters``
    columns back to *df*.

    Rows whose nearest match exceeds *max_gap_s* seconds are handled in two ways
    depending on where the image timestamp falls relative to the geo series:

    - **Within the series range** (between first and last geo fix): geo fields
      are left empty and a warning is logged. This covers mid-deployment GPS
      dropouts where omitting the field is preferable to carrying a stale value.
    - **Outside the series range** (before the first or after the last geo fix):
      a warning is logged, and if *every* image is out of range a
      ``ValueError`` is raised, since that usually indicates a file mismatch or
      incorrect date configuration rather than a transient data-quality issue.
    """
    prefix = f"{context}: " if context else ""
    dt_index = pd.DatetimeIndex(df["image-datetime"])
    idxs = geo_df.index.get_indexer(dt_index, method="nearest")
    gaps = np.abs((geo_df.index[idxs] - dt_index).total_seconds().to_numpy())
    beyond = gaps > max_gap_s
    if beyond.any():
        out_of_range = (dt_index < geo_df.index[0]) | (dt_index > geo_df.index[-1])
        oor = beyond & out_of_range
        if oor.any():
            oor_pos = int(np.where(oor)[0][0])
            logger.warning(
                "%s%d images fall outside the geo data range [%s, %s] by more "
                "than %s s (e.g., image at %s, nearest geo match at %s, gap %.1f s).",
                prefix,
                int(oor.sum()),
                geo_df.index[0],
                geo_df.index[-1],
                max_gap_s,
                dt_index[oor_pos],
                geo_df.index[idxs[oor_pos]],
                gaps[oor_pos],
            )
            if int(oor.sum()) == len(dt_index):
                raise ValueError(
                    "all images fall outside the geo data range, stopping "
                    "as this likely indicates a larger underlying issue"
                )
        n_skipped = int(beyond.sum())
        example_pos = int(np.where(beyond)[0][0])
        logger.warning(
            "%s%d images have no geo match within %s s, leaving geo fields empty"
            " (e.g., image at %s, nearest geo match at %s, gap %.1f s).",
            prefix,
            n_skipped,
            max_gap_s,
            dt_index[example_pos],
            geo_df.index[idxs[example_pos]],
            gaps[example_pos],
        )
    valid = ~beyond
    geo_rows = geo_df.iloc[idxs[valid]]
    df.loc[valid, "image-latitude"] = geo_rows[lat_col].values
    df.loc[valid, "image-longitude"] = geo_rows[lon_col].values
    df.loc[valid, "image-depth-meters"] = geo_rows[depth_col].values


def _process_isiis_archive(
    archive: Path,
    parse_start_time,  # None when timestamps come from per-image filenames
    extract_group,
    geo_df: "pd.DataFrame | None",
    output_dir: Path,
    max_gap_s: float = 10,
    num_bundles: int | None = None,
) -> None:
    if archive.stat().st_size < 256:
        logger.warning("archive %s is empty, skipping...", archive)
        return

    workunit_name = workunit_name_from_path(archive)

    start_time = None
    if parse_start_time is not None:
        start_time = parse_start_time(workunit_name)
        if start_time is None:
            raise ValueError(f"could not parse datetime from tar name: {archive.name}")

    # Collect (group_key, image_name, optional_timestamp) triples.
    # For the labelled variant each image carries its own timestamp; for the others
    # all images share the archive-level start_time (per-image timestamp is None).
    groups: list[int] = []
    image_names: list[str] = []
    image_timestamps: list[pd.Timestamp | None] = []
    try:
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                result = extract_group(member.name)
                if result is None:
                    continue
                group_key, image_name, img_ts = result
                groups.append(group_key)
                image_names.append(image_name)
                image_timestamps.append(img_ts)
    except Exception as e:
        e.add_note(f"Failed to read from archive {archive}")
        raise

    if not image_names:
        raise ValueError(f"no matching images found in {archive.name}")

    if parse_start_time is None:
        if image_timestamps[0] is None:
            raise ValueError("no timestamps from file names available")
        datetime_col: pd.DatetimeIndex | pd.Timestamp = pd.DatetimeIndex(
            image_timestamps
        )
    else:
        datetime_col = start_time  # type: ignore[assignment]

    df = pd.DataFrame({"image-name": image_names, "image-datetime": datetime_col})

    if (
        geo_df is not None
        and isinstance(geo_df.index, pd.DatetimeIndex)
        and geo_df.index.tz is not None
    ):
        df["image-datetime"] = df["image-datetime"].dt.tz_localize(geo_df.index.tz)

    # Vectorized geo lookup (single get_indexer call)
    if geo_df is not None:
        _geo_gap_assign(
            df,
            geo_df,
            max_gap_s,
            lat_col="Latitude",
            lon_col="Longitude",
            depth_col="Depth",
            context=archive.name,
        )

    if num_bundles is None:
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, "", "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("writing %d rows to %s", len(df), out_file)
        df.to_csv(out_file, index=False)
    else:
        sorted_keys = sorted(set(groups))
        chunk_size = math.ceil(len(sorted_keys) / num_bundles)
        chunks = [
            sorted_keys[i : i + chunk_size]
            for i in range(0, len(sorted_keys), chunk_size)
        ]
        key_to_chunk = {k: i for i, chunk in enumerate(chunks) for k in chunk}
        chunk_indices = np.array([key_to_chunk[g] for g in groups])
        for i, chunk in enumerate(chunks):
            bundle_name = f"{chunk[0]:04d}-{chunk[-1]:04d}"
            mask = chunk_indices == i
            chunk_df = df.iloc[mask]
            out_file = preprocessed_metadata_path(
                output_dir, workunit_name, bundle_name, "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            logger.debug(
                "writing bundle %s: %d rows to %s", bundle_name, len(chunk_df), out_file
            )
            chunk_df.to_csv(out_file, index=False)


def preprocess_isiis(in_files, args, output_dir):
    """Preprocess ISIIS data for use with the generic reader.

    Handles three archive layouts, selected via args["variant"].
    Iterates over tar.gz archives; for each archive the timestamp is either parsed from the
    archive filename (jpeg-frame-dirs, png-frame-crops) or from each image filename
    (labelled sets) and assigned
    to all images in that archive. Optionally, if a geo CSV is provided, lat/lon/depth are
    interpolated from it by nearest-neighbour lookup on the image timestamp. Writes one
    metadata CSV per archive (workunit) into the preprocessed metadata directory.

    Variant differences:
    - jpeg-frame-dirs: timestamp parsed as ISO timestamp from tar name; images matched by path
      pattern NNNN_NNN/seg/img.jpg where the leading integers are frame and crop
      counters; .jpg images.
    - png-frame-crops: timestamp parsed from CamBottom-MM-DD-YYYY-... or
      Camera_Bottom-MM-DD-YY-... tar name; images matched by _NNNN_crop_N.png suffix
      where the integers are frame and crop counters; .png images.
    - labelled: no timestamp in the tar name; each image carries its own timestamp
      embedded in the filename as CamTop/CamBottom-MM-DD-YYYY-HH-MM-SS.mmm_NNNN_crop_NNNN.png;
      geo interpolation uses per-image timestamps. .png images.

    Parameters
    ----------
    in_files:
      glob: glob pattern to find tar.gz archives
      csv-file: (optional) CSV with Time, Depth, Latitude, Longitude for geo-interpolation
    args:
      variant: "jpeg-frame-dirs", "png-frame-crops", or "labelled" — selects filename parsing and image
        extraction logic
      max-geo-gap-seconds: maximum allowed gap in seconds between an image timestamp
        and its nearest geo row (default: 10). Images within the geo series range but
        beyond this threshold have geo fields left empty (warning logged). Images outside
        the series range by more than this threshold also have geo fields left empty
        (warning logged); if *every* image is outside the range, a ValueError is raised,
        since that usually indicates a file mismatch or incorrect date configuration.
      bundles-per-archive: (optional) number of output bundles to split each archive into.
        When set, the unique group keys are divided as evenly as possible into this many
        chunks and one metadata CSV is written per chunk instead of a single metadata CSV
        for the whole archive. Use this for tarballs that contain too many files to process
        as a single bundle. Requires split-from-preprocessed = true in [generic.bundle]
        for the image set.
    """
    variant = args["variant"]
    if variant == "jpeg-frame-dirs":
        parse_start_time = _isiis_parse_start_time_iso
        extract_group = _isiis_extract_frame_dir
    elif variant == "png-frame-crops":
        parse_start_time = _isiis_parse_start_time_camera
        extract_group = _isiis_extract_frame_crop
    elif variant == "labelled":
        parse_start_time = None
        extract_group = _isiis_extract_labelled
    else:
        raise ValueError(
            f"Unknown ISIIS variant: {variant!r}. Expected 'jpeg-frame-dirs', "
            "'png-frame-crops', or 'labelled'."
        )

    _validate_in_files(in_files)
    path, glob_pat = in_files["glob"].parent, in_files["glob"].name
    archives = sorted(Path(path).glob(glob_pat))
    max_gap_s = args.get("max-geo-gap-seconds", 10)

    num_bundles = args.get("bundles-per-archive")
    if num_bundles is not None and num_bundles < 1:
        raise ValueError(
            f"bundles-per-archive must be a positive integer, got {num_bundles!r}"
        )

    geo_df = None
    if "csv-file" in in_files:
        geo_df = pd.read_csv(in_files["csv-file"], parse_dates=["Time"])
        geo_df = (
            geo_df.sort_values("Time").drop_duplicates(subset="Time").set_index("Time")
        )

    process_fn = partial(
        _process_isiis_archive,
        parse_start_time=parse_start_time,
        extract_group=extract_group,
        geo_df=geo_df,
        output_dir=output_dir,
        max_gap_s=max_gap_s,
        num_bundles=num_bundles,
    )
    workers = min(len(archives), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_fn, archive): archive for archive in archives}
        failures = _ConsecutiveFailureTracker(item_desc="archive")
        for future in as_completed(futures):
            archive = futures[future]
            try:
                future.result()
                failures.reset()
            except Exception as e:
                try:
                    failures.record_failure(f"archive {archive.name}", e)
                except TooManySuccessiveFailures:
                    for pending in futures:
                        pending.cancel()
                    raise
        failures.log_summary()


def preprocess_folder_deployments_xlsx(in_files, args, output_dir):
    """Preprocess image folders described by a per-folder deployment Excel sheet.

    Opens a zip archive that contains an Excel file and per-sample image directories.
    Reads the Excel file (header on row 3) for per-folder deployment metadata: lat,
    lon, depth, datetime, and image resolution (µm/pixel). For each folder, lists
    matching TIFF images directly from the outer zip and writes a metadata CSV with
    all per-image fields populated from the Excel row. Writes one CSV per sample
    folder (workunit) into the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: zip file containing one directory with the xlsx and one sub-directory
        of TIFF images per folder listed in it
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]

    with zipfile.ZipFile(archive) as zf:
        xlsx_name = next(n for n in zf.namelist() if n.endswith(".xlsx"))
        with zf.open(xlsx_name) as f:
            xlsx_data = f.read()
        all_names = zf.namelist()

    df = pd.read_excel(io.BytesIO(xlsx_data), header=2)
    # Columns: Folder name, Lon, Lat, Time of Deployment (UTC), Depth, Image Resolution (µm/pixel), ...

    for _, row in df.iterrows():
        folder_name = row["Folder name"]
        if not isinstance(folder_name, str):
            continue
        lon = float(row["Lon"])
        lat = float(row["Lat"])
        depth_m = float(str(row["Depth"]).split()[0])
        pixel_mag = float(row["Image Resolution (µm/pixel)"])
        dt_str = str(row["Time of Deployment (UTC)"]).replace(";", " ")
        dt = pd.to_datetime(dt_str, dayfirst=True).tz_localize("UTC")

        img_names = [
            Path(n).name
            for n in all_names
            if not n.startswith("._")
            and n.endswith(".tiff")
            and Path(n).parts[-2] == folder_name
        ]
        if not img_names:
            raise ValueError(
                f"no TIFF images found for folder {folder_name} in {archive}"
            )
        rows = [
            {
                "image-name": img_name,
                "image-datetime": dt,
                "image-latitude": lat,
                "image-longitude": lon,
                "image-depth-meters": depth_m,
                "image-pixel-size-um": pixel_mag,
            }
            for img_name in img_names
        ]

        out_file = preprocessed_metadata_path(
            output_dir, folder_name, "", "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("writing %d rows to %s", len(rows), out_file)
        pd.DataFrame(rows).to_csv(out_file, index=False)


_ECOTAXA_MISSION_DT_PAT = re.compile(
    r"ecotaxa_[^_]+_(\d{4}-\d{2}-\d{2})T(\d{2})[_-](\d{2})[_-](\d{2})"
)


def preprocess_station_zips_with_metadata_csv(in_files, args, output_dir):
    """Preprocess one zip per sampling station, each with a Metadata.csv per image.

    Opens an outer zip containing one inner zip per sampling station. For each
    station zip, reads a Metadata.csv with per-image datetime, lat, lon and depth,
    and constructs image-name paths relative to the station subdirectory. Some
    station zips (e.g. the manually reviewed subset) additionally carry a `Label`
    column with a class annotation per image; when present it becomes the row's
    `image-annotations` label. Writes one metadata CSV per station (workunit) into
    the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: Outer zip containing one inner zip per station
    """
    _validate_in_files(in_files)
    outer_archive = in_files["zip-file"]
    with zipfile.ZipFile(outer_archive) as outer_zf:
        station_zips = [n for n in outer_zf.namelist() if n.endswith(".zip")]
        if not station_zips:
            raise ValueError(f"no station zip archives found in {outer_archive}")
        for station_zip_name in station_zips:
            workunit_name = Path(
                station_zip_name
            ).stem  # used for preprocessed metadata path
            # Read Metadata.csv from the inner zip, auto-detecting the subdirectory
            with zipfile.ZipFile(
                io.BytesIO(outer_zf.read(station_zip_name))
            ) as inner_zf:
                csv_path = next(
                    (n for n in inner_zf.namelist() if n.endswith("Metadata.csv")), None
                )
                if csv_path is None:
                    logger.warning("no Metadata.csv found in %s", station_zip_name)
                    continue
                subdir = str(Path(csv_path).parent)
                df = pd.read_csv(io.BytesIO(inner_zf.read(csv_path)))

            df["image-name"] = subdir + "/" + df["Filename"] + ".tif"
            df["image-datetime"] = pd.to_datetime(
                df["Time"], format="mixed", dayfirst=True
            )
            df = df.rename(columns={"Lat": "image-latitude", "Long": "image-longitude"})
            df["image-depth-meters"] = df["Depth(m)"]
            out_cols = [
                "image-name",
                "image-datetime",
                "image-latitude",
                "image-longitude",
                "image-depth-meters",
            ]
            if "Label" in df.columns:
                df["image-annotations"] = df["Label"]
                out_cols.append("image-annotations")
            out_file = preprocessed_metadata_path(
                output_dir, workunit_name, "", "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            df[out_cols].to_csv(out_file, index=False)
            logger.debug("wrote %d rows to %s", len(df), out_file)


def preprocess_objectid_timestamped_images(in_files, args, output_dir):
    """Date images by the MongoDB ObjectID at the end of their file names.

    Opens a zip archive structured as workunit/taxon/image.jpg. For each JPG,
    derives the image datetime by decoding the MongoDB ObjectID embedded in the
    filename stem (last 24-character hex suffix): the first 4 bytes encode a Unix
    timestamp in seconds. The taxon directory becomes the label via
    ``parent-as-label``. Writes one metadata CSV per workunit directory into the
    preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: zip archive containing taxon directories of JPG images
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]
    rows_by_workunit: dict[str, list[dict]] = {}
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name.endswith("/") or not name.lower().endswith(".jpg"):
                continue
            parts = Path(name).parts
            if len(parts) < 3:
                continue
            stem = Path(name).stem
            objectid_hex = stem.rsplit("_", 1)[-1]
            if len(objectid_hex) != 24:
                continue
            timestamp_seconds = int(objectid_hex[:8], 16)
            dt = pd.Timestamp(timestamp_seconds, unit="s", tz="UTC")
            # image-name must be relative to the workunit directory (strip workunit prefix)
            image_name = str(Path(*parts[1:]))
            rows_by_workunit.setdefault(parts[0], []).append(
                {
                    "image-name": image_name,
                    "image-datetime": dt,
                }
            )
    if not rows_by_workunit:
        raise ValueError(f"no valid images found in {archive}")
    for workunit_dir, rows in rows_by_workunit.items():
        workunit_name = workunit_name_from_path(Path(workunit_dir))
        out_file = preprocessed_metadata_path(
            output_dir, workunit_name, "", "metadata.csv"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_file, index=False)
        logger.debug("wrote %d rows to %s", len(rows), out_file)


def preprocess_ecotaxa_mission_zips(in_files, args, output_dir):
    """Date the images of per-mission EcoTaxa export zips by the zip names.

    Opens an outer zip containing one inner zip per mission (named with a
    _corrected.zip suffix). Parses the mission datetime from the inner zip's
    filename (``ecotaxa_<site>_<YYYY-MM-DD>T<HH>_<MM>_<SS>…``). Lists
    all JPG images from the inner zip (excluding macOS metadata entries) and
    assigns the single mission datetime to every image. Writes one metadata CSV
    per mission (workunit) into the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: Outer zip containing inner per-mission corrected zips
    """
    _validate_in_files(in_files)
    outer_archive = in_files["zip-file"]
    with zipfile.ZipFile(outer_archive) as outer_zf:
        inner_zip_names = [
            n
            for n in outer_zf.namelist()
            if n.endswith("_corrected.zip") and not n.startswith("__MACOSX")
        ]
        if not inner_zip_names:
            raise ValueError(
                f"no _corrected.zip inner archives found in {outer_archive}"
            )
        for inner_zip_name in inner_zip_names:
            stem = Path(inner_zip_name).stem
            m = _ECOTAXA_MISSION_DT_PAT.search(stem)
            if not m:
                logger.warning(
                    "could not parse datetime from zip name: %s", inner_zip_name
                )
                continue
            date_str, hh, mm, ss = m.groups()
            mission_dt = pd.Timestamp(f"{date_str}T{hh}:{mm}:{ss}")
            workunit_name = workunit_name_from_path(Path(stem))
            with zipfile.ZipFile(io.BytesIO(outer_zf.read(inner_zip_name))) as inner_zf:
                img_names = sorted(
                    [
                        Path(n).name
                        for n in inner_zf.namelist()
                        if not n.endswith("/")
                        and not n.startswith("__MACOSX")
                        and n.lower().endswith(".jpg")
                    ]
                )

            if not img_names:
                raise ValueError(f"no JPG images found in {inner_zip_name}")
            rows = [
                {"image-name": img_name, "image-datetime": mission_dt}
                for img_name in img_names
            ]
            out_file = preprocessed_metadata_path(
                output_dir, workunit_name, "", "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out_file, index=False)
            logger.debug("wrote %d rows to %s", len(rows), out_file)


def preprocess_flowcam_sample_table(in_files, args, output_dir):
    """Write per-bundle defaults from a FlowCAM per-sample csv, and split annotations.

    The archive contains a csv file with one row per sample
    bundle, providing deployment metadata (lat, lon, depth, pixel resolution).
    Date information (year/month/day) is encoded in the bundle directory name
    and is extracted directly from image filenames by the generic reader via
    ``metadata-from-filename``.
    This function writes a ``bundle_defaults_metadata.toml`` file.

    An archive may also hold one annotation csv (``annotations-csv-file``) with a
    manually validated ``Class`` for some of its particles, keyed by particle
    ``Id`` (``<bundle_name>_<item>``) and sample ``Label`` (the bundle name). It is
    split into one ``annotations.csv`` per bundle, with columns ``image-name``
    (``Id`` plus ".jpg") and ``Class``, for ``[generic.bundle.meta.annotations]``
    with ``metadata-location = "preprocessed"``.

    Parameters
    ----------
    in_files:
      zip-file: Path to zip
    args:
      csv-file: Path to metadata csv file within zip file
      annotations-csv-file: Optional path to per-particle annotation csv within
        zip file
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]
    csv_file = args["csv-file"]

    with zipfile.ZipFile(archive) as zf:
        with zf.open(csv_file) as f:
            df = pd.read_csv(f)

    df = df.rename(columns={"resolution (um pixel-1)": "resolution(um pixel-1)"})

    expected_columns = {
        "Label",
        "LocationLatitude(degreesN)",
        "LocationLongitude(degreesE)",
        "LocationDepth(m)",
        "resolution(um pixel-1)",
    }
    require_columns(df, expected_columns, f"CSV {csv_file}")

    bdm: dict = {}
    for i, row in df.iterrows():
        try:
            bundle_name = bundle_name_from_path(Path(row["Label"]))
            entry = {
                "image-latitude": float(row["LocationLatitude(degreesN)"]),
                "image-longitude": float(row["LocationLongitude(degreesE)"]),
                "image-depth-meters": float(row["LocationDepth(m)"]),
                "image-pixel-size-um": float(row["resolution(um pixel-1)"]),
            }
        except (ValueError, TypeError) as e:
            logger.warning("skipping row %d in %s: %s", i, csv_file, e)
            continue
        bdm[bundle_name] = entry

    if not bdm:
        raise ValueError(f"preprocessing produced no bundle metadata from {archive}")

    out_file = preprocessed_metadata_path(
        output_dir, "", "", "bundle_defaults_metadata.toml"
    )
    Path(out_file.parent).mkdir(parents=True, exist_ok=True)
    out_file.write_text(tomlkit.dumps(bdm))
    logger.debug(
        "wrote bundle_defaults_metadata.toml with %d entries to %s", len(bdm), out_file
    )

    if annotations_csv_file := args.get("annotations-csv-file"):
        _split_particle_annotations(archive, annotations_csv_file, output_dir)


def _split_particle_annotations(
    archive: Path, annotations_csv_file: str, output_dir: Path
) -> None:
    """Write one ``annotations.csv`` per bundle named in the shared annotation csv.

    The files go below the csv's top-level directory, which has to be the workunit
    holding the bundles: the reader takes a missing annotation file for an unlabelled
    bundle, so files written anywhere else would leave the set without a single
    annotation. A csv naming no bundle of that directory is therefore an error.
    """
    workunit_dir = Path(annotations_csv_file).parts[0]
    workunit_name = workunit_name_from_path(Path(workunit_dir))
    with zipfile.ZipFile(archive) as zf:
        with zf.open(annotations_csv_file) as f:
            annotations_df = pd.read_csv(f)
        bundle_dirs = {
            parts[1]
            for parts in (Path(name).parts for name in zf.namelist())
            if len(parts) > 1 and parts[0] == workunit_dir
        }
    require_columns(
        annotations_df, {"Id", "Label", "Class"}, f"CSV {annotations_csv_file}"
    )

    unassigned = annotations_df["Label"].isna()
    if unassigned.any():
        logger.warning(
            "%s: dropping %d row(s) without the 'Label' that names their bundle",
            annotations_csv_file,
            unassigned.sum(),
        )
        annotations_df = annotations_df[~unassigned]

    # an all-digit `Id` column reads as int64
    annotations_df = annotations_df.assign(
        **{"image-name": annotations_df["Id"].astype(str) + ".jpg"}
    )

    groups = {str(label): group for label, group in annotations_df.groupby("Label")}
    missing = sorted(set(groups) - bundle_dirs)
    if groups and len(missing) == len(groups):
        raise ValueError(
            f"none of the {len(groups)} bundle(s) named in the 'Label' column of "
            f"{annotations_csv_file} is a directory of {workunit_dir!r} in "
            f"{archive.name}, e.g. {missing[0]!r}. The per-bundle annotation files "
            "are written below the csv's top-level directory, so that has to be "
            "the workunit holding the bundles."
        )
    if missing:
        logger.warning(
            "%s: %d bundle(s) named in 'Label' are not in %s, e.g. %r; not "
            "writing annotation files for them",
            annotations_csv_file,
            len(missing),
            archive.name,
            missing[0],
        )

    for label in sorted(set(groups) - set(missing)):
        out_file = preprocessed_metadata_path(
            output_dir,
            workunit_name,
            bundle_name_from_path(Path(label)),
            "annotations.csv",
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        groups[label][["image-name", "Class"]].to_csv(out_file, index=False)
    logger.debug(
        "wrote %d per-bundle annotation file(s) from %s to %s",
        len(groups) - len(missing),
        annotations_csv_file,
        output_dir / workunit_name,
    )


def preprocess_flowcam_station_zips_xlsx(in_files, args, output_dir):
    """Preprocess one FlowCAM zip per station with station metadata in an Excel sheet.

    Opens an outer zip containing an Excel file with per-station deployment
    metadata (datetime, lat, lon, depth) and one inner zip per station. For each
    station, looks up the deployment metadata from the Excel table by station
    folder name, reads the particle-level metadata CSV from the inner zip for
    image filenames, and merges the station-level fields onto every row. Writes
    one metadata CSV per station (workunit) into the preprocessed metadata directory.

    Parameters
    ----------
    in_files:
      zip-file: outer zip archive
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]

    with zipfile.ZipFile(archive) as outer_zf:
        # Read Excel for station-level metadata
        xlsx_name = next(n for n in outer_zf.namelist() if n.endswith(".xlsx"))
        df_excel = pd.read_excel(io.BytesIO(outer_zf.read(xlsx_name)), sheet_name=0)

        station_meta = {}
        for _, row in df_excel.iterrows():
            sf = row.get("station_folder")
            if not isinstance(sf, str):
                continue
            try:
                dt = pd.Timestamp(
                    year=int(row["year"]),
                    month=int(row["month"]),
                    day=int(row["day"]),
                    hour=int(row["hour"]),
                    minute=int(row["min"]),
                    second=int(row["sec"]),
                )
            except Exception:
                logger.warning("could not parse datetime for station: %s", sf)
                continue
            lon = float(row["longitude"])
            if lon > 180:
                lon -= 360
            station_meta[sf] = {
                "image-datetime": dt,
                "image-latitude": float(row["latitude"]),
                "image-longitude": lon,
                "image-depth-meters": float(row["depth (m)"]),
            }

        # Iterate over inner station zips
        inner_zips = [n for n in outer_zf.namelist() if n.endswith(".zip") and "/" in n]
        if not inner_zips:
            raise ValueError(f"no inner station zip archives found in {archive}")
        for inner_zip_name in inner_zips:
            station_name = Path(inner_zip_name).stem
            meta = station_meta.get(station_name.upper())
            if meta is None:
                # Excel may have a spurious _P1 suffix when only one part exists
                meta = station_meta.get(station_name + "_P1")
            if meta is None:
                logger.warning("no Excel metadata for station: %s", station_name)
                continue

            # Read particle CSV from inner zip
            with zipfile.ZipFile(io.BytesIO(outer_zf.read(inner_zip_name))) as inner_zf:
                csv_name = f"{station_name}/{station_name}_metadata.csv"
                df = pd.read_csv(io.BytesIO(inner_zf.read(csv_name)))

            # image-name relative to extracted zip root: "station_name/filename.tiff"
            df["image-name"] = station_name + "/" + df["segmented_file"]
            for col, val in meta.items():
                df[col] = val

            workunit_name = workunit_name_from_path(Path(inner_zip_name))
            out_file = preprocessed_metadata_path(
                output_dir, workunit_name, "", "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            df[
                [
                    "image-name",
                    "image-datetime",
                    "image-latitude",
                    "image-longitude",
                    "image-depth-meters",
                ]
            ].to_csv(out_file, index=False)
            logger.debug("wrote %d rows to %s", len(df), out_file)


def preprocess_sample_zips_xlsx(in_files, args, output_dir):
    """Preprocess one zip of TIF crops per sample with sample metadata in an Excel sheet.

    Opens an outer zip containing an Excel file (header on row 2) with per-sample
    deployment metadata (lat, lon, depth, datetime, resolution in pixels/mm) and
    one inner zip per sample. Reads the Excel table indexed by sample identifier,
    then for each inner zip lists TIF images, derives the identifier by stripping
    the _crops_color suffix from the zip stem, looks up the corresponding metadata
    row, and converts resolution to µm/pixel (1000 / pixels_per_mm). Writes one
    metadata CSV per sample (workunit) into the preprocessed metadata directory.

    A trap collects from deployment to recovery, usually across two or more
    calendar days, so ``image-datetime`` is only the deployment date.

    Parameters
    ----------
    in_files:
      zip-file: Outer zip containing xlsx metadata and inner zip archives per sample
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]

    with zipfile.ZipFile(archive) as outer_zf:
        xlsx_name = next(n for n in outer_zf.namelist() if n.endswith(".xlsx"))
        with outer_zf.open(xlsx_name) as f:
            xlsx_data = f.read()

        df = pd.read_excel(io.BytesIO(xlsx_data), header=1)
        # Columns: Name/Identifier, Latitude[deg], Longitude[deg], Depth[m],
        #          Deployment [UTC], Resolution [number of pixels per mm], ...

        meta_by_id = {}
        for _, row in df.iterrows():
            ident = row["Name/Identifier"]
            if not isinstance(ident, str):
                continue
            meta_by_id[ident] = {
                "lat": float(row["Latitude[deg]"]),
                "lon": float(row["Longitude[deg]"]),
                "depth_m": float(row["Depth[m]"]),
                "dt": pd.Timestamp(row["Deployment [UTC]"])
                .tz_localize("UTC")
                .normalize(),
                "pixel_mag": 1000.0
                / float(row["Resolution [number of pixels per mm]"]),
            }

        inner_zips = [n for n in outer_zf.namelist() if n.endswith(".zip")]
        for inner_zip_name in inner_zips:
            inner_stem = Path(inner_zip_name).stem  # e.g. "XX01_T01_20m_crops_color"
            ident = re.sub(r"_[Cc]rops_color$", "", inner_stem)
            meta = meta_by_id.get(ident)
            if meta is None:
                logger.warning("no metadata found for identifier: %s", ident)
                continue

            with outer_zf.open(inner_zip_name) as f:
                inner_data = f.read()
            with zipfile.ZipFile(io.BytesIO(inner_data)) as inner_zf:
                img_names = [n for n in inner_zf.namelist() if n.endswith(".tif")]
            if not img_names:
                raise ValueError(f"no TIF images found in {inner_zip_name}")

            rows = [
                {
                    "image-name": img_name,
                    "image-datetime": meta["dt"],
                    "image-latitude": meta["lat"],
                    "image-longitude": meta["lon"],
                    "image-depth-meters": meta["depth_m"],
                    "image-pixel-size-um": meta["pixel_mag"],
                }
                for img_name in img_names
            ]
            out_file = preprocessed_metadata_path(
                output_dir, inner_stem, "", "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            logger.debug("writing %d rows to %s", len(rows), out_file)
            pd.DataFrame(rows).to_csv(out_file, index=False)


# Regex to parse YYYYMMDDHHMMSS (14 digits) from ISIIS image filenames.
# Matches both "Plankton_YYYYMMDDHHMMSS" and "Dataset3_YYYYMMDDHHMMSS" patterns.
_ISIIS_IMAGE_DT = re.compile(r"(?:Plankton|Dataset3)_(\d{14})")
# Optional classification prefix before Plankton_ (e.g. "hydro_Plankton_…")
_ISIIS_CLS_PLANKTON = r"^([A-Za-z][A-Za-z0-9]*)_Plankton_"
# Classification prefix before Dataset3_ (e.g. "scyphomedusa_Dataset3_…")
_ISIIS_CLS_DATASET3 = r"^([A-Za-z][A-Za-z0-9]*)_Dataset3_"
# "Gelatinous Zooplankton" archives, but not "Non-gelatinous", "Non gelatinous" or
# "NonGelatinous" ones
_ISIIS_GELATINOUS = re.compile(r"(?<![a-z])(?<!non[ _-])gelatinous", re.I)


def _parse_isiis_image_datetime(basename: str) -> pd.Timestamp | None:
    """Parse UTC datetime from an ISIIS image basename (14-digit YYYYMMDDHHMMSS)."""
    m = _ISIIS_IMAGE_DT.search(basename)
    if not m:
        return None
    try:
        return pd.Timestamp(m.group(1), tz="UTC")
    except Exception:
        return None


def _build_geo_index(
    df: pd.DataFrame,
    ts_col: str,
    lat_col: str,
    lon_col: str,
    depth_col: str,
    ts_unit: Literal["D", "s", "ms", "us", "ns"] = "s",
) -> pd.DataFrame:
    """Build a UTC-indexed geo DataFrame from a physical-data CSV fragment."""
    geo = pd.DataFrame(
        {
            "lat": pd.to_numeric(df[lat_col], errors="coerce"),
            "lon": pd.to_numeric(df[lon_col], errors="coerce"),
            "depth": pd.to_numeric(df[depth_col], errors="coerce"),
        }
    )
    geo.index = pd.to_datetime(df[ts_col], unit=ts_unit, utc=True)
    return geo.dropna()


def _median_utc_offset_hours(diffs: list[pd.Series]) -> int | None:
    """Round the median of local-minus-UTC timedelta diffs to whole hours.

    *diffs* is a list of per-CSV-fragment Series of (local_time - utc_time)
    timedeltas. Returns None if no diffs were collected.
    """
    if not diffs:
        return None
    combined = pd.concat(diffs)
    if combined.empty:
        return None
    return int(round(pd.Timedelta(combined.median()).total_seconds() / 3600))


def _shift_local_datetimes_to_utc(
    datetimes: list[pd.Timestamp], utc_offset_hours: int
) -> list[pd.Timestamp] | pd.DatetimeIndex:
    """Shift timestamps naively labelled as UTC by *utc_offset_hours* to true UTC.

    Image filenames encode local time but ``_parse_isiis_image_datetime`` labels
    the parsed value as UTC; this strips that label, subtracts the derived
    offset, and re-attaches the UTC label.
    """
    if utc_offset_hours == 0:
        return datetimes
    return (
        pd.DatetimeIndex(datetimes).tz_localize(None)
        - pd.Timedelta(hours=utc_offset_hours)
    ).tz_localize("UTC")


class _ConsecutiveFailureTracker:
    """Tracks consecutive per-item failures across a preprocessing loop.

    Call ``record_failure`` from an ``except`` clause and ``reset`` on success.
    ``record_failure`` raises ``TooManySuccessiveFailures`` once *max_consecutive*
    failures happen in a row; a success in between resets the streak.
    """

    def __init__(self, max_consecutive: int = 3, item_desc: str = "bundle") -> None:
        self.max_consecutive = max_consecutive
        self.item_desc = item_desc
        self.num_consecutive = 0
        self.num_total = 0

    def reset(self) -> None:
        self.num_consecutive = 0

    def record_failure(self, description: str, exc: Exception) -> None:
        self.num_consecutive += 1
        self.num_total += 1
        logger.warning(
            "Failed to preprocess %s (%d consecutive): %s",
            description,
            self.num_consecutive,
            exc,
        )
        if self.num_consecutive >= self.max_consecutive:
            raise TooManySuccessiveFailures(
                f"At least {self.num_consecutive} {self.item_desc}s failed"
                " consecutively, stopping early."
            ) from exc

    def log_summary(self) -> None:
        if self.num_total:
            logger.warning(
                "Finished preprocessing with %d failed %s(s).",
                self.num_total,
                self.item_desc,
            )


def preprocess_isiis_nested_image_zips(in_files, args, output_dir):
    """Preprocess an ISIIS archive of nested Images.zip bundles and physall csvs.

    The outer ZIP contains nested Images.zip bundles (one per taxonomic group per
    day/night period) together with per-period physical-data CSVs that hold 6 Hz
    lat/lon/depth measurements.  This function:

    1. Reads all ``*physall*.csv`` files inside the outer ZIP and builds a
       UTC-indexed geo lookup table (nearest-neighbour on Unix timestamp).
    2. Iterates every inner ``Images.zip``; for each ``.tif`` member it parses the
       image datetime from the filename, looks up the nearest geo row, and records
       a metadata row.
    3. Writes one ``metadata.csv`` per inner bundle ZIP into the preprocessed metadata
       directory (bundle-name-depth=3).

    The physical-data CSVs contain both ``Unixtime`` (UTC epoch seconds) and
    ``central`` (local datetime string).  Image filenames encode local time, not UTC.
    The UTC offset is derived by subtracting the UTC datetime implied by ``Unixtime``
    from the naive ``central`` datetime, then applied to shift parsed image datetimes
    to UTC before geo matching.

    Parameters
    ----------
    in_files:
      glob: glob pattern locating the outer ZIP archive(s) (e.g. ``raw/*.zip``)
    args:
      max-geo-gap-seconds: maximum allowed gap in seconds between an image timestamp
        and its nearest geo row (default: 10). Images within the geo series range but
        beyond this threshold have geo fields left empty (warning logged). Images outside
        the series range by more than this threshold also have geo fields left empty
        (warning logged); if *every* image is outside the range, a ValueError is raised,
        since that usually indicates a file mismatch or incorrect date configuration.
    """
    _validate_in_files(in_files)
    path, glob_pat = in_files["glob"].parent, in_files["glob"].name
    archives = sorted(Path(path).glob(glob_pat))
    max_gap_s = args.get("max-geo-gap-seconds", 10)

    failures = _ConsecutiveFailureTracker()
    for archive in archives:
        workunit_name = workunit_name_from_path(archive)

        with zipfile.ZipFile(archive) as outer_zf:
            # ── Build geo lookup from all physical-data CSVs ──────────────────
            phys_names = [
                n
                for n in outer_zf.namelist()
                if "physall" in n.lower() and n.endswith(".csv")
            ]
            if not phys_names:
                logger.warning(
                    "no physical-data CSV found in %s; skipping", archive.name
                )
                continue

            geo_frames = []
            offset_diffs: list[pd.Series] = []
            for phys_name in phys_names:
                with outer_zf.open(phys_name) as f:
                    df = pd.read_csv(f)
                df.columns = df.columns.str.strip()
                if "Unixtime" not in df.columns:
                    logger.warning("no Unixtime column in %s; skipping", phys_name)
                    continue
                if "central" in df.columns and {"Year", "Month", "Day"}.issubset(
                    df.columns
                ):
                    utc_naive = pd.to_datetime(
                        df["Unixtime"], unit="s", utc=True
                    ).dt.tz_convert(None)
                    date_str = (
                        df["Year"].astype(str)
                        + "-"
                        + df["Month"].astype(str).str.zfill(2)
                        + "-"
                        + df["Day"].astype(str).str.zfill(2)
                    )
                    local_times = pd.to_datetime(
                        date_str + " " + df["central"].astype(str), errors="coerce"
                    )
                    diffs = (local_times - utc_naive).dropna()
                    if not diffs.empty:
                        offset_diffs.append(diffs)
                else:
                    logger.warning(
                        "%s: cannot derive UTC offset (missing central/Year/Month/Day columns); "
                        "using 0h offset",
                        phys_name,
                    )
                geo_frames.append(
                    _build_geo_index(df, "Unixtime", "lat", "lon", "depth")
                )
            if not geo_frames:
                continue
            geo_df = pd.concat(geo_frames).sort_index().groupby(level=0).mean()

            utc_offset_hours = 0
            if (derived := _median_utc_offset_hours(offset_diffs)) is not None:
                utc_offset_hours = derived
                logger.debug(
                    "derived UTC offset %+d h from central column", utc_offset_hours
                )

            # ── Iterate inner Images.zip bundles, one metadata.csv per bundle ──
            inner_zip_names = [
                n for n in outer_zf.namelist() if n.lower().endswith("images.zip")
            ]
            if not inner_zip_names:
                logger.info("no Images.zip bundles found in %s", archive.name)
            for inner_name in inner_zip_names:
                try:
                    # bundle-name-depth = 3 matches the TOML setting
                    bundle_name = bundle_name_from_path(
                        Path(inner_name), base=Path(""), depth=3
                    )

                    # Pass 1: collect image names, datetimes, and basenames
                    image_names, image_datetimes, basenames = [], [], []
                    inner_data = outer_zf.read(inner_name)  # pyright: ignore[reportAttributeAccessIssue]
                    with zipfile.ZipFile(io.BytesIO(inner_data)) as inner_zf:
                        for member in inner_zf.infolist():
                            if not member.filename.lower().endswith(".tif"):
                                continue
                            basename = Path(member.filename).name
                            image_dt = _parse_isiis_image_datetime(basename)
                            if image_dt is None:
                                logger.debug(
                                    "could not parse datetime from %s", basename
                                )
                                continue
                            image_names.append(member.filename)
                            image_datetimes.append(image_dt)
                            basenames.append(basename)

                    if not image_names:
                        raise ValueError(
                            f"no images with parseable datetime in {inner_name}"
                        )

                    # Filenames encode local time; shift to UTC using the derived offset.
                    image_datetimes = _shift_local_datetimes_to_utc(
                        image_datetimes, utc_offset_hours
                    )

                    df = pd.DataFrame(
                        {"image-name": image_names, "image-datetime": image_datetimes}
                    )

                    # In gelatinous bundles the filename prefix is a placeholder
                    # for a whole group ("hydro_Plankton_..." spans Clytia,
                    # Nemopsis, Pegantha); the class is the parent directory
                    # (".../Pass 1/Salp/salp_Plankton_...tif" -> "Salp"), which
                    # unlike the Biophys2 csv also covers the "Pass 2" images.
                    if _ISIIS_GELATINOUS.search(inner_name):
                        df["image-annotations"] = [
                            Path(n).parent.name for n in image_names
                        ]
                    else:
                        cls_series = pd.Series(basenames).str.extract(
                            _ISIIS_CLS_PLANKTON, expand=False
                        )
                        if cls_series.notna().any():
                            df["image-annotations"] = cls_series.values

                    # Vectorized geo lookup (single get_indexer call)
                    _geo_gap_assign(df, geo_df, max_gap_s)

                    out_file = preprocessed_metadata_path(
                        output_dir, workunit_name, bundle_name, "metadata.csv"
                    )
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    logger.debug("writing %d rows to %s", len(df), out_file)
                    df.to_csv(out_file, index=False)
                    failures.reset()
                except Exception as e:
                    failures.record_failure(f"bundle {inner_name} in {archive.name}", e)
    failures.log_summary()


def preprocess_isiis_plankton_image_dirs(in_files, args, output_dir):
    """Preprocess an ISIIS archive of PlanktonImages directories from two campaigns.

    The outer ZIP holds plankton images from two campaigns:

    * **2016** (``PlanktonImages-July2016/``): filenames ``Plankton_YYYYMMDDHHMMSS…``;
      physical data in ``PhysicalData2016/*physical*.csv`` with ``UNIX_timestamp``
      (UTC epoch seconds) and ``central`` (local datetime string) columns.  The UTC
      offset is derived by comparing ``central`` against ``UNIX_timestamp``.
    * **2011** (``PlanktonImages07-24-11/``): filenames
      ``{cls}_Dataset3_YYYYMMDDHHMMSSMMM…``; physical data in
      ``PhysicalData2011/PhysicalData072411.csv`` with a ``julian`` column that is the
      fraction of the day since midnight in local time (0.0–1.0).  The CSV contains no
      date column; the date is parsed from the filename (``PhysicalData072411.csv`` →
      2011-07-24).  The UTC offset derived from the 2016 data is reused; CDT (UTC−5)
      is used as a fallback if no 2016 data is present.

    Both physical datasets are merged into a single UTC-indexed geo lookup table;
    each image is matched to the nearest geo row by timestamp.  Image filenames
    encode local time and are shifted to UTC using the derived offset.

    Parameters
    ----------
    in_files:
      glob: glob pattern locating the outer ZIP archive(s) (e.g. ``raw/*.zip``)
    args:
      max-geo-gap-seconds: maximum allowed gap in seconds between an image timestamp
        and its nearest geo row (default: 10). Images within the geo series range but
        beyond this threshold have geo fields left empty (warning logged). Images outside
        the series range by more than this threshold also have geo fields left empty
        (warning logged); if *every* image is outside the range, a ValueError is raised,
        since that usually indicates a file mismatch or incorrect date configuration.
    """
    _validate_in_files(in_files)
    path, glob_pat = in_files["glob"].parent, in_files["glob"].name
    archives = sorted(Path(path).glob(glob_pat))

    failures = _ConsecutiveFailureTracker()
    for archive in archives:
        workunit_name = workunit_name_from_path(archive)

        with zipfile.ZipFile(archive) as outer_zf:
            all_names = outer_zf.namelist()

            # ── 2016 physical data ────────────────────────────────────────────
            phys_2016_names = [
                n for n in all_names if "PhysicalData2016" in n and n.endswith(".csv")
            ]
            geo_frames = []
            offset_diffs: list[pd.Series] = []
            for phys_name in phys_2016_names:
                with outer_zf.open(phys_name) as f:
                    try:
                        df = pd.read_csv(f, skiprows=4)
                    except Exception:
                        continue
                if "UNIX_timestamp" not in df.columns:
                    # Try without skiprows (test data has no header comments)
                    with outer_zf.open(phys_name) as f:
                        df = pd.read_csv(f)
                if "UNIX_timestamp" not in df.columns:
                    logger.warning("no UNIX_timestamp in %s; skipping", phys_name)
                    continue
                if "central" in df.columns:
                    m_date = re.search(
                        r"(\d{2})(\d{2})(\d{2})\w*physical",
                        Path(phys_name).name,
                    )
                    if m_date is not None:
                        mm, dd, yy = m_date.groups()
                        date_str = f"20{yy}-{mm}-{dd}"
                        utc_naive = pd.to_datetime(
                            df["UNIX_timestamp"], unit="s", utc=True
                        ).dt.tz_convert(None)
                        local_times = pd.to_datetime(
                            date_str + " " + df["central"].astype(str), errors="coerce"
                        )
                        diffs = (local_times - utc_naive).dropna()
                        if not diffs.empty:
                            offset_diffs.append(diffs)
                geo_frames.append(
                    _build_geo_index(
                        df,
                        "UNIX_timestamp",
                        "TS_LATITUDE_DEG",
                        "TS_LONGITUDE_DEG",
                        "DEPTH_M",
                    )
                )

            # CDT (UTC−5) is the known offset for both campaigns; derived from the
            # 2016 central column when available, used as fallback for 2011-only runs.
            utc_offset_hours = -5
            if (derived := _median_utc_offset_hours(offset_diffs)) is not None:
                utc_offset_hours = derived
                logger.debug(
                    "derived UTC offset %+d h from central column", utc_offset_hours
                )

            # ── 2011 physical data ────────────────────────────────────────────
            phys_2011_names = [
                n for n in all_names if "PhysicalData2011" in n and n.endswith(".csv")
            ]
            for phys_name in phys_2011_names:
                with outer_zf.open(phys_name) as f:
                    df = pd.read_csv(f)
                if "julian" not in df.columns:
                    logger.warning("no julian column in %s; skipping", phys_name)
                    continue
                # The dataset documentation notes that the "time" column in
                # PhysicalData072411.csv is incorrect (hours off by 8).  Use
                # "julian" (time-of-day fraction 0–1 in local time) instead.
                # All entries share one date, which is parsed from the filename.
                m_date = re.search(
                    r"PhysicalData(\d{2})(\d{2})(\d{2})\.csv",
                    Path(phys_name).name,
                )
                if m_date is None:
                    logger.warning(
                        "could not parse date from filename %s; skipping", phys_name
                    )
                    continue
                mm, dd, yy = m_date.groups()
                phys_date = pd.Timestamp(f"20{yy}-{mm}-{dd}")
                geo = pd.DataFrame(
                    {
                        "lat": pd.to_numeric(df["lat"], errors="coerce"),
                        "lon": pd.to_numeric(df["lon"], errors="coerce"),
                        "depth": pd.to_numeric(df["depth"], errors="coerce"),
                    }
                )
                geo.index = (
                    phys_date
                    + pd.to_timedelta(df["julian"].astype(float), unit="D")
                    + pd.Timedelta(hours=-utc_offset_hours)
                )
                geo = geo.dropna()
                geo.index = pd.DatetimeIndex(geo.index).tz_localize("UTC")
                geo_frames.append(geo)

            if not geo_frames:
                logger.warning("no physical data found in %s; skipping", archive.name)
                continue
            geo_df = pd.concat(geo_frames).sort_index().groupby(level=0).mean()

            # ── Find unique bundle directories and write one metadata.csv each ─
            # Bundles match glob "<top>/PlanktonImages*/*" (depth 1)
            bundle_dirs = sorted(
                {
                    str(Path(n).parent)
                    for n in all_names
                    if "PlanktonImages" in n and n.endswith(".tif")
                }
            )
            if not bundle_dirs:
                logger.info("no PlanktonImages TIF bundles found in %s", archive.name)
            for bundle_dir in bundle_dirs:
                try:
                    bundle_name = bundle_name_from_path(Path(bundle_dir))

                    # Pass 1: collect image names and datetimes
                    image_names, image_datetimes, basenames = [], [], []
                    for img_path in all_names:
                        if not (
                            img_path.startswith(bundle_dir + "/")
                            and img_path.endswith(".tif")
                        ):
                            continue
                        basename = Path(img_path).name
                        image_dt = _parse_isiis_image_datetime(basename)
                        if image_dt is None:
                            logger.debug("could not parse datetime from %s", basename)
                            continue
                        image_names.append(basename)
                        image_datetimes.append(image_dt)
                        basenames.append(basename)

                    if not image_names:
                        raise ValueError(
                            f"no images with parseable datetime in {bundle_dir}"
                        )

                    # Filenames encode local time; shift to UTC using the derived offset.
                    image_datetimes = _shift_local_datetimes_to_utc(
                        image_datetimes, utc_offset_hours
                    )

                    df = pd.DataFrame(
                        {"image-name": image_names, "image-datetime": image_datetimes}
                    )

                    # Vectorized classification extraction (2011 images only; NaN for 2016)
                    cls_series = pd.Series(basenames).str.extract(
                        _ISIIS_CLS_DATASET3, expand=False
                    )
                    if cls_series.notna().any():
                        df["image-annotations"] = cls_series.values

                    # Vectorized geo lookup (single get_indexer call)
                    _geo_gap_assign(
                        df, geo_df, max_gap_s=args.get("max-geo-gap-seconds", 10)
                    )

                    out_file = preprocessed_metadata_path(
                        output_dir, workunit_name, bundle_name, "metadata.csv"
                    )
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    logger.debug("writing %d rows to %s", len(df), out_file)
                    df.to_csv(out_file, index=False)
                    failures.reset()
                except Exception as e:
                    failures.record_failure(f"bundle {bundle_dir} in {archive.name}", e)
    failures.log_summary()


def preprocess_isiis_segment_zip(in_files, args, output_dir):
    """Preprocess an ISIIS archive of one inner zip of classified thin-layer segments.

    The outer ZIP contains a full-resolution physical-data CSV at
    ``ISIIS_physical_data/20160724physical.csv`` (4-line header comment, then
    columns including ``UNIX_timestamp``, ``TS_LATITUDE_DEG``, ``TS_LONGITUDE_DEG``,
    ``DEPTH_M``, and ``julian``) and an inner ZIP of classified image segments at
    ``ISIIS_biological_data/AllThinLayerSegments-900-infT170.zip``.

    ``UNIX_timestamp`` is UTC epoch seconds and is used for geo matching.
    ``julian`` is the fraction of the day since midnight in *local* time (0.0–1.0).
    Image filenames encode the acquisition time in local time, not UTC.  The UTC
    offset is derived by comparing ``julian`` against the UTC time-of-day implied
    by ``UNIX_timestamp``, then applied to convert parsed image datetimes to UTC
    before geo matching.

    Parameters
    ----------
    in_files:
      glob: glob pattern locating the outer ZIP archive(s) (e.g. ``raw/*.zip``)
    args:
      max-geo-gap-seconds: maximum allowed gap in seconds between an image timestamp
        and its nearest geo row (default: 10). Images within the geo series range but
        beyond this threshold have geo fields left empty (warning logged). Images outside
        the series range by more than this threshold also have geo fields left empty
        (warning logged); if *every* image is outside the range, a ValueError is raised,
        since that usually indicates a file mismatch or incorrect date configuration.
    """
    _validate_in_files(in_files)
    path, glob_pat = in_files["glob"].parent, in_files["glob"].name
    archives = sorted(Path(path).glob(glob_pat))

    failures = _ConsecutiveFailureTracker()
    for archive in archives:
        workunit_name = workunit_name_from_path(archive)

        with zipfile.ZipFile(archive) as outer_zf:
            # ── Physical data CSV ─────────────────────────────────────────────
            phys_name = "ISIIS_physical_data/20160724physical.csv"
            if phys_name not in outer_zf.namelist():
                logger.warning("%s not found in %s; skipping", phys_name, archive.name)
                continue

            with outer_zf.open(phys_name) as f:
                try:
                    df = pd.read_csv(f, skiprows=4)
                except Exception:
                    continue
            if "UNIX_timestamp" not in df.columns:
                # Fallback for test data without header comments
                with outer_zf.open(phys_name) as f:
                    df = pd.read_csv(f)
            if "UNIX_timestamp" not in df.columns:
                logger.warning("no UNIX_timestamp in %s; skipping", phys_name)
                continue
            geo_df = (
                _build_geo_index(
                    df,
                    "UNIX_timestamp",
                    "TS_LATITUDE_DEG",
                    "TS_LONGITUDE_DEG",
                    "DEPTH_M",
                )
                .sort_index()
                .groupby(level=0)
                .mean()
            )

            # Derive the UTC offset from julian (local time-of-day fraction, 0–1)
            # vs. UNIX_timestamp (UTC epoch seconds), so that image filename
            # datetimes (which are in local time) can be correctly shifted to UTC.
            utc_offset_hours = 0
            if "julian" in df.columns:
                utc_seconds = pd.to_numeric(
                    df["UNIX_timestamp"], errors="coerce"
                ).dropna()
                utc_tod_frac = (utc_seconds % 86400) / 86400
                local_tod_frac = (
                    pd.to_numeric(df["julian"], errors="coerce").dropna() % 1.0
                )
                common_idx = utc_tod_frac.index.intersection(local_tod_frac.index)
                if len(common_idx) > 0:
                    diff_frac = local_tod_frac[common_idx] - utc_tod_frac[common_idx]
                    diff_frac = ((diff_frac + 0.5) % 1.0) - 0.5
                    utc_offset_hours = int(round(float(diff_frac.median()) * 24))
                    logger.debug(
                        "derived UTC offset %+d h from julian column", utc_offset_hours
                    )

            # ── Inner image ZIP ───────────────────────────────────────────────
            inner_name = "ISIIS_biological_data/AllThinLayerSegments-900-infT170.zip"
            if inner_name not in outer_zf.namelist():
                logger.warning("%s not found in %s; skipping", inner_name, archive.name)
                continue

            try:
                bundle_name = bundle_name_from_path(Path(inner_name))

                # Pass 1: collect image names, datetimes, and basenames
                image_names, image_datetimes, basenames = [], [], []
                inner_data = outer_zf.read(inner_name)
                with zipfile.ZipFile(io.BytesIO(inner_data)) as inner_zf:
                    for member in inner_zf.infolist():
                        if not member.filename.lower().endswith(".tif"):
                            continue
                        basename = Path(member.filename).name
                        image_dt = _parse_isiis_image_datetime(basename)
                        if image_dt is None:
                            logger.debug("could not parse datetime from %s", basename)
                            continue
                        image_names.append(member.filename)
                        image_datetimes.append(image_dt)
                        basenames.append(basename)

                if not image_names:
                    raise ValueError(
                        f"no images with parseable datetime in {inner_name}"
                    )

                # Filenames encode local time; shift to UTC using the derived offset.
                # _parse_isiis_image_datetime labels the naive local value as UTC, so
                # strip the tz label, subtract the UTC offset, then re-attach UTC.
                image_datetimes = _shift_local_datetimes_to_utc(
                    image_datetimes, utc_offset_hours
                )

                df = pd.DataFrame(
                    {"image-name": image_names, "image-datetime": image_datetimes}
                )

                # Vectorized classification extraction
                cls_series = pd.Series(basenames).str.extract(
                    _ISIIS_CLS_PLANKTON, expand=False
                )
                if cls_series.notna().any():
                    df["image-annotations"] = cls_series.values

                # Vectorized geo lookup (single get_indexer call)
                _geo_gap_assign(
                    df, geo_df, max_gap_s=args.get("max-geo-gap-seconds", 10)
                )

                out_file = preprocessed_metadata_path(
                    output_dir, workunit_name, bundle_name, "metadata.csv"
                )
                out_file.parent.mkdir(parents=True, exist_ok=True)
                logger.debug("writing %d rows to %s", len(df), out_file)
                df.to_csv(out_file, index=False)
                failures.reset()
            except Exception as e:
                failures.record_failure(f"bundle {inner_name} in {archive.name}", e)
    failures.log_summary()


def preprocess_day_of_year_filenames(in_files, args, output_dir):
    """Date PNG images by year, day of year and time in their file names.

    `image-datetime` is parsed from image file names like
    ``<prefix><YYYY>_<day of year>_<HHMMSS>_<n>.png``, as written by IFCB
    classification benchmarks. Cannot be handled by `metadata-from-file`
    as the date is given as an ordinal number.

    Creates a "metadata.csv" with one row per image.
    """
    _validate_in_files(in_files)
    path, glob = in_files["glob"].parent, in_files["glob"].name
    date_pattern = r"(\d{4})_(\d+)_(\d{2})(\d{2})(\d{2})_\d+.png"
    for zip_wu in Path(path).glob(glob):
        csv_path = preprocessed_metadata_path(
            output_dir, workunit_name_from_path(zip_wu), "", "metadata.csv"
        )
        data = {"image-name": [], "image-datetime": []}
        with zipfile.ZipFile(zip_wu) as f_in:
            for p in filter(lambda n: n.endswith(".png"), f_in.namelist()):
                year, d_ordinal, hours, minutes, seconds = map(
                    int,
                    re.search(date_pattern, p).groups(),  # pyright: ignore[reportOptionalMemberAccess]
                )
                _date = date.fromordinal(d_ordinal).replace(year=year)
                _time = time(hours, minutes, seconds)
                data["image-name"].append(p)
                data["image-datetime"].append(datetime.combine(_date, _time))
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_csv(csv_path)


_IMAGESTREAM_ID_PATTERN = re.compile(r"^image_S(\d+)\.tiff?$", re.IGNORECASE)


def _pair_imagestream_files(names: Iterable[str]) -> list[tuple[str, str | None]]:
    """Pair ImageStream image files with their mask file, as (image, mask or None)
    tuples ordered by id. Names not matching ``image_S<N>.tif`` are ignored.

    The mask of image ``N`` is file ``N+1``. Claiming ``N+1`` greedily over the
    sorted ids derives which parity the images have rather than assuming it, and
    allows a trailing image without a mask.

    A missing image would shift every pair after it. In the middle of the sequence
    that leaves the image ids on mixed parities and is refused; a missing *first*
    image, or an archive of images only, looks fine by name and needs
    :func:`_validate_pairing_by_size`.
    """
    ids: dict[int, str] = {}
    for name in names:
        match = _IMAGESTREAM_ID_PATTERN.match(Path(name).name)
        if not match:
            continue
        file_id = int(match.group(1))
        # ids come from basenames, so members of two directories can collide, and
        # keeping either would pair an image with a mask of the other directory
        if file_id in ids:
            raise ValueError(
                f"duplicate ImageStream file id {file_id}: {ids[file_id]!r} and "
                f"{name!r} have the same name, so images cannot be paired with "
                "their masks unambiguously"
            )
        ids[file_id] = name

    pairs: list[tuple[str, str | None]] = []
    claimed: set[int] = set()
    image_ids: list[int] = []
    for image_id in sorted(ids):
        if image_id in claimed:
            continue
        image_ids.append(image_id)
        mask_id = image_id + 1
        if mask_id in ids:
            claimed.add(mask_id)
            pairs.append((ids[image_id], ids[mask_id]))
        else:
            pairs.append((ids[image_id], None))

    if len({image_id % 2 for image_id in image_ids}) > 1:
        raise ValueError(
            "image/mask pairing is ambiguous: the derived image ids "
            f"{image_ids} do not all have the same parity, which means a file is "
            "missing from the middle of the sequence and the pairing after it "
            "cannot be trusted"
        )
    return pairs


def _validate_pairing_by_size(
    pairs: Sequence[tuple[str, str | None]], sizes: Mapping[str, int]
) -> None:
    """Refuse a pairing in which a mask is larger than its image.

    This catches what names cannot: an archive of images only, or one missing its
    first image, both of which mispair every file. A mask has its image's shape in
    uint8 where the image is uint16, so it is about half the size; refusing only a
    strictly larger one lets an export with uint16 masks pass. The sizes come from the
    zip's central directory, so nothing is decoded.
    """
    too_large = [
        (image_name, mask_name)
        for image_name, mask_name in pairs
        if mask_name is not None and sizes[mask_name] > sizes[image_name]
    ]
    if not too_large:
        return

    image_name, mask_name = too_large[0]
    raise ValueError(
        f"{len(too_large)} of {len(pairs)} files paired as a mask are larger than "
        f"the image they were paired with, for instance {mask_name!r} "
        f"({sizes[mask_name]} bytes) with {image_name!r} ({sizes[image_name]} bytes). "
        "The pairing comes from the file names, so this means the archive does not "
        "interleave images with masks the way `pair-masks` assumes: either it holds "
        "images only and `pair-masks` should be off, or its first image is missing "
        "and every file after it is paired one place out."
    )


def _imagestream_bundle_metadata(archive: Path) -> pd.DataFrame:
    """List the images of one ImageStream archive, one row each, with its mask file
    in ``_image-mask-source`` (empty if it has none).

    Only names and sizes are read. Masks are decoded and reduced by the reader during
    conversion, so that the object ids come from the array that is actually stored.
    """
    with zipfile.ZipFile(archive) as zf:
        sizes = {
            info.filename: info.file_size
            for info in zf.infolist()
            if not info.filename.endswith("/")
        }

    pairs = _pair_imagestream_files(list(sizes))
    if not pairs:
        raise ValueError(
            f"no files matching {_IMAGESTREAM_ID_PATTERN.pattern} in {archive}"
        )
    _validate_pairing_by_size(pairs, sizes)

    skipped = sum(
        1 for name in sizes if not _IMAGESTREAM_ID_PATTERN.match(Path(name).name)
    )
    if skipped:
        logger.warning(
            "%s: ignoring %d file(s) not matching %s",
            archive.name,
            skipped,
            _IMAGESTREAM_ID_PATTERN.pattern,
        )

    n_without_mask = sum(1 for _, mask_name in pairs if mask_name is None)
    logger.info(
        "%s: %d images, %d without a paired mask file",
        archive.name,
        len(pairs),
        n_without_mask,
    )
    return pd.DataFrame(
        [
            {"image-name": image_name, "_image-mask-source": mask_name}
            for image_name, mask_name in pairs
        ]
    )


def preprocess_imagestream_meta_csv_to_bundle_defaults(
    in_files: dict, args: dict, output_dir: Path
) -> None:
    """Convert an ImageStream meta.csv (one row per bundle) to bundle_defaults_metadata.toml.

    The resulting TOML file is written to ``output_dir`` and is automatically picked up
    by ``GenericImageSet.bundle_defaults_metadata``.
    This broadcasts the per-bundle metadata (datetime, coordinates, …) to every image
    in each ZIP bundle when the generic reader loads the image set.

    Parameters
    ----------
    in_files:
      meta: path to the meta.csv file (one row per ZIP bundle)
    args:
      lookup-column: column name whose value identifies the bundle (default: ``"filename"``)
      fields: optional ``{pif_name: raw_name}`` column renames applied before writing
      timezone: optional timezone string used to localize ``image-datetime`` values
                (e.g. ``"UTC"``)
      pair-masks: for exports whose archives interleave each image with its
                  segmentation mask. Writes a per-bundle ``metadata.csv`` listing
                  only the images, each with its mask file in
                  ``_image-mask-source``; ``[generic.bundle.masks]`` has the masks
                  read. Leave it off for exports without masks, whose consecutive
                  ids are all images and would be paired up.

    With ``pair-masks``, ``[generic.bundle.meta]`` has to read that file
    (``metadata-location = "preprocessed"``, ``metadata-file = "metadata.csv"``);
    globbing the archive instead lists the masks as images.
    """
    _validate_in_files(in_files)
    meta_csv: Path = in_files["meta"]

    lookup_column: str = args.get("lookup-column", "filename")
    field_renames: dict[str, str] = args.get("fields", {})
    timezone: str | None = args.get("timezone")
    pair_masks: bool = args.get("pair-masks", False)

    df = pd.read_csv(meta_csv)

    if lookup_column not in df.columns:
        raise ValueError(
            f"lookup-column {lookup_column!r} not found in {meta_csv}; "
            f"available columns: {list(df.columns)}"
        )

    result: dict = {}
    for _, row in df.iterrows():
        key = bundle_name_from_path(Path(str(row[lookup_column])))
        row_dict: dict = row.to_dict()
        # apply column renames: {pif_name: raw_name}
        for pif_name, raw_name in field_renames.items():
            if raw_name in row_dict:
                row_dict[pif_name] = row_dict.pop(raw_name)
        # localize image-datetime if timezone is set
        if (
            timezone
            and "image-datetime" in row_dict
            and pd.notna(row_dict["image-datetime"])
        ):
            row_dict["image-datetime"] = str(
                pd.to_datetime(row_dict["image-datetime"]).tz_localize(timezone)
            )
        result[key] = row_dict

        if pair_masks:
            archive = meta_csv.parent / str(row[lookup_column])
            if not archive.is_file():
                logger.warning(
                    "%s: no archive %s, not writing per-image metadata for it",
                    meta_csv.parent,
                    archive.name,
                )
                continue
            bundle_metadata = _imagestream_bundle_metadata(archive)
            # the archive is the workunit, without sub-bundles
            bundle_file = preprocessed_metadata_path(
                output_dir, workunit_name_from_path(archive), "", "metadata.csv"
            )
            bundle_file.parent.mkdir(parents=True, exist_ok=True)
            bundle_metadata.to_csv(bundle_file, index=False)
            logger.info("wrote per-image metadata to %s", bundle_file)

    if not result:
        raise ValueError(f"preprocessing produced no bundle metadata from {meta_csv}")

    out_file = preprocessed_metadata_path(
        output_dir, "", "", "bundle_defaults_metadata.toml"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(tomlkit.dumps(result))
    logger.info("wrote bundle defaults metadata to %s", out_file)


def preprocess_dataset_identifier_xlsx(
    in_files: dict, args: dict, output_dir: Path
) -> None:
    """Write per-bundle defaults from the Metadata sheet of a sample Excel file.

    Reads the Metadata sheet (columns ``Dataset Identifier``, ``latitude``,
    ``longitude`` in DMS or decimal degrees, ``depth (m)``, ``data`` for the date
    and ``time``) and writes ``bundle_defaults_metadata.toml`` mapping each bundle
    name to its geospatial and temporal defaults. Bundles imaged at 40x
    magnification (identifier ending in ``_40x``) get their pixel size.

    Parameters
    ----------
    in_files:
      metadata_file: path to the Excel file
    args:
      dataset_type: which identifiers of the sheet to use: ``"ch"`` (``CH_M<n>_<date>``),
        ``"salt_marshes"`` (``Salt Marshes_…``), ``"raceway"`` (``Raceway …``, whose
        first space becomes ``_`` as in the bundle directory names) or
        ``"labelled"`` (all rows)
    """
    _validate_in_files(in_files)
    metadata_file = in_files["metadata_file"]
    dataset_type = args["dataset_type"]

    df = pd.read_excel(metadata_file, sheet_name="Metadata")
    required_cols = {
        "Dataset Identifier",
        "latitude",
        "longitude",
        "depth (m)",
        "data",
        "time",
    }
    require_columns(df, required_cols, f"metadata file {metadata_file.name}")

    def _row_to_defaults(row: pd.Series, identifier: str) -> dict | None:
        """Return a bundle-defaults dict for one metadata row, or None if unusable."""
        lat = parse_dms_coord(str(row["latitude"]))
        lon = parse_dms_coord(str(row["longitude"]))
        if lat is None or lon is None:
            return None
        # rounds to about 0.1m precision
        result: dict = {
            "image-latitude": round(lat, 6),
            "image-longitude": round(lon, 6),
        }
        depth_val = row["depth (m)"]
        if pd.notna(depth_val) and str(depth_val) not in ("no data", "nan"):
            try:
                result["image-depth-meters"] = float(depth_val)
            except (ValueError, TypeError):
                logger.warning(
                    "could not convert depth %r to float for %s, skipping depth",
                    depth_val,
                    identifier,
                )
        # "data" is correct here, a typo in the sheet layout this reads
        date_val = row["data"]
        if pd.notna(date_val) and str(date_val) not in ("no data", "nan"):
            try:
                date_ts = pd.to_datetime(date_val)
                time_val = row["time"]
                if pd.notna(time_val) and str(time_val) not in ("no data", "nan"):
                    time_td = pd.to_timedelta(str(time_val))
                    dt = date_ts + time_td
                else:
                    dt = date_ts
                result["image-datetime"] = dt.strftime("%Y-%m-%dT%H:%M:%S")
            except (ValueError, TypeError) as e:
                logger.warning(
                    "could not parse date/time for %s, skipping datetime: %s",
                    identifier,
                    e,
                )
        return result

    if dataset_type == "ch":
        rows = df[df["Dataset Identifier"].str.match(r"CH_M\d+_\d+", na=False)]
    elif dataset_type == "salt_marshes":
        rows = df[df["Dataset Identifier"].str.startswith("Salt Marshes_", na=False)]
    elif dataset_type == "raceway":
        rows = df[df["Dataset Identifier"].str.startswith("Raceway ", na=False)]
    elif dataset_type == "labelled":
        rows = df
    else:
        raise ValueError(
            f"unknown dataset_type for preprocess_dataset_identifier_xlsx: {dataset_type!r}"
        )

    bundles: dict[str, dict] = {}
    for _, row in rows.iterrows():
        identifier = str(row["Dataset Identifier"])
        # Normalise "Raceway A_MIX" → "Raceway_A_MIX" to match zip dir name
        bundle_key = (
            identifier.replace(" ", "_", 1)
            if (
                dataset_type == "raceway"
                and "E_CUPI" not in identifier
                and dataset_type != "labelled"
            )
            else identifier
        )
        defaults = _row_to_defaults(row, identifier)
        if defaults is None:
            logger.warning("no valid coordinates for %s, skipping", identifier)
            continue

        if identifier.split("_")[-1] == "40x":
            defaults["image-pixel-size-um"] = 0.45

        bundles[bundle_key] = defaults

    if not bundles:
        raise ValueError(
            f"preprocess_dataset_identifier_xlsx produced no bundle metadata for "
            f"dataset_type={dataset_type!r} from {metadata_file}"
        )

    out_file = preprocessed_metadata_path(
        output_dir, "", "", "bundle_defaults_metadata.toml"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(tomlkit.dumps(bundles))
    logger.info("wrote %d bundle defaults to %s", len(bundles), out_file)


# Identifies a path component as an SPC session directory.
_SPC_SESSION_RE = re.compile(r"SPC\d+")

_SPC_CAM_PIXEL_SIZE_UM: dict[str, float] = {
    "high_mag_cam": 0.86,
    "low_mag_cam": 7.69,
}

# Matches session dirs that encode the camera position:
# SPC{n}_{location}_{depth_m}_{height_mab}_{High|Low}_...
# Captures: depth from surface to bottom (integer m), height from object to bottom (decimal m).
# Example: SPC1_Site_43_0.15_High_2022_7_12_h13_m0_f  →  depth=43, height=0.15  →  object at 42.85 m
_SPC_POSITION_RE = re.compile(r"^SPC\d+_\w+_(\d+)_([\d.]+)_(High|Low)_")


def _parse_spc_session_depth(
    session_dir: str, session_depths: Mapping[str, float]
) -> float | None:
    """Return surface-to-object depth in metres from a session dir name, else None.

    The first key of *session_depths* contained in the name gives a fixed depth,
    for sessions whose names do not encode the camera position. Otherwise the
    depth is depth_m - height_above_bottom, if both are encoded in the name.
    """
    for marker, depth in session_depths.items():
        if marker in session_dir:
            return float(depth)
    m = _SPC_POSITION_RE.match(session_dir)
    if m:
        return float(m.group(1)) - float(m.group(2))
    return None


def preprocess_spc_sessions(in_files, args, output_dir):
    """Preprocess zips of Scripps Plankton Camera (SPC) sessions.

    Reads each zip and groups images by session directory, writing one metadata
    CSV per session to ``.preprocessed/{workunit_name}/{session_name}/metadata.csv``
    for use with ``split-from-preprocessed``.

    Sessions without the ``-output-`` classifier suffix are skipped as duplicates.
    Depth is extracted from session names that encode the camera position
    (``SPC{n}_{site}_{depth}_{height}_{mag}_…``), or taken from ``session-depths``.
    The pixel size follows from the camera (``high_mag_cam`` or ``low_mag_cam``)
    in the image path. Only images in a ``True`` sub-directory, i.e. manually
    confirmed, are labelled, with the name of the taxon directory above it.

    Parameters
    ----------
    in_files:
      glob: glob pattern to find zip archives (e.g. "*.zip")
    args:
      session-depths: optional ``{name part: depth in m}`` for sessions whose names
        do not encode the camera position; the first name part a session directory
        contains gives its fixed surface-to-object depth
    """
    _validate_in_files(in_files)
    path, glob_pat = in_files["glob"].parent, in_files["glob"].name
    archives = sorted(Path(path).glob(glob_pat))
    session_depths = args.get("session-depths", {})

    for archive in archives:
        workunit_name = archive.stem
        sessions: dict[str, list[dict]] = {}

        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if not name.endswith(".jpeg"):
                    continue

                parts = name.split("/")

                session_dir = next(
                    (p for p in parts if _SPC_SESSION_RE.search(p)), None
                )

                # Raw/unprocessed sessions lack the -output- classifier suffix and
                # are duplicates of the corresponding processed sessions.
                if session_dir is None or "-output-" not in session_dir:
                    continue

                depth = _parse_spc_session_depth(session_dir, session_depths)

                pixel_size_um = next(
                    (v for k, v in _SPC_CAM_PIXEL_SIZE_UM.items() if k in name),
                    None,
                )

                # Only annotate images manually confirmed in a "True" subfolder;
                # the label comes from the taxon dir that contains "True".
                annotations = (
                    parts[-3] if len(parts) >= 3 and parts[-2] == "True" else None
                )

                sessions.setdefault(session_dir, []).append(
                    {
                        "image-name": name,
                        "image-depth-meters": depth,
                        "image-pixel-size-um": pixel_size_um,
                        "image-annotations": annotations,
                    }
                )

        for session_name, rows in sorted(sessions.items()):
            df = pd.DataFrame(rows)
            out_file = preprocessed_metadata_path(
                output_dir, workunit_name, session_name, "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_file, index=False)
            logger.info(
                "%s/%s: wrote %d rows (%d with depth)",
                workunit_name,
                session_name,
                len(df),
                df["image-depth-meters"].notna().sum(),
            )


def _parse_flowcam_lst(content: str) -> pd.DataFrame:
    """Parse a FlowCam .lst file into a DataFrame.

    Format: version line, num-fields|N line, N field-definition lines
    (name|type), then pipe-delimited data rows.
    """
    lines = content.splitlines()
    n_fields = int(lines[1].split("|")[1])
    field_names = [lines[2 + i].split("|")[0] for i in range(n_fields)]
    data_start = 2 + n_fields
    rows = [line.split("|") for line in lines[data_start:] if line.strip()]
    return pd.DataFrame(rows, columns=field_names)


def _normalize_sample_id(name: str) -> str:
    """Normalize a Sample ID or workunit-name prefix for location matching.

    Strips spaces, replaces hyphens with underscores, strips leading zeros from
    purely numeric segments, and upper-cases the result so that e.g.
    "ABC - 031", "ABC-031", and "ABC_031" all map to "ABC_31".
    """
    name = name.replace(" ", "").replace("-", "_")
    parts = name.split("_")
    parts = [p.lstrip("0") or "0" for p in parts]
    return "_".join(parts).upper()


def preprocess_flowcam_lst_with_locations_xlsx(
    in_files: dict, args: dict, output_dir: Path
) -> None:
    """Preprocess FlowCam runs, with crops from .lst files and sample positions from Excel.

    Opens the zip, reads the external locations xlsx to build a per-workunit
    lookup of lat/lon/datetime/depth, then for each workunit directory parses
    the .lst file (pipe-delimited, variable-length header) to extract
    per-particle crop coordinates. Writes one metadata CSV per workunit.

    Handles two workunit naming conventions:
    - Underscore-delimited: e.g. ABC_031_29_11_21 — ID = first 2 segments
    - Space-delimited: e.g. "XYZ-001 x2 Formalin" — ID = first space token

    Parameters
    ----------
    in_files:
      zip-file: zip archive containing data
      locations-xlsx: xlsx with columns Sample ID, NET Lat IN, NET Long IN,
                      Date, NET Time IN, Tow Depth
    args:
      glob: glob for workunit dirs inside the zip
    """
    _validate_in_files(in_files)
    archive = in_files["zip-file"]
    locations_xlsx = in_files["locations-xlsx"]
    workunits_glob = args["glob"]

    loc_df = pd.read_excel(locations_xlsx, sheet_name=0)
    loc_df.columns = loc_df.columns.str.strip()

    location_lookup: dict[str, tuple[float, float, datetime, float]] = {}
    for _, row in loc_df.iterrows():
        if pd.isna(row["Sample ID"]):
            continue
        key = _normalize_sample_id(str(row["Sample ID"]))
        date_ts = pd.Timestamp(row["Date"])
        local_time = (
            row["NET Time IN"] if isinstance(row["NET Time IN"], time) else time(0, 0)
        )
        dt = datetime.combine(date_ts.date(), local_time)
        depth = float(row["Tow Depth"]) if pd.notna(row["Tow Depth"]) else float("nan")
        location_lookup[key] = (
            float(row["NET Lat IN"]),
            float(row["NET Long IN"]),
            dt,
            depth,
        )
    logger.debug(
        "loaded %d location entries from %s", len(location_lookup), locations_xlsx
    )

    n_workunits = 0
    with zipfile.ZipFile(archive) as zf:
        zp = zipfile.Path(zf)
        for wu_path in sorted(zp.glob(workunits_glob), key=lambda p: p.name):
            if not wu_path.is_dir():
                continue
            workunit_name = wu_path.name

            first_token = workunit_name.split(" ")[0]
            wu_key = _normalize_sample_id(
                "_".join(first_token.replace("-", "_").split("_")[:2])
            )
            if wu_key not in location_lookup:
                logger.warning(
                    "workunit %s: no location found (normalized key: %s), skipping",
                    workunit_name,
                    wu_key,
                )
                continue
            lat, lon, image_datetime, tow_depth = location_lookup[wu_key]

            lst_files = list(wu_path.glob("*.lst"))
            if not lst_files:
                logger.warning(
                    "workunit %s: no .lst file found, skipping", workunit_name
                )
                continue
            with zf.open(lst_files[0].at) as f:
                content = f.read().decode("utf-8", errors="replace")
            df = _parse_flowcam_lst(content)

            if df.empty:
                logger.warning(
                    "workunit %s: .lst file contains no data rows, skipping",
                    workunit_name,
                )
                continue

            safe_wu_name = workunit_name.replace(" ", "_")
            out_df = pd.DataFrame(
                {
                    "image-name": safe_wu_name + "_" + df["id"].str.zfill(6),
                    "image-datetime": image_datetime,
                    "image-latitude": lat,
                    "image-longitude": lon,
                    "image-depth-meters": tow_depth,
                    "image-source": df["collage_file"],
                    "image-crop-x": pd.to_numeric(df["image_x"]),
                    "image-crop-y": pd.to_numeric(df["image_y"]),
                    "image-crop-width": pd.to_numeric(df["image_w"]),
                    "image-crop-height": pd.to_numeric(df["image_h"]),
                    "image-pixel-size-um": pd.to_numeric(df["cal_const"]),
                }
            )

            out_file = preprocessed_metadata_path(
                output_dir, workunit_name, "", "metadata.csv"
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(out_file, index=False)
            logger.debug(
                "wrote %d rows for workunit %s to %s",
                len(out_df),
                workunit_name,
                out_file,
            )
            n_workunits += 1

    if n_workunits == 0:
        raise ValueError(f"preprocessing produced no output from {archive}")
    logger.info("wrote %d workunit metadata files from %s", n_workunits, archive)
