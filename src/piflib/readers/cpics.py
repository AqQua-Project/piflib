"""
This module provides classes to read and process CPICS image data.

The metadata is stored in a .roicoords.txt file, and the images are stored in tar files (.tar or tar.gz files).
"""

import collections.abc
import contextlib
import functools
import gzip
import logging
import re
import shutil
import tarfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import override
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import parse
import PIL.Image
from natsort import natsorted

from piflib.core.base import ImageAccessor, ImageBundle, ImageSet, SimpleWorkUnit
from piflib.readers.common.utils import (
    log_annotation_join,
    read_annotation_key_value_table,
)

logger = logging.getLogger(__name__)

_image_fn_parser = parse.compile(
    "{year:04d}{month:02d}{day:02d}_{hour:02d}{minute:02d}{second:02d}.{millisecond:03d}.{nthROI:d}.{ext}"
)


class CPICSArchiveCache(
    contextlib.AbstractContextManager, collections.abc.Mapping[str, tarfile.TarFile]
):
    """
    A cache for handling multiple tarfile archives with TarInfo caching.

    The cache is also responsible for opening and closing the tar archives.
    """

    def __init__(self) -> None:
        self._exit_stack = contextlib.ExitStack()
        self._archives: dict[str, tarfile.TarFile] = {}
        # Cache mapping: (tar_fn, image_fn) -> TarInfo
        self._tarinfo_cache: dict[tuple[str, str], tarfile.TarInfo] = {}

    def __getitem__(self, tar_fn: str) -> tarfile.TarFile:
        try:
            return self._archives[tar_fn]
        except KeyError:
            # Validate tar file exists
            if not Path(tar_fn).exists():
                raise KeyError(f"Tar file {tar_fn} does not exist")

            # Open tar file and register with exit stack
            try:
                tar = self._exit_stack.enter_context(tarfile.open(tar_fn))
                self._archives[tar_fn] = tar

                # Build TarInfo cache for this tar file
                # One-time cost when the tar file is first opened
                for member in tar.getmembers():
                    if member.isfile():  # Only cache files, not directories
                        self._tarinfo_cache[(tar_fn, member.name)] = member

            except Exception as e:
                e.add_note(f"Error opening tar file {tar_fn}")
                raise
            return self._archives[tar_fn]

    def get_tarinfo(self, tar_fn: str, image_fn: str) -> tarfile.TarInfo | None:
        """Get TarInfo object for a file in a tar archive."""
        # Ensure tar is opened (this will build cache if needed)
        if tar_fn not in self._archives:
            _ = self[tar_fn]  # This will open and cache TarInfo objects
        return self._tarinfo_cache.get((tar_fn, image_fn))

    def close(self):
        """Close all opened archives."""
        self._archives.clear()
        self._tarinfo_cache.clear()
        self._exit_stack.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __iter__(self) -> Iterator[str]:
        return iter(self._archives)

    def __len__(self):
        return len(self._archives)


class CPICSImageAccessor(ImageAccessor["CPICSImageBundle"]):
    """Provide a mapping interface to access image data inside the tars."""

    @override
    def _get_image(self, key: int) -> np.ndarray:
        try:
            # Lookup image metadata
            image_metadata = self.bundle.raw_metadata.loc[key]

            # Get tar file from cache
            tar_fn = image_metadata["_tar_fn"]
            assert isinstance(tar_fn, str)
            image_fn = image_metadata["image_fn"]
            assert isinstance(image_fn, str)

            # Get TarInfo object from cache
            tarinfo = self.bundle._archive_manager.get_tarinfo(tar_fn, image_fn)
            if tarinfo is None:
                raise KeyError(f"Image {image_fn} not found in tar file {tar_fn}")

            tar = self.bundle._archive_manager[tar_fn]
            try:
                # Use TarInfo object instead of filename - this avoids seeks!
                fl = tar.extractfile(tarinfo)
                if fl is None:
                    raise ValueError(f"tar member {tarinfo} is not a regular file!")
                with fl as f:
                    if f is None:
                        raise KeyError(
                            f"Image {image_fn} not found in tar file {tar_fn}"
                        )
                    pil_image = PIL.Image.open(f)
                    image = np.array(pil_image)
                    if image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError(
                            f"Expected RGB image with 3 channels, got shape {image.shape}"
                        )
                    return image.transpose((2, 0, 1))  # (C, H, W)
            except KeyError:
                raise KeyError(f"Image {image_fn} not found in tar file {tar_fn}")
            except Exception as e:
                e.add_note(f"Error processing image {key} from tar file {tar_fn}")
                raise
        except KeyError:
            raise
        except Exception as e:
            e.add_note(f"Unexpected error accessing image {key}")
            raise


def _csv_numbers(values: pd.Series, bundle: "CPICSImageBundle") -> pd.Series:
    """`values` of a CSV column as floats. A value that is not a number becomes
    NaN, which `[image-defaults]` then fills, so these are counted in a warning."""
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    if count := int((numbers.isna() & values.notna()).sum()):
        logger.warning(
            "Bundle %s: %d values of CSV column %s are not numbers; taken as unknown",
            bundle.path,
            count,
            values.name,
        )
    return numbers


def _known_positions(
    latitude: pd.Series, longitude: pd.Series, bundle: "CPICSImageBundle"
) -> tuple[pd.Series, pd.Series]:
    """Latitude and longitude from the CSV, with positions out of range or with
    only one coordinate set to unknown in both coordinates. Keeping the other
    coordinate would let `[image-defaults]` fill the gap and mix a CSV
    coordinate with a default one."""
    out_of_range = (latitude.abs() > 90) | (longitude.abs() > 180)
    one_sided = ~out_of_range & (latitude.isna() != longitude.isna())
    for discarded, reason in [
        (out_of_range, "are out of range"),
        (one_sided, "have only one of latitude and longitude"),
    ]:
        if count := int(discarded.sum()):
            logger.warning(
                "Bundle %s: %d CSV positions %s; taken as unknown",
                bundle.path,
                count,
                reason,
            )
    unknown = out_of_range | one_sided
    return latitude.mask(unknown), longitude.mask(unknown)


class CPICSImageBundle(ImageBundle):
    """Each CPICSImageBundle refers to all images in a single .roicoords.txt
    file which may need to be accessed through multiple tar files."""

    # The columns of a .roicoords.txt file, by position. The trailing CTD columns
    # (temperature to ctd_time) are named only to parse the file; they are not read
    # because PIF has no fields for them.
    ROICOORDS_HEADER = [
        "roi",
        "datetime",
        "image_fn",
        "x",
        "y",
        "width",
        "height",
        "temperature",
        "conductivity",
        "pressure",
        "salinity",
        "ctd_date",
        "ctd_time",
    ]

    ROICOORDS_DTYPES = {
        # "roi": str,
        "datetime": pd.StringDtype(),
        "image_fn": pd.StringDtype(),
        "x": int,
        "y": int,
        "width": int,
        "height": int,
    }

    def __init__(self, roicoords_path: Path, image_set: "CPICSImageSet"):
        super().__init__(roicoords_path, image_set)

        self._archive_manager = CPICSArchiveCache()

    def close(self):
        self._archive_manager.close()

        return super().close()

    def _get_timezone(self) -> ZoneInfo:
        """Return timezone for datetimes. Required in config when data has no timezone."""
        config = self.image_set.settings.get("cpics", {}).get("image-set-metadata", {})
        if "timezone" not in config:
            raise ValueError(
                "Datetime data has no timezone. Timezone must be specified in "
                "[cpics.image-set-metadata]."
            )
        return ZoneInfo(config["timezone"])

    def _read_raw_roicoords(self) -> pd.DataFrame:
        """Read the raw roicoords txt file without any tar file processing."""
        try:
            # Determine number of columns from the first row
            with self.path.open() as f:
                row = f.readline().split(",")
                names = self.ROICOORDS_HEADER[: len(row)]
                df = pd.read_csv(
                    self.path,
                    sep=",",
                    header=None,
                    names=names,
                    encoding="ISO-8859-1",
                    # Use only the columns for which we defined a dtype
                    dtype={
                        k: v for k, v in self.ROICOORDS_DTYPES.items() if k in names
                    },
                    usecols=[c for c in names if c in self.ROICOORDS_DTYPES],
                    parse_dates=["datetime"] if "datetime" in names else False,
                    low_memory=False,
                    on_bad_lines="skip",
                )

        except Exception:
            logger.warning(f"Could not parse {self.path}, giving up.", exc_info=True)
            # Could not parse file, create empty DataFrame
            return pd.DataFrame(
                [],
                columns=list(self.ROICOORDS_DTYPES.keys()),
            )

        for col in self.ROICOORDS_DTYPES:
            if col not in df.columns:
                df[col] = None

        df = df.astype(self.ROICOORDS_DTYPES)
        df["datetime"] = pd.to_datetime(df["datetime"])
        if df["datetime"].dt.tz is None:
            tz = self._get_timezone()
            df["datetime"] = df["datetime"].dt.tz_localize(tz)

        return df

    @staticmethod
    def _decompress_targz_if_needed(tar_fn: Path) -> Path:
        """
        Decompress .tar.gz to .tar if needed.
        Returns the path to the tar file to use (either original or decompressed).
        """
        # If it's not .tar.gz, return as-is
        if tar_fn.suffixes[-2:] != [".tar", ".gz"]:
            return tar_fn

        # Check if .tar file already exists
        tar_uncompressed = tar_fn.with_suffix("")  # Remove .gz
        if tar_uncompressed.exists():
            return tar_uncompressed

        # Decompress
        logger.info(f"Decompressing {tar_fn.name} to {tar_uncompressed.name}...")
        try:
            with gzip.open(tar_fn, "rb") as gz_file:
                with open(tar_uncompressed, "wb") as tar_file:
                    shutil.copyfileobj(
                        gz_file, tar_file, length=1024 * 1024
                    )  # 1MB chunks
            logger.info(f"Decompressed {tar_fn.name} to {tar_uncompressed.name}")
            return tar_uncompressed
        except Exception as e:
            logger.warning(
                f"Failed to decompress {tar_fn}, using compressed version: {e}"
            )
            return tar_fn  # Fallback to compressed version

    @functools.cached_property
    @override
    def raw_metadata(self) -> pd.DataFrame:
        """Parse roicoords, associate tar files, and merge extra metadata (CSV, syslog)."""
        roicoords = self._read_raw_roicoords()

        # For each image, find the corresponding tar folder. Two layouts occur below
        # data_path: {YYYY}/{YYYYMMDD}/{YYYYMMDD}_{HH}00 and {YYYYMMDD}/{YYYYMMDD}_{HH}00.
        # Resolve the hourly folder once per (date, hour) instead of once per image.
        resolved_folders: dict[str, str] = {}

        def calc_tar_folder_name(image_fn):
            # Parse image_fn
            parse_result = _image_fn_parser.parse(image_fn)

            if parse_result is None:
                logger.warning(f"Warning: Could not parse image filename {image_fn}")
                return None

            fields: Mapping = parse_result.named  # pyright: ignore[reportAttributeAccessIssue]

            day_hour = "{year:04d}{month:02d}{day:02d}/{year:04d}{month:02d}{day:02d}_{hour:02d}00".format_map(
                fields
            )
            if day_hour not in resolved_folders:
                with_year = "{year:04d}/".format_map(fields) + day_hour
                if (self.image_set.data_path / with_year).is_dir() or not (
                    self.image_set.data_path / day_hour
                ).is_dir():
                    resolved_folders[day_hour] = with_year
                else:
                    resolved_folders[day_hour] = day_hour
            return resolved_folders[day_hour]

        roicoords["_tar_folder_name"] = roicoords["image_fn"].apply(
            calc_tar_folder_name
        )

        # Efficiently build a mapping from image filename to tar file for each subfolder
        tarfile_indices = {}
        for tar_folder_name in roicoords["_tar_folder_name"].dropna().unique():
            tar_subfolder_path = self.image_set.data_path / tar_folder_name
            index = {}
            duplicates_in_folder = []  # Track duplicates for this folder

            # deterministic resolution of an image present in two tars
            for tar_fn in natsorted(tar_subfolder_path.glob("*.tar*")):
                if tarfile.is_tarfile(tar_fn):
                    try:
                        # Decompress .tar.gz to .tar if needed
                        actual_tar_fn = self._decompress_targz_if_needed(tar_fn)

                        # Use decompressed file for fast getnames()
                        with tarfile.open(actual_tar_fn) as tar:
                            for name in tar.getnames():
                                if name in index:
                                    # Duplicate detected - already seen in another tar file
                                    duplicates_in_folder.append(
                                        {
                                            "image_fn": name,
                                            "first_tar": index[name],
                                            "duplicate_tar": str(actual_tar_fn),
                                        }
                                    )
                                    # Keep the first occurrence, don't overwrite
                                else:
                                    # First time seeing this image - add it
                                    index[name] = str(actual_tar_fn)
                    except Exception as e:
                        logger.warning(f"Could not open tar file {tar_fn}: {e}")

            tarfile_indices[tar_folder_name] = index

            # Log duplicates for this folder
            if duplicates_in_folder:
                duplicate_count = len(duplicates_in_folder)
                logger.info(
                    f"Bundle {self.path.name}: Found {duplicate_count} duplicate images "
                    f"across multiple tar files in folder {tar_folder_name}"
                )
                # Log first few examples
                for dup in duplicates_in_folder[:5]:
                    logger.debug(
                        f"  Duplicate: {dup['image_fn']} in both {Path(dup['first_tar']).name} "
                        f"and {Path(dup['duplicate_tar']).name}"
                    )
                if duplicate_count > 5:
                    logger.debug(f"  ... and {duplicate_count - 5} more duplicates")

        def lookup_tar_fn(row):
            folder = row["_tar_folder_name"]
            image_fn = row["image_fn"]
            if folder in tarfile_indices:
                return tarfile_indices[folder].get(image_fn, None)
            return None

        roicoords["_tar_fn"] = roicoords.apply(lookup_tar_fn, axis=1)

        # Drop rows where no tar was found
        drop_mask = pd.isna(roicoords["_tar_fn"])
        missing_count = drop_mask.sum()
        total_count = len(roicoords)
        logger.warning(
            f"Bundle {self.path}: {missing_count:,d} ({missing_count / total_count:.2%}) images without tar file"
        )
        roicoords = roicoords[~drop_mask]

        image_set = self.image_set
        assert isinstance(image_set, CPICSImageSet)

        # Merge image-set level CSV metadata
        if image_set._csv_metadata is not None:
            roicoords = roicoords.merge(
                image_set._csv_metadata,
                left_on="image_fn",
                right_on="filename",
                how="left",
                suffixes=("", "_csv"),
            )

        annotations = image_set._annotation_metadata
        if annotations is not None:
            assert image_set._annotation_file is not None
            roicoords = roicoords.merge(annotations, on="image_fn", how="left")
            # no warning on a bundle matching nothing: the table covers the whole
            # image set, and a partially labelled one leaves most bundles out. A
            # key format mismatch shows as "annotated 0 of N" on every bundle.
            log_annotation_join(
                self,
                roicoords,
                annotations,
                value_column="_annotation_label",
                join_key="image_fn",
                source=image_set._annotation_file.name,
            )

        # Merge bundle-level syslog metadata (adds fps via interval matching)
        roicoords = self._merge_syslog_metadata(roicoords)

        return roicoords

    def _load_syslog_metadata(self) -> pd.DataFrame:
        """Load and parse syslog files for this bundle.

        Syslog files are expected to be in a 'syslog' directory at the image-set level,
        with the same base name as the roicoords file.

        # Bundle level syslog metadata (one per bundle) configuration in the image-set.toml:
        [cpics.bundle-metadata]
        syslog-file = "*.syslog.txt"  # Glob pattern relative to bundle location
        syslog-fields = ["elapsed-time", "total-images"]"""

        result = pd.DataFrame()
        config = self.image_set.settings.get("cpics", {}).get("bundle-metadata", {})

        if "syslog-file" in config:
            # Syslog files are in a 'syslog' directory with same name as roicoords file
            # Get base name of roicoords file (without .roicoords.txt extension)
            # e.g., "sample" from "sample.roicoords.txt" or "20240101" from "20240101.roicoords.txt"
            roicoords_name = self.path
            if roicoords_name.suffix == ".txt":
                roicoords_name = roicoords_name.with_suffix("")
            roicoords_stem = roicoords_name.stem

            # Construct syslog file path: data_path/syslog/{roicoords_stem}.syslog.txt
            syslog_dir = self.image_set.data_path / "syslog"
            syslog_pattern = config["syslog-file"]

            # Replace pattern with actual filename based on roicoords name
            # If pattern is "*.syslog.txt", construct "{roicoords_stem}.syslog.txt"
            if "*" in syslog_pattern:
                # Replace * with roicoords stem
                syslog_filename = syslog_pattern.replace("*", roicoords_stem)
                syslog_file = syslog_dir / syslog_filename
            else:
                # Use pattern as-is, but in syslog directory
                syslog_file = syslog_dir / syslog_pattern

            # Check if file exists
            if not syslog_file.exists():
                logger.warning(
                    f"Syslog file not found at {syslog_file} for bundle {self.path.name}. "
                    f"Configuration specifies syslog-file = '{syslog_pattern}'. "
                    f"Continuing without syslog metadata."
                )
                return result

            logger.info(
                f"Found syslog file {syslog_file.name} for bundle {self.path.name}"
            )

            # Parse syslog file
            fields = config.get("syslog-fields", [])
            syslog_metadata = self._parse_syslog_file(syslog_file, fields)

            result = syslog_metadata

        return result

    def _parse_syslog_file(self, syslog_path: Path, fields: list[str]) -> pd.DataFrame:
        """Parse syslog file and extract configured fields with haul tracking.

        Handles multiple restarts by tracking "RBR Monitor Started" events.
        Calculates FpS per entry:
        - First entry after "RBR Monitor Started": cumulative (total_images / elapsed_time)
        - Subsequent entries: incremental ((total_images[i] - total_images[i-1]) / (elapsed_time[i] - elapsed_time[i-1]))
        """
        if "elapsed-time" not in fields or "total-images" not in fields:
            raise ValueError(
                f"Both 'elapsed-time' and 'total-images' must be in syslog-fields for FpS calculation. "
                f"Configured fields: {fields}. This indicates a configuration error."
            )

        # Regex patterns
        timestamp_pattern = r"(\d{4}/\d{2}/\d{2})\s+(\d{2}:\d{2}:\d{2}\.\d{3})"
        rbr_started_pattern = r"RBR Monitor Started"
        cpics_entry_pattern = (
            r"CPICS Elapsed Time:\s+(\d{2}):(\d{2}):(\d{2})\s+Total Images:\s+(\d+)"
        )

        entries = []
        current_haul = 0
        last_entry_in_haul = None  # (total_images, elapsed_time)

        with open(syslog_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                # Check for "RBR Monitor Started" - marks start of new haul
                if re.search(rbr_started_pattern, line):
                    current_haul += 1
                    last_entry_in_haul = None
                    continue

                # Check for CPICS Elapsed Time entry
                cpics_match = re.search(cpics_entry_pattern, line)
                if cpics_match:
                    # Extract timestamp from line
                    timestamp_match = re.search(timestamp_pattern, line)
                    if not timestamp_match:
                        continue

                    date_str, time_str = timestamp_match.groups()
                    # Convert syslog timestamp to pandas datetime
                    # Format: "2022/06/11 08:03:30.292"
                    timestamp_str = f"{date_str} {time_str}"
                    try:
                        timestamp = pd.to_datetime(
                            timestamp_str, format="%Y/%m/%d %H:%M:%S.%f"
                        )
                        if timestamp.tz is None:
                            tz = self._get_timezone()
                            timestamp = timestamp.tz_localize(tz)
                    except Exception:
                        logger.warning(
                            f"Could not parse timestamp from line: {line[:80]}"
                        )
                        continue

                    # Extract elapsed time and total images
                    hours, minutes, seconds, total_images = map(
                        int, cpics_match.groups()
                    )
                    elapsed_seconds = hours * 3600 + minutes * 60 + seconds

                    # Calculate FpS
                    if last_entry_in_haul is None:
                        # First entry in haul: cumulative calculation
                        if elapsed_seconds > 0:
                            fps = total_images / elapsed_seconds
                        else:
                            fps = float("nan")
                    else:
                        # Subsequent entry: incremental calculation
                        prev_total, prev_elapsed = last_entry_in_haul
                        delta_images = total_images - prev_total
                        delta_time = elapsed_seconds - prev_elapsed

                        if delta_time > 0:
                            fps = delta_images / delta_time
                        else:
                            fps = float("nan")

                    entries.append(
                        {
                            "timestamp": timestamp,
                            "elapsed-time": elapsed_seconds,
                            "total-images": total_images,
                            "haul_id": current_haul,
                            "fps": fps,
                        }
                    )

                    # Update last entry for next incremental calculation
                    last_entry_in_haul = (total_images, elapsed_seconds)

        if not entries:
            logger.warning(f"No CPICS entries found in {syslog_path}")

        return pd.DataFrame(entries)

    def _calculate_syslog_intervals(
        self, syslog_metadata: pd.DataFrame
    ) -> pd.DataFrame:
        """Calculate time intervals for each syslog entry.

        Each syslog entry covers the interval [previous_entry_timestamp, current_entry_timestamp].
        For the first entry in a haul: [timestamp - elapsed_time, timestamp].

        Args:
            syslog_metadata: DataFrame with columns: timestamp, elapsed-time, haul_id

        Returns:
            DataFrame with added columns: interval_start, interval_end
        """
        # Sort syslog entries chronologically to build intervals
        syslog_sorted = syslog_metadata.sort_values("timestamp", ascending=True)

        # Calculate interval_start and interval_end for each entry
        interval_starts = []
        interval_ends = []
        prev_timestamp = None
        prev_haul_id = None

        for idx, syslog_row in syslog_sorted.iterrows():
            entry_timestamp = syslog_row["timestamp"]
            elapsed_time = float(syslog_row["elapsed-time"])
            haul_id = syslog_row["haul_id"]

            # Check if this is the first entry in its haul
            is_first_in_haul = prev_haul_id is None or prev_haul_id != haul_id

            if is_first_in_haul:
                # First entry: interval starts from timestamp - elapsed_time
                interval_start = entry_timestamp - pd.Timedelta(seconds=elapsed_time)
            else:
                # Subsequent entry: interval starts from previous entry's timestamp
                if prev_timestamp is None:
                    # Fallback: use same logic as first entry (shouldn't happen in practice)
                    logger.warning(
                        f"Unexpected: prev_timestamp is None for non-first entry in haul {haul_id}"
                    )
                    interval_start = entry_timestamp - pd.Timedelta(
                        seconds=elapsed_time
                    )
                else:
                    interval_start = prev_timestamp

            interval_starts.append(interval_start)
            interval_ends.append(entry_timestamp)

            # Update for next iteration
            prev_timestamp = entry_timestamp
            prev_haul_id = haul_id

        syslog_sorted = syslog_sorted.copy()
        syslog_sorted["interval_start"] = interval_starts
        syslog_sorted["interval_end"] = interval_ends

        return syslog_sorted

    def _match_syslog_fps_to_roicoords(
        self, roicoords: pd.DataFrame, syslog_with_intervals: pd.DataFrame
    ) -> pd.DataFrame:
        """Match roicoords timestamps to syslog entries and assign FpS values.

        Uses pd.IntervalIndex for O(n log m) vectorized interval matching instead of
        O(n*m) nested loops.

        Args:
            roicoords: DataFrame with datetime column
            syslog_with_intervals: DataFrame with interval_start, interval_end, and fps columns

        Returns:
            roicoords DataFrame with fps column added/updated
        """
        # Create IntervalIndex from syslog intervals
        # Use closed="left" ([start, end)) to avoid overlap at shared boundaries
        intervals = pd.IntervalIndex.from_arrays(
            syslog_with_intervals["interval_start"],
            syslog_with_intervals["interval_end"],
            closed="left",
        )

        # Get indices of matching intervals for each roicoords timestamp (-1 if no match)
        indices = intervals.get_indexer(pd.Index(roicoords["datetime"]))

        # Map fps values: use NaN for unmatched (-1) indices
        fps_values = syslog_with_intervals["fps"].values
        roicoords["fps"] = [fps_values[i] if i >= 0 else float("nan") for i in indices]

        return roicoords

    def _merge_syslog_metadata(self, roicoords: pd.DataFrame) -> pd.DataFrame:
        """Merge bundle-level syslog metadata with roicoords.

        Args:
            roicoords: DataFrame with datetime column

        Returns:
            roicoords DataFrame with fps column added
        """
        syslog_metadata = self._load_syslog_metadata()
        if syslog_metadata.empty:
            return roicoords

        # Validate required columns
        required_columns = ["timestamp", "fps", "haul_id"]
        missing_columns = [
            col for col in required_columns if col not in syslog_metadata.columns
        ]
        if missing_columns:
            logger.warning(
                f"Bundle {self.path.name}: Syslog metadata missing required columns: {missing_columns}"
            )
            return roicoords

        # Calculate intervals for each syslog entry
        syslog_with_intervals = self._calculate_syslog_intervals(syslog_metadata)

        # Match roicoords timestamps to syslog entries and assign FpS
        roicoords = self._match_syslog_fps_to_roicoords(
            roicoords, syslog_with_intervals
        )

        # Log statistics
        fps_series = pd.Series(roicoords["fps"])
        fps_valid = fps_series.notna().sum()
        total_rows = len(roicoords)
        if fps_valid > 0:
            logger.info(
                f"Bundle {self.path.name}: Matched FpS for {fps_valid}/{total_rows} images"
            )
        else:
            logger.warning(
                f"Bundle {self.path.name}: No FpS values matched for any images"
            )

        return roicoords

    def validate_images_in_tarfiles(self, roicoords: pd.DataFrame | None = None):
        """Check for images listed in metadata but missing from their assigned tar files."""
        if roicoords is None:
            roicoords = self.raw_metadata
        missing_in_tar = []
        for tar_fn, group in roicoords.groupby("_tar_fn"):
            try:
                tar_path = Path(str(tar_fn))
                with tarfile.open(tar_path) as tar:
                    tar_members = set(tar.getnames())
                    missing = group.loc[
                        ~group["image_fn"].isin(tar_members), "image_fn"
                    ]
                    missing_in_tar.extend(missing)
            except Exception as e:
                logger.error(f"Error checking tar file {tar_fn}: {e}")
        if missing_in_tar:
            logger.warning(
                f"Bundle {self.path}: {len(missing_in_tar)} images found in roicoords but missing from tar files:"
            )
            for fn in missing_in_tar[:10]:  # Show first 10 missing files
                logger.warning(f"  - {fn}")
            if len(missing_in_tar) > 10:
                logger.warning(f"  ... and {len(missing_in_tar) - 10} more")

    @property
    @override
    def _metadata(self) -> pd.DataFrame:
        column_map = {
            "image_fn": "image-name",
            "datetime": "image-datetime",
            "x": "image-x",
            "y": "image-y",
            "width": "image-width",
            "height": "image-height",
            "fps": "image-realtime-fps",
        }
        # Only emit columns the source actually has: a column created empty would be
        # typed `object` and fail the numeric dtype check (e.g. fps without syslog).
        # Absent optional columns are written as null by the conversion.
        available_cols = [
            col for col in column_map.keys() if col in self.raw_metadata.columns
        ]
        metadata = self.raw_metadata[available_cols].rename(columns=column_map)

        if "_annotation_label" in self.raw_metadata.columns:
            # An unlabelled image keeps the join's NaN, which validation turns into
            # None. An empty array would instead mean "annotated with nothing" and
            # block an `[image-defaults]` annotation.
            metadata["image-annotations"] = self.raw_metadata["_annotation_label"]

        # Position from the image-set CSV (merged in raw_metadata), accepting both
        # short and long column names.
        position_map = {
            "image-latitude": ["lat", "latitude"],
            "image-longitude": ["lon", "longitude"],
            "image-depth-meters": ["depth"],
        }
        for target, candidates in position_map.items():
            source = next(
                (c for c in candidates if c in self.raw_metadata.columns), None
            )
            if source is not None:
                metadata[target] = _csv_numbers(self.raw_metadata[source], self)
        if {"image-latitude", "image-longitude"} <= set(metadata.columns):
            metadata["image-latitude"], metadata["image-longitude"] = _known_positions(
                metadata["image-latitude"], metadata["image-longitude"], self
            )

        return metadata

    @functools.cached_property
    @override
    def images(self) -> CPICSImageAccessor:
        return CPICSImageAccessor(self)


class CPICSImageSet(ImageSet):
    @functools.cached_property
    def _csv_metadata(self) -> pd.DataFrame | None:
        """Load image-set level CSV metadata if configured. Code expects one csv file per image set. CSV file must contain a 'filename' column.
        Configuration structure in the image-set.toml:
        [meta]
        # ... existing meta fields ...

        [cpics.image-set-metadata]
        csv-file = "CPICSExtraVariables.csv"  # Filename relative to data_path
        csv-fields = ["latitude", "longitude", "temperature", "salinity", "depth"]
        timezone = "UTC"  # Timezone for roicoords and syslog datetimes (no default)"""

        config = self.settings.get("cpics", {}).get("image-set-metadata", {})
        if "csv-file" not in config:
            return None

        # Load CSV file from data_path
        csv_file = self.data_path / config["csv-file"]

        if not csv_file.exists():
            raise FileNotFoundError(
                f"CSV file not found: {csv_file} (configured as {config['csv-file']}). "
                "Image-set metadata is configured but the file is missing."
            )

        # Load CSV
        csv_metadata = pd.read_csv(csv_file)

        # Ensure filename column exists for matching
        if "filename" not in csv_metadata.columns:
            raise ValueError(
                f"Matching only supported on filename column. Filename column not found in CSV file {csv_file}. "
            )

        # Columns that csv-fields does not name never reach the bundles' metadata,
        # even if no configured field is found: a CSV `lat` or `depth` column would
        # otherwise replace the image set's position defaults unasked.
        fields = config.get("csv-fields", [])
        missing = [f for f in fields if f not in csv_metadata.columns]
        if missing:
            logger.warning("Fields missing in CSV file %s: %s", csv_file, missing)
        present = [f for f in fields if f in csv_metadata.columns and f != "filename"]
        return csv_metadata[["filename", *present]]

    @functools.cached_property
    def _annotation_file(self) -> Path | None:
        """The image-set level class-label annotation file, or None if the image
        set does not configure one. Bundles name it when logging their join.
        """
        config = self.settings.get("cpics", {}).get("image-set-metadata", {})
        if "annotation-file" not in config:
            return None

        annotation_file = self.data_path / config["annotation-file"]
        if not annotation_file.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {annotation_file} (configured as "
                f"{config['annotation-file']}). Image-set annotations are "
                "configured but the file is missing."
            )
        return annotation_file

    @functools.cached_property
    def _annotation_metadata(self) -> pd.DataFrame | None:
        """The class labels of :py:attr:`_annotation_file`, as an ``[image_fn,
        _annotation_label]`` table for the bundles to join on their image filenames.
        Configured in ``[cpics.image-set-metadata]``, see the CPICS source data docs.
        """
        annotation_file = self._annotation_file
        if annotation_file is None:
            return None

        config = self.settings["cpics"]["image-set-metadata"]
        return read_annotation_key_value_table(
            annotation_file,
            key_column=config["annotation-image-column"],
            value_column=config["annotation-label-column"],
            rename_key_to="image_fn",
            rename_value_to="_annotation_label",
        )

    def work_units(self) -> list[SimpleWorkUnit]:
        wus = []
        data_path = self.data_path

        if not data_path.exists():
            logger.error(f"Raw directory not found: {data_path}")
            return wus

        if not data_path.is_dir():
            logger.error(f"Raw path is not a directory: {data_path}")
            return wus

        # deterministic work unit and therefore LMDB key order
        for roicoords_path in natsorted(data_path.rglob("*.roicoords.txt")):
            bundle = CPICSImageBundle(roicoords_path, self)
            wus.append(SimpleWorkUnit([bundle]))

        return wus
