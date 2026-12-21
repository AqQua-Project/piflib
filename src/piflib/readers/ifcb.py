"""Reader for IFCB data.
IFCBImageBundle, IFCBImageSet: Specialized ImageBundle and ImageSet
implementations for data in the (WHOI) IFCB (dashboard) format. The data can be
stored in "raw" roi/adc/hdr files or as pngs in zipped bins. pyifcb is used to read data.
"""

import functools
import logging
import re
import tempfile
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from enum import StrEnum
from pathlib import Path
from typing import override

import ifcb
import ifcb.data
import ifcb.data.adc
import ifcb.data.files
import ifcb.data.zip
import numpy as np
import pandas as pd
from natsort import natsorted

from piflib.core.base import (
    ImageAccessor,
    ImageBundle,
    ImageSet,
    Repository,
    SimpleWorkUnit,
    Settings,
    WorkUnit,
)
from piflib.core.settings_schema import IFCB_DEFAULT_MAX_TIME_GAP_SECONDS

logger = logging.getLogger(__name__)


class IFCBFileExtension(StrEnum):
    """File extensions used in IFCB data."""

    ADC = ".adc"
    ROI = ".roi"
    HDR = ".hdr"
    ZIP = ".zip"


class IFCBImageAccessor(ImageAccessor["IFCBImageBundle"]):
    """Provide a mapping interface to access IFCB image data."""

    @override
    def _get_image(self, key: int) -> np.ndarray:
        """Retrieve an image by its key."""
        img_array = self.bundle.bin.images[key]
        return np.expand_dims(img_array, 0)  # add channel dimension


class IFCBImageBundle(ImageBundle, ABC):
    """A bundle ("bin") of an IFCB dataset."""

    image_set: "IFCBImageSet"

    @functools.cached_property
    @abstractmethod
    def bin(self) -> "ifcb.data.files.FilesetBin | ifcb.data.zip.ZipBin":
        """Access to IFCB bin, to be implemented in specialized class
        depending on used file backend.
        """

    @override
    def close(self):
        """In addition to the general `ImageBundle.close()` functionality,
        calls `.close()` on the underlying 'bin'."""
        if "bin" in self.__dict__:
            self.bin.close()

        return super().close()

    @override
    def __len__(self) -> int:
        """Return the number of images in the bundle."""
        try:
            return len(self.raw_metadata)
        except pd.errors.EmptyDataError:  # if data or header from csv is empty
            return 0

    @property
    def _ifcb_fileset_metadata_renamed(self) -> pd.DataFrame:
        """Raw metadata from the bin with column names from IFCB schema."""
        # Map inter column names in `self.bin.images_adc` to schema fields
        schema: ifcb.data.adc.SCHEMA_VERSION_1 | ifcb.data.adc.SCHEMA_VERSION_2 = (
            self.bin.schema
        )
        idx2name: dict[int, str] = {
            getattr(schema, n): n
            for n in dir(schema)
            if not n.startswith("_") and n == n.upper()
        }
        meta = self.bin.images_adc.rename(columns=idx2name)[idx2name.values()]

        # if at one point we decide to include the information from hdr again, this is the way.
        # field_names = list(self.bin.headers.keys())
        # field_values = list(self.bin.headers.values())
        # meta[field_names] = field_values
        return meta

    @property
    @override
    def _metadata(self) -> pd.DataFrame:
        """Metadata in the PIF metadata format as specified in
        :ref:`metadata`."""
        select_columns = ["image-name"]
        new_columns = {
            "image-datetime": self.bin.timestamp,
        }
        for mapping_key, mapping_value in (
            self.image_set.settings.get("ifcb", {})
            .get("mapping", {})
            .get("fields", {})
            .items()
        ):
            source_type = mapping_value.get("source-type", "hdr")
            source_name = mapping_value["source-name"]
            source_factor = mapping_value.get("source-factor", None)
            if source_type.lower() == "hdr":
                if source_name not in self.bin.headers.keys():
                    continue
                value = self.bin.headers[source_name]
            elif source_type.lower() == "csv":  # csv
                df = self.image_set.meta_csv
                if df is None:
                    raise ValueError(
                        "csv source-type requires [ifcb.mapping.csv-file] config."
                    )

                lid = self.bin.lid

                if lid not in df.index:
                    logger.warning(
                        "Could not find bin %s in .csv metadata file, resorting to default.",
                        lid,
                    )
                    continue

                value = df.at[lid, source_name]
            elif source_type.lower() == "sb":
                if self.image_set.bundle_defaults_metadata is None:
                    raise ValueError(
                        "bundle-level default metadata expected for sb/seabass source-type."
                        "Please supply the appropriate path in ifcb.mapping.seabass-metadata"
                    )
                lid = self.bin.lid
                df = self.image_set.bundle_defaults_metadata

                if lid not in df.index:
                    logger.warning(
                        "Could not find .sb file for bin %s, resorting to default.",
                        lid,
                    )
                    continue

                value = df.at[lid, source_name]
            elif source_type.lower() == "timeseries-csv":
                df = self.image_set.timeseries_csv
                if df is None:
                    raise ValueError(
                        "timeseries-csv source-type requires [ifcb.mapping.timeseries-csv] config."
                    )
                ts = pd.Timestamp(new_columns["image-datetime"]).tz_convert("UTC")
                idx = df.index.get_indexer(pd.Index([ts]), method="nearest")[0]
                gap = abs(pd.Timestamp(df.index[int(idx)]) - ts)
                max_gap_s = self.image_set.settings["ifcb"]["mapping"][
                    "timeseries-csv"
                ].get("max-time-gap-seconds", IFCB_DEFAULT_MAX_TIME_GAP_SECONDS)
                if gap.total_seconds() > max_gap_s:
                    logger.warning(
                        "Bin %s: nearest SCS timestamp is %.0f s away (max %s s), skipping (%d images)",
                        self.bin.lid,
                        gap.total_seconds(),
                        max_gap_s,
                        len(self.raw_metadata),
                    )
                    continue
                value = df[source_name].iloc[idx]
            else:
                raise ValueError(f"The source-type {source_type} is not supported.")
            if mapping_value.get("source-longitude-wrap", False):
                value = (value + 180.0) % 360.0 - 180.0  # pyright: ignore[reportOperatorIssue]
            if source_factor is not None:
                value *= source_factor
            new_columns[mapping_key] = value

        return self.raw_metadata[select_columns].assign(**new_columns)

    @functools.cached_property
    @override
    def images(self) -> IFCBImageAccessor:
        """Provide an accessor to the images in this bundle.
        This guarantees (raw) metadata and image keys to be synced.
        """
        return IFCBImageAccessor(self)


class FilesetIFCBImageBundle(IFCBImageBundle):
    """A bundle of IFCB data stored in a fileset (.adc, .roi, .hdr files)."""

    def __init__(
        self,
        path: str | Path,
        image_set: "IFCBImageSet",
    ) -> None:
        """
        Parameters
        ----------
        path : str | Path
            Absolute path of the .adc, .roi, and .hdr files (no extension).
        image_set : IFCBImageSet
            The image set this bundle belongs to.
        """
        super().__init__(path, image_set)

        self._fileset = ifcb.data.files.Fileset(str(self.path))

    @functools.cached_property
    @override
    def bin(self) -> "ifcb.data.files.FilesetBin":
        return ifcb.data.files.FilesetBin(self._fileset)

    @functools.cached_property
    @override
    def raw_metadata(self) -> pd.DataFrame:
        """Raw metadata from the ADC file, with column names from the IFCB schema.
        With additional 'image-name' column and records with ROI_HEIGHT <= 0 filtered out.
        """
        meta = (_df := self._ifcb_fileset_metadata_renamed).assign(
            **{"image-name": self.bin.pid.pid + "_" + _df.index.astype(str)}
        )
        filtered = meta[
            meta["ROI_HEIGHT"] > 0
        ]  # can be 0, having inspected pyifcb source code
        if len(filtered) < len(meta):
            logging.debug(
                "IFCB bundle %s has %d images with zero ROI height.",
                self.bin.pid,
                len(meta) - len(filtered),
            )
        return filtered


class ZipIFCBImageBundle(IFCBImageBundle):
    """IFCBImageBundle with Zip backend"""

    def __init__(self, path: str | Path, image_set: "IFCBImageSet") -> None:
        """
        Parameters
        ----------
        path : str | Path
            Absolute path to the zip file containing the IFCB data.
        image_set : IFCBImageSet
            The image set this bundle belongs to.
        """

        super().__init__(path, image_set)

    @functools.cached_property
    @override
    def bin(self) -> ifcb.data.zip.ZipBin:
        return ifcb.data.zip.ZipBin(str(self.path))

    @functools.cached_property
    @override
    def raw_metadata(self) -> pd.DataFrame:
        """Raw metadata from the ADC file, with column names from the IFCB schema.
        With additional 'image-name' column and records with ROI_HEIGHT <= 0 or no matching
        image file in the archive filtered out.
        """
        # append image names as in archive
        meta = (df := self._ifcb_fileset_metadata_renamed).assign(
            **{"image-name": df.index.map(lambda i: self.bin.images.arcname(i))}
        )
        assert self.bin._zip is not None, "Zip file is not open"  # mostly for pyright
        filtered = meta[
            (
                meta["image-name"].isin(self.bin._zip.namelist())
            )  # filter out images that do not exist in the archive
            & (
                meta["ROI_HEIGHT"] > 0
            )  # can apparently be 0, having inspecting pyifcb source code
        ]
        if (n_filtered := len(filtered)) < (n := len(meta)):
            logging.debug(
                "IFCB bundle %s lists %d images (%d%%) "
                "with zero ROI height or for which PNG could not be retrieved.",
                self.bin.pid,
                n_faulty := n - n_filtered,
                round(n_faulty / n * 100, 2),
            )
        return filtered


class ZipArchiveWorkUnit(WorkUnit):
    """A work unit for processing a zip archive of IFCB bins."""

    def __init__(
        self,
        archives: Sequence[Path],
        image_set: "IFCBImageSet",
        archive_prefix: str | None = None,
    ):
        """
        Parameters
        ----------
        archives : list[Path]
            List of paths to zip files containing IFCB bins.
        image_set : IFCBImageSet
            The image set this work unit belongs to.
        archive_prefix : str | None
            If set, only process members within this sub-folder of the archive
            (as returned by ``zipfile.Path.at``, e.g. ``"D20211118/"``).
            Members are discovered recursively, so bins may be nested at any depth.
        """
        self.archives = archives
        self.image_set = image_set
        self.archive_prefix = archive_prefix
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self._zip: zipfile.ZipFile | None = None

    @override
    def close(self):
        """Close the work unit, releasing the open zip file and temporary directory."""
        if self._zip is not None:
            self._zip.close()
            self._zip = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        super().close()

    @override
    def __iter__(self) -> Iterator[ZipIFCBImageBundle | FilesetIFCBImageBundle]:
        """Iterate over the bins in the zip archive."""
        for archive in self.archives:
            self._zip = zipfile.ZipFile(archive)
            with self._zip as zf:
                prefix = self.archive_prefix or ""
                archive_members = [
                    info.filename
                    for info in zf.infolist()
                    if info.filename.startswith(prefix)
                    and not info.is_dir()
                    and info.file_size > 0
                    and Path(info.filename).stem not in self.image_set.bundles_to_skip
                ]
                for member in archive_members:
                    self._tmpdir = tempfile.TemporaryDirectory()
                    with self._tmpdir as tmpdir:
                        bundle = self._create_bundle_from_archive_member(
                            zf, member, archive_members, tmpdir
                        )
                        if bundle is not None:
                            yield bundle
                    self._tmpdir = None

    def _create_bundle_from_archive_member(
        self,
        open_archive: zipfile.ZipFile,
        member: str,
        archive_members: list[str],
        extract_dest: Path | str,
    ) -> ZipIFCBImageBundle | FilesetIFCBImageBundle | None:
        """Create an IFCBImageBundle from a member of the zip archive."""
        member_path = Path(member)
        extension = member_path.suffix.lower()
        if extension == IFCBFileExtension.ZIP:
            return self._create_zip_bundle_from_archive(
                open_archive, member, extract_dest
            )
        elif extension == IFCBFileExtension.ROI:
            return self._create_fileset_bundle_from_archive(
                open_archive, member_path, archive_members, extract_dest
            )
        elif extension not in (
            IFCBFileExtension.ADC,
            IFCBFileExtension.HDR,
        ):
            logger.warning(
                "IFCB bundle %s has unexpected file type %s, skipping.",
                member_path.stem,
                extension,
            )

    def _create_zip_bundle_from_archive(
        self,
        open_archive: zipfile.ZipFile,
        member: str,
        extract_dest: Path | str,
    ) -> ZipIFCBImageBundle | None:
        """Create a ZipIFCBImageBundle from a zip archive."""
        try:
            tmp_bin_path = open_archive.extract(member, extract_dest)
            return ZipIFCBImageBundle(tmp_bin_path, self.image_set)
        except Exception as e:
            logger.error(
                "Error reading zip bundle %s: %s",
                member,
                e,
            )

    def _create_fileset_bundle_from_archive(
        self,
        open_archive: zipfile.ZipFile,
        member_path: Path,
        archive_members: list[str],
        extract_dest: Path | str,
    ) -> FilesetIFCBImageBundle | None:
        """Create a FilesetIFCBImageBundle from a zip archive."""
        if (
            str(member_path.with_suffix(IFCBFileExtension.ADC)) in archive_members
            and str(member_path.with_suffix(IFCBFileExtension.HDR)) in archive_members
        ):
            try:
                self._extract_file_set(
                    str(member_path.with_suffix("")), open_archive, extract_dest
                )
                return FilesetIFCBImageBundle(
                    Path(extract_dest, member_path.with_suffix("")), self.image_set
                )
            except Exception as e:
                logger.error(
                    "Error reading fileset bundle %s: %s",
                    member_path.stem,
                    e,
                )
        else:
            logger.warning(
                "IFCB bundle %s is missing .adc or .hdr file, skipping.",
                member_path.stem,
            )

    @staticmethod
    def _extract_file_set(pid: str, archive: zipfile.ZipFile, dest: Path | str) -> None:
        """Extract a fileset from the zip archive to the destination directory."""
        for ext in (
            IFCBFileExtension.ROI,
            IFCBFileExtension.ADC,
            IFCBFileExtension.HDR,
        ):
            archive.extract(pid + ext, dest)

    def __repr__(self) -> str:
        return self._repr_format(self.archives)


class IFCBImageSet(ImageSet):
    """An image set ("dataset") from the IFCB dashboard."""

    def __init__(
        self,
        path: Path,
        settings: Settings,
        parent: Repository | None = None,
    ) -> None:
        super().__init__(path, settings, parent)

    @functools.cached_property
    def bundles_to_skip(self):
        if self.settings.get("ifcb", {}).get("mapping", {}).get("csv-file", None):
            if (
                skip_field := self.settings.get("ifcb", {})
                .get("mapping", {})
                .get("skip", "skip")
            ):
                df = self.meta_csv
                if df is not None and skip_field in df.columns:
                    true_vals = {"1", "true", "yes", "y", "t"}
                    return set(
                        df.index[df[skip_field].astype(str).str.lower().isin(true_vals)]
                    )
        return set()

    @functools.cached_property
    def meta_csv(self):
        if csv_path := (
            self.settings.get("ifcb", {}).get("mapping", {}).get("csv-file", None)
        ):
            bin_col = self.settings["ifcb"]["mapping"]["bin-col"]
            return pd.read_csv(
                self.data_path / csv_path,
                index_col=bin_col,
            )

    @functools.cached_property
    def timeseries_csv(self) -> pd.DataFrame | None:
        """Load a time-indexed CSV for nearest-timestamp field lookups.

        Configured via ``[ifcb.mapping.timeseries-csv]`` with keys ``file``
        (path relative to ``data_path``) and ``time-col`` (timestamp column name).
        Returns a DataFrame sorted by a UTC DatetimeIndex, or ``None`` if not configured.
        """
        if cfg := (
            self.settings.get("ifcb", {}).get("mapping", {}).get("timeseries-csv", None)
        ):
            time_col = cfg["time-col"]
            df = pd.read_csv(self.data_path / cfg["file"])
            if df.empty:
                raise ValueError(f"timeseries-csv file {cfg['file']!r} is empty.")
            df[time_col] = pd.to_datetime(df[time_col], utc=True)
            return df.set_index(time_col).sort_index()

    @functools.cached_property
    def bundle_defaults_metadata(self) -> pd.DataFrame | None:
        def read_sb_header(filename):
            header = {}
            with open(filename) as fl:
                found_header = False
                for line in fl:
                    if "/begin_header" in line:
                        found_header = True
                        continue
                    if "/end_header" in line:
                        break
                    if found_header and line.startswith("/"):
                        k, v = line[1:].split("=", 1)
                        v = v.strip()  # removes \n and other stuff
                        if "latitude" in k or "longitude" in k:
                            v = v.split("[DEG]")[0]

                        try:
                            v = pd.to_numeric(v)
                        except ValueError:
                            pass

                        header[k] = v
            return header

        if bdm_path := (
            self.settings.get("ifcb", {})
            .get("mapping", {})
            .get("seabass-metadata", None)
        ):
            metadata = {}
            with zipfile.ZipFile(self.data_path / bdm_path) as zf:
                pattern = re.compile(r"_(?P<bin>D\d{8}T\d{6}_IFCB\d+)\.sb$")
                with tempfile.TemporaryDirectory() as tmp_dir:
                    for member in zf.namelist():
                        if match := pattern.search(member):
                            bin = match.group("bin")
                            metadata[bin] = read_sb_header(
                                zf.extract(member, path=tmp_dir)
                            )
            df = pd.DataFrame.from_dict(metadata, orient="index")
            return df

    @override
    def work_units(self) -> Sequence[SimpleWorkUnit | ZipArchiveWorkUnit]:
        """Return bundles in this image set as work units.

        Can handle both 'fileset' and 'zip' bins. Bins may further reside in zip-archives.
        """
        units = (
            self._create_units_from_nested_bins()
            if self.settings.get("ifcb", {}).get("nested-bins", False)
            else self._create_units_from_plain_bins()
        )
        if not units:
            logger.warning("No IFCB bins found in %s.", self.data_path)
        return units

    def _create_units_from_nested_bins(self) -> list[ZipArchiveWorkUnit]:
        """Create work units from nested zip archives containing IFCB bins.

        Each ``*.zip`` file in ``data_path`` normally becomes one
        :class:`ZipArchiveWorkUnit`.  When ``ifcb.workunit-depth`` is set in the
        image-set config, each zip is instead split into multiple work units —
        one per sub-folder at the specified depth.  Depth 1 uses top-level
        folders, depth 2 uses second-level folders, etc.  This is useful for
        datasets delivered as a single large archive whose bins are organised
        into sub-directories (e.g. by date), allowing better parallelism and
        fault isolation during processing.
        """
        depth = self.settings.get("ifcb", {}).get("workunit-depth", None)
        ifcb_work_units: list[ZipArchiveWorkUnit] = []
        # deterministic work unit and therefore LMDB key order
        for archive in natsorted(self.data_path.glob("*.zip")):
            if depth is not None:
                pattern = "/".join(["*"] * depth)
                with zipfile.ZipFile(archive) as zf:
                    prefixes = [
                        p.at for p in zipfile.Path(zf).glob(pattern) if p.is_dir()
                    ]
                if not prefixes:
                    logger.warning(
                        "No folders at depth %d in %s, skipping.", depth, archive
                    )
                    continue
                for prefix in sorted(prefixes):
                    ifcb_work_units.append(
                        ZipArchiveWorkUnit([archive], self, archive_prefix=prefix)
                    )
            else:
                ifcb_work_units.append(ZipArchiveWorkUnit([archive], self))
        return ifcb_work_units

    def _create_units_from_plain_bins(
        self,
    ) -> list[SimpleWorkUnit]:
        """Create work units from plain IFCB bins (fileset or zip) in the 'raw' directory."""

        ifcb_work_units: list[SimpleWorkUnit] = []
        # deterministic work unit and therefore LMDB key order
        for file in natsorted(self.data_path.iterdir()):
            # pattern = re.compile(r"(?P<bin>D\d{8}T\d{6}_IFCB\d+)")
            # if match := pattern.search(file.stem):
            #     bin = match.group("bin")
            if file.stem in self.bundles_to_skip:
                continue
            if file.stat().st_size == 0:
                continue

            if file.suffix.lower() == IFCBFileExtension.ZIP:
                ifcb_work_units.append(SimpleWorkUnit([ZipIFCBImageBundle(file, self)]))
            elif file.suffix.lower() == IFCBFileExtension.ROI and not next(
                file.parent.glob(f"{file.stem}.zip", case_sensitive=False), False
            ):  # let zips take precedence
                if (
                    file.with_suffix(IFCBFileExtension.ADC).exists()
                    and file.with_suffix(IFCBFileExtension.HDR).exists()
                ):  # If we have a .roi file, we expect the corresponding .adc and .hdr
                    ifcb_work_units.append(
                        SimpleWorkUnit(
                            [FilesetIFCBImageBundle(file.with_suffix(""), self)]
                        )
                    )
                else:
                    logger.warning(
                        "IFCB bundle %s is missing .adc or .hdr file, skipping.",
                        file.stem,
                    )
            elif file.suffix.lower() not in (
                IFCBFileExtension.ADC,
                IFCBFileExtension.HDR,
            ):
                logger.warning(
                    "IFCB bundle %s has unexpected file type %s, skipping.",
                    file.stem,
                    file.suffix,
                )
        return ifcb_work_units
