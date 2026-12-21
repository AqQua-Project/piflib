from __future__ import annotations

import ast
import fnmatch
import functools
import hashlib
import inspect
import json
import logging
import sys
import tempfile
import zoneinfo
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast, override

import numpy as np
import pandas as pd
import PIL.Image
import pyecotaxa.archive
import tifffile
import tomlkit

import piflib.readers.common.preprocessing as preprocessing_functions
from piflib.core.base import (
    ImageAccessor,
    ImageBundle,
    ImageSet,
    MaskAccessor,
    Repository,
    SimpleWorkUnit,
    Settings,
    WorkUnit,
)
from piflib.core.enums import Shape
from piflib.core.plugins import PluginRegistry
from piflib.core.masks import MaskNormalizationError, get_normalizer
from piflib.core.metadata_schema import OPTIONAL_COLS, REQUIRED_COLS
from piflib.readers.common.exif import IMAGE_TAG_FIELDS, metadata_from_image_tags
from piflib.readers.common.file_trees import (
    ArchiveTree,
    DirectoryTree,
    FileTree,
    Match,
    Subtree,
    detect_data_format,
    discover_files_by_pattern,
    extract_archive,
    open_file_tree,
)
from piflib.readers.common.utils import (
    PREPROCESSING_OUTPUT_DIR,
    bundle_name_from_path,
    log_annotation_join,
    preprocessed_metadata_path,
    read_annotation_key_value_table,
    require_columns,
    workunit_name_from_path,
)

logger = logging.getLogger(__name__)


## Suppress the error from the tifffile "<tifffile.TiffPages @8> invalid page offset"
class _HideInvalidPageOffset(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "invalid page offset" not in record.msg


logging.getLogger("tifffile").addFilter(_HideInvalidPageOffset())


# Dictionary mapping format strings to pandas reader functions
FORMAT_READERS: dict[str, Callable] = {
    "csv": pd.read_csv,
    "json": pd.read_json,
    "parquet": pd.read_parquet,
    "excel": pd.read_excel,
    "feather": pd.read_feather,
    "fwf": pd.read_fwf,
    "hdf5": pd.read_hdf,
    "text": pd.read_csv,  # Text files use read_csv with delimiter handling
    "tsv": pyecotaxa.archive.read_tsv,  # ecotaxa tsv files with newline-quote fix
}


def _keep_directories_and_archives(
    matches: Iterable[Match], format_type: str | None = None
) -> list[Match]:
    """Keep the glob matches that can be read as a workunit or bundle:
    directories, and files in an archive format, by their extension or by
    ``format_type`` when given. Any other file, like a README next to the data,
    is skipped with a warning instead of failing to be read."""
    kept, skipped = [], []
    for m in matches:
        readable = (
            m.is_dir or (format_type or detect_data_format(Path(m.path))) != "directory"
        )
        (kept if readable else skipped).append(m)
    if skipped:
        logger.warning(
            "skipping %d glob matches that are neither a directory nor a zip, tar "
            "or cyz archive, e.g. %s",
            len(skipped),
            skipped[0].path,
        )
    return kept


def _metadata_file_pattern(config: dict[str, Any]) -> str:
    """Describe what a metadata config entry looks for, for log/error messages."""
    return repr(config.get("metadata-file") or config.get("glob"))


def _generates_metadata_from_image_files(meta: dict[str, Any]) -> bool:
    """Whether ``[generic.bundle.meta]`` has metadata generated from a bundle's
    image files: when an option reads them, or no tabular source (``glob`` /
    ``metadata-file``) is configured at all."""
    return (
        "metadata-from-filename" in meta
        or bool(meta.get("parent-as-label"))
        or bool(meta.get("metadata-from-image-tags"))
        or not (meta.get("glob") or meta.get("metadata-file"))
    )


def _discover_image_files(base_path: Path, images_config: dict[str, Any]) -> list[Path]:
    """Discover the image files of a bundle to generate its metadata from.

    ``[generic.bundle.images]`` selects them by ``glob`` and ``recursive``, by
    default every file with its ``extension``, at any depth.
    """
    logger.debug("discovering image files to generate metadata")
    image_files = discover_files_by_pattern(
        {
            "glob": images_config.get("glob", f"*{images_config['extension']}"),
            "recursive": images_config.get("recursive", "glob" not in images_config),
        },
        base_path,
    )
    if not image_files:
        raise ValueError(
            f"No images found in bundle {base_path} to generate metadata from"
        )
    return image_files


def _metadata_from_filenames(
    base_path: Path,
    image_files: Sequence[Path],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Generate metadata from the paths of the image files.

    Args:
        base_path: Actual path where images are located
        image_files: The image files below ``base_path``
        config: Configuration for extraction
            - metadata-from-filename: regex for extracting substrings from filename
            - parent-as-label: if true, use parent directory name as label

    Returns:
        DataFrame with columns: image-name + image-datetime and/or image-annotations,
        in the order of ``image_files``
    """
    metadata: dict[str, list[Any]] = {
        "image-name": [str(f.relative_to(base_path)) for f in image_files]
    }
    if config.get("parent-as-label", False):
        metadata["image-annotations"] = [
            [{"labels": [f.parent.name], "shape": Shape.WHOLE_IMAGE.value}]
            for f in image_files
        ]

    metadata_df = pd.DataFrame(metadata)
    if pattern := config.get("metadata-from-filename"):
        extracted = metadata_df["image-name"].str.extract(pattern)
        _DATETIME_GROUPS = {
            "year",
            "month",
            "day",
            "hour",
            "minute",
            "second",
            "microsecond",
            "nanosecond",
        }

        dt_cols = [c for c in extracted.columns if c in _DATETIME_GROUPS]
        if unit := config.get("timestamp-unit"):
            image_datetime = pd.to_datetime(
                extracted["timestamp"].astype(int), unit=unit, utc=True
            ).rename("image-datetime")
        elif dt_cols:
            if config.get("datetime-allow-date-only"):
                _REQUIRED_TIME = {"year", "month", "day"}
                _OPTIONAL_TIME = {
                    "hour",
                    "minute",
                    "second",
                    "microsecond",
                    "nanosecond",
                }
            else:
                _REQUIRED_TIME = {"year", "month", "day", "hour", "minute"}
                _OPTIONAL_TIME = {"second", "microsecond", "nanosecond"}

            missing_datetime_cols = _REQUIRED_TIME - set(dt_cols)
            if missing_datetime_cols:
                raise ValueError(
                    f"Missing datetime information: {missing_datetime_cols}"
                )

            for col in dt_cols:
                if col in _OPTIONAL_TIME:
                    extracted[col] = extracted[col].infer_objects(copy=False).fillna(0)
            image_datetime = pd.to_datetime(extracted[dt_cols]).rename("image-datetime")
        else:
            raise ValueError(
                "metadata-from-filename pattern captures no datetime groups and "
                "no timestamp-unit is configured; cannot determine image-datetime"
            )

        if (
            "image_classification" in extracted.columns
        ):  # naming backwards compatability if label in file name
            metadata_df["image-annotations"] = extracted["image_classification"].apply(
                lambda x: [{"labels": [x], "shape": Shape.WHOLE_IMAGE.value}]
            )

        metadata_df["image-datetime"] = image_datetime

    return metadata_df


def _raise_on_shared_fields(
    left: Iterable[str], left_source: str, right: Iterable[str], right_source: str
) -> None:
    """Raise if a field comes from both sources.

    Merged, pandas would keep both copies under suffixed names (``_x``, ``_y``),
    which no field selects, and mapped, the mapping would replace the other
    source's values; either way they would be silently lost.
    """
    if shared := set(left) & set(right):
        raise ValueError(
            f"{sorted(shared)} would be read from both {left_source} and "
            f"{right_source}, but each field can only come from one source"
        )


def _resolve_source_path(
    bundle: GenericImageBundle, filename: str, extension: str
) -> Path:
    """Resolve a file named in the bundle metadata against the extracted bundle."""
    try:
        return (bundle._actual_path / filename).with_suffix(extension)
    except ValueError as e:
        e.add_note("(Please verify that the image file extension starts with a dot)")
        raise


def _maybe_apply_crop(array: np.ndarray, metadata_row: pd.Series) -> np.ndarray:
    """Apply the per-particle crop when the bounding box columns are present."""
    # Per-particle bounding box columns, applied identically to images and masks so the
    # two stay pixel-aligned.

    if any(col in metadata_row.index for col in GenericImageBundle._CROP_COLS):
        if not all(col in metadata_row.index for col in GenericImageBundle._CROP_COLS):
            raise ValueError(
                "Some but not all image crop fields set ("
                f"{[(col, col in metadata_row.index) for col in GenericImageBundle._CROP_COLS]})"
            )
        x = int(metadata_row["image-crop-x"])
        y = int(metadata_row["image-crop-y"])
        w = int(metadata_row["image-crop-width"])
        h = int(metadata_row["image-crop-height"])
        return array[:, y : y + h, x : x + w]  # (C, H, W) slicing

    return array


class GenericImageAccessor(ImageAccessor["GenericImageBundle"]):
    """Configurable image accessor that can handle various image formats and locations."""

    def __init__(self, bundle: GenericImageBundle):
        super().__init__(bundle)
        self.bundle = bundle
        self.meta_config: dict[str, Any] = bundle.meta_config

        # Cache pre-restriction metadata so image-source and crop columns are accessible
        # (bundle.metadata strips any columns not in REQUIRED_COLS | OPTIONAL_COLS)
        self._full_metadata = bundle._metadata

    @override
    def _get_image(
        self, key: int
    ) -> np.ndarray[tuple[Any, Any, Any], np.dtype[np.number]]:
        """Load image by index using configured patterns and format."""
        logger.debug("%s: getting metadata for image with key %d", self, key)
        metadata_row: pd.Series = self._full_metadata.loc[key]  # type:ignore
        # Use image-source (mosaic file) if present, otherwise fall back to image-name
        if "image-source" in metadata_row.index:
            image_filename = metadata_row["image-source"]
        else:
            image_filename = metadata_row["image-name"]

        images_config = self.bundle.bundle_config["images"]
        image_path = _resolve_source_path(
            self.bundle, image_filename, images_config["extension"]
        )
        image = _load_array(images_config, image_path)
        return _maybe_apply_crop(image, metadata_row)


class GenericMaskAccessor(MaskAccessor["GenericImageBundle"]):
    """Accessor for per-object masks paired with images by the preprocessing step.

    The mask file for each image is named in the ``_image-mask-source`` metadata
    column. It is decoded exactly like its image — same loader, same crop — and then
    reduced by the configured ``norm-type`` to packed ``uint16`` object ids.
    """

    def __init__(self, bundle: GenericImageBundle):
        super().__init__(bundle)
        self.bundle = bundle
        masks_config: dict[str, Any] = bundle.bundle_config.get("masks", {})
        self.norm_type: str = masks_config["norm-type"]
        self.normalize = get_normalizer(self.norm_type, masks_config.get("class-ids"))
        self._labels_by_index: dict[int, dict[int, list[str]]] = {}
        # A mask is decoded exactly like its image unless it says otherwise, which is
        # what keeps the two pixel-aligned.
        self.loader_config = {
            **bundle.bundle_config["images"],
            **{
                key: masks_config[key]
                for key in ("extension", "use-tifffile")
                if key in masks_config
            },
        }
        # Pre-restriction metadata, so `_image-mask-source` is still present
        self._full_metadata = bundle._metadata

    @override
    def _get_mask(self, key: int) -> np.ndarray | None:
        metadata_row: pd.Series = self._full_metadata.loc[key]  # type: ignore
        mask_filename = metadata_row.get("_image-mask-source")
        if not mask_filename or pd.isna(mask_filename):
            return None

        mask = _load_array(
            self.loader_config,
            _resolve_source_path(
                self.bundle, str(mask_filename), self.loader_config["extension"]
            ),
        )
        mask = _maybe_apply_crop(mask, metadata_row)
        # Reading the file may legitimately fail for one image, and the caller drops
        # that row; reducing it cannot -- a normalizer rejecting this mask rejects
        # every mask of the image set -- so the two are reported differently.
        try:
            reduced = self.normalize(mask)
        except (ValueError, KeyError, IndexError) as e:
            raise MaskNormalizationError(
                f"could not normalize mask {mask_filename!r} of image {key} in "
                f"{self.bundle} with norm-type {self.norm_type!r}: {e}"
            ) from e
        if reduced is None:
            return None
        packed, self._labels_by_index[key] = reduced
        return packed

    @override
    def labels_for(self, key: int) -> dict[int, list[str]]:
        return self._labels_by_index.get(key, {})


def _load_array(
    images_config: dict[str, Any], path: Path
) -> np.ndarray[tuple[Any, Any, Any], np.dtype[np.number]]:
    """Load an array from disk and return it in (C, H, W) format.

    Shared by the image and the mask accessor, so a mask is decoded exactly the way
    its image is.

    Supports two readers:
    - ``tifffile`` (``use-tifffile = true`` in ``[generic.bundle.images]``):
      reads multichannel TIFFs already in (C, H, W) layout.
    - PIL (default): reads (H, W, C) images, expands 2-D arrays, then
      transposes to (C, H, W).
    """
    logger.debug("loading image %s", path)

    if images_config.get("use-tifffile"):
        # tifffile returns (C, H, W) for CYX TIFFs
        image = cast(
            np.ndarray[tuple[Any, Any, Any], np.dtype[np.number]],
            tifffile.imread(path),
        )
    else:
        with PIL.Image.open(path) as pil_img:
            image: np.ndarray[tuple[Any, Any, Any], np.dtype[np.number]] = cast(
                np.ndarray[tuple[Any, Any, Any], np.dtype[np.number]],
                np.array(pil_img),
            )

            # Convert to channel-first format (H, W, C) -> (C, H, W)
            if image.ndim == 3:
                image = image.transpose((2, 0, 1))

    # Fix 2D images - must have at least 3 dimensions (C, H, W)
    if image.ndim == 2:
        logger.debug("image has no channel dim, silently adding it...")
        image = cast(
            np.ndarray[tuple[Any, Any, Any], np.dtype[np.number]],
            np.expand_dims(image, axis=0),
        )

    # Require 3D images (C, H, W)
    if image.ndim != 3:
        raise ValueError(
            f"Unexpected image dimensions {image.ndim} for {path}. "
            + "Expected 3D array (channels, height, width)."
        )

    return image


class GenericImageBundle(ImageBundle):
    r"""A configurable image bundle that can handle various archive and file formats.

    This class reads configuration from the ``[generic]`` section in ``image-set.toml``
    to determine how to discover bundles, extract archives, load metadata files, and
    map raw metadata columns to PIF fields. The configuration supports various
    archive formats (ZIP, TAR, directories), metadata file formats (CSV, JSON, Parquet,
    Excel, Feather, Fixed-width, HDF5, Text), and flexible field mapping rules.

    **Bundle discovery modes**

    ``GenericWorkUnit`` supports three ways to find bundles inside an extracted workunit:

    1. **glob** (``[generic.bundle] glob = "*.zip"``): discover sub-archives or
       sub-directories within the workunit by glob. Each match becomes one bundle.
       Used when the workunit archive contains multiple physically separate bundle
       archives. For zip and tar workunits the glob is matched against the
       archive's own member listing, and each bundle is extracted when it is first
       read and removed before the next one (avoiding disk and inode exhaustion on
       HPC systems), so only the bundle's own subtree is on disk while it is read.
       A directory workunit is read in place, a cyz workunit is extracted in full.

    2. **split-from-preprocessed** (``[generic.bundle] split-from-preprocessed = true``):
       discover bundles from sub-directories written by the preprocessing step into
       ``<dataset>/.preprocessed/<workunit_name>/<bundle_name>/metadata.csv``. Each
       bundle's metadata is loaded from its own sub-directory. Only for tar and zip
       workunits, whose bundles are extracted one at a time like those of a glob.
       Use this when a single large archive contains too many images to handle as one
       bundle. The preprocessing function must write one metadata CSV per bundle;
       see ``bundles-per-archive`` in :func:`preprocess_isiis`.

    3. **single bundle** (neither of the above): the entire extracted workunit is one
       bundle with metadata at ``<dataset>/.preprocessed/<workunit_name>/metadata.csv``
       (when ``metadata-location = "preprocessed"``) or inside the archive itself.

    Example TOML configuration for the split-from-preprocessed mode:

    .. code-block:: toml

        [generic.bundle]
        split-from-preprocessed = true

        [generic.bundle.meta]
        metadata-location = "preprocessed"
        metadata-file = "metadata.csv"

        [generic.bundle.images]
        extension = ".png"

        [generic.preprocessing]
        func = "preprocess_isiis"
        in-files = { glob = "*.tar.gz", csv-file = "nav.csv" }
        args = { variant = "png-frame-crops", bundles-per-archive = 16 }

    Example TOML configuration for the glob mode:

    .. code-block:: toml

        [generic.bundle]
        glob = "*.zip" # or "Zooscan/*"
        recursive = false
        format = "zip"  # or "tar", "directory"

        [generic.bundle.images]
        format = ".png"  # or ".jpg", ".tiff", etc.

        [generic.bundle.meta]
        format = "csv"  # or "json", "parquet", "excel", "feather", "fwf", "hdf5", "text"
        glob = "metadata.csv"
        recursive = false

        # Text file reader configuration example
        # [generic.bundle.meta.reader.text]
        # delimiter = '\s+' # (notice single quotes for regex)
        # delimiter = "\t"
        # encoding = "utf-8"

        # Field mappings: map raw metadata columns to PIF fields
        [generic.bundle.meta.fields.image-name]
        name = "Label"
        idx = "index"
    """

    _CROP_COLS: set[str] = {
        "image-crop-x",
        "image-crop-y",
        "image-crop-width",
        "image-crop-height",
    }
    _INTERNAL_COLS: set[str] = {"image-source", "_image-mask-source"} | _CROP_COLS

    def __init__(
        self,
        subtree: Subtree,
        image_set: GenericImageSet,
        config: dict,
        workunit_name: str = "",
        bundle_name: str = "",
    ):
        """``subtree`` is the bundle's directory or archive file, put on disk
        when the bundle is first read."""
        self._subtree = subtree
        super().__init__(subtree.path, image_set)
        self.bundle_config: dict[str, Any] = config
        self.meta_config = config.get("meta", {})
        self.workunit_name = workunit_name
        self.bundle_name = bundle_name

    @functools.cached_property
    def bundle_defaults_metadata(self) -> dict[str, Any] | None:
        assert isinstance(self.image_set, GenericImageSet)
        if self.image_set.bundle_defaults_metadata is not None:
            # When bundle_name is empty (workunit IS the bundle, no sub-glob),
            # fall back to workunit_name as the lookup key.
            key = self.bundle_name or self.workunit_name
            if not self.bundle_name:
                logger.debug(
                    "bundle_name is empty; using workunit_name %s as metadata key",
                    self.workunit_name,
                )
            try:
                return self.image_set.bundle_defaults_metadata[key]
            except KeyError:
                raise KeyError(
                    f"bundle_defaults_metadata has no entry for key {key} "
                    f"(bundle_name={self.bundle_name}, "
                    f"workunit_name={self.workunit_name})"
                ) from None

    @functools.cached_property
    def raw_metadata(self) -> pd.DataFrame:
        r"""Load metadata based on configuration patterns.

        This method handles tabular, per-image data and can extract information
        from filenames

        Example configuration:

        .. code-block:: toml

            [generic.bundle.meta]
            format = "text"
            glob = "*meas.txt"
            recursive = false

            # Or generate from filenames if no metadata file:
            # [generic.bundle.meta]
            # note single quotes (') -> literal strings, for regex
            # metadata-from-filename = '(?<=file.._|Test.._)(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})_(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})\.(?P<millisecond>\d{3})'

        When both metadata generated from the image files and tabular metadata are
        present, they are merged, and each field can only come from one of them.
        By default this merge happens on a shared ``image-name`` column. If the
        tabular source does not have a matching ``image-name`` column, but there is a
        one-to-one matching, set ``lookup-column`` to the name of that column in the
        tabular metadata to join on it. If a direct mapping is not possible, for
        instance because each tabular entry corresponds to a set of files, set
        ``lookup-key-from-image-name`` (a regex with one capture group) to extract
        the required join key from the filename-derived ``image-name``:

        .. code-block:: toml

            [generic.bundle.meta]
            glob = "*.csv"
            lookup-key-from-image-name = '(?P<frame_id>\d+)$'
            lookup-column = "frame_id"

        Images whose extracted key has no matching row in the tabular metadata (or
        vice versa) are dropped from the merge, with a warning logged for each side.
        """
        # By what is configured rather than by which tags these images carry,
        # so a conflict fails every bundle, not just some.
        tag_fields = (
            set(IMAGE_TAG_FIELDS)
            if self.meta_config.get("metadata-from-image-tags")
            else set()
        )
        _raise_on_shared_fields(
            tag_fields,
            "the image tags",
            {
                field
                for field, raw in self.meta_config.get("fields", {}).items()
                if isinstance(raw, str | dict) and raw != field
            },
            "the field mappings of [generic.bundle.meta.fields]",
        )

        metadata = pd.DataFrame()
        if _generates_metadata_from_image_files(self.meta_config):
            image_files = self._image_files()
            metadata = _metadata_from_filenames(
                self._actual_path, image_files, self.meta_config
            )
            _raise_on_shared_fields(
                tag_fields, "the image tags", metadata.columns, "the filenames"
            )
            if tag_fields:
                metadata = metadata.join(
                    metadata_from_image_tags(
                        image_files, self.meta_config.get("timezone")
                    )
                )

        if self.meta_config.get("metadata-file") or self.meta_config.get("glob"):
            tabular_metadata = self._load_tabular_metadata()
            if metadata.empty:
                metadata = tabular_metadata
            else:
                lookup_key_pattern = self.meta_config.get("lookup-key-from-image-name")
                lookup_column = self.meta_config.get("lookup-column", "image-name")
                left_key = "_lookup_key" if lookup_key_pattern else "image-name"
                _raise_on_shared_fields(
                    (set(metadata.columns) | tag_fields)
                    - ({left_key} & {lookup_column}),
                    "the image files",
                    tabular_metadata.columns,
                    "the tabular metadata",
                )
                if lookup_key_pattern:
                    extracted = metadata["image-name"].str.extract(lookup_key_pattern)
                    if extracted.shape[1] != 1:
                        raise ValueError(
                            "lookup-key-from-image-name must have exactly one capture group"
                        )
                    metadata["_lookup_key"] = extracted.iloc[:, 0]
                    unmatched = metadata["_lookup_key"].isna().sum()
                    if unmatched:
                        logger.warning(
                            "%s: lookup-key-from-image-name matched no key for %d image(s)",
                            self,
                            unmatched,
                        )
                n_before = len(metadata)
                metadata = pd.merge(
                    metadata,
                    tabular_metadata,
                    left_on=left_key,
                    right_on=lookup_column,
                ).drop(columns=["_lookup_key"], errors="ignore")
                n_dropped = n_before - len(metadata)
                if n_dropped:
                    logger.warning(
                        "%s: dropped %d/%d image(s) with no matching %s to %s "
                        "in tabular metadata",
                        self,
                        n_dropped,
                        n_before,
                        left_key,
                        lookup_column,
                    )

        if metadata.empty:
            raise ValueError(f"No metadata found in bundle {self.path}")

        if self.meta_config.get("annotations"):
            metadata = self._merge_bundle_annotations(metadata)

        return metadata

    def _image_files(self) -> list[Path]:
        """The bundle's image files, to generate its metadata from."""
        images_config = self.bundle_config.get("images", {})
        if "extension" not in images_config:
            raise ValueError(
                "Image extension not specified in [generic.bundle.images] for bundle "
                f"{self.path}. Please add 'extension = <ext> (e.g., .tiff, .jpg, "
                ".png) to the TOML configuration."
            )
        logger.info("Generating metadata from the image files in bundle %s", self.path)
        return _discover_image_files(self._actual_path, images_config)

    def _merge_bundle_annotations(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """Left-join an optional per-bundle annotation file onto the raw metadata.

        The file is located and read like the primary metadata, see
        ``[generic.bundle.meta.annotations]``; its key column may be named
        differently there (FlowCam's "Particle ID" is LabelChecker's "Id").

        Typically only some bundles are annotated, so a missing file is not an
        error. The label column is then added empty, so that the
        ``[generic.bundle.meta.fields]`` mapping resolves for every bundle.
        """
        config = self.meta_config["annotations"]
        label_column = config["label-column"]
        join_column = config["join-column"]
        if label_column in metadata.columns:
            raise ValueError(
                f"annotation label-column {label_column!r} already exists in the "
                f"primary bundle metadata for {self.path}"
            )

        annotation_file = self._find_metadata_file(config)
        if annotation_file is None:
            logger.info(
                "%s: no annotation file found matching %s in %s, leaving %r empty",
                self,
                _metadata_file_pattern(config),
                self._metadata_search_path(config),
                label_column,
            )
            return metadata.assign(
                **{label_column: pd.Series(None, index=metadata.index, dtype=object)}
            )

        require_columns(metadata, [join_column], f"Bundle metadata of {self.path}")
        annotations = read_annotation_key_value_table(
            annotation_file,
            key_column=config.get("annotation-join-column", join_column),
            value_column=label_column,
            reader=lambda path: self._read_tabular_file(path, config),
            rename_key_to=join_column,
        )
        merged = pd.merge(metadata, annotations, on=join_column, how="left")

        n_matched_entries = log_annotation_join(
            self,
            merged,
            annotations,
            value_column=label_column,
            join_key=join_column,
            source=annotation_file.name,
        )
        # the file belongs to this bundle, so matching none of its images is a key
        # format mismatch rather than a partially labelled set
        if not n_matched_entries and len(annotations):
            logger.warning(
                "%s: none of the %d labelled entries in %s matched on %r; expected "
                "values like %r, got %r",
                self,
                len(annotations),
                annotation_file.name,
                join_column,
                metadata[join_column].iloc[0],
                annotations[join_column].iloc[0],
            )
        return merged

    def _metadata_search_path(self, config: dict[str, Any]) -> Path:
        """Return the directory a metadata config entry's file is looked up in.

        `metadata-location` selects it: `contained` (the default) the bundle's
        own -- possibly extracted -- files, `root` the image set's data path,
        and `preprocessed` the workunit/bundle specific directory a
        preprocessing function writes to.
        """
        location = config.get("metadata-location", "contained")
        if location == "contained":
            return self._actual_path
        if location == "root":
            return self.image_set.data_path
        if location == "preprocessed":
            return preprocessed_metadata_path(
                cast(GenericImageSet, self.image_set).preprocessing_output_dir,
                self.workunit_name,
                self.bundle_name,
            )
        raise ValueError(
            f"invalid metadata-location set ({location}), valid options are: "
            "contained, root, preprocessed"
        )

    def _find_metadata_file(self, config: dict[str, Any]) -> Path | None:
        """Resolve the file a metadata config entry points at, or None if there
        is none.

        `metadata-file` names it exactly while `glob`/`glob-exclude` search for
        it, both below :py:meth:`_metadata_search_path`. Matching more than one
        file is an error; whether matching none is one is up to the caller.
        """
        base_path = self._metadata_search_path(config)
        if metadata_file := config.get("metadata-file"):
            files = [base_path / metadata_file]
        else:
            files = discover_files_by_pattern(config, base_path)
            glob_exclude = config.get("glob-exclude", [])
            if glob_exclude:
                files = [
                    f
                    for f in files
                    if not any(fnmatch.fnmatch(f.name, pat) for pat in glob_exclude)
                ]
        files = [f for f in files if f.is_file()]

        if len(files) > 1:
            raise ValueError(
                f"Unable to unambiguously determine metadata file for {self.path}: "
                f"{_metadata_file_pattern(config)} matched {files} in {base_path}"
            )
        return files[0] if files else None

    def _read_tabular_file(self, path: Path, config: dict[str, Any]) -> pd.DataFrame:
        """Read a tabular file with the reader selected by `config["format"]` (or
        the file's suffix) and any per-format reader kwargs in `config["reader"]`."""
        format_type = config.get("format", path.suffix[1:])
        reader_config = config.get("reader", {}).get(format_type, {})
        try:
            reader_func = FORMAT_READERS[format_type]
        except KeyError as e:
            e.add_note(f"Unsupported metadata format: {format_type}")
            raise
        logger.debug(
            "loading tabular file %s with reader %s and config %s",
            path,
            reader_func,
            reader_config,
        )
        return reader_func(path, **reader_config)

    def _load_tabular_metadata(self) -> pd.DataFrame:
        """Load the bundle's primary tabular metadata file, located and read as
        ``[generic.bundle.meta]`` configures it."""
        config = self.meta_config
        logger.debug("%s: loading primary metadata source with %s", self, config)

        metadata_file = self._find_metadata_file(config)
        if metadata_file is None:
            raise ValueError(
                f"metadata file {_metadata_file_pattern(config)} not found in "
                f"{self._metadata_search_path(config)}"
            )

        metadata = self._read_tabular_file(metadata_file, config)
        logger.debug(
            "read metadata with columns %s: %s",
            metadata.columns,
            metadata.head().to_string(),
        )

        if not pd.api.types.is_integer_dtype(metadata.index):
            raise ValueError("index of metadata does not have integer dtype!")
        if metadata.index.has_duplicates:
            raise ValueError("index of metadata has duplicates!")

        return metadata

    @functools.cached_property
    @override
    def images(
        self,
    ) -> GenericImageAccessor:
        """Load images based on configuration patterns."""
        return GenericImageAccessor(self)

    @functools.cached_property
    @override
    def masks(self) -> GenericMaskAccessor | None:
        """Per-object masks, when ``[generic.bundle.masks]`` is configured."""
        if not self.bundle_config.get("masks"):
            return None
        return GenericMaskAccessor(self)

    @functools.cached_property
    def _temp_dir(self):
        """Extract the bundle to a temporary directory."""
        temp_dir = tempfile.TemporaryDirectory()
        try:
            logger.debug(
                "extracting %s %s to %s",
                self.path,
                self._format,
                temp_dir,
            )
            extract_archive(
                self._format,
                self._on_disk,
                Path(temp_dir.name),
                bool(self.bundle_config.get("extract-recursive")),
            )
        except Exception as e:
            # Clean up on error
            temp_dir.cleanup()
            raise ValueError(f"Failed to extract bundle {self.path}: {e}")

        return temp_dir

    @functools.cached_property
    def _on_disk(self) -> Path:
        """The bundle's directory or archive file on disk."""
        return self._subtree.materialize()

    @functools.cached_property
    def _format(self) -> str:
        # Detected on disk rather than from ``path``: a tar or zip workunit
        # read as one bundle is on disk as the directory it was extracted to,
        # while ``path`` still names the archive.
        return self.bundle_config.get("format", detect_data_format(self._on_disk))

    @functools.cached_property
    def _is_archive(self) -> bool:
        """Check if bundle is an archive."""
        return self._format in ["zip", "tar", "cyz"]

    @functools.cached_property
    def _actual_path(self) -> Path:
        """The directory the bundle's files are read from: the bundle's own,
        or a temporary one its archive file was extracted to."""
        logger.debug("actual path %s %s", self._is_archive, self.bundle_config)
        if self._is_archive:
            return Path(self._temp_dir.name)
        else:
            return self._on_disk

    @property
    @override
    def _metadata(self) -> pd.DataFrame:
        """Transform raw metadata to PIF using field mapping."""
        fields_config = self.meta_config.get("fields", {})

        # Apply field mappings
        metadata = self.raw_metadata[
            self.raw_metadata.columns.intersection(
                list(
                    # `select` comes from TOML as a list, so it is made a set before
                    # the union below
                    set(fields_config.get("select", REQUIRED_COLS | OPTIONAL_COLS))
                    # carried through the field mapping so `GenericMaskAccessor` can
                    # read it off `_metadata`; `bundle.metadata` drops it again, since
                    # it is not a PIF metadata column
                    | {"_image-mask-source"}
                )
            )
        ].copy()
        for pif_field, raw_field in fields_config.items():
            if isinstance(raw_field, str):
                # Simple field mapping
                if raw_field in self.raw_metadata.columns:
                    metadata[pif_field] = self.raw_metadata[raw_field].copy()
            elif isinstance(raw_field, dict):
                # Complex field mapping (e.g., datetime from multiple columns)
                metadata[pif_field] = self._apply_complex_mapping(pif_field, raw_field)

        if self.bundle_defaults_metadata is not None:
            metadata = self.assign_metadata_with_defaults(
                metadata,
                {
                    k: v
                    for k, v in self.bundle_defaults_metadata.items()
                    if k
                    in fields_config.get(
                        "select-from-bundle-defaults",
                        REQUIRED_COLS | OPTIONAL_COLS,
                    )
                },
            )

        if "image-datetime" in metadata.columns:
            metadata["image-datetime"] = pd.to_datetime(metadata["image-datetime"])
            if metadata["image-datetime"].dt.tz is None:
                if metadata["image-datetime"].isna().all():
                    # Without a single datetime there is no clock to name, and a
                    # missing one is missing on any clock.
                    timezone = "UTC"
                elif not (timezone := self.meta_config.get("timezone")):
                    raise ValueError(
                        "image-datetime has no timezone and no timezone "
                        "information was provided in [generic.bundle.meta]"
                    )
                metadata["image-datetime"] = (
                    metadata["image-datetime"]
                    .dt.tz_localize(zoneinfo.ZoneInfo(timezone))
                    .dt.tz_convert("UTC")
                )

        if metadata.empty:
            raise ValueError(f"No metadata after mapping for bundle {self.path}")

        logger.debug(
            "read metadata for bundle %s: %s", self, metadata.head().to_string()
        )

        return metadata

    def _apply_complex_mapping(self, pif_field: str, mapping: dict) -> pd.Series:
        """Apply complex field mapping based on PIF field name.

        The mapping type is determined by the pif_field name from the TOML config.
        The mapping dict contains the column names needed for that field type.

        Supported field types:
        - image-name: Combine name and idx columns into image-name
        """
        if pif_field == "image-name":
            name = mapping["name"]
            idx = mapping["idx"]
            if idx == "index":
                mapped_field = (
                    self.raw_metadata[name]
                    + "_"
                    + (self.raw_metadata.index).astype(str)
                )
            else:
                mapped_field = (
                    self.raw_metadata[name] + "_" + self.raw_metadata[idx].astype(str)
                )
        elif pif_field == "image-datetime":
            mapped_field = pd.to_datetime(
                self.raw_metadata[mapping["name"]], format=mapping["format"]
            )
        elif pif_field == "image-depth-meters":
            mapped_field = mapping.get("factor", 1) * self.raw_metadata[mapping["name"]]
        else:
            # Add other complex mappings as needed
            raise ValueError(f"Unsupported complex mapping for field: {pif_field}")

        return pd.Series(mapped_field)

    @override
    def __len__(self):
        return len(self.raw_metadata)

    def close(self):
        """Clean up temporary resources."""
        if "_temp_dir" in self.__dict__:
            self._temp_dir.cleanup()
        self._subtree.cleanup()
        super().close()


class GenericWorkUnit(WorkUnit):
    """A work unit: a directory or archive file whose bundles are read one at a
    time.

    Each instance corresponds to one match of ``[generic.workunits] glob``.
    On iteration bundles are discovered according to ``[generic.bundle]`` — see
    :class:`GenericImageBundle` for the three available discovery modes
    (glob, split-from-preprocessed, single).
    """

    def __init__(
        self,
        workunit_path: Path,
        image_set: GenericImageSet,
        config: dict[str, str],
        archive_at: str = "",
    ):
        self.workunit_path = workunit_path
        self.image_set = image_set
        self.workunit_config = config
        self.bundle_config = image_set.generic_config.get("bundle", {})
        # Non-empty when this workunit lives inside a zip archive at the given path
        self.archive_at = archive_at

    @override
    def __repr__(self) -> str:
        return self._repr_format(self.workunit_path, self.image_set)

    @functools.cached_property
    def _workunit_name(self) -> str:
        return workunit_name_from_path(
            Path(self.archive_at) if self.archive_at else self.workunit_path
        )

    def __iter__(self) -> Iterator[ImageBundle]:
        """Iterate over the bundles in the work unit.

        A bundle of a tar or zip workunit is extracted when it is first read,
        and removed when it is closed or, at the latest, when the next bundle
        is requested: unpacking a large workunit archive as a whole exhausts
        disk space and inodes on HPC systems. As the archive is only open
        while the workunit is iterated, a bundle can only be read until then.
        """
        with open_file_tree(self.workunit_path, self.archive_at) as tree:
            for name, subtree in self._bundle_subtrees(tree):
                logger.debug("workunit %s: reading bundle %s", self, subtree)
                try:
                    yield GenericImageBundle(
                        subtree,
                        self.image_set,
                        self.bundle_config,
                        workunit_name=self._workunit_name,
                        bundle_name=name,
                    )
                finally:
                    subtree.cleanup()

    def _bundle_subtrees(self, tree: FileTree) -> list[tuple[str, Subtree]]:
        """The bundles of the workunit, each with its bundle name: those the
        preprocessing listed, those the bundle glob matches, or the whole
        workunit as one bundle."""
        if self.bundle_config.get("split-from-preprocessed"):
            return list(self._preprocessed_bundle_subtrees(tree).items())
        if not self.bundle_config.get("glob"):
            return [("", tree.whole())]
        found = tree.glob(self.bundle_config)
        matches = _keep_directories_and_archives(
            found, format_type=self.bundle_config.get("format")
        )
        if not matches:
            logger.warning(
                "workunit %s: [generic.bundle] glob %r matched no bundle",
                self,
                self.bundle_config["glob"],
            )
        depth = int(self.bundle_config.get("bundle-name-depth", 1))
        return [
            (
                bundle_name_from_path(Path(m.path), base=Path(), depth=depth),
                found[m],
            )
            for m in matches
        ]

    def _preprocessed_bundle_subtrees(self, tree: FileTree) -> dict[str, Subtree]:
        """The bundles whose images are listed by the preprocessing metadata."""
        if not isinstance(tree, ArchiveTree):
            raise ValueError(
                "[bundle.split-from-preprocessed] only supported for "
                f"tar or zip archives, not {self.workunit_path}"
            )
        # The preprocessing CSVs name images by their path from the root of a
        # standalone archive; nothing produces names relative to a workunit
        # nested inside a shared archive.
        if self.archive_at:
            raise ValueError(
                "[bundle.split-from-preprocessed] is not supported for "
                'workunits inside an archive ([generic] format = "archive")'
            )
        metadata_filename = self.bundle_config.get("meta", {}).get(
            "metadata-file", "metadata.csv"
        )
        preprocessed_workunit_dir = (
            self.image_set.preprocessing_output_dir / self._workunit_name
        )
        if not preprocessed_workunit_dir.is_dir():
            raise ValueError(
                f"workunit {self._workunit_name}: preprocessed directory "
                f"{preprocessed_workunit_dir} not found. "
                "Run preprocessing before reading this image set."
            )
        bundles = sorted(
            d
            for d in preprocessed_workunit_dir.iterdir()
            if d.is_dir() and (d / metadata_filename).is_file()
        )
        if not bundles:
            raise ValueError(
                f"workunit {self._workunit_name}: no bundle metadata found in "
                f"{preprocessed_workunit_dir}. "
                "Re-run preprocessing with 'bundles-per-archive' set."
            )
        return tree.subtrees_by_member_names(
            {
                b.name: set(pd.read_csv(b / metadata_filename)["image-name"])
                for b in bundles
            }
        )


PREPROCESSING_ENTRY_POINT_GROUP = "piflib.preprocessing"

PreprocessingFunction = Callable[[dict[str, Path], dict[str, Any], Path], None]
"""``func(in_files, args, output_dir)``, see ``[generic.preprocessing]``."""

_PREPROCESSING: PluginRegistry[PreprocessingFunction] = PluginRegistry(
    kind="preprocessing function",
    group=PREPROCESSING_ENTRY_POINT_GROUP,
    builtins={
        name: f"{preprocessing_functions.__name__}:{name}"
        for name, obj in vars(preprocessing_functions).items()
        if inspect.isfunction(obj)
        and obj.__module__ == preprocessing_functions.__name__
        and not name.startswith("_")
    },
    is_valid=callable,
    expected="callable",
)


def register_preprocessing(name: str, func: PreprocessingFunction) -> None:
    """Make ``func`` available as preprocessing function ``name`` in this Python
    process, for ``func = "<name>"`` in ``[generic.preprocessing]``.

    Meant for trying out a preprocessing function, e.g. in a notebook, without
    packaging it. One that others should use belongs in a package that registers it
    in the ``piflib.preprocessing`` entry point group, which also makes it available
    to ``piflib convert``.

    Registering a name again replaces the earlier function, so that a redefined
    function can be registered anew; the name of a built-in or installed preprocessing
    function is an error.
    """
    _PREPROCESSING.register(name, func)


def preprocessing_names() -> tuple[str, ...]:
    """The names of all preprocessing functions: the built-in ones, those that
    installed packages register in the ``piflib.preprocessing`` entry point group, and
    those added with :func:`register_preprocessing`."""
    return _PREPROCESSING.names()


def _collect_sources(func: object, module_name: str, seen: set[str]) -> list[str]:
    """Recursively collect source of func and all same-module helpers it calls."""
    name = getattr(func, "__name__", None)
    if name is None or name in seen:
        return []
    seen.add(name)
    func = cast(Callable, func)
    source = inspect.getsource(func)
    sources = [source]
    module = sys.modules.get(module_name)
    if module is None:
        return sources
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            ref = getattr(module, node.id, None)
            if callable(ref) and getattr(ref, "__module__", None) == module_name:
                sources.extend(_collect_sources(ref, module_name, seen))
    return sources


def _preprocessing_hash(func: object, args: dict) -> str | None:
    """A hash of the source of ``func``, of its helpers and of ``args``, or None if
    the source can't be read, e.g. for a function typed into an interactive prompt."""
    module_name = getattr(func, "__module__", "")
    try:
        sources = _collect_sources(func, module_name, set())
    except (OSError, TypeError):
        return None
    if not sources:
        return None
    content = "\n".join(sources) + "\n" + json.dumps(args, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


class GenericImageSet(ImageSet):
    """A configurable image set that can handle various directory and archive layouts.

    The configuration is read from the [generic] section in the image-set.toml file.
    It is done on workunit [generic.workunits] and bundle [generic.bundle] level.
    """

    def __init__(
        self,
        path: Path,
        settings: Settings,
        parent: Repository | None = None,
    ):
        super().__init__(path, settings, parent)
        self.generic_config: dict[str, dict[str, Any]] = settings.get("generic", {})
        logger.debug("creating image set %s with config %s", self, self.generic_config)

    @functools.cached_property
    def bundle_defaults_metadata(self) -> dict[str, Any] | None:
        if (
            bm_path := self.preprocessing_output_dir / "bundle_defaults_metadata.toml"
        ).is_file():
            bdm: dict[str, dict[str, Any]] = tomlkit.loads(bm_path.read_text()).unwrap()
            logger.debug("found bundle defaults metadata: %s", bdm)
            return bdm

    @property
    def preprocessing_output_dir(self) -> Path:
        """The directory preprocessing functions write to and the reader reads
        preprocessed files from."""
        return self.data_path / PREPROCESSING_OUTPUT_DIR

    def preprocess(self):
        if not (preprocessing := self.generic_config.get("preprocessing", {})):
            logger.info("no proprocessing function defined")
            return

        func_name = preprocessing["func"]
        func = _PREPROCESSING.get(func_name)
        in_files: dict[str, Path] = {
            k: self.data_path / fl for k, fl in preprocessing["in-files"].items()
        }
        args = preprocessing.get("args", {})
        output_dir = self.preprocessing_output_dir

        cache_path = output_dir / ".cache" / f"{func_name}.hash"
        current_hash = _preprocessing_hash(func, args)
        if current_hash is None:
            logger.warning(
                "cannot read the source of preprocessing function %s to tell whether "
                "it changed, so it runs every time the image set is read",
                func_name,
            )
        elif cache_path.exists() and cache_path.read_text().strip() == current_hash:
            logger.info("preprocessing %s is up to date, skipping", func_name)
            return

        logger.info("preprocessing data using %s...", func_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        func(in_files, args, output_dir)
        if current_hash is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(current_hash)

    @override
    def work_units(self) -> Sequence[WorkUnit]:
        """Create work units based on configuration."""

        # make sure preprocessing was run
        self.preprocess()

        format_type = self.generic_config["format"]
        if format_type == "archive":
            # Option 1:
            # There is a single zip archive, each archive or folder within that
            # archive that matches 'glob' is mapped to a workunit
            logger.debug("image set %s: creating archive workunits", self)
            return self._create_archive_work_units()
        elif format_type == "filesystem":
            # Option 2:
            # There are 1+ zip archives or folders, each archive or folder
            # that matches 'glob' is mapped to a workunit
            logger.debug("image set %s: creating filesystem workunits", self)
            return self._create_filesystem_work_units()
        elif format_type == "single":
            # Option 3:
            # There is a single workunit and a single bundle (small dataset)
            return [
                SimpleWorkUnit(
                    [
                        GenericImageBundle(
                            Subtree(
                                self.data_path / self.generic_config["bundle"]["file"]
                            ),
                            self,
                            self.generic_config["bundle"],
                        )
                    ]
                )
            ]
        else:
            raise ValueError(
                f"invalid format for workunit creation: {format_type}",
            )

    def _create_archive_work_units(self) -> list[GenericWorkUnit]:
        """Create work units for archive structures."""
        workunit_config = self.generic_config["workunits"]
        work_units = []

        logger.debug("image set %s: discovering workunits in archive", self)
        archive = self.data_path / str(self.generic_config["archive-file"])
        if detect_data_format(archive) != "zip":
            raise ValueError(
                f"[generic] archive-file has to be a zip archive, not {archive}"
            )
        with open_file_tree(archive) as tree:
            matches = _keep_directories_and_archives(tree.glob(workunit_config))
        for match in matches:
            # A directory workunit is marked by a trailing "/"
            at = match.path + "/" if match.is_dir else match.path
            logger.debug(
                "image set %s: creating workunit %s:%s with config %s",
                self,
                archive,
                at,
                workunit_config,
            )
            work_units.append(
                GenericWorkUnit(archive, self, workunit_config, archive_at=at)
            )

        return work_units

    def _create_filesystem_work_units(self) -> list[GenericWorkUnit]:
        """Create work units for filesystem structures."""
        workunit_config = self.generic_config["workunits"]
        work_units = []

        logger.debug(
            "image set %s: discovering workunits in filesystem structure", self
        )
        matches = _keep_directories_and_archives(
            DirectoryTree(self.data_path).glob(workunit_config)
        )
        for workunit_path in (self.data_path / m.path for m in matches):
            logger.debug(
                "image set %s: creating workunit %s with config %s",
                self,
                workunit_path,
                workunit_config,
            )
            work_units.append(GenericWorkUnit(workunit_path, self, workunit_config))

        return work_units
