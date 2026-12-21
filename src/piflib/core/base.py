"""ImageBundle, ImageSet, Repository, RepositoryCatalog: Base implementations
for data to be converted to PIF. If a new type of data should be
converted, implement specialized classes of ImageBundle, ImageSet, Repository.
For examples see existing specialized classes.
"""

from __future__ import annotations

import abc
import contextlib
import datetime
import fcntl
import functools
import hashlib
import json
import logging
import math
import os
import shutil
import uuid
from abc import abstractmethod
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
    Sized,
)
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Self, cast, final, override

import blosc2
import dask.config
import latlon_to_region
import lmdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import slugify
import tomlkit
from tomlkit.container import Container
from tomlkit.items import AoT, Comment, Null, Table

from piflib.core.annotations import (
    ANNOTATION_SCHEMA,
    flatten_annotations,
    validate_annotation_column,
    validate_normalize_annotations,
)
from piflib.core.artifacts import (
    ANNOTATIONS_TOKEN,
    META_TOKEN,
    images_lmdb_path,
)
from piflib.core.cached_properties import CachedPropContextManager
from piflib.core.dicts import merge_dicts_recursively
from piflib.core.enums import DataSplit, SensorFamily, Shape
from piflib.core.errors import (
    ExhaustedLMDBKeyRange,
    NoValidImagesInBundle,
    TooManySuccessiveFailures,
)
from piflib.core.manifest import ManifestEntry, aggregate_manifest
from piflib.core.masks import MASK_ID_DTYPE
from piflib.core.plugins import PluginRegistry
from piflib.core.metadata_schema import (
    ANNOTATION_COLS,
    CALCULATED_COLS,
    CONVERSION_COLS,
    GEOSPATIAL_EXPLORATION_COLS,
    METADATA_SCHEMA,
    OPTIONAL_COLS,
    REQUIRED_COLS,
)
from piflib.core.reporting import (
    DoJsonReport,
    DoNullReport,
    DoReport,
    ErrorReport,
    Report,
    WorkUnitReport,
)
from piflib.core.runtime import (
    install_signal_handler,
    slurm_memory_limit_per_worker,
    stop_requested,
)
from piflib.core.settings_schema import (
    ConversionInfo,
    ImageSetSettings,
    reader_sections,
    validate_image_set_metadata,
    validate_repository_metadata,
)
from piflib.core.solar_time import get_solar_timer
from piflib.core.status import Status

with dask.config.set(
    {
        "logging.distributed": "warn",
        "dask.distributed.scheduler.allowed-failures": 0,
    }
):  # only concerns dask-internal logging
    from dask.distributed import Client, LocalCluster, as_completed

logger = logging.getLogger(__name__)


ImageShape = tuple[int, int]  # x H x W

#: Largest block blosc2 will build, and so the largest array that can be stored as a
#: single chunk and block the way images and masks are. Only a mask can approach it:
#: its first dimension is the deepest overlap in the image, where an image's channel
#: count is small.
_BLOSC2_MAX_BLOCK = 2**29


class LMDBTarget(NamedTuple):
    """The write side of one split's LMDB file."""

    path: Path
    txn: lmdb.Transaction
    #: Opens (and creates) the `mask_data` sub-database, in the same lmdb file as the
    #: images. Only called for the first mask that is actually written, so a file for
    #: an image set without masks does not carry an empty `mask_data`.
    open_mask_db: Callable[[], lmdb._Database]  # type: ignore


LMDBContext = dict[DataSplit | None, LMDBTarget]


class WrittenImages(NamedTuple):
    """What :py:meth:`WorkUnit._write_images` produced for one bundle."""

    lmdb_keys: list[int]
    dropped_indices: list[Any]
    image_shapes: list[ImageShape]
    image_hashes: list[str]
    mask_annotations: dict[Any, list[dict]]


_LOG_FORMAT = "%(asctime)s %(levelname)s %(module)s - %(funcName)s: %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=_LOG_FORMAT,
        datefmt=_LOG_DATEFMT,
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("latlon_to_region").setLevel(logging.INFO)


def _add_file_handler(log_path: Path) -> logging.Handler:
    """Attach a FileHandler to the root logger so a run's log output is also
    captured on disk (e.g. in an ImageSet's ``reports/`` directory), in addition
    to wherever the stream handler from ``setup_logging`` sends it."""
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
    logging.getLogger().addHandler(handler)
    return handler


def _add_file_handler_in_worker(log_path: Path) -> None:
    """Same as ``_add_file_handler``, but for use with ``client.run`` — the
    handler is intentionally not returned, since a ``logging.Handler`` holds a
    thread lock and cannot be pickled back to the driver process."""
    _add_file_handler(log_path)


def _remove_file_handler(handler: logging.Handler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()


def _without_redacted_fields(meta: Mapping[str, Any]) -> dict[str, Any]:
    """*meta* without ``image-set-redacted-fields``.

    The converted data lacks the redacted columns altogether; naming them in its
    settings would still tell what was withheld.
    """
    return {k: v for k, v in meta.items() if k != "image-set-redacted-fields"}


def _with_canonical_sensor_family(
    meta: Mapping[str, Any], owner: str
) -> dict[str, Any]:
    """*meta* with ``image-set-sensor-family``, if set, mapped to its
    :py:class:`~piflib.core.enums.SensorFamily` value.

    Only the converted data is mapped: readers of the raw data may tell apart
    what the canonical family merges (e.g. a FlowCam 8100 from other FlowCams).
    """
    if "image-set-sensor-family" not in meta:
        return dict(meta)
    raw_family = meta["image-set-sensor-family"]
    family = SensorFamily.parse(raw_family)
    if family is None:
        logger.warning(
            "Unrecognized image-set-sensor-family %r of %s; writing %r",
            raw_family,
            owner,
            SensorFamily.OTHER.value,
        )
        family = SensorFamily.OTHER
    return {**meta, "image-set-sensor-family": family.value}


# Parsing a region file takes about a third of a second, and a conversion or a catalog
# walk opens many image sets in one process; the finder only reads its definitions,
# so all image sets of a process can share it.
@functools.cache
def _region_finder(is_marine: bool) -> latlon_to_region.RegionFinderCallable:
    return latlon_to_region.find_region(is_marine=is_marine)


class Representable(abc.ABC):
    """
    Mixin for classes that can be stringified with arguments.

    Subclasses should implement `__repr__` by calling `self._repr_format`
    with the arguments to be included in the string representation, e.g.:

    .. code-block:: python

        def __repr__(self) -> str:
            return self._repr_format(self.arg1, self.arg2, kwarg1=self.kwarg1)
    """

    def _repr_format(self, *args, **kwargs) -> str:
        """Return a string representation of the object with its arguments."""
        parts = [repr(a) for a in args]
        parts += [f"{k}={v!r}" for k, v in kwargs.items() if v is not None]
        parameters = ", ".join(parts)
        return f"<{self.__class__.__name__}({parameters})>"

    @abstractmethod
    @override
    def __repr__(self) -> str:
        pass


class FilesystemObject(CachedPropContextManager, Representable):
    """
    Base class for objects with a filesystem path.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.__lock_fd: int | None = None

    @override
    def __repr__(self) -> str:
        return self._repr_format(self.path)

    def lock(self):
        """
        Lock the filesystem object for exclusive access.

        The lock is released when the object is closed.

        Raises OSError if the lock cannot be acquired.

        .. note::

            This method uses fcntl.flock and is therefore only available on Unix-like systems.
            It might not work on network filesystems like NFS.
        """

        self.__lock_fd = os.open(self.path, os.O_RDONLY)
        fcntl.flock(self.__lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        return self

    def close(self):
        """Release the lock on the filesystem object."""
        if self.__lock_fd is not None:
            os.close(self.__lock_fd)
            self.__lock_fd = None

        return super().close()


class DataCollectionMember[TParent: DataCollection[Any]](FilesystemObject, abc.ABC):
    """A DataObject that is the member of a collection."""

    @classmethod
    @abstractmethod
    def exists_at(cls, path: Path) -> bool:
        """Check if this DataObject exists at the specified location."""
        ...

    @classmethod
    @abstractmethod
    def from_path(cls, path: Path, parent: TParent) -> Self:
        """Create a DataObject from a filesystem location."""
        ...


class MembersView[M: DataCollectionMember](Iterable[M], Sized):
    """A view of the members of a DataCollection."""

    def __init__(self, collection: DataCollection[M]):
        self._promises = list(collection._iter_member_promises())

    @override
    def __iter__(self) -> Iterator[M]:
        for promise in self._promises:
            yield promise()

    @override
    def __len__(self) -> int:
        return len(self._promises)


class DataCollection[M: DataCollectionMember](FilesystemObject):
    """
    A DataObject that is also a collection of other DataObjects.

    Provides an iterator to loop over all members as defined by the sub-folders located inside `self.path`.
    Members can be filtered by providing inclusion and exclusion patterns.

    Args:
        inclusion_patterns (Collection[str], optional): A collection of glob patterns to include.
            If None, all members are included.
            Matching is done from left to right, i.e. `<pattern1>/<pattern2>/...` selects members
            that match `<pattern1>`. If a member is also a collection, the remainder `<pattern2>/...`
            is passed on to the child collection.
        exclusion_patterns (Collection[str], optional): A collection of glob patterns to exclude.
            If None, no members are excluded.
            If a member is also a collection, `exclusion_patterns` is passed on.
    """

    #: The type of members contained in this collection.
    #: Must be set by subclasses.
    #: Although the collection can contain subclasses of `MEMBER_TYPE`,
    #: the class methods `exists_at` and `from_path` are always called on `MEMBER_TYPE`
    #: (unless a subclass overrides `_member_exists_at`).
    MEMBER_TYPE: type[M]

    def __init__(
        self,
        path: str | Path,
        inclusion_patterns: Collection[str] | None = None,
        exclusion_patterns: Collection[str] | None = None,
    ) -> None:
        super().__init__(path)

        # Validate patterns
        self.__validate_match_patterns(inclusion_patterns)
        self.__validate_match_patterns(exclusion_patterns)

        self.inclusion_patterns = inclusion_patterns
        self.exclusion_patterns = exclusion_patterns

    def __validate_match_patterns(self, patterns):
        if patterns is not None:
            if any(not p for p in patterns):
                raise ValueError(
                    "Filename patterns cannot contain empty strings, use '*' instead."
                )

    def _member_is_included(
        self, sub_directory: Path
    ) -> tuple[bool, Collection[str] | None]:
        """
        Check if a sub-directory is included based on inclusion and exclusion patterns.
        Returns a tuple of (is_included, child_inclusion_patterns).
        `child_inclusion_patterns` is the patterns to pass on to child collections,
        or None if no patterns should be passed on.
        """

        # Skip if matched by an exclusion pattern
        if self.exclusion_patterns is not None and any(
            sub_directory.match(pattern) for pattern in self.exclusion_patterns
        ):
            return False, None

        # Skip if not matched by an inclusion pattern (if present)
        child_inclusion_patterns = None
        if self.inclusion_patterns is not None:
            if issubclass(self.MEMBER_TYPE, DataCollection):
                # If members are also collections, only check first segment and pass on remainder of pattern to child collections
                child_inclusion_patterns = set()

                for pattern in self.inclusion_patterns:
                    # Split patterns by os.sep (e.g. '/') and only match the first part
                    head, tail = (
                        pattern.split(os.sep, 1)
                        if os.sep in pattern
                        else (pattern, "*")
                    )
                    if sub_directory.match(head):
                        if head == "**":
                            # pass on full pattern to child collections (because ** can match multiple levels)
                            child_inclusion_patterns.add(pattern)
                        else:
                            # If the pattern ends in "/", tail is empty, so we use "*" to match all child members
                            child_inclusion_patterns.add(tail or "*")

                if not child_inclusion_patterns:
                    return False, None

                # Avoid the overhead of passing a wildcard pattern to child collections
                if child_inclusion_patterns == {"*"}:
                    child_inclusion_patterns = None
            else:
                # If members are not collections, match full pattern
                if not any(
                    sub_directory.match(pattern) for pattern in self.inclusion_patterns
                ):
                    return False, None

        return True, child_inclusion_patterns

    def _member_exists_at(self, path: Path) -> bool:
        """Whether ``path`` holds a member of this collection.

        Subclasses override this when it depends on the collection, not only on the
        member type.
        """
        return self.MEMBER_TYPE.exists_at(path)

    def _create_member_from_path(
        self,
        path: Path,
    ) -> M:
        """
        Create a member instance from a sub-directory path.

        This is a helper for `__iter__` and `find`.
        Subclasses can override this method to customize member creation.

        This is mainly useful for testing purposes, but also to support dynamic member types.
        """
        return self.MEMBER_TYPE.from_path(path, self)

    def __create_member_from_path(
        self,
        path: Path,
        inclusion_patterns: Collection[str] | None,
        exclusion_patterns: Collection[str] | None,
    ) -> M:
        # Private method to create member and pass on inclusion/exclusion patterns

        try:
            member = self._create_member_from_path(path)
        except Exception as e:
            e.add_note(f"Failed to create {self.MEMBER_TYPE.__name__} at {path}")
            raise

        # Pass on inclusion/exclusion patterns to child collections
        if isinstance(member, DataCollection):
            member.inclusion_patterns = inclusion_patterns
            member.exclusion_patterns = exclusion_patterns

        return member

    @final
    def _iter_member_promises(self) -> Iterator[Callable[[], M]]:
        """
        Iterate over member constructors for the collection.

        Yields callables that initialize members lazily when called.
        This is useful to first discover all members (for example to count them
        for progress tracking) without initializing them immediately.
        """

        logger.debug(
            "Iterating over members of %s, including %s, excluding %s",
            self,
            self.inclusion_patterns,
            self.exclusion_patterns,
        )

        for sub_directory in self.path.iterdir():
            if not sub_directory.is_dir():
                continue

            # Skip if the sub-directory does not contain a valid member
            if not self._member_exists_at(sub_directory):
                continue

            is_included, child_inclusion_patterns = self._member_is_included(
                sub_directory
            )

            if not is_included:
                continue

            # Return a promise to create the member
            yield partial(
                self.__create_member_from_path,
                sub_directory,
                child_inclusion_patterns,
                self.exclusion_patterns,
            )

    def members(self) -> MembersView[M]:
        """Return an iterable and sized view of the members of the collection."""
        return MembersView(self)

    def __iter__(self) -> Iterator[M]:
        """Iterate over the members of the collection."""

        return iter(self.members())

    @final
    def find(self, name: str) -> M:
        """Find a member by name."""

        member_path = self.path / name

        is_included, child_inclusion_patterns = self._member_is_included(member_path)

        if not is_included or not self._member_exists_at(member_path):
            raise FileNotFoundError(f"Member with name {name} not found in {self.path}")

        # Create the member instance
        member = self.__create_member_from_path(
            member_path, child_inclusion_patterns, self.exclusion_patterns
        )

        return member

    def __repr__(self) -> str:
        return self._repr_format(
            self.path,
            inclusion_patterns=self.inclusion_patterns,
            exclusion_patterns=self.exclusion_patterns,
        )


def _blank_trailing_comments(body: list[tuple[Any, Any]], end: int) -> None:
    """Replace the comments that directly precede position *end* in *body* with Null."""
    i = end - 1
    while i >= 0 and body[i][0] is None and isinstance(body[i][1], Comment | Null):
        body[i] = (None, Null())
        i -= 1


#: Raw metadata and configuration is written by hand, in TOML.
RAW_SETTINGS_SUFFIX = ".toml"
#: Metadata of processed data (the output of ``write``) is written as JSON.
PROCESSED_SETTINGS_SUFFIX = ".json"


def raw_settings_path(directory: Path, stem: str) -> Path:
    """Path of the raw settings file ``<stem>.toml`` in ``directory``."""
    return directory / f"{stem}{RAW_SETTINGS_SUFFIX}"


def processed_settings_path(directory: Path, stem: str) -> Path:
    """Path of the processed settings file ``<stem>.json`` in ``directory``."""
    return directory / f"{stem}{PROCESSED_SETTINGS_SUFFIX}"


def settings_path(directory: Path, stem: str, *, processed: bool) -> Path:
    """Path of the processed (JSON) or the raw (TOML) settings file in ``directory``.

    Processed data is never read from TOML and raw data never from JSON.
    """
    if processed:
        return processed_settings_path(directory, stem)
    return raw_settings_path(directory, stem)


def json_default(obj: Any) -> Any:
    """``default`` hook for ``json.dumps``, for values JSON has no native type for.

    Datetimes, dates and times become ISO 8601 strings (keeping a UTC offset if the
    value has one), numpy scalars become Python numbers. Any other type raises
    ``TypeError`` rather than being silently stringified, so that an unexpected value
    is handled explicitly where it occurs.
    """
    if isinstance(obj, datetime.datetime | datetime.date | datetime.time):
        return obj.isoformat()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable: {obj!r}"
    )


def _first_value_json_cannot_encode(
    value: Any, key: str = ""
) -> tuple[str, Any] | None:
    """The first value in ``value`` that :func:`json_default` and JSON's own types
    cannot encode, such as NaN, with its key, e.g.
    ``meta.image-set-channel[0].illumination.wavelength-nm``."""
    if isinstance(value, Mapping):
        for k, v in value.items():
            found = _first_value_json_cannot_encode(v, f"{key}.{k}" if key else str(k))
            if found is not None:
                return found
        return None
    if isinstance(value, list | tuple):
        for i, v in enumerate(value):
            found = _first_value_json_cannot_encode(v, f"{key}[{i}]")
            if found is not None:
                return found
        return None
    if isinstance(value, float | np.floating):
        return None if math.isfinite(value) else (key, value)
    if value is None or isinstance(value, str | int):
        return None
    try:
        json_default(value)
    except TypeError:
        return key, value
    return None


def _refuse_values_json_cannot_encode(data: Mapping[str, Any], owner: str) -> None:
    """Raise ``ValueError`` naming ``owner`` and the key if ``data`` holds a value
    that JSON settings cannot hold: NaN, infinity or a type without a JSON form."""
    found = _first_value_json_cannot_encode(data)
    if found is not None:
        key, value = found
        raise ValueError(
            f"Cannot write the settings of {owner} as JSON: {key} is {value!r}, "
            "which JSON cannot represent"
        )


def _refuse_raw_settings_at(directory: Path, stem: str, what: str) -> None:
    """Raise ``ValueError`` if ``directory``, where processed ``<stem>.json`` settings
    are to be written, holds raw ``<stem>.toml`` settings.

    Such a directory holds raw data, possibly the very data being converted. The output
    would be mixed into it, and a catalog with both settings files cannot be opened.
    """
    raw = raw_settings_path(directory, stem)
    if raw.is_file():
        raise ValueError(
            f"Cannot write the processed {what} into {directory}: it holds {raw.name}, "
            "the settings of raw data"
        )


def save_processed_settings(settings: Settings, directory: Path, stem: str) -> None:
    """Save ``settings`` as the processed settings file ``<stem>.json`` in ``directory``."""
    settings.save(processed_settings_path(directory, stem))


def _write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that it is never seen half-written.

    Conversions running in parallel read the settings that another one is rewriting,
    and a job killed while writing must not leave a truncated file behind. The text
    goes to a uniquely named temporary file next to ``path`` first, which then
    replaces ``path`` in one step.
    """
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(text)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class Settings(MutableMapping[str, Any], Representable):
    """A mutable mapping that can be loaded from and saved to a TOML or JSON file.

    The format follows the file suffix. Raw metadata and configuration is written by
    hand in TOML; the metadata of processed data is written as JSON.
    """

    def __init__(self, path: Path, data: Mapping[str, Any] | None = None) -> None:
        super().__init__()

        self.path = path
        if data is not None:
            self.data = dict(data)
        elif self.path.suffix == PROCESSED_SETTINGS_SUFFIX:
            self.data = json.loads(self.path.read_text())
        else:
            self.data = tomlkit.loads(self.path.read_text()).unwrap()

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value

    def __delitem__(self, key: str) -> None:
        del self.data[key]

    def __contains__(self, key) -> bool:
        return key in self.data

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __repr__(self) -> str:
        return self._repr_format(self.path, data=self.data)

    @staticmethod
    def _apply_to_toml_doc(data: Mapping[str, Any], doc: Any) -> None:
        """Recursively write plain-dict changes into a live tomlkit document or table.

        Existing keys that are no longer present in *data* are removed.  Values that
        exist in both *data* and *doc* are updated in-place for nested mappings (so
        that surrounding comments are preserved) or replaced outright for scalar /
        list values.  New keys are appended at the end.
        """
        for key in list(doc):
            if key not in data:
                Settings._drop_comments_above(doc, key)
                del doc[key]
        for key, value in data.items():
            if (
                key in doc
                and isinstance(value, Mapping)
                and isinstance(doc[key], Mapping)
            ):
                Settings._apply_to_toml_doc(value, doc[key])
            else:
                doc[key] = value

    @staticmethod
    def _drop_comments_above(doc: Any, key: str) -> None:
        """Remove the comment lines directly above *key* in *doc*.

        tomlkit keeps such comments as part of what precedes them: the items before
        *key* in the same table or, above a table header, the end of the previous
        table. Removing *key* alone would leave them describing whatever follows.
        Blank lines stay, so the remaining sections stay apart.
        """
        container = doc if isinstance(doc, Container) else getattr(doc, "value", None)
        if not isinstance(container, Container):
            return
        body = container.body
        position = next(
            (i for i, (k, _) in enumerate(body) if k is not None and k.key == key),
            None,
        )
        if position is None:
            return
        # Removed items are kept in place as Null, as tomlkit indexes keys by position.
        _blank_trailing_comments(body, position)
        if position and isinstance(body[position][1], Table | AoT):
            previous = body[position - 1][1]
            while isinstance(previous, Table | AoT):
                if isinstance(previous, AoT):
                    if not previous.body:
                        break
                    previous = previous.body[-1]
                    continue
                inner = previous.value.body
                _blank_trailing_comments(inner, len(inner))
                previous = inner[-1][1] if inner else None

    def save(self, path: Path | None = None):
        """Save the current settings to ``path`` (default: where they were loaded from).

        A ``.json`` target is written as plain JSON, which has no NaN or infinity: such a
        float, or a value of a type ``json_default`` does not handle, raises
        ``ValueError`` naming the file and the key rather than producing invalid JSON.
        For a TOML target, if the source file (``self.path``) is a TOML file that
        exists on disk its tomlkit document is re-parsed and the current in-memory
        state is applied on top of it before serialising, so that comments and key
        ordering that were present in the original file are preserved in the output.
        """

        if path is None:
            path = self.path

        path.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix == PROCESSED_SETTINGS_SUFFIX:
            _refuse_values_json_cannot_encode(self.data, str(path))
            text = (
                json.dumps(self.data, indent=2, default=json_default, allow_nan=False)
                + "\n"
            )
        elif self.path.suffix == RAW_SETTINGS_SUFFIX and self.path.exists():
            doc = tomlkit.loads(self.path.read_text())
            self._apply_to_toml_doc(self.data, doc)
            text = tomlkit.dumps(doc)
        else:
            text = tomlkit.dumps(self.data)
        _write_atomically(path, text)

    def merge_recursive(self, other: Mapping[str, Any]) -> Self:
        """Merge another mapping into this one recursively."""
        merge_dicts_recursively(self.data, other)
        return self


class ImageAccessor[T: ImageBundle](Mapping[int, np.ndarray]):
    """
    A mapping interface to access images in an ImageBundle as :py:class:`numpy.ndarray`.

    Images are provided in C x H x W format, and the channel dimension is guaranteed to match the image set metadata.
    """

    def __init__(self, bundle: T):
        self.bundle = bundle
        self.image_set_channels = self.bundle.image_set.settings["meta"].get(
            "image-set-channel", []
        )

    @override
    def __getitem__(self, key: int) -> np.ndarray:
        image = self._get_image(key)
        return self._select_channels(image)

    @override
    def __len__(self) -> int:
        return len(self.bundle)

    @override
    def __iter__(self) -> Iterator[int]:
        return iter(self.bundle.metadata.index)

    @abstractmethod
    def _get_image(self, key: int) -> np.ndarray:
        """Get the image corresponding to the given key as :py:class:`numpy.ndarray` in C x H x W format."""
        ...

    def _validate_channels(self, image: np.ndarray) -> np.ndarray:
        """Validate that the number of channels in the image matches the image set metadata and return the image."""

        if len(self.image_set_channels) != image.shape[0]:
            raise ValueError(
                f"Number of channels in image-set-channel ({len(self.image_set_channels)}) "
                f"does not match number of channels in image data ({image.shape[0]})"
            )
        return image

    def _select_channels(self, image: np.ndarray) -> np.ndarray:
        """
        Select channels from the image based on the "source-channel-index" specified in the image set metadata.

        If no "source-channel-index" is specified for any channel, the image is handed over to `_validate_channels`.
        Otherwise, the specified channels are selected and a slice of the image is returned.
        """

        channels_config = self.image_set_channels
        has_source_index = [
            "source-channel-index" in ch.get("reader", {}) for ch in channels_config
        ]

        if not any(has_source_index):
            if len(channels_config) == 1 and image.shape[0] == 3:
                logger.debug(
                    "image-set-channel states only one channel but the image has 3, "
                    "attempting to auto-fix by picking only one channel. If this is not correct, "
                    "please fix the image-set-channel configuration."
                )
                return self._fix_fake_rgb(image)
            return self._validate_channels(image)

        if not all(has_source_index):
            raise ValueError(
                "Either all channels must define 'source-channel-index' or none."
            )

        selected_channel_indices = []

        for channel_config in channels_config:
            reader = channel_config.get("reader", {})
            assert isinstance(reader, dict)

            source_idx: int = reader["source-channel-index"]

            # Bounds check
            if source_idx < 0 or source_idx >= image.shape[0]:
                raise ValueError(
                    f"Source channel index {source_idx} out of range "
                    f"(image has {image.shape[0]} channels)."
                )

            if source_idx in selected_channel_indices:
                raise ValueError(
                    f"Duplicate reader.source-channel-index={source_idx} detected. "
                    "Duplicates are not allowed."
                )

            selected_channel_indices.append(source_idx)

        return image[selected_channel_indices]

    @staticmethod
    def _fix_fake_rgb(image: np.ndarray) -> np.ndarray:
        """Fix images that have 3 identical channels by keeping only one channel."""
        if np.allclose(image[0, :, :], image[1, :, :]) and np.allclose(
            image[0, :, :], image[2, :, :]
        ):
            return image[0:1, :, :]  # type:ignore
        raise ValueError(
            "Cannot auto-fix channel count mismatch, difference too big, "
            f"({np.sum(image[0, :, :] - image[1, :, :])} or"
            f" {np.sum(image[0, :, :] - image[2, :, :])})",
        )


class MaskAccessor[T: ImageBundle](Mapping[int, np.ndarray | None]):
    """
    A mapping interface to access per-object segmentation masks in an ImageBundle.

    Yields an N x H x W `uint16` array whose H, W match the image's spatial
    dimensions. Each object is a distinct non-zero pixel value, unique across the
    whole array; 0 is background. Objects that do not overlap share a plane, and N is
    therefore the deepest overlap in the image, not its object count -- an image with
    three hundred well-separated objects is one plane.

    Returns `None` for images that have no mask annotations.
    """

    def __init__(self, bundle: T):
        self.bundle = bundle

    @override
    def __getitem__(self, key: int) -> np.ndarray | None:
        return self._validate_mask(self._get_mask(key), key)

    @override
    def __len__(self) -> int:
        return len(self.bundle)

    @override
    def __iter__(self) -> Iterator[int]:
        return iter(self.bundle.metadata.index)

    @abstractmethod
    def _get_mask(self, key: int) -> np.ndarray | None:
        """Get the objects of the given key as an N x H x W array, or `None` if the
        image has no mask annotations."""
        ...

    def _validate_mask(self, mask: np.ndarray | None, key: int) -> np.ndarray | None:
        """Check that a mask array is in the stored format, and return it.

        Covers what can be judged from the array alone. What needs the image or the
        row's annotations is checked at write time, in
        :py:meth:`WorkUnit._check_mask_consistency`.

        Raises `ValueError`.
        """
        if mask is None:
            return None

        if mask.ndim != 3:
            raise ValueError(
                f"mask at index {key} must be of shape N x H x W, got {mask.shape}"
            )
        if mask.shape[0] == 0:
            raise ValueError(
                f"mask at index {key} has no planes; a normalizer returns `None` "
                "rather than an empty array when nothing is segmented"
            )
        # The stored format is `uint16` ids, unique across the planes, numbered from
        # 1 without gaps -- see :ref:`image-annotations`.
        if mask.dtype != MASK_ID_DTYPE:
            raise ValueError(
                f"mask at index {key} is {mask.dtype}; object ids are stored as "
                f"{np.dtype(MASK_ID_DTYPE).name}."
            )

        # one `unique` per plane answers everything below: which ids exist, whether
        # any plane is empty, and whether two planes claim the same id
        ids_per_plane = [set(np.unique(plane).tolist()) - {0} for plane in mask]
        empty = [i for i, ids in enumerate(ids_per_plane) if not ids]
        if empty:
            raise ValueError(
                f"mask planes {empty} at index {key} hold no object; a plane exists "
                "only to separate overlapping objects, so an empty one is either a "
                "packing bug or an object that lost its pixels"
            )

        ids = sorted(set().union(*ids_per_plane))
        repeated = sorted(
            id_
            for id_ in ids
            if sum(id_ in plane_ids for plane_ids in ids_per_plane) > 1
        )
        if repeated:
            raise ValueError(
                f"mask object ids {repeated} at index {key} appear on more than one "
                "plane; an id names one object, so the same id in two planes is two "
                "objects that cannot be told apart -- or one that should have been "
                "packed into a single plane"
            )
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError(
                f"mask object ids at index {key} must be numbered from 1 without "
                f"gaps, got {ids}. The ids are assigned by the normalizer, so a gap "
                "means objects were dropped after they were numbered"
            )
        return mask

    def labels_for(self, key: int) -> dict[int, list[str]]:
        """Per-object labels, by `object-id`, that the accessor's normalizer derived
        while producing the mask array at `key`.

        Empty by default: most layouts carry no class in the raw mask at all, and
        `_get_mask` is what populates anything beyond that for the ones that do.
        Override this method if needed for your layout.
        """
        return {}


class ImageBundle(FilesystemObject, Sized, abc.ABC):
    """A sub-unit of an image set that can be processed independently.

    The use of ImageBundle is optional, it depends on the structure of the
    dataset. It allows access to images and metadata.
    """

    # If a reader creates some temporary internal metadata columns they can be
    # added here. This will make logging more informative
    # (it will not complain about unexpected columns).
    _INTERNAL_COLS: set[str] = set()

    def __init__(self, path: str | Path, image_set: ImageSet):
        super().__init__(path)

        self.image_set = image_set

    @functools.cached_property
    @abstractmethod
    def raw_metadata(self) -> pd.DataFrame:
        """Raw metadata as provided by the source data format.
        A :py:class:`pandas.DataFrame` with an integer index.
        """

    @functools.cached_property
    @abstractmethod
    def images(self) -> ImageAccessor:
        """A mapping of medatata index to a :py:class:`numpy.ndarray` containing
        the image data, which channel dimension is ensured to match the image set
        metadata.

        Images are always of shape C x H x W.
        """
        ...

    @functools.cached_property
    def masks(self) -> MaskAccessor | None:
        """A mapping of metadata index to a :py:class:`numpy.ndarray` containing
        per-object segmentation masks of shape N x H x W, or `None` for images
        without mask annotations.

        Returning `None` here (the default) means this bundle format does not
        provide mask annotations at all, which makes the whole mask write path a
        no-op. Readers that can supply masks override this.
        """
        return None

    # Number of rows processed at a time through the expensive per-row metadata
    # pipeline (uuid, region, solartime). Reduces peak intermediate allocations
    # from O(all_rows) to O(chunk_size) without changing the final output.
    METADATA_CHUNK_SIZE = 8_192

    @functools.cached_property
    @final
    def metadata(self) -> pd.DataFrame:
        """Metadata in the PIF metadata format as specified in
        :ref:`metadata`.
        A :py:class:`pandas.DataFrame` with an integer index."""
        out = self._metadata

        # Ensure `image-annotations` has the documented array-of-mappings form.
        if "image-annotations" in out.columns:
            out = out.assign(
                **{
                    "image-annotations": out["image-annotations"].map(
                        validate_normalize_annotations
                    )
                }
            )

        if defaults := self.image_set.settings.get("image-defaults", False):
            out = self.assign_metadata_with_defaults(out, defaults)  # pyright: ignore[reportArgumentType]

        self._check_req_source_columns(out)

        # Process the expensive per-row steps (uuid, region, solartime) in chunks
        # so that intermediate allocations are bounded to METADATA_CHUNK_SIZE rows
        # rather than the full bundle size.
        chunks = []
        for i in range(0, max(len(out), 1), self.METADATA_CHUNK_SIZE):
            chunk = out.iloc[i : i + self.METADATA_CHUNK_SIZE]
            chunk = self._add_uuid(chunk)
            chunk = self._add_region(chunk)
            chunk = self._add_solartime(chunk)
            chunk = self._apply_field_restrictions(chunk)
            chunks.append(chunk)

        return self._restrict_and_validate_metadata(pd.concat(chunks))

    @property
    @abstractmethod
    def _metadata(self) -> pd.DataFrame:
        """Metadata in the PIF metadata format as specified in :ref:`metadata`,
        not yet including computed fields such as `image-uuid` and `image-region`."""
        ...

    @override
    def __len__(self) -> int:
        """Return the number of images in the bundle."""
        return len(self.raw_metadata)

    @final
    def _add_uuid(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """add uuid based on image-set-uuid to each image"""
        image_set_uuid = uuid.UUID(self.image_set.settings["meta"]["image-set-uuid"])
        return metadata.assign(
            **{
                "image-uuid": metadata["image-name"]
                .map(lambda n: uuid.uuid5(image_set_uuid, n).hex)
                .astype(pd.StringDtype()),
            }
        )

    @final
    def _add_region(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """add region based on latitude/longitude to each image"""

        if "image-region" in metadata.columns:
            return metadata

        coords = metadata[["image-latitude", "image-longitude"]]
        valid_mask = ~coords.isna().any(axis=1)
        valid_coords = coords[valid_mask].itertuples(index=False, name=None)
        regions = self.image_set.region_finder(*valid_coords)
        if not isinstance(regions, list):
            regions = [regions]
        image_region_col = pd.Series(index=metadata.index, dtype=pd.StringDtype())
        image_region_col.loc[valid_mask] = [
            r.name if r else pd.NA  # type: ignore
            for r in regions
        ]  # fill with regions
        meta_with_regions = metadata.assign(**{"image-region": image_region_col})
        unknown_regions = meta_with_regions[meta_with_regions["image-region"].isna()]
        if len(unknown_regions) != 0:
            logger.info(
                f"Could not determine region for {len(unknown_regions)} "
                f"out of {len(metadata)} images in {self}."
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Could not determine region for the following coordinates in %s:\n%s",
                    self,
                    unknown_regions[
                        ["image-latitude", "image-longitude"]
                    ].drop_duplicates(),
                )
        # TODO: Report unknown regions in a structured form (e.g. per-image-set
        #  counts in the conversion report) instead of only logging them.
        return meta_with_regions

    @final
    def _add_solartime(self, metadata: pd.DataFrame) -> pd.DataFrame:
        # Solar time is a time of day, which pandas has no native dtype for.
        solartime = pd.Series(
            pd.NA,
            index=metadata.index,
            dtype=pd.ArrowDtype(METADATA_SCHEMA.field("image-solartime").type),
        )

        # Image sets whose source records no acquisition time.
        if metadata["image-datetime"].isnull().all():
            return metadata.assign(**{"image-solartime": solartime})

        if (
            not pd.api.types.is_datetime64_any_dtype(metadata["image-datetime"])
            or metadata["image-datetime"].dt.tz is None
        ):
            raise ValueError(
                "image-datetime has to be in UTC (or, for now, at least localized)!"
            )
        else:
            metadata_utc = metadata

        valid_mask = (
            metadata_utc[["image-datetime", "image-longitude"]].notna().all(axis=1)
        )

        if valid_mask.any():
            solartime.loc[valid_mask] = self.image_set.solar_timer(
                metadata_utc[valid_mask]
            )

        return metadata.assign(**{"image-solartime": solartime})

    @final
    def _check_req_source_columns(self, metadata: pd.DataFrame) -> None:
        """Report what the reader failed to supply, before anything reads it."""
        if missing := (REQUIRED_COLS - CALCULATED_COLS) - set(metadata.columns):
            raise ValueError(
                f"Incomplete metadata in {self}:\n"
                f" - Missing image metadata: {sorted(missing)}"
            )

    @final
    def _restrict_and_validate_metadata(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """Verify that the supplied metadata is in the correct PIF
        metadata format (:ref:`metadata`) and remove any fields from the metadata
        that are neither required nor optional
        """
        from piflib.readers.pif import PifImageBundle

        missing_image_meta = REQUIRED_COLS - set(metadata.columns)
        required_image_set_meta = {"image-set-channel"}
        missing_image_set_meta = required_image_set_meta - set(
            self.image_set.settings["meta"].keys()
        )

        if missing_image_meta or missing_image_set_meta:
            msg = ["Incomplete metadata:"]
            if missing_image_meta:
                msg.append(f" - Missing image metadata: {missing_image_meta}")
            if missing_image_set_meta:
                msg.append(f" - Missing image set metadata: {missing_image_set_meta}")
            raise ValueError("\n".join(msg))

        permitted_cols = REQUIRED_COLS | OPTIONAL_COLS
        if isinstance(self, PifImageBundle):
            permitted_cols |= CONVERSION_COLS
        if extra := set(metadata.columns) - permitted_cols:
            if expected := extra & (self._INTERNAL_COLS | CONVERSION_COLS):
                logger.debug(
                    "Dropping fields that are not part of the metadata a reader "
                    "supplies: %s",
                    sorted(expected),
                )
            if unexpected := extra - self._INTERNAL_COLS - CONVERSION_COLS:
                logger.warning(
                    "%s: dropping field(s) %s -- not defined in the data layout and "
                    "neither reader-internal nor recomputed by conversion, so they "
                    "will not be written",
                    self,
                    sorted(unexpected),
                )
            metadata = metadata[metadata.columns.intersection(list(permitted_cols))]

        # Validate channels configuration structure
        channels = self.image_set.settings["meta"]["image-set-channel"]

        if not isinstance(channels, list):
            raise ValueError(f"image-set-channel must be a list, got {type(channels)}")

        if "image-source-dataset-split" in metadata.columns:
            split_col_wo_na = metadata["image-source-dataset-split"].dropna()
            if not split_col_wo_na.isin(list(DataSplit)).all():
                raise ValueError(
                    f"`image-source-dataset-split` can only contain the values: {', '.join(DataSplit)}"
                )
            if not split_col_wo_na.empty:
                self.image_set.settings["meta"].setdefault(
                    "image-set-with-source-dataset-split", True
                )

        self._validate_numeric_dtypes(metadata)

        # Validate all datetime columns
        for column in sorted(
            metadata.columns.intersection(
                list(
                    field.name
                    for field in METADATA_SCHEMA
                    if pa.types.is_timestamp(field.type)
                )
            )
        ):
            if not pd.api.types.is_datetime64_any_dtype(metadata[column]):
                raise ValueError(
                    f"dtype of {column} has to be a datetime dtype but is "
                    f"{metadata.dtypes[column]}!"
                )
            if metadata[column].notnull().any() and (
                (tz := metadata[column].dt.tz) is None
                or tz.utcoffset(None) != datetime.timedelta(0)
            ):
                raise ValueError(f"{column} has to be in UTC!")

        return metadata

    @final
    @staticmethod
    def _validate_numeric_dtypes(metadata: pd.DataFrame) -> None:
        """Require a numpy numeric dtype for every *numeric* metadata column, which
        leaves `np.nan` as the only missing value one can hold.

        No column is exempt: a source that holds no value at all gives pandas
        nothing to type the column from, so it arrives as `object` holding `None`.
        That is a statement about the source, and the image set has to make it --
        by declaring the field in `[image-defaults]` -- rather than have conversion
        read it as "every image is missing this" on its behalf.
        """
        numeric = {
            field.name
            for field in METADATA_SCHEMA
            if pa.types.is_floating(field.type) or pa.types.is_integer(field.type)
        }
        offenders = {
            column: dtype
            for column in metadata.columns.intersection(list(numeric))
            if not (
                isinstance(dtype := metadata[column].dtype, np.dtype)
                and np.issubdtype(dtype, np.number)
            )
        }
        if offenders:
            raise ValueError(
                "numeric metadata columns have to use a numpy numeric dtype: "
                + ", ".join(
                    f"{column} ({dtype})" for column, dtype in offenders.items()
                )
            )

    @final
    @staticmethod
    def assign_metadata_with_defaults(
        metadata: pd.DataFrame, metadata_defaults: dict[str, Any]
    ) -> pd.DataFrame:
        """Fill the columns named in `[image-defaults]`, returning a new frame."""
        for k, v in metadata_defaults.items():
            if k == "image-annotations":
                # A default says "every image in this set carries these labels", so
                # only the whole-image shorthand is accepted: a mask or polygon is a
                # property of the individual image and cannot be defaulted.
                labels = [v] if isinstance(v, str) else v
                if not (
                    isinstance(labels, list)
                    and labels
                    and all(isinstance(label, str) for label in labels)
                ):
                    raise ValueError(
                        "`image-defaults.image-annotations` takes a label or a "
                        f"non-empty array of labels, got {v!r}"
                    )
                v = [{"labels": list(labels), "shape": Shape.WHOLE_IMAGE.value}]
                default = pd.Series(
                    [v] * len(metadata), index=metadata.index, dtype=object
                )
                if k in metadata.columns:
                    default = metadata[k].where(metadata[k].notna(), other=default)
                metadata = metadata.assign(**{k: default})
            elif k in metadata.columns:
                # Use option_context and infer_objects to avoid FutureWarning
                with pd.option_context("future.no_silent_downcasting", True):
                    metadata = metadata.fillna({k: v}).infer_objects(copy=False)  # pyright: ignore[reportCallIssue]
                    # copy parameter will be removed in pandas 3.0
            else:
                metadata = metadata.assign(**{k: v})

            if k == "image-datetime":
                metadata = metadata.assign(
                    **{"image-datetime": pd.to_datetime(metadata["image-datetime"])}
                )

        return metadata

    @functools.cached_property
    @final
    def _restricted_cols(self) -> dict[str, str]:
        """Columns this image set's sharing policy forbids, mapped to the reason.

        The single source of truth for what may leave the reader:
        :py:meth:`_apply_field_restrictions` drops them from the metadata, and the
        mask write path asks :py:attr:`annotations_allowed` whether masks -- a far
        more revealing annotation than a label -- may be written at all. Deriving
        both from one set is what stops the two drifting apart.
        """
        restricted = dict.fromkeys(
            self.image_set.settings["meta"].get("image-set-redacted-fields", {}),
            "redacted",
        )
        # `[data-sharing]` exists only for AqQua image sets (`aqqua-internal = true`), where
        # validation requires both permissions. Other image sets withhold data with
        # `image-set-redacted-fields` alone.
        data_sharing = self.image_set.settings.get("data-sharing", {})
        if not data_sharing.get("allow-geospatial-exploration", True):
            restricted |= dict.fromkeys(
                GEOSPATIAL_EXPLORATION_COLS,
                "geospatial exploration not allowed",
            )
        if not data_sharing.get("allow-annotations", True):
            restricted |= dict.fromkeys(ANNOTATION_COLS, "annotations not allowed")
        return restricted

    @property
    @final
    def annotations_allowed(self) -> bool:
        """Whether annotation data may be written for this bundle at all."""
        return not (ANNOTATION_COLS & self._restricted_cols.keys())

    @final
    def _apply_field_restrictions(self, metadata: pd.DataFrame) -> pd.DataFrame:
        cols_to_drop = metadata.columns.intersection(list(self._restricted_cols))
        if not cols_to_drop.empty:
            logger.debug(
                "dropping restricted fields from bundle %s: %s",
                self,
                {col: self._restricted_cols[col] for col in cols_to_drop},
            )
            metadata = metadata.drop(columns=cols_to_drop)
        return metadata


class WorkUnit(CachedPropContextManager, Representable, abc.ABC):
    """A unit of image bundles that can be processed independently.

    This class is used to represent a unit of work that can be processed by a
    worker. It encompasses (related) image bundles and is meant to handle the external resources
    involved in reading these savely. Override .close() to this purpose and use work unit objects with `with`.

    .. important::

        Subclasses are expected to call `super().close()` when overriding `close()`.
    """

    @abstractmethod
    def __iter__(self) -> Iterator[ImageBundle]:
        """Iterate over the image bundles in this work unit."""
        ...

    @final
    @staticmethod
    def _schema_column(name: str, values: pd.Series) -> pa.Array:
        """One metadata column as the type
        :py:data:`~piflib.core.metadata_schema.METADATA_SCHEMA` declares for it.

        A column whose values do not fit that type is reported by name.
        """
        field = METADATA_SCHEMA.field(name)
        if pa.types.is_nested(field.type):
            raise ValueError(f"`{name}` has unexpected nested type `{field.type}`")
        try:
            return pa.array(values, type=field.type, from_pandas=True)
        except (pa.ArrowException, TypeError, OverflowError) as e:
            # Trim error message to be meaningful
            detail = str(e)
            if len(detail) > 200:
                detail = f"{detail[:120]} [...] {detail[-80:]}"
            raise ValueError(
                f"`{name}` does not fit the metadata schema: a "
                f"`{values.dtype}` column cannot be stored as `{field.type}`. "
                f"Either the reader has to supply a type that converts, or "
                f"`METADATA_SCHEMA` has to declare a different one. ({detail})"
            ) from e

    @final
    @staticmethod
    def _check_metadata_fits_schema(metadata: pd.DataFrame) -> None:
        """Fail on a schema-incompatible bundle *before* its images are written."""
        for name in metadata.columns.intersection(METADATA_SCHEMA.names):
            WorkUnit._schema_column(name, metadata[name])

    @final
    @staticmethod
    def _metadata_table(metadata: pd.DataFrame) -> pa.Table:
        """Build the parquet table for one bundle against the fixed
        :py:data:`~piflib.core.metadata_schema.METADATA_SCHEMA`.

        Columns the bundle does not carry are written as typed nulls.
        A column whose values do not fit its declared type is reported by name.
        """
        columns = [
            WorkUnit._schema_column(field.name, metadata[field.name])
            if field.name in metadata.columns
            else pa.nulls(len(metadata), type=field.type)
            for field in METADATA_SCHEMA
        ]

        return pa.Table.from_arrays(columns, schema=METADATA_SCHEMA)

    @staticmethod
    def convert_mask_to_blosc2_cframe(mask: np.ndarray) -> bytes:
        """Encode a per-object mask array (N x H x W, uint16) as a blosc2 cframe.

        One chunk and block covering the whole array, as for the image beside it.
        Chunking by plane instead would lift the size limit below, but it costs
        roughly 60 us of encode time per chunk, paid for every image written.
        """
        if mask.nbytes >= _BLOSC2_MAX_BLOCK:
            raise ValueError(
                f"a mask of shape {mask.shape} is "
                f"{mask.nbytes / 2**20:.0f} MiB, at or above blosc2's "
                f"{_BLOSC2_MAX_BLOCK // 2**20} MiB block limit. Objects are "
                "already packed by id, so this is depth times image size rather than "
                "object count -- the decompressed array is N x H x W however well it "
                "compresses. Chunking by plane is the fix, not a larger block"
            )

        cparams = {
            "codec": blosc2.Codec.LZ4,
            "filters": [],
            "clevel": 1,
            "splitmode": blosc2.SplitMode.NEVER_SPLIT,
            "nthreads": 1,
        }
        array = blosc2.asarray(
            mask, chunks=mask.shape, blocks=mask.shape, cparams=cparams
        )
        return array.to_cframe()

    @staticmethod
    def convert_image_metadata_to_blosc2_cframe(
        image: np.ndarray, metadata: pd.Series, image_set_meta: dict
    ) -> bytes:
        cparams = {
            "codec": blosc2.Codec.LZ4,
            "filters": [],
            "clevel": 1,
            "splitmode": blosc2.SplitMode.NEVER_SPLIT,
            "nthreads": 1,
        }

        meta = {}

        meta["image-datetime"] = pd.to_datetime(metadata["image-datetime"]).isoformat(
            sep=" ", timespec="seconds"
        )
        meta["image-region"] = str(metadata["image-region"])
        meta["image-depth-meters"] = float(metadata["image-depth-meters"])
        meta["image-pixel-size-um"] = float(metadata["image-pixel-size-um"])
        meta["image-uuid"] = str(metadata["image-uuid"])
        meta["image-channels"] = image_set_meta["image-set-channel"]

        if "image-annotations" in metadata:
            meta["image-annotations"] = metadata["image-annotations"]

        array = blosc2.asarray(
            image, chunks=image.shape, blocks=image.shape, cparams=cparams, meta=meta
        )
        return array.to_cframe()

    @final
    @staticmethod
    def _declared_mask_object_ids(annotations: Any) -> list[int]:
        """The mask `object-id` values a row's annotations already declare, sorted.

        Normally empty: mask entries are derived from the mask array itself in
        :py:meth:`_mask_annotation_entries`. A non-empty result means the row was
        read back from an already converted image set.
        """
        if not isinstance(annotations, list | tuple | np.ndarray):
            return []
        return sorted(
            int(entry["object-id"])
            for entry in annotations
            if isinstance(entry, Mapping)
            and entry.get("shape") == Shape.MASK.value
            and entry.get("object-id") is not None
        )

    @final
    @staticmethod
    def _check_mask_consistency(
        mask: np.ndarray | None,
        annotations: Any,
        image_shape: tuple[int, ...],
        index: Any,
    ) -> None:
        """Check a row's mask array against its image and the object ids its
        annotations declare.

        Called for every row, including those with no mask array (`mask is None`),
        because the inconsistency runs both ways: a mask that does not line up with
        its image is unusable, and a `shape = "mask"` annotation with no mask array
        is a parquet entry pointing at an lmdb key that was never written.

        Raises `ValueError`.
        """
        declared = WorkUnit._declared_mask_object_ids(annotations)

        if mask is None:
            if declared:
                raise ValueError(
                    f"`image-annotations` at index {index} declare mask `object-id` "
                    f"values {declared}, but no mask is available for this image"
                )
            return

        if tuple(mask.shape[1:]) != tuple(image_shape[1:]):
            raise ValueError(
                f"mask at index {index} has spatial dimensions "
                f"{tuple(mask.shape[1:])} which do not match the image's "
                f"{tuple(image_shape[1:])}"
            )

        if declared:
            ids = sorted(set(np.unique(mask).tolist()) - {0})
            if declared != ids:
                raise ValueError(
                    f"mask `object-id` values at index {index} must be exactly the ids "
                    f"in the mask array {ids}, got {declared}"
                )

    @final
    @staticmethod
    def _assign_mask_annotations(
        metadata: pd.DataFrame, mask_annotations: dict[Any, list[dict]]
    ) -> pd.DataFrame:
        """Put the derived mask annotations onto the frame that goes to parquet."""
        if not mask_annotations:
            return metadata

        # validated here rather than in `metadata`, whose `validate_normalize_annotations`
        # pass ran before these entries existed.
        derived = pd.Series(mask_annotations, dtype=object)
        validate_annotation_column(derived)

        column = metadata.get(
            "image-annotations", pd.Series(index=metadata.index, dtype=object)
        )
        return metadata.assign(
            **{
                "image-annotations": column.astype(object).where(
                    ~metadata.index.isin(derived.index), derived
                )
            }
        )

    @final
    @staticmethod
    def _mask_annotation_entries(
        mask: np.ndarray,
        annotations: Any,
        object_labels: dict[int, list[str]] | None = None,
    ) -> list[dict]:
        """Rebuild a row's annotations with one `mask` entry per object.

        One entry per *id*, not per plane: a plane holds as many non-overlapping
        objects as it can fit, and how they were packed says nothing about them.

        `object_labels` is whatever the mask's normalizer could tell about an id from
        the raw layout (see `MaskAccessor.labels_for`); an id missing from it, or
        given no mapping at all, is stored with `labels: None` -- nothing on this
        path otherwise knows what any object is.
        """
        entries = [
            dict(entry)
            for entry in (
                annotations
                if isinstance(annotations, list | tuple | np.ndarray)
                else []
            )
            if isinstance(entry, Mapping) and entry.get("shape") != Shape.MASK.value
        ]

        return entries + [
            {
                "shape": Shape.MASK.value,
                "labels": (object_labels or {}).get(object_id) or None,
                "object-id": int(object_id),
            }
            for object_id in sorted(set(np.unique(mask).tolist()) - {0})
        ]

    @final
    @staticmethod
    def _write_images(
        txns: LMDBContext | None,
        bundle: ImageBundle,
        lmdb_key_current: int,
        dry_run: bool = False,
    ) -> WrittenImages:
        """Write images in bundle to lmdb file, and per-object masks to the
        `mask_data` sub-database if the bundle provides them."""
        lmdb_keys = []
        dropped_indices = []
        image_shapes = []
        image_hashes = []
        mask_annotations: dict[Any, list[dict]] = {}

        metadata_frame = bundle.metadata
        write_masks = bundle.masks is not None and bundle.annotations_allowed
        masks = bundle.masks if write_masks else None
        if bundle.masks is not None and not write_masks:
            logger.info(
                "not writing masks for %s: annotations are not allowed for this "
                "image set (redacted, or `data-sharing.allow-annotations` is false)",
                bundle,
            )

        for index, metadata in metadata_frame.iterrows():
            # Read image and mask together (and fail together)
            try:
                image = bundle.images[int(index)]  # type: ignore
                mask = masks[int(index)] if masks is not None else None  # type: ignore
            except (ValueError, KeyError, IndexError, OSError) as e:
                logger.warning(
                    "Dropping image at index %s in %s: %s",
                    index,
                    bundle,
                    e,
                )
                dropped_indices.append(index)
                continue

            if "image-lmdb-key" in metadata:
                lmdb_key_current = int(metadata["image-lmdb-key"])

            # inconsistencies between mask and annotations fail the whole bundle
            annotations = metadata.get("image-annotations")
            WorkUnit._check_mask_consistency(mask, annotations, image.shape, index)

            # Read (and add) the object ids now that the mask array is in hand.
            if (
                masks is not None
                and mask is not None
                and not WorkUnit._declared_mask_object_ids(annotations)
            ):
                annotations = WorkUnit._mask_annotation_entries(
                    mask,
                    annotations,
                    masks.labels_for(int(index)),  # pyright: ignore[reportArgumentType]
                )
                metadata = metadata.copy()
                metadata["image-annotations"] = annotations
                mask_annotations[index] = annotations

            image_bytes = WorkUnit.convert_image_metadata_to_blosc2_cframe(
                image, metadata, bundle.image_set.settings["meta"]
            )
            if not dry_run:
                assert txns is not None, (
                    "LMDB transactions got created despite dry run."
                )
                target = WorkUnit._select_lmdb_by_split(txns, metadata)
                target.txn.put(np.uint64(lmdb_key_current), image_bytes)  # type: ignore
                if mask is not None:
                    target.txn.put(  # type: ignore
                        np.uint64(lmdb_key_current),
                        WorkUnit.convert_mask_to_blosc2_cframe(mask),
                        db=target.open_mask_db(),
                    )

            lmdb_keys.append(lmdb_key_current)
            lmdb_key_current += 1

            image_shapes.append(image.shape[1:])  # H x W
            image_hashes.append(hashlib.sha256(image_bytes).hexdigest())

        n_dropped = len(dropped_indices)
        if n_dropped > 0 and n_dropped == len(bundle):
            raise NoValidImagesInBundle(
                "All images in the bundle are invalid or could not be accessed."
            )
        return WrittenImages(
            lmdb_keys, dropped_indices, image_shapes, image_hashes, mask_annotations
        )

    @staticmethod
    def _select_lmdb_by_split(txns: LMDBContext, metadata: pd.Series) -> LMDBTarget:
        """Return the LMDB target corresponding to the LMDB env for the split
        of the given metadata row."""
        split = metadata.get("image-source-dataset-split")
        if isinstance(split, str) and split in DataSplit:
            return txns[DataSplit(split)]
        return txns[None]

    @final
    def write(
        self,
        dst_path: Path,
        slug_filename: str,
        lmdb_key_initial: int,
        lmdb_key_limit: int,
        error_tolerance: int = 3,  # tolerate errors in this many successive bundles before failing
        dry_run: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ) -> WorkUnitReport:
        # Two-phase commit protocol:
        #   1. Write data to .temp files
        #   2. Rename .temp → final  (downstream can read output even for INCOMPLETE)
        #   3. Write status sidecar atomically via os.replace  ← commit point
        # On restart: sidecar present → return stored status; final-but-no-sidecar →
        # conservative re-run; .temp files → existing cleanup, then re-run.
        ## path setup
        wunit_id = str(lmdb_key_initial)
        slug_meta_base = dst_path / (slug_filename + META_TOKEN + wunit_id)
        dst_path_parquet = slug_meta_base.with_suffix(".parquet.temp")
        dst_path_lmdb_per_split = self._prepare_lmdb_paths(
            slug_meta_base.with_suffix(".parquet")
        )
        dst_paths_lmdb = list(dst_path_lmdb_per_split.values())
        dst_path_annotations = (
            dst_path / (slug_filename + ANNOTATIONS_TOKEN + wunit_id)
        ).with_suffix(".parquet.temp")
        final_data = [
            p.with_suffix("")
            for p in dst_paths_lmdb + [dst_path_parquet, dst_path_annotations]
        ]
        # one sidecar per work unit, covering all of its files
        sidecar_path = slug_meta_base.with_suffix(".status.json")
        sidecar_tmp = slug_meta_base.with_suffix(".status.json.temp")

        ## skip-check via status sidecar (source of truth for WorkUnit completion)
        if sidecar_path.is_file():
            wu_report = WorkUnitReport.loads(sidecar_path.read_text())
            if wu_report.status == Status.FAILED:
                # failed workunits are always retried — failure is assumed transient
                logger.info(
                    "retrying failed work unit %s (num_items=%d)",
                    wunit_id,
                    wu_report.num_samples_converted,
                )
                sidecar_path.unlink()
            elif wu_report.status not in retry_statuses:
                logger.info(
                    "skipping work unit %s (status=%s, num_items=%d), already processed",
                    wunit_id,
                    wu_report.status,
                    wu_report.num_samples_converted,
                )
                return wu_report
            else:
                logger.info(
                    "retrying work unit %s (status=%s, num_items=%d)",
                    wunit_id,
                    wu_report.status,
                    wu_report.num_samples_converted,
                )
                sidecar_path.unlink()
        elif any(p.exists() for p in final_data):
            ## final files present but no sidecar → either legacy (pre-sidecar) data or
            ## a crash between rename and sidecar write. Conservative: rerun.
            logger.warning(
                "work unit %s has final files but no status sidecar — rerunning (%s)",
                wunit_id,
                slug_meta_base,
            )
        if not dry_run:
            ## clear files before (re)writing
            self._remove_if_exists(
                dst_path_parquet,
                dst_path_annotations,
                *dst_paths_lmdb,
                *final_data,
                sidecar_tmp,
            )

        err_bundles = 0
        lmdb_key_current = lmdb_key_initial
        bundle_idx = -1
        bundle_reports: list[Report] = []
        metadata_writer = None
        annotations_writer = None
        # Set when the bundle loop ran to completion, i.e. the temp files may be
        # published. Acted on only after the `ExitStack` below has closed, see there.
        publish_files = False
        empty_lmdbs: list[Path] = []
        try:
            with contextlib.ExitStack() as stack:
                lmdb_ctx = None
                if not dry_run:
                    lmdb_ctx = WorkUnit._create_txns(dst_path_lmdb_per_split, stack)
                for bundle_idx, bundle in enumerate(self):
                    # The limit is the first key of the next work unit.
                    if lmdb_key_current >= lmdb_key_limit:
                        wu_report = WorkUnitReport.from_bundle_reports(
                            wunit_id,
                            bundle_reports,
                            error=ErrorReport.from_exception(
                                ExhaustedLMDBKeyRange(
                                    "Warning, lmdb_key out of valid range while writing "
                                    f"{slug_filename}! ({lmdb_key_current})"
                                )
                            ),
                        )
                        break
                    try:
                        with bundle:
                            if (n_total := len(bundle)) == 0:
                                bundle_reports.append(Report.empty(bundle.path.name))
                                continue
                            logger.info("writing %d. bundle (%s)", bundle_idx, bundle)
                            # Before any image is written, see `_check_metadata_fits_schema`
                            self._check_metadata_fits_schema(bundle.metadata)
                            logger.debug("..writing images to %s", dst_path)
                            written = self._write_images(
                                lmdb_ctx,
                                bundle,
                                lmdb_key_current,
                                dry_run=dry_run,
                            )
                            lmdb_keys = written.lmdb_keys
                            dropped_indices = written.dropped_indices
                            img_shapes = written.image_shapes
                            if len(lmdb_keys) > 0:
                                lmdb_key_current = lmdb_keys[-1] + 1
                            n_dropped = len(dropped_indices)
                            logger.debug(
                                "..dropping %d items with invalid images",
                                n_dropped,
                            )
                            metadata = bundle.metadata.drop(index=dropped_indices)
                            stored = metadata.columns.intersection(
                                METADATA_SCHEMA.names
                            )
                            missing_mask = metadata[stored].isna().any(axis=0)
                            missing_cols = sorted(
                                missing_mask[missing_mask].index.tolist()
                            )
                            metadata = self._assign_mask_annotations(
                                metadata, written.mask_annotations
                            )
                            if "image-lmdb-key" not in metadata.columns:
                                metadata["image-lmdb-key"] = lmdb_keys
                            metadata["image-height"], metadata["image-width"] = zip(
                                *img_shapes
                            )
                            metadata["image-hash-sha256"] = written.image_hashes
                            logger.debug("..writing metadata to %s", dst_path_parquet)

                            if not dry_run:
                                if metadata_writer is None:
                                    metadata_writer = stack.enter_context(
                                        pq.ParquetWriter(
                                            dst_path_parquet, METADATA_SCHEMA
                                        )
                                    )
                                metadata_writer.write_table(
                                    self._metadata_table(metadata)
                                )

                                annotation_table = flatten_annotations(
                                    metadata["image-lmdb-key"],
                                    metadata.get("image-annotations"),
                                )
                                if annotation_table.num_rows:
                                    if annotations_writer is None:
                                        annotations_writer = stack.enter_context(
                                            pq.ParquetWriter(
                                                dst_path_annotations,
                                                ANNOTATION_SCHEMA,
                                            )
                                        )
                                    annotations_writer.write_table(annotation_table)
                    except Exception as e:
                        bundle_reports.append(
                            Report.failure(
                                bundle.path.name, ErrorReport.from_exception(e)
                            )
                        )
                        err_bundles += 1
                        if error_tolerance >= 0 and err_bundles > error_tolerance:
                            wu_report = WorkUnitReport.from_bundle_reports(
                                wunit_id,
                                bundle_reports,
                                error=ErrorReport.from_exception(
                                    TooManySuccessiveFailures(
                                        "Too many bundles failed in a row."
                                    )
                                ),
                            )
                            break
                        logger.warning(
                            "encountered error while writing %d. bundle, skipping for now ...\n(%s)",
                            bundle_idx,
                            e,
                        )
                    else:
                        err_bundles = 0  # reset
                        if dropped_indices:
                            bundle_reports.append(
                                Report.incomplete(
                                    bundle.path.name,
                                    n_total - n_dropped,
                                    message=f"Not all images could be accessed: Dropped {n_dropped} / {n_total}.",
                                    missing_metadata_columns=missing_cols,
                                )
                            )
                        else:
                            bundle_reports.append(
                                Report.success(
                                    bundle.path.name,
                                    n_total,
                                    missing_metadata_columns=missing_cols,
                                )
                            )
                else:
                    wu_report = WorkUnitReport.from_bundle_reports(
                        wunit_id, bundle_reports
                    )
                    publish_files = not dry_run
                    if lmdb_ctx is not None:
                        # transactions are unusable once the stack has closed
                        empty_lmdbs = [
                            p
                            for p, txn, _ in lmdb_ctx.values()
                            if txn.stat(db=None)["entries"] == 0
                        ]
        except Exception as e:
            wu_report = WorkUnitReport.from_bundle_reports(
                wunit_id,
                bundle_reports,
                error=ErrorReport.from_exception(e),
            )

        # Publishing happens *here*, outside the `ExitStack`, because only now are the
        # parquet writers closed and the lmdb transactions committed.
        if publish_files:
            self._publish_temp_files(
                [dst_path_parquet, dst_path_annotations],
                dst_paths_lmdb,
                empty_lmdbs,
            )

        logger.info("iterated over %d bundles", bundle_idx + 1)
        # Commit point: atomic sidecar write records the true status so
        # restarts can distinguish SUCCESS / INCOMPLETE / FAILED / EMPTY.
        # Runs for all paths (normal completion and early break) so failed
        # WorkUnits are not re-run needlessly on restart.
        if not dry_run:
            final_parquet = dst_path_parquet.with_suffix("")
            if final_parquet.is_file():
                wu_report.parquet_checksum = ManifestEntry.from_file(
                    final_parquet, relative_to=dst_path
                )
                for split, lmdb_path in dst_path_lmdb_per_split.items():
                    data_mdb = lmdb_path.with_suffix("") / "data.mdb"
                    if data_mdb.is_file():
                        wu_report.lmdb_checksums[split] = ManifestEntry.from_file(
                            data_mdb, relative_to=dst_path
                        )
                    else:
                        wu_report.lmdb_checksums[split] = None
            sidecar_tmp.write_text(wu_report.dumps())
            os.replace(
                sidecar_tmp, sidecar_path
            )  # atomic even if sidecar already exists
        return wu_report

    @staticmethod
    def _remove_if_exists(*paths) -> None:
        """Remove the given paths if they exist. If a path is a directory, remove it recursively."""
        for p in paths:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink(missing_ok=True)

    @staticmethod
    def _prepare_lmdb_paths(metadata_parquet: Path) -> dict[DataSplit | None, Path]:
        """The temporary path of the LMDB of each data split of the work unit whose
        metadata goes to `metadata_parquet`."""
        out = {}
        for split in [None, *DataSplit]:
            p = images_lmdb_path(metadata_parquet, split)
            out[split] = p.with_name(p.name + ".temp")
        return out

    @staticmethod
    def _create_txns(
        lmdb_paths: dict[DataSplit | None, Path],
        stack: contextlib.ExitStack,
    ) -> LMDBContext:
        """Create LMDB environments and transactions for each data split and return a dictionary mapping splits
        to (path, transaction) tuples."""
        out = {}
        for split, p in lmdb_paths.items():
            env = stack.enter_context(
                lmdb.open(
                    str(p),
                    # 1TB, setting it much larger leads to "Cannot allocate memory" errors on some HPC systems
                    map_size=1024**4,
                    readonly=False,
                    max_dbs=2,
                    readahead=False,
                )
            )
            db = env.open_db(key=b"image_data", integerkey=True)
            txn = stack.enter_context(env.begin(db=db, write=True, buffers=False))
            dir_mode = p.parent.stat().st_mode & 0o7777
            os.chmod(p, dir_mode)
            file_mode = dir_mode & ~0o111
            os.chmod(p / "data.mdb", file_mode)
            os.chmod(p / "lock.mdb", file_mode)
            # Has to be opened *within* the write transaction: `open_db` would otherwise
            # start one of its own and block on the writer lock this one already holds.
            open_mask_db = functools.cache(
                partial(env.open_db, key=b"mask_data", integerkey=True, txn=txn)
            )
            out[split] = LMDBTarget(p, txn, open_mask_db)
        return out

    @staticmethod
    def _publish_temp_files(
        parquet_paths: Sequence[Path],
        lmdb_paths: Sequence[Path],
        empty_lmdbs: Collection[Path],
    ) -> None:
        """Remove the `.temp` suffix from the written files to mark completion.

        Parquet files that were never written are skipped. LMDBs are created upfront,
        so those without entries are removed instead.
        """
        for parquet_path in parquet_paths:
            if parquet_path.exists():
                parquet_path.rename(parquet_path.with_suffix(""))
        for p in lmdb_paths:
            if p in empty_lmdbs:
                WorkUnit._remove_if_exists(p)
            else:
                p.rename(p.with_suffix(""))


class SimpleWorkUnit(WorkUnit):
    """A simple work unit for iterating over a sequence of image bundles."""

    def __init__(self, bundles: Sequence[ImageBundle]) -> None:
        self.bundles = bundles

    @override
    def __iter__(self) -> Iterator[ImageBundle]:
        """Iterate over the image bundles in this work unit."""
        yield from self.bundles

    def __repr__(self) -> str:
        return self._repr_format(self.bundles)


class ImageSet(DataCollectionMember[Any], abc.ABC):
    """A collection of images that share the same origin, typically from the same cruise / time period.

    Specialized sub-classes should implement:
    work_units: Return a sequence of parallel-processable units of image bundles.

    Note:
    -----
    See Repository doc string for more information on LMDB_KEY_STEP_SIZE
    """

    LMDB_KEY_STEP_SIZE: int = 2**32  # 4 billion
    SETTINGS_FILE_STEM = "image-set"
    # A reader with its own section in image-set.toml sets a subclass that adds it.
    SETTINGS_MODEL: ClassVar[type[ImageSetSettings]] = ImageSetSettings
    #: Whether this reader reads processed data (PIF), whose settings are
    #: ``image-set.json``; the readers of raw data read ``image-set.toml``. This
    #: applies to an image set without a repository; in a repository, the
    #: repository's settings format decides.
    PROCESSED: ClassVar[bool] = False

    @classmethod
    def settings_path(cls, path: Path, parent: Repository | None = None) -> Path:
        """The settings file of the image set at ``path``: JSON in a processed
        repository, TOML in a raw one, and without a repository the format this
        reader reads (see :attr:`PROCESSED`).
        """
        processed = cls.PROCESSED if parent is None else parent.processed
        return settings_path(path, cls.SETTINGS_FILE_STEM, processed=processed)

    @classmethod
    def exists_at(cls, path: Path) -> bool:
        """Check if this ImageSet exists at the specified location
        (i.e. that path contains the settings file this reader reads).
        """
        return cls.settings_path(path).is_file()

    @classmethod
    def from_path(cls, path: Path, parent: Repository | None = None) -> Self:
        """Create a (specialized) ImageSet from a filesystem location.

        Without a ``parent`` the image set stands alone: it inherits no repository
        defaults and its output files are not prefixed with a repository name.
        """
        settings = Settings(cls.settings_path(path, parent))
        return cls(path, settings, parent)

    @classmethod
    def create_at(
        cls,
        path: Path,
        parent: Repository | None,
        settings_dict: Mapping[str, Any],
    ) -> Self:
        """Create a new ImageSet at the specified filesystem location."""

        path_of_settings = cls.settings_path(path, parent)
        if path_of_settings.is_file():
            raise FileExistsError(
                f"ImageSet already exists at {path}. "
                f"Please use ImageSet.from_path() to load it."
            )

        # Initialize with default values
        settings_dict = dict(settings_dict)
        settings_dict.setdefault("meta", {}).setdefault("image-set-name", path.name)
        settings_dict["meta"].setdefault("image-set-uuid", uuid.uuid4().hex)

        settings = Settings(path_of_settings, data=settings_dict)
        settings.save()

        return cls(path, settings, parent)

    def __init__(
        self,
        path: Path,
        settings: Settings,
        parent: Repository | None = None,
    ) -> None:
        super().__init__(path)

        self.settings = settings
        self._parent = parent

        if parent is not None:
            # insert default imageset-level metadata from repository
            if "image-set-defaults" in parent.settings:
                meta = self.settings.setdefault("meta", {})
                for k, v in parent.settings["image-set-defaults"].items():
                    meta.setdefault(k, v)

            # insert default image-level metadata from repository
            if "image-defaults" in parent.settings:
                self_image_defaults = self.settings.setdefault("image-defaults", {})
                for k, v in parent.settings["image-defaults"].items():
                    self_image_defaults.setdefault(k, v)

    @functools.cached_property
    def data_path(self):
        """The path to the data of the image set."""
        if "data-path" in self.settings:
            return self.path / self.settings["data-path"]
        else:
            return self.path / "raw"

    @property
    def repository(self) -> Repository | None:
        """The parent repository of the image set, if it belongs to one."""
        return self._parent

    @functools.cached_property
    def _get_slug_filename(self) -> str:
        parts = []
        if self.repository is not None:
            parts.append(
                slugify.slugify(self.repository.settings["meta"]["repository-name"])
            )
        parts.append(slugify.slugify(self.settings["meta"]["image-set-sensor"]))
        parts.append(slugify.slugify(self.settings["meta"]["image-set-name"]))

        return "-".join(parts)

    @functools.cached_property
    def region_finder(self) -> latlon_to_region.RegionFinderCallable:
        """Compute the region from lat/lon."""
        is_marine = (
            self.settings["meta"].get("image-set-aquatic-system", "marine") == "marine"
        )
        return _region_finder(is_marine)

    @functools.cached_property
    def solar_timer(self) -> Callable:
        """Compute the local solar time from lon and datetime(UTC)"""
        return get_solar_timer()

    @staticmethod
    def check_conversion_completed(dst_path: Path) -> tuple[bool, int]:
        """The `completed` check depends on the ``conversion.status`` field.
        The check will fail after quality control and deduplication have been
        performed as the files will have been merged.

        Returns a tuple of (is_completed, num_samples_converted).
        """
        num_samples_converted = 0
        processed = processed_settings_path(dst_path, ImageSet.SETTINGS_FILE_STEM)
        if processed.is_file():
            settings = Settings(processed)
            num_samples_converted = settings["meta"].get("image-set-num-items", 0)
            conversion = settings.get("conversion", {})
            if conversion.get("status") == Status.SUCCESS:
                logger.info(
                    "Skipping image set %s, already converted (it contains %d items)",
                    settings["meta"]["image-set-name"],
                    num_samples_converted,
                )
                return True, num_samples_converted
        return False, num_samples_converted

    @final
    def write(
        self,
        src_root: Path,
        dst_root: Path,
        lmdb_key_initial: int,
        error_tolerance: int = 3,
        dry_run: bool = False,
        n_workers: int = 1,
        verbose: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ) -> Report:
        """Convert this image set to the Plankton Imaging Format (PIF), keeping
        its path relative to ``src_root``.

        Args:
            src_root (Path): Source root containing the image set.
            dst_root (Path): Destination root. The image set is written at its
                path relative to ``src_root``.

        See :meth:`write_to` for the other arguments, the return value and the
        written files.
        """
        return self.write_to(
            dst_root / self.path.relative_to(src_root),
            lmdb_key_initial,
            error_tolerance=error_tolerance,
            dry_run=dry_run,
            n_workers=n_workers,
            verbose=verbose,
            retry_statuses=retry_statuses,
        )

    @final
    def write_to(
        self,
        dst_path: str | Path,
        lmdb_key_initial: int = 0,
        error_tolerance: int = 3,
        dry_run: bool = False,
        n_workers: int = 1,
        verbose: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ) -> Report:
        """Convert this image set to the Plankton Imaging Format (PIF) and write
        it into the directory ``dst_path``.

        Args:
            dst_path (str | Path): Directory to write the converted image set into.
            lmdb_key_initial (int): First key in this image set's reserved LMDB
                key range. Keys have to be unique across all image sets that are
                later combined; the default is fine for a single, stand-alone
                image set. Catalog conversion derives the offset from assigned
                repository and image-set IDs, as :func:`lmdb_key_initial` does.
            error_tolerance (int): Limit on successive failures;
                negative disables the limit. In parallel conversion this also
                controls early cancellation after successive failed work units.
            dry_run (bool): Process the input without writing
                image-set output.
            n_workers (int): Use sequential processing at 1 or a local
                Dask cluster above 1.
            verbose (bool): Enable verbose logging on parallel workers.
            retry_statuses (Collection[Status]): Completed work-unit
                statuses to retry. Failed work units are always retried. An image
                set already marked successful is skipped before work-unit retries
                are considered.

        Returns:
            Report: Conversion status and sample count. Processing failures may
                be reported without raising an exception.

        Note:
            Unless ``dry_run`` is set, writes PIF data, reports, image-set
            settings, and a manifest under the destination. The image set's
            in-memory settings can be updated even during a dry run. Filesystem
            and reader operations can also raise errors.
        """

        # ensure final image set configuration is valid
        validate_image_set_metadata(
            self.settings.data,
            raise_exception=True,
            model=self.SETTINGS_MODEL,
        )

        dst_path = Path(dst_path)
        src_path = self.path
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")
        # The PIF files and the output's image-set.json would end up among the raw
        # data the image set is read from.
        if dst_path.resolve().is_relative_to(src_path.resolve()):
            raise ValueError(
                f"Cannot write image set {src_path} into itself ({dst_path}); "
                "choose a destination outside it"
            )
        _refuse_raw_settings_at(dst_path, self.SETTINGS_FILE_STEM, "image set")
        # image-set.json is saved only after all images were written, and a rerun
        # skips to that point; a value that cannot be saved is to fail beforehand.
        _refuse_values_json_cannot_encode(
            self._output_settings(),
            f"image set {self.settings['meta']['image-set-name']}",
        )

        work_units = self.work_units()
        set_id = self.settings["meta"]["image-set-uuid"]

        report_id = (
            f"report_image_set_{set_id}-"
            # ISO 8601 basic format (no ':' or '+') so the filename is valid on Windows
            f"{datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ')}"
        )
        if not dry_run:
            (report_dest := dst_path / "reports").mkdir(parents=True, exist_ok=True)
            do_report = DoJsonReport(report_dest)
            log_path = report_dest / f"{report_id}.log"
            log_handler = _add_file_handler(log_path)
        else:
            do_report = DoNullReport()
            log_path = None
            log_handler = None

        try:
            if len(work_units) == 0:
                logger.info(
                    "ImageSet %s does not contain any work units, returning early.",
                    self.settings["meta"]["image-set-name"],
                )
                set_report = Report.empty(set_id)
                do_report.write_summary(report_id, set_report)
                return set_report

            already_converted, num_samples_converted = self.check_conversion_completed(
                dst_path
            )
            if already_converted:
                set_report = Report.skipped(
                    set_id,
                    num_samples_converted,
                    "Image Set is already converted.",
                )
                do_report.write_summary(report_id, set_report)
                return set_report

            logger.info(
                "Writing ImageSet %s with %d work units %s from %s to %s",
                self.settings["meta"]["image-set-name"],
                len(work_units),
                "sequentially" if n_workers == 1 else "in parallel",
                src_path,
                dst_path,
            )

            if n_workers == 1:
                # serial
                set_report = self._write_sequential(
                    work_units,
                    dst_path,
                    lmdb_key_initial,
                    do_report,
                    report_id,
                    error_tolerance=error_tolerance,
                    dry_run=dry_run,
                    retry_statuses=retry_statuses,
                )
            else:
                # parallel
                set_report = self._write_parallel(
                    work_units,
                    dst_path,
                    lmdb_key_initial,
                    n_workers,
                    do_report,
                    report_id,
                    log_path,
                    error_tolerance=error_tolerance,
                    dry_run=dry_run,
                    verbose=verbose,
                    retry_statuses=retry_statuses,
                )

            # Update settings
            self.settings["meta"]["image-set-num-items"] = (
                set_report.num_samples_converted
            )

            conversion_info = ConversionInfo(
                status=set_report.status,
                flags=set_report.flags,
                partly_missing_columns=set_report.missing_metadata_columns,
                completed=datetime.datetime.now(datetime.UTC).replace(microsecond=0)
                if set_report.is_success
                else None,
            )
            if set_report.is_success:
                logger.info(
                    "Conversion of image set %s completed successfully",
                    self.settings["meta"]["image-set-name"],
                )
            else:
                logger.info(
                    "Conversion of image set %s not successful: %s",
                    self.settings["meta"]["image-set-name"],
                    set_report.dumps(),
                )

            self.settings["conversion"] = conversion_info.model_dump(
                by_alias=True, exclude_none=True
            )

            do_report.write_summary(report_id, set_report)

            output_settings = self._output_settings()
            # Built in a dry run too, so that it warns of an unrecognized family.
            output_settings["meta"] = _with_canonical_sensor_family(
                output_settings["meta"],
                f"image set {self.settings['meta']['image-set-name']}",
            )
            if not dry_run:
                save_processed_settings(
                    Settings(self.settings.path, output_settings),
                    dst_path,
                    self.SETTINGS_FILE_STEM,
                )
                aggregate_manifest(dst_path, set_id).save(dst_path / "manifest.json")

            logger.info(
                "Written ImageSet %s %s containing %d items",
                self.settings["meta"]["image-set-name"],
                "sequentially" if n_workers == 1 else "in parallel",
                set_report.num_samples_converted,
            )
            return set_report
        finally:
            if log_handler is not None:
                _remove_file_handler(log_handler)

    def _output_settings(self) -> dict[str, Any]:
        """The settings of the converted image set, but for its sensor family, which
        is still to be mapped to its canonical one."""
        # The reader sections and the channels' `reader` tables (where a channel is
        # in the raw data, e.g. `source-channel-index`) say how to read the raw
        # data, which the output no longer is, and the image defaults are filled
        # into its metadata already; they are left out of the output only, as the
        # image set may still be read.
        dropped = {*reader_sections(self.SETTINGS_MODEL), "image-defaults"}
        output_settings = {
            key: value
            for key, value in self.settings.data.items()
            if key not in dropped
        }
        meta = _without_redacted_fields(output_settings["meta"])
        meta["image-set-channel"] = [
            {k: v for k, v in channel.items() if k != "reader"}
            for channel in meta.get("image-set-channel", [])
        ]
        output_settings["meta"] = meta
        return output_settings

    @final
    def _write_sequential(
        self,
        work_units: Sequence[WorkUnit],
        dst_path: Path,
        lmdb_key_initial: int,
        do_report: DoReport,
        report_id: str,
        error_tolerance: int = 3,
        dry_run: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ) -> Report:
        lmdb_key_work_unit_step_size = self.LMDB_KEY_STEP_SIZE // len(work_units)
        set_id = self.settings["meta"]["image-set-uuid"]
        success, num_samples_converted, num_workunits_empty = True, 0, 0
        missing_cols: set[str] = set()
        for unit_idx, unit in enumerate(work_units):
            if stop_requested():
                logger.info(
                    "Stop requested, cancelling after (%d/%d) work units and %d samples",
                    unit_idx,
                    len(work_units),
                    num_samples_converted,
                )
                return Report.incomplete(
                    set_id,
                    num_samples_converted,
                    message="Stopped early due to time limit",
                    missing_metadata_columns=sorted(missing_cols),
                )
            wu_report = self._write_unit(
                unit,
                unit_idx,
                dst_path,
                lmdb_key_initial,
                lmdb_key_work_unit_step_size,
                error_tolerance=error_tolerance,
                dry_run=dry_run,
                retry_statuses=retry_statuses,
            )
            do_report(report_id, wu_report)
            success &= wu_report.is_success
            num_samples_converted += wu_report.num_samples_converted
            num_workunits_empty += int(wu_report.is_empty)
            missing_cols.update(wu_report.missing_metadata_columns)
        missing_cols_sorted = sorted(missing_cols)
        if success:
            return Report.success(
                set_id,
                num_samples_converted,
                missing_metadata_columns=missing_cols_sorted,
            )
        elif num_workunits_empty == len(work_units):
            return Report.empty(set_id)
        return Report.incomplete(
            set_id, num_samples_converted, missing_metadata_columns=missing_cols_sorted
        )

    @final
    def _write_parallel(
        self,
        work_units: Sequence[WorkUnit],
        dst_path: Path,
        lmdb_key_initial: int,
        n_workers: int,
        do_report: DoReport,
        report_id: str,
        log_path: Path | None,
        error_tolerance: int = 3,
        dry_run: bool = False,
        verbose: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ) -> Report:
        lmdb_key_work_unit_step_size = self.LMDB_KEY_STEP_SIZE // len(work_units)
        set_id = self.settings["meta"]["image-set-uuid"]
        success, num_samples_converted, num_workunits_empty = True, 0, 0
        missing_cols: set[str] = set()
        # Create Dask client, uses LocalCluster with processes by default.
        # Manage cluster lifetime manually so we can close with a generous
        # timeout — workers doing LMDB/IO cleanup can exceed the default ~10s.
        n_workers = min(n_workers, len(work_units))
        memory_limit = slurm_memory_limit_per_worker(n_workers)
        logger.info(
            "Starting dask cluster with %d workers and a memory limit of %s...",
            n_workers,
            "dask's default" if memory_limit is None else f"{memory_limit} bytes",
        )
        cluster = LocalCluster(
            n_workers=n_workers,
            processes=True,
            threads_per_worker=1,
            silence_logs=False,
            **({"memory_limit": memory_limit} if memory_limit is not None else {}),  # pyright: ignore[reportArgumentType]
        )
        try:
            with Client(cluster) as client:
                client.run(
                    partial(setup_logging, verbose)
                )  # Otherwise logging not serialized into workers
                if log_path is not None:
                    client.run(partial(_add_file_handler_in_worker, log_path))
                futures = client.map(
                    lambda x: self._write_unit(
                        x[1],
                        x[0],
                        dst_path,
                        lmdb_key_initial,
                        lmdb_key_work_unit_step_size,
                        error_tolerance=error_tolerance,
                        dry_run=dry_run,
                        retry_statuses=retry_statuses,
                    ),
                    list(enumerate(work_units)),
                    pure=False,
                    retries=0,
                )
                num_seq_failures = 0
                max_seq_failures = error_tolerance
                num_completed = 0
                pending = list(futures)
                while pending:
                    if stop_requested():
                        logger.info(
                            "Stop requested, cancelling after (%d/%d) work units and %d samples",
                            num_completed,
                            len(work_units),
                            num_samples_converted,
                        )
                        client.cancel(pending)
                        return Report.incomplete(
                            set_id,
                            num_samples_converted,
                            message="Stopped early due to time limit",
                            missing_metadata_columns=sorted(missing_cols),
                        )
                    try:
                        for future in as_completed(pending, timeout=10):
                            pending.remove(future)
                            num_completed += 1
                            try:
                                if future.status == "error":
                                    num_seq_failures += 1
                                else:
                                    wu_report = future.result()
                                    if wu_report.is_failure:
                                        num_seq_failures += 1
                                    else:
                                        num_seq_failures = 0
                                    do_report(report_id, wu_report)
                                    success &= wu_report.is_success
                                    num_samples_converted += (
                                        wu_report.num_samples_converted
                                    )
                                    num_workunits_empty += int(wu_report.is_empty)
                                    missing_cols.update(
                                        wu_report.missing_metadata_columns
                                    )

                                if (
                                    max_seq_failures >= 0
                                    and num_seq_failures >= max_seq_failures
                                ):
                                    client.cancel(pending)
                                    return Report.failure(
                                        set_id,
                                        ErrorReport.from_exception(
                                            TooManySuccessiveFailures(
                                                f"{self}: At least {num_seq_failures} WorkUnits"
                                                " failed to convert sequentially, stopping early!"
                                            )
                                        ),
                                        num_samples_converted=num_samples_converted,
                                    )
                            except Exception as e:
                                client.cancel(pending)
                                return Report.failure(
                                    set_id,
                                    ErrorReport.from_exception(e),
                                    num_samples_converted=num_samples_converted,
                                )
                    except TimeoutError:
                        pass
        finally:
            try:
                cluster.close(timeout=10)
            except TimeoutError:
                logger.warning(
                    "Dask cluster did not shut down cleanly within 10s"
                    " (workers may still be running mid-task)"
                )
        # Only reached on normal completion (no early return inside the with block).
        # Early returns propagate through finally without continuing here.
        missing_cols_sorted = sorted(missing_cols)
        if success:
            return Report.success(
                set_id,
                num_samples_converted,
                missing_metadata_columns=missing_cols_sorted,
            )
        elif num_workunits_empty == len(work_units):
            return Report.empty(set_id)
        return Report.incomplete(
            set_id, num_samples_converted, missing_metadata_columns=missing_cols_sorted
        )

    @final
    def _write_unit(
        self,
        unit: WorkUnit,
        unit_idx: int,
        dst_path: Path,
        lmdb_key_initial: int,
        lmdb_key_work_unit_step_size: int,
        error_tolerance: int = 3,
        dry_run: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ) -> WorkUnitReport:
        logger.debug("writing %d. WorkUnit", unit_idx)
        with unit:
            lmdb_key_range_lower = (
                lmdb_key_initial + unit_idx * lmdb_key_work_unit_step_size
            )
            lmdb_key_range_upper = (
                lmdb_key_initial + (unit_idx + 1) * lmdb_key_work_unit_step_size
            )
            wu_report = unit.write(
                dst_path,
                self._get_slug_filename,
                lmdb_key_range_lower,
                lmdb_key_range_upper,
                error_tolerance=error_tolerance,
                dry_run=dry_run,
                retry_statuses=retry_statuses,
            )
            if wu_report.is_failure:
                logger.info(
                    "encountered failure while writing %d. WorkUnit: %s",
                    unit_idx,
                    wu_report.error.message
                    if wu_report.error is not None
                    else "no error message",
                )
            else:
                logger.info("wrote %d. WorkUnit", unit_idx)

            return wu_report

    @abstractmethod
    def work_units(self) -> Sequence[WorkUnit]:
        """Return a list of work units that can be processed independently."""
        ...

    @final
    def items(self) -> Iterator[tuple[pd.Series, np.ndarray]]:
        """Iterate over all images of the image set, each with its metadata.

        Yields the metadata row of an image (its name is the key of the image in its
        bundle) and the image as a C x H x W array. Work units and bundles are opened
        for the iteration and closed when it moves on. Every image is read.
        """
        for work_unit in self.work_units():
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        for key, row in bundle.metadata.iterrows():
                            yield row, bundle.images[cast(int, key)]

    def __repr__(self) -> str:
        return self._repr_format(self.path)

    @property
    def raw_size(self) -> int:
        """Return the sum of the size of all files in this ImageSet in bytes"""
        return sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file())


class UnknownRepositoryTypeError(ValueError):
    """Raised when an unknown repository type is encountered."""


# Keyed by the ``repository-type`` of a repository.
_READERS: PluginRegistry[type[ImageSet]] = PluginRegistry(
    kind="reader",
    group="piflib.readers",
    builtins={
        "ecotaxa": "piflib.readers.ecotaxa:EcoTaxaImageSet",
        "ifcb": "piflib.readers.ifcb:IFCBImageSet",
        "cpics": "piflib.readers.cpics:CPICSImageSet",
        "pif": "piflib.readers.pif:PifImageSet",
        "generic": "piflib.readers.generic:GenericImageSet",
        "null": "piflib.readers.null:NullImageSet",
    },
    is_valid=lambda obj: isinstance(obj, type) and issubclass(obj, ImageSet),
    expected="an ImageSet subclass",
    unknown_error=UnknownRepositoryTypeError,
)


def register_reader(name: str, image_set_class: type[ImageSet]) -> None:
    """Make ``image_set_class`` available as reader ``name`` in this Python process.

    Meant for a reader defined in a script or notebook. One that others should use
    belongs in a package that lists it in the ``piflib.readers`` entry point group,
    which also makes it available to ``piflib convert``. Register the reader before
    opening the catalog or repository that uses it. Registering a name again replaces
    the earlier class, so that a redefined class can be registered anew; the name of a
    built-in or installed reader is an error.
    """
    _READERS.register(name, image_set_class)


def reader_class(reader: str) -> type[ImageSet]:
    """The :class:`ImageSet` subclass of the reader named ``reader``, one of
    :func:`reader_names`.

    Raises ``UnknownRepositoryTypeError`` if there is no reader of that name, and
    ``PluginError`` if an installed package provides it but it cannot be used.
    """
    return _READERS.get(reader)


def reader_names() -> tuple[str, ...]:
    """The names of all readers, as accepted by :func:`open_image_set`: the built-in
    ones, those that installed packages list in the ``piflib.readers`` entry point
    group, and those added with :func:`register_reader`."""
    return _READERS.names()


def open_image_set(path: str | Path, reader: str) -> ImageSet:
    """Open the image set at ``path`` without a repository or catalog.

    Args:
        path: Directory containing the settings of the image set: its
            ``image-set.toml``, or for the ``pif`` reader its ``image-set.json``.
        reader: Name of the reader that interprets the image set: the value that
            ``repository-type`` would have in a repository containing it
            (e.g. ``"generic"``, ``"ifcb"``, ``"pif"``).

    The image set inherits no repository defaults. Convert it with
    :meth:`ImageSet.write_to`.
    """
    return reader_class(reader).from_path(Path(path))


class Repository(DataCollection[ImageSet], DataCollectionMember["RepositoryCatalog"]):
    """A collection of image sets with a common source.

    LMDB Keys are represented as large (64bit) signed integers.
    (signed because that is what Postgres supports natively)
    Therefore the range is [-2^63, 2^63]

    We set the key range of one repository to 2^49 (~0.5 quadrillion/500 trillion).
    Thus there can be at max 2^14 (16384) repositories.
    We use a fixed range as additional repositories can be added after conversion.

    We set the key range of one image set to 2^32 (4 billion).
    Thus there can be at max 2^17 (~131k) image sets per repository.
    We use a fixed range as additional image sets can be added to a repository
    after conversion.

    We set the key range of one work unit to `2^32/len(work_units)`
    Thus the range per work unit is computed dynamically (distributed) based on
    the number of work units.
    We can divided it by the number of work units because that number won't
    change after conversion.
    The compliance with this range is verified during writing.
    """

    LMDB_KEY_STEP_SIZE: int = 2**49  # 500 trillion
    MAX_IMAGE_SET_ID: int = 2**17  # 131k
    SETTINGS_FILE_STEM = "repository"
    MEMBER_TYPE = ImageSet

    @classmethod
    def exists_at(cls, path: Path, processed: bool = False) -> bool:
        """Check if this Repository exists at the specified location
        (i.e. that path contains the raw settings file, or the processed one if
        ``processed``).
        """
        return settings_path(
            path, cls.SETTINGS_FILE_STEM, processed=processed
        ).is_file()

    @classmethod
    def create_at(
        cls,
        path: Path,
        parent: RepositoryCatalog,
        settings_dict: Mapping[str, Any],
        inclusion_patterns: Collection[str] | None = None,
        exclusion_patterns: Collection[str] | None = None,
    ) -> Self:
        """Create a new Repository at the specified filesystem location.

        Its settings are written in the format of ``parent``: JSON in a processed
        catalog, TOML in a raw one.
        """

        if cls.exists_at(path, processed=parent.processed):
            raise FileExistsError(
                f"Repository already exists at {path}. "
                f"Please use Repository.from_path() to load it."
            )

        # Initialize with default values
        settings_dict = dict(settings_dict)
        settings_dict.setdefault("meta", {}).setdefault("repository-name", path.name)

        settings = Settings(
            settings_path(path, cls.SETTINGS_FILE_STEM, processed=parent.processed),
            data=settings_dict,
        )
        settings.save()

        return cls(path, settings, inclusion_patterns, exclusion_patterns)

    @classmethod
    def from_path(cls, path: Path, parent: RepositoryCatalog) -> Self:
        """Create a Repository from a filesystem location."""

        settings = Settings(
            settings_path(path, cls.SETTINGS_FILE_STEM, processed=parent.processed)
        )

        return cls(path, settings)

    def __init__(
        self,
        path: str | Path,
        settings: Settings,
        inclusion_patterns: Collection[str] | None = None,
        exclusion_patterns: Collection[str] | None = None,
    ) -> None:
        super().__init__(
            path,
            inclusion_patterns=inclusion_patterns,
            exclusion_patterns=exclusion_patterns,
        )

        self.settings = settings

        # Make sure we have a "repository-uuid"
        meta = self.settings.setdefault("meta", {})
        if "repository-uuid" not in meta and "repository-name" in meta:
            meta["repository-uuid"] = uuid.uuid5(
                uuid.NAMESPACE_DNS, meta["repository-name"]
            ).hex

    def _get_repository_type(self) -> str:
        """
        Get the repository type from settings.

        Instead of calling this method directly, use the cached property
        `self._repository_type`.

        Subclasses may override this method to provide custom logic for
        determining the repository type.
        """
        try:
            return self.settings["meta"]["repository-type"]
        except KeyError:
            raise ValueError(
                f"Missing meta.repository-type in {self.settings.path}"
            ) from None

    # Cache the repository type for performance (called for each image set).
    # We create the cached_property separately, to allow easier overriding in subclasses.
    _repository_type = functools.cached_property(_get_repository_type)

    @property
    def processed(self) -> bool:
        """Whether this is a repository of processed data, read from JSON settings.

        It is if its catalog is; its image sets then have JSON settings, too.
        """
        return self.settings.path.suffix == PROCESSED_SETTINGS_SUFFIX

    @override
    def _member_exists_at(self, path: Path) -> bool:
        # Not the reader's exists_at: an unknown repository type is to fail where an
        # image set is created, which callers may handle, not in discovering them.
        return ImageSet.settings_path(path, self).is_file()

    @override
    def _create_member_from_path(self, path: Path) -> ImageSet:
        # Select the appropriate ImageSet subclass based on repository-type
        repository_type = self._repository_type
        try:
            image_set_class = reader_class(repository_type)
        except UnknownRepositoryTypeError:
            raise UnknownRepositoryTypeError(
                f"Unknown repository type in {self.settings.path}: {repository_type}"
            ) from None
        return image_set_class.from_path(path, self)

    def _output_settings(self) -> dict[str, Any]:
        """The settings of the converted repository, but for the sensor family of its
        image-set defaults, which is still to be mapped to its canonical one."""
        # Conversion has filled the image defaults into the images' metadata.
        output_settings = {
            key: value
            for key, value in self.settings.data.items()
            if key != "image-defaults"
        }
        if "image-set-defaults" in output_settings:
            output_settings["image-set-defaults"] = _without_redacted_fields(
                output_settings["image-set-defaults"]
            )
        return output_settings

    def write(
        self,
        src_root,
        dst_root: Path,
        repository_id: int,
        error_tolerance: int = 3,
        dry_run: bool = False,
        n_workers: int = 1,
        verbose: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ):
        """Convert the selected image sets in this repository to PIF.

        Inclusion and exclusion patterns determine which image sets are
        processed. Image sets without an assigned ID are skipped.

        Args:
            src_root (Path): Source root containing the repository.
            dst_root (Path): Destination root for converted image sets and
                repository settings.
            repository_id (int): Assigned ID used to reserve the repository's
                LMDB key range.
            error_tolerance (int): Limit on successive failures;
                negative disables the limit.
            dry_run (bool): Process image sets without writing their
                output or repository settings.
            n_workers (int): Number of workers used for each image set.
            verbose (bool): Enable verbose logging on parallel workers.
            retry_statuses (Collection[Status]): Completed work-unit
                statuses to retry.

        Note:
            The repository's in-memory type is changed to ``pif`` even during a
            dry run. See :py:meth:`ImageSet.write` for the conversion options.
        """

        logger.info("writing Repository: %s", self)
        # ensure final repository configuration is valid
        validate_repository_metadata(self.settings.data, raise_exception=True)
        _refuse_raw_settings_at(
            Path(dst_root) / self.path.relative_to(src_root),
            self.SETTINGS_FILE_STEM,
            "repository",
        )

        # repository.json is saved only after all image sets were converted.
        _refuse_values_json_cannot_encode(
            self._output_settings(), f"repository {self.path}"
        )

        if "image-set-ids" not in self.settings:
            raise ValueError(
                f"No image set IDs ([image-set-ids]) in {self.settings.path}; "
                "assign them first with `piflib assign-ids`"
            )

        # Local import to avoid circular dependency
        from piflib.readers.null import NullImageSet

        reports = {}
        for member in self:
            if stop_requested():
                logger.info(
                    "Stop requested, skipping remaining image sets in repository %s",
                    self,
                )
                break

            # Skip NullImageSet
            if isinstance(member, NullImageSet):
                logger.info(
                    "Skipping image set %s, NullImageSet cannot be converted!",
                    member.settings["meta"]["image-set-name"],
                )
                continue

            with member:
                image_set_idx = self.settings["image-set-ids"].get(
                    member.settings["meta"]["image-set-uuid"]
                )
                if image_set_idx is None:
                    logger.info(
                        "Skipping image set %s, no ID assigned!",
                        member.settings["meta"]["image-set-name"],
                    )
                    continue
                elif not 0 <= image_set_idx < self.MAX_IMAGE_SET_ID:
                    logger.warning(
                        "Skipping image set %s, assigned ID %d out of valid range! "
                        "(0 <= ID < %d)",
                        member.settings["meta"]["image-set-name"],
                        image_set_idx,
                        self.MAX_IMAGE_SET_ID,
                    )
                    continue

                report = member.write(
                    src_root,
                    dst_root,
                    lmdb_key_initial(repository_id, image_set_idx),
                    error_tolerance=error_tolerance,
                    dry_run=dry_run,
                    n_workers=n_workers,
                    verbose=verbose,
                    retry_statuses=retry_statuses,
                )
                reports[member] = report

        for image_set, image_set_report in reports.items():
            logger.info(
                (
                    "Result of writing image set %s: Status: %s, "
                    "Number of converted samples: %i"
                ),
                image_set,
                image_set_report.status.upper(),
                image_set_report.num_samples_converted,
            )

        # all converted data has to have the repository type "pif"
        self.settings["meta"]["repository-type"] = "pif"

        if not dry_run:
            output_settings = self._output_settings()
            if "image-set-defaults" in output_settings:
                output_settings["image-set-defaults"] = _with_canonical_sensor_family(
                    output_settings["image-set-defaults"],
                    f"the image-set-defaults of repository {self.path}",
                )
            save_processed_settings(
                Settings(self.settings.path, output_settings),
                dst_root / self.path.relative_to(src_root),
                self.SETTINGS_FILE_STEM,
            )


class RepositoryCatalog(DataCollection[Repository], Representable):
    """A collection of repositories."""

    SETTINGS_FILE_STEM = "repository-catalog"
    MAX_REPO_ID = 2**14  # 16384
    MEMBER_TYPE = Repository

    def __init__(
        self,
        path: str | Path,
        inclusion_patterns: Collection[str] | None = None,
        exclusion_patterns: Collection[str] | None = None,
    ) -> None:
        super().__init__(
            path,
            inclusion_patterns=inclusion_patterns,
            exclusion_patterns=exclusion_patterns,
        )

        self.settings = Settings(self._find_settings_path(Path(path)))

    @classmethod
    def _find_settings_path(cls, path: Path) -> Path:
        """The settings file of the catalog at ``path``, which tells whether it is
        processed (``repository-catalog.json``) or raw (``repository-catalog.toml``).

        The raw path is returned if neither exists, for reading it to raise
        ``FileNotFoundError`` as usual.
        """
        raw = raw_settings_path(path, cls.SETTINGS_FILE_STEM)
        processed = processed_settings_path(path, cls.SETTINGS_FILE_STEM)
        if raw.is_file() and processed.is_file():
            raise ValueError(
                f"{path} holds both {raw.name} and {processed.name}; a repository "
                "catalog is either raw (TOML settings) or processed (JSON settings)"
            )
        return processed if processed.is_file() else raw

    @property
    def processed(self) -> bool:
        """Whether this is a catalog of processed data, read from JSON settings.

        Its repositories and image sets are then read from JSON settings, too.
        """
        return self.settings.path.suffix == PROCESSED_SETTINGS_SUFFIX

    @classmethod
    def exists_at(cls, path: Path) -> bool:
        """Check if a RepositoryCatalog, raw or processed, exists at the specified
        location (i.e. that path contains its TOML or JSON settings file).
        """
        return (
            raw_settings_path(path, cls.SETTINGS_FILE_STEM).is_file()
            or processed_settings_path(path, cls.SETTINGS_FILE_STEM).is_file()
        )

    @override
    def _member_exists_at(self, path: Path) -> bool:
        return self.MEMBER_TYPE.exists_at(path, processed=self.processed)

    @classmethod
    def create_at(
        cls,
        path: Path,
        settings_dict: Mapping[str, Any],
        processed: bool = False,
    ) -> Self:
        """Create a new RepositoryCatalog at the specified filesystem location.

        With ``processed=True`` the settings are written as JSON (metadata of processed
        data), otherwise as hand-writable TOML.
        """

        if cls.exists_at(path):
            raise FileExistsError(
                f"RepositoryCatalog already exists at {path}. "
                f"Please use RepositoryCatalog() to load it."
            )

        # Initialize with default values
        settings_dict = dict(settings_dict)
        settings_dict.setdefault("meta", {})

        settings = Settings(
            settings_path(path, cls.SETTINGS_FILE_STEM, processed=processed),
            data=settings_dict,
        )
        settings.save()

        return cls(path)

    def write(
        self,
        dst_root: Path,
        error_tolerance: int = 3,
        dry_run: bool = False,
        n_workers: int = 1,
        verbose: bool = False,
        retry_statuses: Collection[Status] = frozenset(),
    ):
        """Convert the selected repositories in this catalog to PIF.

        Repository IDs from ``repository-ids`` determine their key ranges.
        Repositories without an assigned ID are skipped with a warning.

        Args:
            dst_root (Path): Destination root for the converted catalog.
            error_tolerance (int): Limit on successive failures;
                negative disables the limit.
            dry_run (bool): Process the repositories without writing
                image-set output.
            n_workers (int): Number of workers used for each image set.
            verbose (bool): Enable verbose logging on parallel workers.
            retry_statuses (Collection[Status]): Completed work-unit
                statuses to retry.

        Note:
            Creates or merges destination catalog settings even during a dry run,
            and installs a signal handler. See :py:meth:`ImageSet.write` for the
            conversion options and :doc:`conversion` for assigning IDs.
        """
        logger.info("writing RepositoryCatalog: %s", self)
        _refuse_raw_settings_at(
            Path(dst_root), self.SETTINGS_FILE_STEM, "repository catalog"
        )
        install_signal_handler()

        if "repository-ids" not in self.settings:
            raise ValueError(
                f"No repository IDs ([repository-ids]) in {self.settings.path}; "
                "assign them first with `piflib assign-ids`"
            )

        # Create destination RepositoryCatalog
        try:
            dst_repository_catalog = RepositoryCatalog.create_at(
                dst_root, self.settings, processed=True
            )
        except FileExistsError:
            dst_repository_catalog = RepositoryCatalog(dst_root)
            dst_repository_catalog.settings.merge_recursive(self.settings)
            save_processed_settings(
                dst_repository_catalog.settings, dst_root, self.SETTINGS_FILE_STEM
            )

        for member in self:
            if stop_requested():
                logger.info(
                    "Stop requested, skipping remaining repositories in catalog %s",
                    self,
                )
                break

            with member:
                repository_id = self.settings["repository-ids"].get(
                    member.settings["meta"]["repository-uuid"]
                )
                if repository_id is None:
                    logger.warning(
                        "Skipping repository %s, no ID assigned!",
                        member.settings["meta"]["repository-name"],
                    )
                    continue
                elif not 0 <= repository_id < self.MAX_REPO_ID:
                    logger.warning(
                        "Skipping repository %s, assigned ID %d out of valid range! "
                        "(0 <= ID < %d)",
                        member.settings["meta"]["repository-name"],
                        repository_id,
                        self.MAX_REPO_ID,
                    )
                    continue
                member.write(
                    self.path,
                    dst_root,
                    repository_id,
                    error_tolerance=error_tolerance,
                    dry_run=dry_run,
                    n_workers=n_workers,
                    verbose=verbose,
                    retry_statuses=retry_statuses,
                )


def lmdb_key_initial(repository_id: int, image_set_id: int) -> int:
    """The first LMDB key of the image set with ID ``image_set_id`` in the repository
    with ID ``repository_id``, as :meth:`RepositoryCatalog.write` reserves it.

    Converting an image set on its own with this as ``lmdb_key_initial`` (see
    :meth:`ImageSet.write_to`) gives it the keys it would get in its catalog, so that
    it can later be combined with the catalog's other image sets.

    Raises:
        ValueError: If an ID is negative or too large.
    """
    if not 0 <= repository_id < RepositoryCatalog.MAX_REPO_ID:
        raise ValueError(
            f"Repository ID {repository_id} out of range "
            f"[0, {RepositoryCatalog.MAX_REPO_ID})"
        )
    if not 0 <= image_set_id < Repository.MAX_IMAGE_SET_ID:
        raise ValueError(
            f"Image set ID {image_set_id} out of range "
            f"[0, {Repository.MAX_IMAGE_SET_ID})"
        )
    return (
        repository_id * Repository.LMDB_KEY_STEP_SIZE
        + image_set_id * ImageSet.LMDB_KEY_STEP_SIZE
    )
