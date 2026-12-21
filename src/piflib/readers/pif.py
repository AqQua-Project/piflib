"""PifImageSet: Specialized ImageSet implementation for data in the Plankton
Imaging Format (PIF). The metadata is stored in parquet files, the image data in
lmdb files with integer keys, one per dataset split. The metadata contains a field
`image-lmdb-key` that can be used to query the corresponding image data.
"""

import functools
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import override

import blosc2
import lmdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from piflib.core.annotations import ANNOTATION_SCHEMA, nest_annotations
from piflib.core.artifacts import (
    annotations_parquet_path,
    images_lmdb_path,
    iter_metadata_parquets,
)
from piflib.core.base import (
    ImageAccessor,
    ImageBundle,
    ImageSet,
    MaskAccessor,
    SimpleWorkUnit,
)
from piflib.core.enums import DataSplit
from piflib.core.metadata_schema import METADATA_SCHEMA

logger = logging.getLogger(__name__)

# `to_pandas` reconstructs numpy dtypes, and numpy has no dtype for text or for a
# time of day, so both come back as `object` unless it is told otherwise -- leaving
# the caller unable to tell them from a column of arbitrary python objects, with
# `None` rather than `pd.NA` for missing. Every string column in `METADATA_SCHEMA`
# is text, so all of them get pandas' string dtype, and solar time gets the same
# arrow-backed dtype `ImageBundle._add_solartime` builds it with.
PANDAS_TYPES = {
    pa.string(): pd.StringDtype(),
    METADATA_SCHEMA.field("image-solartime").type: pd.ArrowDtype(
        METADATA_SCHEMA.field("image-solartime").type
    ),
}.get


class PifImageAccessor(ImageAccessor["PifImageBundle"]):
    """Provide a mapping interface to access the PIF image data."""

    @override
    def _get_image(self, key: int) -> np.ndarray:
        """Retrieve an image by its key."""
        image_bytes = _get_from_any(self.bundle.image_txns, key)
        if image_bytes is None:
            raise KeyError(f"no image with lmdb key {key} for {self.bundle.path}")
        return np.asarray(blosc2.ndarray_from_cframe(image_bytes, True))


class PifMaskAccessor(MaskAccessor["PifImageBundle"]):
    """Provide a mapping interface to access the PIF per-object mask data."""

    @override
    def _get_mask(self, key: int) -> np.ndarray | None:
        """Retrieve a mask by its key, or `None` if the image has no masks."""
        mask_bytes = _get_from_any(self.bundle.mask_txns, key)
        if mask_bytes is None:
            return None
        return np.asarray(blosc2.ndarray_from_cframe(mask_bytes, True))


def _get_from_any(txns: Sequence[lmdb.Transaction], key: int) -> bytes | None:
    """The value stored under `key` in whichever of a work unit's lmdb files has it.

    The writer numbers the images of all splits of a work unit in one sequence, so
    a key is in at most one of the files.
    """
    lmdb_key = np.uint64(key)
    for txn in txns:
        value = txn.get(lmdb_key)
        if value is not None:
            return value  # pyright: ignore[reportReturnType]
    return None


class PifImageBundle(ImageBundle):
    def __init__(
        self,
        path: str | Path,
        image_set: "PifImageSet",
        row_group_index: int,
    ) -> None:
        """
        Parameters
        ----------
        path : str | Path
            Path of the .parquet metadata file.
        image_set : PifImageSet
            The image set this bundle belongs to.
        row_group_index: int
            Index of row group to use for this bundle within parquet file.
            Parquet format detail: Contains all the column data for a subset of rows;
            Each row group can be processed independently.
        """
        super().__init__(path, image_set)

        self.row_group_index = row_group_index
        self.lmdb_envs: list[lmdb.Environment] = []
        self.image_txns: list[lmdb.Transaction] = []
        self.mask_txns: list[lmdb.Transaction] = []

    def _ensure_lmdb_envs(self) -> list[lmdb.Environment]:
        """Open the lmdb environments of this bundle's work unit, once.

        The work unit keeps the images of each dataset split in a file of its own,
        and the bundle's rows can be in any of them. Both `images` and `masks` read
        from these files, so they share the environments.
        """
        if not self.lmdb_envs:
            paths = [images_lmdb_path(self.path, split) for split in (None, *DataSplit)]
            existing = [p for p in paths if p.exists()]
            if not existing:
                raise FileNotFoundError(f"no images lmdb file for {self.path}")
            self.lmdb_envs = [
                lmdb.open(str(p), readonly=True, max_dbs=2, readahead=False)
                for p in existing
            ]
        return self.lmdb_envs

    @functools.cached_property
    @override
    def images(self) -> PifImageAccessor:
        """Provide an accessor to the images in this bundle.
        This guarantees (raw) metadata and image keys to be synced.
        """
        self.image_txns = [
            env.begin(
                db=env.open_db(key=b"image_data", integerkey=True, create=False),
                write=False,
            )
            for env in self._ensure_lmdb_envs()
        ]
        return PifImageAccessor(self)

    @functools.cached_property
    @override
    def masks(self) -> PifMaskAccessor | None:
        """Provide an accessor to the per-object masks in this bundle, or `None`
        if none of its lmdb files has a `mask_data` sub-database.
        """
        for env in self._ensure_lmdb_envs():
            try:
                mask_db = env.open_db(key=b"mask_data", integerkey=True, create=False)
            except lmdb.NotFoundError:
                continue
            self.mask_txns.append(env.begin(db=mask_db, write=False))
        if not self.mask_txns:
            logger.debug("no mask_data sub-database for %s", self.path)
            return None
        return PifMaskAccessor(self)

    def _read_row_group(self) -> pd.DataFrame:
        """Read this bundle's row group, indexed by `image-lmdb-key`."""
        with pq.ParquetFile(self.path) as pf:
            frame = pf.read_row_group(self.row_group_index).to_pandas(
                types_mapper=PANDAS_TYPES
            )
        frame = frame.set_index("image-lmdb-key", drop=False)
        return self._attach_annotations(frame)

    def _attach_annotations(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Add `image-annotations` from the work unit's sibling table.

        "filters" works because of monotonic keys
        """
        path = annotations_parquet_path(self.path)
        if not path.is_file():
            return frame

        keys = frame.index
        table = pq.read_table(
            path,
            schema=ANNOTATION_SCHEMA,
            filters=[
                ("image-lmdb-key", ">=", int(keys.min())),
                ("image-lmdb-key", "<=", int(keys.max())),
            ],
        )
        nested = nest_annotations(table)
        frame["image-annotations"] = pd.Series(
            [nested.get(int(key)) for key in keys], index=keys, dtype=object
        )
        return frame

    @functools.cached_property
    @override
    def raw_metadata(self) -> pd.DataFrame:
        return self._read_row_group()

    @property
    @override
    def _metadata(self) -> pd.DataFrame:
        return self._read_row_group()

    @override
    def close(self):
        """Close the lmdb environments and drop accessors via `super().close()`."""
        for txn in (*self.image_txns, *self.mask_txns):
            txn.abort()
        for env in self.lmdb_envs:
            env.close()
        self.image_txns = []
        self.mask_txns = []
        self.lmdb_envs = []
        super().close()


class PifImageSet(ImageSet):
    """An image set ("dataset") in PIF."""

    PROCESSED = True

    @override
    def work_units(self) -> Sequence[SimpleWorkUnit]:
        """Return bundles in this image set as work units."""
        units = []
        for fl in self._get_metadata_parquet_files:
            units += [
                SimpleWorkUnit([PifImageBundle(fl, self, rg)])
                for rg in range(pq.ParquetFile(fl).num_row_groups)
            ]
        return units

    @functools.cached_property
    def _get_metadata_parquet_files(self) -> Sequence[Path]:
        """The metadata parquets of this image set."""
        return list(iter_metadata_parquets(self.path))
