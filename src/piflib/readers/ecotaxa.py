"""
Reader for projects exported from the EcoTaxa web interface.

The export is a ZIP archive ``export__TSV_<project-id>_<timestamp>.zip`` with a
fixed layout, rooted at the top of the archive::

    ecotaxa_<name>.tsv
    <name>/<image>.jpg
    ...

The web interface can split the export, e.g. by sample, acquisition or taxon, into
one TSV per value. Image paths are taken relative to the folder of their TSV, so
archives that were repacked with this layout inside a top-level folder are read as
well. The image set's data directory holds exactly one export (``export_*.zip``).

Datasets can hold millions of images, so every TSV gets split into bundles of
:py:data:`CHUNK_OBJECTS` objects that are parsed on demand, and images are read one by
one.

**One image per object.** An export with all images of each object has one row per
image, numbered by ``img_rank``. Only the image with the lowest rank is converted,
which is the image EcoTaxa shows for the object, so that every object becomes one
labelled image. The images of an object have to be on consecutive rows, which is how
EcoTaxa writes them.

The TSV columns are mapped to PIF metadata by :py:mod:`piflib.readers.common.ecotaxa`,
which also finds the pixel size and sampled volume in the free columns, by rules per
sensor family (``meta.image-set-sensor-family``). Export the project with its sample,
acquisition and process columns, as most of these rules read them; what no rule finds
has to come from ``[image-defaults]``.
"""

import csv
import functools
import io
import itertools
import logging
import posixpath
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import IO, override

import numpy as np
import pandas as pd
import PIL.Image

from piflib.core.base import ImageAccessor, ImageBundle, ImageSet, SimpleWorkUnit
from piflib.readers.common.ecotaxa import (
    InstrumentRules,
    rules_for_sensor_family,
    to_pif_metadata,
)

logger = logging.getLogger(__name__)

#: Number of objects per bundle.
CHUNK_OBJECTS = 50_000


def _is_types_row(row: list[str]) -> bool:
    """Whether a TSV row is the optional types row (``[t]`` or ``[f]`` per column)."""
    return bool(row) and all(value in ("[t]", "[f]") for value in row)


def _read_rows(tsv: IO[bytes]) -> tuple[list[str], Iterator[list[str]]]:
    """The column names of a TSV and an iterator over its data rows.

    Rows are parsed with :py:mod:`csv`, so a quoted value that contains a line break
    stays in its row. Blank lines and the optional types row are no data rows.
    """
    text = io.TextIOWrapper(tsv, encoding="utf-8-sig", newline="")
    reader = csv.reader(text, delimiter="\t")
    names = next(reader)
    rows = (row for row in reader if len(row) > 1 or (row and row[0].strip()))
    first = next(rows, None)
    if first is None:
        return names, iter([])
    if _is_types_row(first):
        return names, rows
    return names, itertools.chain([first], rows)


def _first_image_rows(
    rows: Iterator[list[str]], names: list[str]
) -> Iterator[list[str]]:
    """The row of the image with the lowest ``img_rank`` of each object, of `rows` in
    which the rows of an object follow each other. Rows of an export without
    ``object_id`` or ``img_rank`` are each an object of their own."""
    if "object_id" not in names or "img_rank" not in names:
        yield from rows
        return
    id_col, rank_col = names.index("object_id"), names.index("img_rank")

    current: tuple[str, int, list[str]] | None = None  # object_id, img_rank, row
    for row in rows:
        if len(row) != len(names):
            raise ValueError(
                f"A row has {len(row)} fields instead of {len(names)}: {row}"
            )
        object_id, rank_value = row[id_col], row[rank_col]
        try:
            rank = int(rank_value)
        except ValueError:
            raise ValueError(
                f"img_rank {rank_value!r} of object {object_id!r} is not an integer"
            ) from None
        if current is None or not object_id or object_id != current[0]:
            if current is not None:
                yield current[2]
            current = (object_id, rank, row)
        elif rank < current[1]:
            current = (object_id, rank, row)
    if current is not None:
        yield current[2]


def _read_objects(tsv: IO[bytes]) -> tuple[list[str], Iterator[list[str]]]:
    """The column names of a TSV and an iterator over the rows of its objects, one
    per object (see the module documentation)."""
    names, rows = _read_rows(tsv)
    return names, _first_image_rows(rows, names)


def _count_objects(tsv: IO[bytes], tsv_name: str) -> int:
    """The number of objects of a TSV; the rows of further images of an object are
    counted in a log message."""
    names, rows = _read_rows(tsv)
    n_rows = 0

    def counted(rows: Iterator[list[str]]) -> Iterator[list[str]]:
        nonlocal n_rows
        for row in rows:
            n_rows += 1
            yield row

    n_objects = sum(1 for _ in _first_image_rows(counted(rows), names))
    if n_rows > n_objects:
        logger.info(
            "%s: converting the first image of each object only, skipping %d others",
            tsv_name,
            n_rows - n_objects,
        )
    return n_objects


class EcoTaxaImageAccessor(ImageAccessor["EcoTaxaImageBundle"]):
    """Read single images from the export archive."""

    @override
    def _get_image(self, key: int) -> np.ndarray:
        img_file_name = str(self.bundle.raw_metadata.at[key, "img_file_name"])
        member = posixpath.join(posixpath.dirname(self.bundle.tsv_name), img_file_name)

        with self.bundle.archive.open(member) as f:
            pil_image = PIL.Image.open(f)
            # The pixels of a palette image are indices into its palette, not
            # intensities.
            if pil_image.mode == "P":
                pil_image = pil_image.convert()
            image = np.array(pil_image)

        # Grayscale images have no channel dimension.
        if image.ndim == 2:
            return image[np.newaxis, :, :]
        return image.transpose((2, 0, 1))


class EcoTaxaImageBundle(ImageBundle):
    """A range of objects (a chunk) of one TSV file in the export archive.

    The chunk starts at object ``start`` and has ``n_objects`` objects, each of which is
    one row of the TSV, or several if the export has all images of each object.
    """

    image_set: "EcoTaxaImageSet"

    def __init__(
        self,
        path: Path,
        image_set: "EcoTaxaImageSet",
        tsv_name: str,
        start: int,
        n_objects: int,
    ) -> None:
        super().__init__(path, image_set)

        self.tsv_name = tsv_name
        self.start = start
        self.n_objects = n_objects

    @functools.cached_property
    def archive(self) -> zipfile.ZipFile:
        return zipfile.ZipFile(self.path)

    @functools.cached_property
    @override
    def raw_metadata(self) -> pd.DataFrame:
        with self.archive.open(self.tsv_name) as f:
            names, rows = _read_objects(f)
            chunk = list(
                itertools.islice(rows, self.start, self.start + self.n_objects)
            )
        if len(chunk) != self.n_objects:
            raise ValueError(
                f"Expected {self.n_objects} objects from object {self.start} of "
                f"{self.tsv_name} in {self.path}, got {len(chunk)}"
            )
        return pd.DataFrame(chunk, columns=names).replace("", None)

    @property
    def object_table(self) -> pd.DataFrame:
        """The object table that the rules read (see
        :py:mod:`piflib.readers.common.ecotaxa`): the rows of the TSV as they are,
        one per object."""
        return self.raw_metadata

    @override
    def __len__(self) -> int:
        return self.n_objects

    @property
    @override
    def _metadata(self) -> pd.DataFrame:
        return to_pif_metadata(
            self.object_table,
            self.image_set.instrument_rules,
            source=f"{self.path}: {self.tsv_name}, objects {self.start} to "
            f"{self.start + self.n_objects - 1}",
        )

    @functools.cached_property
    @override
    def images(self) -> EcoTaxaImageAccessor:
        return EcoTaxaImageAccessor(self)

    @override
    def close(self) -> None:
        if "archive" in self.__dict__:
            self.archive.close()

        super().close()


class EcoTaxaImageSet(ImageSet):
    """An EcoTaxa project exported via the UI."""

    @functools.cached_property
    def export_path(self) -> Path:
        exports = sorted(self.data_path.glob("export_*.zip"))
        if len(exports) != 1:
            found = ", ".join(p.name for p in exports) or "none"
            raise ValueError(
                f"Expected exactly one EcoTaxa export (export_*.zip) in "
                f"{self.data_path}, found {found}"
            )
        return exports[0]

    @functools.cached_property
    def instrument_rules(self) -> InstrumentRules:
        """Where this project keeps the metadata EcoTaxa has no fixed field for,
        chosen by ``meta.image-set-sensor-family``."""
        return rules_for_sensor_family(
            self.settings["meta"].get("image-set-sensor-family")
        )

    @functools.cached_property
    def _bundles(self) -> list[EcoTaxaImageBundle]:
        bundles = []
        with zipfile.ZipFile(self.export_path) as archive:
            tsv_names = sorted(
                name
                for name in archive.namelist()
                # Archives zipped on macOS carry resource-fork copies of every file.
                if name.endswith(".tsv") and not name.startswith("__MACOSX/")
            )
            for tsv_name in tsv_names:
                with archive.open(tsv_name) as f:
                    n_objects = _count_objects(f, tsv_name)
                bundles.extend(
                    EcoTaxaImageBundle(
                        self.export_path,
                        self,
                        tsv_name,
                        start,
                        min(CHUNK_OBJECTS, n_objects - start),
                    )
                    for start in range(0, n_objects, CHUNK_OBJECTS)
                )

        if not bundles:
            raise ValueError(f"No TSV files with data found in {self.export_path}")
        return bundles

    @override
    def work_units(self) -> list[SimpleWorkUnit]:
        return [SimpleWorkUnit([bundle]) for bundle in self._bundles]
