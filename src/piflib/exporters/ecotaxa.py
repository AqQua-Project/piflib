"""Export a PIF image set to EcoTaxa import archives.

The image set becomes one ZIP (or several, see `max_objects`) containing an
``ecotaxa_<image set>.tsv`` and one PNG per image, ready for EcoTaxa's "Import"
task.
"""

import io
import logging
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import PIL.Image
from pyecotaxa.archive import Archive, write_tsv
from slugify import slugify

from piflib.core import ImageBundle, ImageSet, open_image_set
from piflib.core.enums import Shape

logger = logging.getLogger(__name__)

#: EcoTaxa annotation statuses a run can assign to the exported labels. The PIF does
#: not record whether a label was made by a human, so the caller has to decide.
ANNOTATION_STATUSES = ("predicted", "validated")

#: Keeps a single upload comfortably below EcoTaxa's size limits.
DEFAULT_MAX_OBJECTS = 20_000

#: Image set metadata exported as constant columns, with the EcoTaxa table they go to.
#: Fields missing from the image set's metadata are skipped.
SET_META_PREFIXES = {
    "image-set-name": "sample",
    "image-set-uuid": "sample",
    "image-set-handle": "sample",
    "image-set-copyright": "sample",
    "image-set-sensor": "acq",
}


def _free_column_name(prefix: str, field: str) -> str:
    """The EcoTaxa column for a PIF field, e.g. ``object_pixel_size_um`` for
    ``image-pixel-size-um``.
    """
    return f"{prefix}_{field.removeprefix('image-').replace('-', '_')}"


def _whole_image_label(annotations: Any) -> str | None:
    """The first label of the first whole-image annotation, if any."""
    if not isinstance(annotations, list | tuple | np.ndarray):
        return None
    for annotation in annotations:
        if annotation.get("shape") == Shape.WHOLE_IMAGE and annotation.get("labels"):
            return str(annotation["labels"][0])
    return None


def to_ecotaxa_tsv(
    metadata: pd.DataFrame,
    set_meta: Mapping[str, Any],
    annotation_status: str = "predicted",
) -> pd.DataFrame:
    """Map PIF metadata (indexed by `image-lmdb-key`) to EcoTaxa TSV columns,
    one row per image.

    Columns mapped to dedicated EcoTaxa fields are popped from a copy of
    `metadata`; every remaining column with at least one value is exported as a
    free ``object_*`` column.
    """
    if annotation_status not in ANNOTATION_STATUSES:
        raise ValueError(
            f"annotation_status must be one of {ANNOTATION_STATUSES}, "
            f"got {annotation_status!r}"
        )
    # The hash is of the blosc2 frame in the LMDB, not of the PNG EcoTaxa receives,
    # so nobody there could check it against their image.
    metadata = metadata.drop(columns="image-hash-sha256", errors="ignore")

    set_slug = slugify(set_meta["image-set-name"])
    if "image-bin-id" in metadata.columns:
        # Not popped: also kept as the free column object_bin_id.
        sample_id = metadata["image-bin-id"].fillna(set_slug)
    else:
        sample_id = pd.Series(set_slug, index=metadata.index)

    if "image-annotations" in metadata.columns:
        annotations = metadata.pop("image-annotations")
        category = annotations.map(_whole_image_label)
        n_unlabelled = annotations.notna().sum() - category.notna().sum()
        if n_unlabelled:
            logger.debug(
                "%d images only have mask or polygon annotations, which are not exported",
                n_unlabelled,
            )
    else:
        category = pd.Series(None, index=metadata.index, dtype=object)

    datetime = metadata.pop("image-datetime")
    depth = metadata.pop("image-depth-meters")
    tsv = pd.DataFrame(
        {
            "img_file_name": [f"{key}.png" for key in metadata.index],
            "img_rank": 0,
            "object_id": metadata.pop("image-uuid"),
            "object_lat": metadata.pop("image-latitude"),
            "object_lon": metadata.pop("image-longitude"),
            "object_date": datetime.dt.strftime("%Y%m%d"),
            "object_time": datetime.dt.strftime("%H%M%S"),
            "object_depth_min": depth,
            "object_depth_max": depth,
            "object_annotation_category": category,
            "object_annotation_status": category.where(
                category.isna(), annotation_status
            ),
            # One acquisition and one process per sample: EcoTaxa nests them as
            # sample > acquisition > process and rejects an acquisition shared by
            # several samples.
            "sample_id": sample_id,
            "acq_id": sample_id,
            "process_id": sample_id,
        },
        index=metadata.index,
    )

    for field in metadata.columns:
        if metadata[field].notna().any():
            tsv[_free_column_name("object", field)] = metadata[field]

    for field, prefix in SET_META_PREFIXES.items():
        value = set_meta.get(field)
        if value is None:
            logger.debug("image set has no %s, not exported", field)
            continue
        tsv[_free_column_name(prefix, field)] = value

    return tsv


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Rescale an image to the full uint8 range (per image, min to max)."""
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float64)
    low, high = np.nanmin(image), np.nanmax(image)
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    scaled = (np.nan_to_num(image, nan=low) - low) / (high - low) * 255
    return scaled.round().astype(np.uint8)


def _png(plane: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    PIL.Image.fromarray(np.ascontiguousarray(plane)).save(buffer, format="PNG")
    return buffer.getvalue()


def encode_image(image: np.ndarray) -> list[bytes]:
    """Encode a C x H x W image as PNGs, one per EcoTaxa `img_rank`.

    One channel gives one grayscale PNG and three channels one RGB PNG. Any other
    number of channels gives one grayscale PNG per channel.
    """
    if image.ndim == 2:
        image = image[np.newaxis]
    image = _to_uint8(image)
    if image.shape[0] == 3:
        return [_png(np.moveaxis(image, 0, -1))]
    return [_png(plane) for plane in image]


def _iter_metadata(image_set: ImageSet) -> Iterator[tuple[ImageBundle, pd.DataFrame]]:
    """Yield every bundle of an image set (kept open) with its metadata."""
    for work_unit in image_set.work_units():
        with work_unit:
            for bundle in work_unit:
                with bundle:
                    yield bundle, bundle.metadata


def _write_images(
    archive: Archive,
    bundle: ImageBundle,
    tsv: pd.DataFrame,
    rescaled_dtypes: set[str],
) -> pd.DataFrame:
    """Write the images of `tsv` to `archive`, returning `tsv` with one row per
    written file.
    """
    files = []
    for key in tsv.index:
        image = bundle.images[key]
        if image.dtype != np.uint8 and image.dtype.name not in rescaled_dtypes:
            rescaled_dtypes.add(image.dtype.name)
            logger.info("rescaling %s images to uint8 for EcoTaxa", image.dtype.name)
        pngs = encode_image(image)
        for rank, png in enumerate(pngs):
            name = f"{key}.png" if len(pngs) == 1 else f"{key}_{rank}.png"
            with archive.open(name, "w", compress_hint=False) as member:
                member.write(png)
            files.append((key, rank, name))

    ranks = pd.DataFrame(files, columns=["key", "img_rank", "img_file_name"])
    return ranks.set_index("key").join(tsv.drop(columns=["img_rank", "img_file_name"]))


def _finish_archive(archive: Archive, tsvs: list[pd.DataFrame], tsv_name: str) -> None:
    with archive.open(tsv_name, "w") as tsv:
        write_tsv(pd.concat(tsvs), tsv)
    archive.close()


def _write_archives(
    image_set: ImageSet,
    out_dir: Path,
    max_objects: int,
    annotation_status: str,
) -> list[Path]:
    set_meta = image_set.settings["meta"]
    stem = slugify(image_set.path.resolve().name)
    tsv_name = f"ecotaxa_{stem}.tsv"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    archive: Archive | None = None
    tsvs: list[pd.DataFrame] = []
    n_objects = 0
    rescaled_dtypes: set[str] = set()

    for bundle, metadata in _iter_metadata(image_set):
        offset = 0
        while offset < len(metadata):
            if archive is None:
                paths.append(out_dir / f"{stem}-{len(paths) + 1}.zip")
                archive = Archive(paths[-1], "w")
                tsvs, n_objects = [], 0
            chunk = metadata.iloc[offset : offset + max_objects - n_objects]
            tsv = to_ecotaxa_tsv(chunk, set_meta, annotation_status)
            tsvs.append(_write_images(archive, bundle, tsv, rescaled_dtypes))
            n_objects += len(chunk)
            offset += len(chunk)
            if n_objects >= max_objects:
                _finish_archive(archive, tsvs, tsv_name)
                archive = None

    if archive is not None:
        _finish_archive(archive, tsvs, tsv_name)

    if not paths:
        logger.warning("%s has no images, nothing exported", image_set.path)
    if len(paths) == 1:
        paths = [paths[0].rename(out_dir / f"{stem}.zip")]

    for path in paths:
        with Archive(path) as written:
            written.validate()
    return paths


def export_ecotaxa(
    image_set: ImageSet | str | Path,
    out_dir: str | Path,
    *,
    max_objects: int = DEFAULT_MAX_OBJECTS,
    annotation_status: str = "predicted",
) -> list[Path]:
    """Write a PIF image set as EcoTaxa import archive(s) to `out_dir`.

    Args:
        image_set: An open PIF image set, or the directory of one (the output of
            ``piflib convert``).
        out_dir: Directory to write the archives into; created if missing.
        max_objects: Most images per archive. A larger image set is split into
            ``<name>-1.zip``, ``<name>-2.zip``, …
        annotation_status: EcoTaxa status given to every exported label, either
            ``"predicted"`` or ``"validated"``. The PIF does not record whether a label
            was checked by a human, so the caller has to decide.

    Returns:
        The written archives. They are named after the image set directory and
        each is checked with pyecotaxa's ``Archive.validate()``.
    """
    if max_objects < 1:
        raise ValueError(f"max_objects must be at least 1, got {max_objects}")
    if annotation_status not in ANNOTATION_STATUSES:
        raise ValueError(
            f"annotation_status must be one of {ANNOTATION_STATUSES}, "
            f"got {annotation_status!r}"
        )
    out_dir = Path(out_dir)
    if isinstance(image_set, ImageSet):
        return _write_archives(image_set, out_dir, max_objects, annotation_status)
    with open_image_set(image_set, "pif") as opened:
        return _write_archives(opened, out_dir, max_objects, annotation_status)
