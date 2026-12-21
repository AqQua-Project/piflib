"""File names of the artifacts written for a work unit, and how to find them."""

from collections.abc import (
    Iterator,
)
from pathlib import Path

from piflib.core.enums import DataSplit

#: The tokens distinguishing a work unit's artefacts, which all share the stem
#: ``<repository>-<sensor>-<image set>-<token>-<lmdb key offset>``. The layout is
#: documented under :doc:`/plankton_imaging_format`.
META_TOKEN = "-meta-"
IMAGES_TOKEN = "-images-"
ANNOTATIONS_TOKEN = "-annotations-"


def _split_stem(path: Path, token: str) -> tuple[str, str]:
    """Split a work unit artefact's stem around `token`, from the right.

    From the right, and on the *file name* only: an image set may itself be named
    something like ``meta-analysis``, and its files then contain the token twice --
    while a parent directory containing it is none of our business.
    """
    prefix, found, suffix = path.name.rpartition(token)
    if not found:
        raise ValueError(f"{path.name!r} is not a {token.strip('-')} artefact")
    return prefix, suffix


def is_metadata_parquet(path: Path) -> bool:
    """Whether `path` is a work unit's metadata parquet.

    Needed because a work unit writes more than one ``.parquet``, so globbing the
    extension alone no longer means "the metadata". Matching ``*-meta-*`` is not
    enough either: an image set named ``meta-analysis`` produces
    ``...-meta-analysis-annotations-0.parquet``, which contains the token but is not
    a metadata file. The distinguishing property is that ``-meta-`` is the *last*
    token, i.e. what follows it is the lmdb key offset.
    """
    if path.suffix != ".parquet":
        return False
    try:
        _, offset = _split_stem(path.with_suffix(""), META_TOKEN)
    except ValueError:
        return False
    return offset.isdigit()


def iter_metadata_parquets(path: Path, *, recursive: bool = True) -> Iterator[Path]:
    """Yield a directory's metadata parquets, in sorted order."""
    yield from sorted(
        p
        for p in (path.rglob if recursive else path.glob)("*.parquet")  # pyright: ignore[reportCallIssue]
        if is_metadata_parquet(p)
    )


def images_lmdb_path(metadata_parquet: Path, split: DataSplit | None = None) -> Path:
    """The lmdb file holding those images of `metadata_parquet`'s work unit whose
    `image-source-dataset-split` is `split`, or that have none if `split` is `None`.

    A work unit writes one such file per split but removes those left empty, so
    callers check whether it exists.
    """
    prefix, offset = _split_stem(metadata_parquet.with_suffix(""), META_TOKEN)
    split_suffix = f"-{split}" if split else ""
    return metadata_parquet.with_name(
        f"{prefix}{IMAGES_TOKEN}{offset}{split_suffix}.lmdb"
    )


def annotations_parquet_path(metadata_parquet: Path) -> Path:
    """The annotations table of `metadata_parquet`'s work unit.

    The file is absent whenever the work unit stored no annotations, so callers
    check :py:meth:`pathlib.Path.is_file` rather than assuming it exists.
    """
    prefix, offset = _split_stem(metadata_parquet.with_suffix(""), META_TOKEN)
    return metadata_parquet.with_name(f"{prefix}{ANNOTATIONS_TOKEN}{offset}.parquet")
