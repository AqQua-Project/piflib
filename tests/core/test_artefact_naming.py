"""Identifying a work unit's artefacts by name.

A work unit writes several files sharing one stem and differing only in a token, so
`*.parquet` stopped being a way to say "the metadata". These pin the two cases that
made the obvious patterns wrong.
"""

from pathlib import Path

import pytest

from piflib.core.artifacts import (
    images_lmdb_path,
    is_metadata_parquet,
    iter_metadata_parquets,
)
from piflib.core.enums import DataSplit

SLUG = "repo-sensor-image-set"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (f"{SLUG}-meta-562954248388608.parquet", True),
        (f"{SLUG}-annotations-562954248388608.parquet", False),
        (f"{SLUG}-images-562954248388608.lmdb", False),
        (f"{SLUG}-meta-562954248388608.status.json", False),
        (f"{SLUG}-meta-0.parquet.temp", False),
        ("no-token-at-all.parquet", False),
        # the token is there but nothing after it is an offset
        (f"{SLUG}-meta-.parquet", False),
    ],
)
def test_only_the_metadata_parquet_is_recognised(name, expected):
    assert is_metadata_parquet(Path("/data") / name) is expected


def test_an_image_set_whose_name_contains_the_token():
    """`*-meta-*.parquet` is not enough: an image set called `meta-analysis` puts the
    token in the middle of every one of its files. What distinguishes the metadata
    parquet is that `-meta-` is the *last* token, followed by the key offset."""
    meta = Path("/data/repo-sensor-meta-analysis-meta-42.parquet")
    annotations = Path("/data/repo-sensor-meta-analysis-annotations-42.parquet")

    assert is_metadata_parquet(meta)
    assert not is_metadata_parquet(annotations)
    assert images_lmdb_path(meta).name == "repo-sensor-meta-analysis-images-42.lmdb"


def test_a_parent_directory_containing_the_token_is_not_touched():
    """The previous derivation was `str(path).replace("meta", "images")`, over the
    whole path, so this produced `/imagesdata/...`."""
    meta = Path("/metadata/sets/repo-sensor-set-meta-7.parquet")

    assert images_lmdb_path(meta) == Path(
        "/metadata/sets/repo-sensor-set-images-7.lmdb"
    )


def test_the_images_of_a_split_have_a_file_of_their_own():
    meta = Path("/data/repo-sensor-set-meta-7.parquet")

    assert images_lmdb_path(meta, DataSplit.VALIDATION) == Path(
        "/data/repo-sensor-set-images-7-validation.lmdb"
    )


def test_iter_metadata_parquets_sorts_and_filters(tmp_path):
    for name in [
        f"{SLUG}-meta-20.parquet",
        f"{SLUG}-meta-3.parquet",
        f"{SLUG}-annotations-3.parquet",
        f"{SLUG}-meta-3.status.json",
        "unrelated.txt",
    ]:
        (tmp_path / name).touch()
    nested = tmp_path / "deeper"
    nested.mkdir()
    (nested / f"{SLUG}-meta-1.parquet").touch()

    assert [p.name for p in iter_metadata_parquets(tmp_path, recursive=False)] == [
        f"{SLUG}-meta-20.parquet",
        f"{SLUG}-meta-3.parquet",
    ]
    assert [p.name for p in iter_metadata_parquets(tmp_path)] == [
        f"{SLUG}-meta-1.parquet",
        f"{SLUG}-meta-20.parquet",
        f"{SLUG}-meta-3.parquet",
    ]


def test_images_lmdb_path_rejects_a_non_metadata_file():
    with pytest.raises(ValueError, match="meta artefact"):
        images_lmdb_path(Path("/data/something-else.parquet"))
