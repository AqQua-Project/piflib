"""End-to-end checks that a read annotation reaches the annotations table.

The reader tests assert what `ImageBundle.metadata` holds; these convert the fixture
image sets and read back the sibling ``-annotations-`` parquet, which is what a
downstream consumer sees.
"""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from piflib.core.artifacts import annotations_parquet_path, iter_metadata_parquets
from piflib.core.enums import Shape
from piflib.readers.cpics import CPICSImageSet
from piflib.readers.generic import GenericImageSet
from piflib.readers.pif import PifImageBundle, PifImageSet


def _written_labels(out: Path) -> dict[str, list[str | None]]:
    """Every written annotation, as ``{image-name: [label, ...]}``, joined back onto
    the metadata parquet on ``image-lmdb-key``: the row groups of the two files need
    not line up.
    """
    labels: dict[str, list[str | None]] = {}
    for meta_path in iter_metadata_parquets(out):
        annotations_path = annotations_parquet_path(meta_path)
        if not annotations_path.is_file():
            continue
        names = (
            pq.read_table(meta_path, columns=["image-lmdb-key", "image-name"])
            .to_pandas()
            .set_index("image-lmdb-key")["image-name"]
        )
        for row in pq.read_table(annotations_path).to_pylist():
            labels.setdefault(names[row["image-lmdb-key"]], []).append(row["label"])
    return labels


def _convert(image_set, out: Path) -> dict[str, list[str | None]]:
    out.mkdir(parents=True, exist_ok=True)
    with image_set:
        image_set.write(image_set.path.parent, out, 0)
    return _written_labels(out)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # LabelChecker's LabelTrue, joined on a shared "Id"; the second particle
        # has no validated label and so no row at all
        ("flowcam_labelchecker", {"BacAstfor_3192686"}),
        # the same, joined across "Particle ID" and "Id"
        ("flowcam_mosaic_crops", {"Cyanobacteria_filament"}),
        # one shared annotation csv, split per bundle during preprocessing
        ("flowcam_sample_table_annotations", {"TestLabel1"}),
    ],
)
def test_generic_annotations_reach_the_table(
    repo_catalog_path, dummy_repository, tmp_path, name, expected
):
    image_set = GenericImageSet.from_path(
        Path(repo_catalog_path, "generic", name), dummy_repository
    )

    written = _convert(image_set, tmp_path / name)

    assert {label for labels in written.values() for label in labels} == expected
    # one row per labelled image, and none for the unlabelled ones
    assert all(labels == [next(iter(expected))] for labels in written.values())
    assert len(written) == 1


def test_cpics_annotations_reach_the_table(
    repo_catalog_path, dummy_repository, tmp_path
):
    image_set = CPICSImageSet.from_path(
        Path(repo_catalog_path, "cpics", "cpics_image_set"),
        dummy_repository,
    )

    written = _convert(image_set, tmp_path / "cpics")

    # the duplicate key in class_labels.csv resolves to its first occurrence
    assert written == {
        "20240101_120000.001.1.jpg": ["copepods"],
        "20240101_120001.002.1.jpg": ["copepods"],
        "20240101_130000.001.1.png": ["polychaetes"],
    }


def test_a_read_annotation_round_trips_back_through_the_reader(
    repo_catalog_path, dummy_repository, tmp_path
):
    """An annotation read from a LabelChecker export comes back from the table
    nested, not as the bare label it was read as."""
    image_set = GenericImageSet.from_path(
        Path(repo_catalog_path, "generic", "flowcam_labelchecker"), dummy_repository
    )
    out = tmp_path / "roundtrip"
    _convert(image_set, out)

    meta = next(iter_metadata_parquets(out))
    converted = PifImageSet.from_path(meta.parent)
    bundle = PifImageBundle(meta, converted, 0)

    annotations = bundle.raw_metadata["image-annotations"].dropna()
    assert annotations.tolist() == [
        [{"shape": Shape.WHOLE_IMAGE.value, "labels": ["BacAstfor_3192686"]}]
    ]
