"""ImageStream preprocessing: list only the images of archives that interleave each
image with its segmentation mask, from file names and sizes, without decoding a pixel.
"""

import shutil
import zipfile
from pathlib import Path

import blosc2
import numpy as np
import pandas as pd
import pytest

from piflib.core import RepositoryCatalog
from piflib.core.enums import Shape
from piflib.readers.common.preprocessing import (
    _imagestream_bundle_metadata,
    _pair_imagestream_files,
    _validate_pairing_by_size,
    preprocess_imagestream_meta_csv_to_bundle_defaults,
)
from piflib.readers.common.utils import (
    PREPROCESSING_OUTPUT_DIR,
    preprocessed_metadata_path,
    workunit_name_from_path,
)
from tests.core.test_masks import (
    array_object_ids,
    mask_object_ids,
    stored_rows,
)

# --------------------------------------------------------------------------------
# pairing
# --------------------------------------------------------------------------------


def test_even_ids_are_images_and_the_odd_successor_is_its_mask():
    names = [f"image_S{i}.tif" for i in range(6)]

    assert _pair_imagestream_files(names) == [
        ("image_S0.tif", "image_S1.tif"),
        ("image_S2.tif", "image_S3.tif"),
        ("image_S4.tif", "image_S5.tif"),
    ]


def test_a_trailing_image_without_a_mask_is_kept():
    pairs = _pair_imagestream_files([f"image_S{i}.tif" for i in range(5)])

    assert pairs[-1] == ("image_S4.tif", None)


def test_parity_is_derived_not_assumed():
    """An export whose ids start at 1 pairs just as well as one starting at 0."""
    pairs = _pair_imagestream_files([f"image_S{i}.tif" for i in range(1, 5)])

    assert pairs == [("image_S1.tif", "image_S2.tif"), ("image_S3.tif", "image_S4.tif")]


def test_a_hole_in_the_sequence_is_refused():
    """A missing *image* would shift every pair after it, so the mismatch in derived
    parity is rejected rather than silently mispaired."""
    names = ["image_S0.tif", "image_S1.tif", "image_S3.tif", "image_S4.tif"]

    with pytest.raises(ValueError, match="ambiguous"):
        _pair_imagestream_files(names)


def test_a_hole_before_the_first_image_is_not_caught_by_name():
    """An archive whose first image is missing reads like one starting at an odd id,
    which is why sizes are checked as well."""
    shifted = [f"image_S{i}.tif" for i in range(1, 5)]

    assert _pair_imagestream_files(shifted) == [
        ("image_S1.tif", "image_S2.tif"),
        ("image_S3.tif", "image_S4.tif"),
    ]


def test_unmatched_names_are_ignored():
    pairs = _pair_imagestream_files(["image_S0.tif", "image_S1.tif", "notes.txt"])

    assert pairs == [("image_S0.tif", "image_S1.tif")]


# --------------------------------------------------------------------------------
# sizes settle what names cannot
# --------------------------------------------------------------------------------


def test_a_mask_smaller_than_its_image_is_accepted():
    pairs = [("image_S0.tif", "image_S1.tif"), ("image_S2.tif", None)]
    sizes = {"image_S0.tif": 27596, "image_S1.tif": 15728, "image_S2.tif": 25532}

    _validate_pairing_by_size(pairs, sizes)  # does not raise


def test_an_equally_sized_mask_is_accepted():
    """An export writing uint16 masks has masks as large as their images."""
    pairs = [("image_S0.tif", "image_S1.tif")]

    _validate_pairing_by_size(pairs, {"image_S0.tif": 1000, "image_S1.tif": 1000})


def test_a_mask_larger_than_its_image_is_refused():
    pairs = [("image_S0.tif", "image_S1.tif")]
    sizes = {"image_S0.tif": 500, "image_S1.tif": 1000}

    with pytest.raises(ValueError, match="pair-masks"):
        _validate_pairing_by_size(pairs, sizes)


def write_archive(path: Path, sizes: dict[str, int]) -> Path:
    """An archive whose members have the given uncompressed sizes but hold no valid
    TIFF, which nothing under test may open."""
    with zipfile.ZipFile(path, "w") as zf:
        for name, size in sizes.items():
            zf.writestr(name, b"\0" * size)
    return path


def test_an_archive_of_images_only_is_refused(tmp_path):
    """`pair-masks` on a mask-free export: the ids are consecutive *images*, which
    pair up happily by name and would silently halve the dataset."""
    archive = write_archive(
        tmp_path / "images-only.zip",
        {f"image_S{i}.tif": size for i, size in enumerate([1000, 1200, 900, 1100])},
    )

    with pytest.raises(ValueError, match="images only"):
        _imagestream_bundle_metadata(archive)


def test_an_archive_missing_its_first_image_is_refused(tmp_path):
    """The shift the parity check cannot see: ids 1-4 with the masks on the odd ids,
    so pairing by name hands back the masks as images."""
    archive = write_archive(
        tmp_path / "shifted.zip",
        {
            "image_S1.tif": 500,
            "image_S2.tif": 1000,
            "image_S3.tif": 500,
            "image_S4.tif": 1000,
        },
    )

    with pytest.raises(ValueError, match="paired one place out"):
        _imagestream_bundle_metadata(archive)


def test_a_well_formed_archive_lists_its_images(tmp_path):
    archive = write_archive(
        tmp_path / "paired.zip",
        {
            "image_S0.tif": 1000,
            "image_S1.tif": 500,
            "image_S2.tif": 1000,
            "image_S3.tif": 500,
        },
    )

    frame = _imagestream_bundle_metadata(archive)

    assert list(frame["image-name"]) == ["image_S0.tif", "image_S2.tif"]


# --------------------------------------------------------------------------------
# what the step writes
# --------------------------------------------------------------------------------


@pytest.fixture
def imagestream_raw(repo_catalog_path, tmp_path) -> Path:
    """A private copy of the raw directory, without the `.preprocessed/` that the
    conversion tests leave in the shared one, whose files would decide what these tests
    see."""
    raw = tmp_path / "raw"
    shutil.copytree(
        Path(repo_catalog_path, "imagestream", "zipped-stream-image", "raw"),
        raw,
        ignore=shutil.ignore_patterns(PREPROCESSING_OUTPUT_DIR),
    )
    assert not (raw / PREPROCESSING_OUTPUT_DIR).exists()
    return raw


def run_preprocessing(raw: Path, **args) -> Path:
    output_dir = raw / PREPROCESSING_OUTPUT_DIR
    preprocess_imagestream_meta_csv_to_bundle_defaults(
        {"meta": raw / "meta.csv"},
        {"lookup-column": "filename", "timezone": "UTC", **args},
        output_dir,
    )
    return output_dir


def bundle_metadata_for(raw: Path, archive_name: str) -> pd.DataFrame:
    return pd.read_csv(
        preprocessed_metadata_path(
            raw / PREPROCESSING_OUTPUT_DIR,
            workunit_name_from_path(raw / archive_name),
            "",
            "metadata.csv",
        )
    )


def file_id(name: str) -> int:
    return int(name.removeprefix("image_S").removesuffix(".tif"))


def test_per_image_metadata_holds_only_names(imagestream_raw):
    """Names only: an object count or a label per mask would mean decoding every
    mask."""
    run_preprocessing(imagestream_raw, **{"pair-masks": True})

    frame = bundle_metadata_for(imagestream_raw, "test-dataset-1.zip")

    assert set(frame.columns) == {"image-name", "_image-mask-source"}


@pytest.mark.parametrize("archive_name", ["test-dataset-1.zip", "test-dataset-2.zip"])
def test_each_image_names_its_mask(imagestream_raw, archive_name):
    run_preprocessing(imagestream_raw, **{"pair-masks": True})

    frame = bundle_metadata_for(imagestream_raw, archive_name)
    with zipfile.ZipFile(imagestream_raw / archive_name) as zf:
        members = set(zf.namelist())

    with_mask = frame.dropna(subset=["_image-mask-source"])
    assert len(with_mask) > 0
    assert set(with_mask["_image-mask-source"]) <= members
    assert all(
        file_id(mask) == file_id(image) + 1
        for image, mask in zip(with_mask["image-name"], with_mask["_image-mask-source"])
    )


def test_an_image_without_a_mask_has_an_empty_mask_source(imagestream_raw):
    """test-dataset-1 ends on image_S100, which has no successor to pair with."""
    run_preprocessing(imagestream_raw, **{"pair-masks": True})

    frame = bundle_metadata_for(imagestream_raw, "test-dataset-1.zip")

    unpaired = frame[frame["image-name"] == "image_S100.tif"]
    assert len(unpaired) == 1
    assert unpaired["_image-mask-source"].isna().all()
    assert frame["_image-mask-source"].notna().sum() == len(frame) - 1


@pytest.mark.parametrize(
    ("archive_name", "n_images"),
    # test-dataset-1 holds ids 0-100: 51 images, 50 masks, and image_S100 trailing
    # without one. test-dataset-2 holds ids 100-221: 61 images and 61 masks.
    [("test-dataset-1.zip", 51), ("test-dataset-2.zip", 61)],
)
def test_masks_are_not_listed_as_images(imagestream_raw, archive_name, n_images):
    """A listed mask would be converted as a plankton image."""
    run_preprocessing(imagestream_raw, **{"pair-masks": True})

    frame = bundle_metadata_for(imagestream_raw, archive_name)
    with zipfile.ZipFile(imagestream_raw / archive_name) as zf:
        members = [n for n in zf.namelist() if not n.endswith("/")]

    listed = set(frame["image-name"])
    assert len(frame) == n_images, "an image was listed twice, or a mask was listed"
    assert len(listed) == n_images
    assert listed < set(members), (
        "every listed name is an archive member, not all of them"
    )
    assert all(file_id(name) % 2 == 0 for name in listed)
    assert not any(f"image_S{file_id(name) + 1}.tif" in listed for name in listed), (
        "a mask was listed as an image"
    )


@pytest.mark.parametrize("archive_name", ["test-dataset-1.zip", "test-dataset-2.zip"])
def test_the_real_archives_hold_masks_smaller_than_their_images(
    imagestream_raw, archive_name
):
    """A uint8 mask of a uint16 image's shape is consistently a little over half its
    size, which gives the size check its margin on real data."""
    with zipfile.ZipFile(imagestream_raw / archive_name) as zf:
        sizes = {i.filename: i.file_size for i in zf.infolist()}

    pairs = _pair_imagestream_files(list(sizes))
    ratios = [sizes[mask] / sizes[image] for image, mask in pairs if mask is not None]

    assert ratios
    assert max(ratios) < 0.6
    _validate_pairing_by_size(pairs, sizes)


def test_pair_masks_off_writes_no_per_image_metadata(imagestream_raw):
    """Pairing an export without masks would drop every other image, which only the
    size check would catch -- hence `pair-masks` is opt-in."""
    out_dir = run_preprocessing(imagestream_raw)

    assert (out_dir / "bundle_defaults_metadata.toml").is_file()
    assert not list(out_dir.glob("*/metadata.csv"))

    consecutive_images = [f"image_S{i}.tif" for i in range(6)]
    assert len(_pair_imagestream_files(consecutive_images)) == 3, (
        "pairing a mask-free export silently discards half of it"
    )


@pytest.fixture
def imagestream_catalog_root(repo_catalog_path, tmp_path) -> Path:
    """The ImageStream test repository on a private copy, so that opening the image
    set does not leave preprocessing output in the shared test data."""
    root = tmp_path / "catalog"
    root.mkdir()
    shutil.copy(Path(repo_catalog_path, "repository-catalog.toml"), root)
    shutil.copytree(
        Path(repo_catalog_path, "imagestream"),
        root / "imagestream",
        ignore=shutil.ignore_patterns(PREPROCESSING_OUTPUT_DIR),
    )
    return root


def test_the_reader_yields_a_mask_for_every_paired_image(imagestream_catalog_root):
    catalog = RepositoryCatalog(
        imagestream_catalog_root, inclusion_patterns=["imagestream"]
    )
    n_images = n_with_mask = 0
    with catalog.find("imagestream") as repository:
        for image_set in repository:
            with image_set:
                for work_unit in image_set.work_units():
                    with work_unit:
                        for bundle in work_unit:
                            with bundle:
                                masks = bundle.masks
                                assert masks is not None
                                for key in bundle.images:
                                    n_images += 1
                                    mask = masks[key]
                                    if mask is None:
                                        continue
                                    n_with_mask += 1
                                    image = bundle.images[key]
                                    assert mask.shape[1:] == image.shape[1:]
                                    assert mask.dtype == np.uint16
                                    assert mask.max() >= 1

    # 51 + 61 images, of which only the trailing image_S100 has no mask file; the
    # others may still come out maskless when nothing is segmented
    assert n_images == 112
    assert 0 < n_with_mask <= n_images - 1


def test_converted_masks_reach_storage_with_one_annotation_per_object(
    imagestream_catalog_root, tmp_path
):
    """Every mask the reader yields is stored, and its objects are what the
    annotations table records."""
    out = tmp_path / "out"
    out.mkdir()
    catalog = RepositoryCatalog(
        imagestream_catalog_root, inclusion_patterns=["imagestream"]
    )
    with catalog.find("imagestream") as repository:
        for image_set in repository:
            with image_set:
                image_set.write(image_set.path.parent, out, 0)

    n_images = n_with_mask = 0
    for row, _, mask in stored_rows(out):
        n_images += 1
        if mask is None:
            assert row["image-annotations"] is None
            continue
        n_with_mask += 1
        entries = row["image-annotations"]
        assert all(entry["shape"] == Shape.MASK.value for entry in entries)
        # the instrument's mask carries no class, so neither does any object
        assert all(entry["labels"] is None for entry in entries)
        assert mask_object_ids(entries) == array_object_ids(
            blosc2.ndarray_from_cframe(mask, True)
        )

    assert n_images == 112
    # every image but the trailing, unpaired image_S100
    assert n_with_mask == n_images - 1
