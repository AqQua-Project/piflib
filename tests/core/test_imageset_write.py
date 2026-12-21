import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4
from unittest.mock import patch

import blosc2
import lmdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from natsort import natsorted

from piflib.core import (
    ANNOTATION_COLS,
    CONVERSION_COLS,
    METADATA_SCHEMA,
    OPTIONAL_COLS,
    REQUIRED_COLS,
    ImageBundle,
    ImageSet,
    Repository,
    RepositoryCatalog,
    SimpleWorkUnit,
    Settings,
    WorkUnit,
    open_image_set,
)
from piflib.core.annotations import ANNOTATION_SCHEMA, nest_annotations
from piflib.core.base import processed_settings_path, raw_settings_path
from piflib.core.artifacts import (
    annotations_parquet_path,
    images_lmdb_path,
    iter_metadata_parquets,
)
from piflib.core.enums import DataSplit, Shape
from piflib.core.manifest import Manifest, checksum_file, validate_manifest
from piflib.core.settings_schema import validate_image_set_metadata
from piflib.core.status import Status
from piflib.readers.ifcb import IFCBImageSet
from piflib.readers.null import NullImageSet
from piflib.readers.pif import PifImageSet
from tests.conftest import create_dummy_images


def test_write_sequential_dry_run(dummy_image_set: ImageSet, tmp_path: Path):
    """Test the write method with dry_run=True."""
    src_root = tmp_path
    dst_root = tmp_path / "output"

    # This should not create any files
    dummy_image_set.write(
        src_root=src_root,
        dst_root=dst_root,
        lmdb_key_initial=0,
        dry_run=True,
    )

    # Check that no output directory was created
    assert not dst_root.exists()


def test_write_parallel_dry_run(
    zipped_ifcb_image_set: ImageSet,
    ifcb_repo_path: Path,
    tmp_path: Path,
):
    """Test the write method with n_workers > 1 and dry_run=True."""

    src_root = ifcb_repo_path
    dst_root = tmp_path / "output"

    # This should not create any files
    zipped_ifcb_image_set.write(
        src_root,
        dst_root,
        lmdb_key_initial=0,
        dry_run=True,
        n_workers=2,
    )

    # Check that no output directory was created
    assert not dst_root.exists()


def test_write_parallel_success_reports(
    zipped_ifcb_image_set: ImageSet,
    ifcb_repo_path: Path,
    zipped_image_set_path: Path,
    tmp_path: Path,
):
    """Test that the parallel path also writes a summary report and log file to
    reports/, capturing log output emitted from dask worker processes."""
    src_root = ifcb_repo_path
    dst_root = tmp_path / "output"

    report = zipped_ifcb_image_set.write(
        src_root,
        dst_root,
        lmdb_key_initial=0,
        n_workers=2,
    )
    assert report.is_success

    output_path = dst_root / zipped_image_set_path.relative_to(src_root)

    with open(next(output_path.glob("reports/*.jsonl"))) as f:
        reports = [json.loads(line) for line in f]
        assert len(reports) > 0

    summary = json.loads(next(output_path.glob("reports/*-summary.json")).read_text())
    assert summary["status"] == "success"
    assert summary["num_samples_converted"] == sum(
        r["num_samples_converted"] for r in reports
    )

    # confirm that cross-process WorkUnit logs are captured into the same
    # per-image-set log file.
    log_content = next(output_path.glob("reports/*.log")).read_text()
    assert "wrote 0. WorkUnit" in log_content


def test_write_success(
    ifcb_repo_catalog: RepositoryCatalog,
    repo_catalog_path: Path,
    zipped_ifcb_image_set: IFCBImageSet,
    zipped_image_set_path: Path,
    plain_ifcb_image_set: IFCBImageSet,
    plain_image_set_path: Path,
    ifcb_repo_path: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Test successful write."""
    src_root = repo_catalog_path
    dst_root = tmp_path

    # INFO-level records must actually reach handlers (incl. the per-image-set
    # FileHandler under test), not just pytest's own log capture.
    caplog.set_level(logging.INFO)

    ifcb_repo_catalog.write(dst_root, dry_run=False)

    # Verify output files were created
    zipped_output_path = dst_root / zipped_image_set_path.relative_to(src_root)
    assert zipped_output_path.exists()

    # Verify completed status
    with open(next(zipped_output_path.glob("reports/*.jsonl"))) as f:
        reports = [json.loads(line) for line in f]
        assert len(reports) > 0
        assert all(r["status"] == "success" for r in reports)
    settings = Settings(
        processed_settings_path(zipped_output_path, ImageSet.SETTINGS_FILE_STEM)
    )
    assert settings["conversion"]["completed"]

    # Verify image-set-level summary report was written to disk
    summary = json.loads(
        next(zipped_output_path.glob("reports/*-summary.json")).read_text()
    )
    assert summary["status"] == "success"
    assert summary["num_samples_converted"] == sum(
        r["num_samples_converted"] for r in reports
    )

    # Verify the run's log output was also captured to a file in reports/
    log_content = next(zipped_output_path.glob("reports/*.log")).read_text()
    assert "Writing ImageSet" in log_content

    # Check for parquet files (metadata)
    parquet_files = list(iter_metadata_parquets(zipped_output_path, recursive=False))
    assert len(parquet_files) > 0

    # Check for LMDB files (images)
    lmdb_files = list(zipped_output_path.glob("*.lmdb"))
    assert len(lmdb_files) > 0

    # Verify lmdb keys of output files
    ifcb_zipped_image_set_lmdb_files = natsorted(
        list(zipped_output_path.glob("*.lmdb"))
    )
    assert len(ifcb_zipped_image_set_lmdb_files) > 1
    ifcb_zipped_key_offsets = [
        int(str(fl.stem).split("-")[-1]) for fl in ifcb_zipped_image_set_lmdb_files
    ]
    ifcb_plain_image_set_lmdb_files = natsorted(
        list((dst_root / plain_image_set_path.relative_to(src_root)).glob("*.lmdb"))
    )
    assert len(ifcb_plain_image_set_lmdb_files) > 1
    ifcb_plain_key_offsets = [
        int(str(fl.stem).split("-")[-1]) for fl in ifcb_plain_image_set_lmdb_files
    ]
    # key range per image set is split by number of workunits
    assert all(
        k1 + plain_ifcb_image_set.LMDB_KEY_STEP_SIZE // len(ifcb_plain_key_offsets)
        == k2
        for k1, k2 in zip(ifcb_plain_key_offsets, ifcb_plain_key_offsets[1:])
    )

    # key range per image set is split by number of workunits
    repository_id: int = ifcb_repo_catalog.settings["repository-ids"][  # pyright: ignore[reportAny]
        zipped_ifcb_image_set.repository.settings["meta"]["repository-uuid"]
    ]

    zipped_image_set_id: int = zipped_ifcb_image_set.repository.settings[
        "image-set-ids"
    ][zipped_ifcb_image_set.settings["meta"]["image-set-uuid"]]
    plain_image_set_id: int = plain_ifcb_image_set.repository.settings["image-set-ids"][
        plain_ifcb_image_set.settings["meta"]["image-set-uuid"]
    ]

    zipped_lmdb_key_initial = (
        repository_id * zipped_ifcb_image_set.repository.LMDB_KEY_STEP_SIZE
        + zipped_image_set_id * zipped_ifcb_image_set.LMDB_KEY_STEP_SIZE
    )
    plain_lmdb_key_initial = (
        repository_id * plain_ifcb_image_set.repository.LMDB_KEY_STEP_SIZE
        + plain_image_set_id * plain_ifcb_image_set.LMDB_KEY_STEP_SIZE
    )
    assert ifcb_zipped_key_offsets[0] == zipped_lmdb_key_initial
    assert all(
        k1 + zipped_ifcb_image_set.LMDB_KEY_STEP_SIZE // len(ifcb_zipped_key_offsets)
        == k2
        for k1, k2 in zip(ifcb_zipped_key_offsets, ifcb_zipped_key_offsets[1:])
    )
    assert ifcb_plain_key_offsets[0] == plain_lmdb_key_initial
    # keys between image sets increase by ImageSet.LMDB_KEY_STEP_SIZE
    # (multipliy by the difference in image set ids to get offset)
    assert ifcb_zipped_key_offsets[0] == ifcb_plain_key_offsets[
        0
    ] + ImageSet.LMDB_KEY_STEP_SIZE * (zipped_image_set_id - plain_image_set_id)

    other_repository_id: int = ifcb_repo_catalog.settings["repository-ids"][
        "4f6a747882685d6dae038b202721e082"  # "Example_IFCB2"
    ]

    # keys between repos increase by Repository.LMDB_KEY_STEP_SIZE
    # (multipliy by the repo id to get offset)
    other_ifcb_repo_path = Path(repo_catalog_path, "ifcb_copy")
    other_ifcb_plain_image_set_path = (
        other_ifcb_repo_path / plain_image_set_path.relative_to(ifcb_repo_path)
    )
    output_path = dst_root / other_ifcb_plain_image_set_path.relative_to(src_root)
    other_ifcb_plain_image_set_lmdb_files = natsorted(list(output_path.glob("*.lmdb")))
    other_ifcb_plain_key_offsets = [
        int(str(fl.stem).split("-")[-1]) for fl in other_ifcb_plain_image_set_lmdb_files
    ]
    assert other_ifcb_plain_key_offsets[0] == ifcb_plain_key_offsets[
        0
    ] + Repository.LMDB_KEY_STEP_SIZE * (other_repository_id - repository_id)

    with lmdb.open(str(lmdb_files[0]), readonly=True) as env:
        with env.begin() as txn:
            # Check that the database is not empty
            cursor = txn.cursor()
            assert cursor.first() is not None

            # Count entries
            count = sum(1 for _ in cursor)
            assert count > 0

    df = pd.read_parquet(parquet_files[0])

    # Check that it contains the expected columns
    expected_columns = [
        "image-uuid",
        "image-name",
        "image-datetime",
        "image-region",
        "image-latitude",
        "image-longitude",
        "image-depth-meters",
        "image-pixel-size-um",
        "image-lmdb-key",
        "image-height",
        "image-width",
    ]
    for col in expected_columns:
        assert col in df.columns

    # Check that we have data
    assert len(df) > 0


def test_skip_write_if_completed_flag(
    plain_ifcb_image_set: IFCBImageSet,
    ifcb_repo_path: Path,
    plain_image_set_path: Path,
    tmp_path: Path,
):
    """Test that image set is skipped if its conversion has already been completed.
    Check is done via `completed = True` flag
    """
    src_root: Path = ifcb_repo_path
    dst_root: Path = tmp_path

    dst_path = dst_root / plain_image_set_path.relative_to(src_root)
    dst_path.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        processed_settings_path(dst_path, ImageSet.SETTINGS_FILE_STEM),
        data={
            "conversion": {"status": Status.SUCCESS},
            "meta": {"image-set-name": "test name", "image-set-num-items": 1},
        },
    )
    settings.save()

    report = plain_ifcb_image_set.write(src_root, dst_root, 0)
    assert report.status == Status.SKIPPED


def test_key_ranges_out_of_range_work_unit_write_sequential_ifcb(
    zipped_ifcb_image_set: IFCBImageSet,
    ifcb_repo_path: Path,
    tmp_path: Path,
):
    """Test key ranges while writing whole repo catalog with sequential write method."""
    src_root = ifcb_repo_path
    dst_root = tmp_path

    with patch.object(ImageSet, "LMDB_KEY_STEP_SIZE", 4):
        ImageSet.LMDB_KEY_STEP_SIZE = 4
        zipped_ifcb_image_set.write(
            src_root, dst_root, lmdb_key_initial=0, dry_run=False
        )
        with open(next(dst_root.glob("**/*.jsonl"))) as f:
            assert any(
                [
                    "lmdb_key out of valid range while writing"
                    in (json.loads(line)["error"] or {}).get("message", "")
                    for line in f
                ]
            )


def test_key_ranges_out_of_range_image_set_write_sequential_ifcb(
    ifcb_repo: Repository,
    ifcb_repo_path: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Test key ranges while writing whole repo catalog with sequential write method."""
    src_root = ifcb_repo_path
    dst_root = tmp_path

    with patch.object(Repository, "MAX_IMAGE_SET_ID", 0):
        with caplog.at_level(logging.WARNING):
            ifcb_repo.write(src_root, dst_root, repository_id=0, dry_run=False)
        assert "Skipping image set" in caplog.text
        assert "out of valid range" in caplog.text


def test_key_ranges_out_of_range_repo_write_sequential_ifcb(
    repo_catalog_path: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Test key ranges while writing whole repo catalog with sequential write method."""
    repo_catalog = RepositoryCatalog(
        repo_catalog_path, inclusion_patterns=["ifcb_copy"]
    )
    dst_root = tmp_path

    with patch.object(RepositoryCatalog, "MAX_REPO_ID", 0):
        with caplog.at_level(logging.WARNING):
            repo_catalog.write(dst_root, dry_run=False)
        assert "Skipping repository" in caplog.text
        assert "out of valid range" in caplog.text


def test_a_negative_repository_id_is_skipped(
    dummy_repository_catalog: RepositoryCatalog,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Like a too large one, rather than stopping the conversion of the catalog."""
    repository_ids = dummy_repository_catalog.settings["repository-ids"]
    repository_ids.update(dict.fromkeys(repository_ids, -1))

    with caplog.at_level(logging.WARNING):
        dummy_repository_catalog.write(tmp_path / "out")

    assert "Skipping repository dummy-repository, assigned ID -1" in caplog.text


def test_a_negative_image_set_id_is_skipped(
    dummy_repository: Repository,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    image_set_ids = dummy_repository.settings["image-set-ids"]
    image_set_ids.update(dict.fromkeys(image_set_ids, -1))

    with caplog.at_level(logging.WARNING):
        dummy_repository.write(
            dummy_repository.path.parent, tmp_path / "out", repository_id=0
        )

    assert "Skipping image set dummy-image-set, assigned ID -1" in caplog.text


def test_empty_range_work_unit_write_sequential(
    caplog: pytest.LogCaptureFixture,
    dummy_image_set,
):
    """Test early exit if no work units."""
    dummy_image_set.settings["generic"]["format"] = "filesystem"
    dummy_image_set.settings["generic"]["workunits"] = {"glob": "xyz"}

    catalog_path = dummy_image_set.repository.path.parent
    with caplog.at_level(logging.INFO):
        dummy_image_set.write(
            catalog_path,
            catalog_path / "output",
            lmdb_key_initial=0,
        )
    assert "does not contain any work units, returning early" in caplog.text

    dst_path = catalog_path / "output" / dummy_image_set.path.relative_to(catalog_path)
    summary_files = list((dst_path / "reports").glob("*-summary.json"))
    assert len(summary_files) == 1
    summary = json.loads(summary_files[0].read_text())
    assert summary["status"] == Status.EMPTY


def test_slug_filename_generation(dummy_image_set: ImageSet):
    """Test that slug filename is generated correctly."""
    slug = dummy_image_set._get_slug_filename

    # Should contain repository name, instrument, and image set name
    assert "dummy-repository" in slug
    assert "dummy-sensor" in slug
    assert "dummy-image-set" in slug
    assert slug.count("-") >= 2  # At least 2 hyphens for the three components


def test_bundle_context_manager(dummy_image_bundle: ImageBundle):
    """Test that bundles work as context managers."""

    with dummy_image_bundle as b:
        assert b is dummy_image_bundle
        # Access metadata
        metadata = b.metadata
        assert len(metadata) == 2


def test_work_unit_iteration(dummy_image_set: ImageSet):
    """Test that work units can be iterated over."""
    work_units = dummy_image_set.work_units()

    for work_unit in work_units:
        bundles = list(work_unit)
        assert len(bundles) == 1
        bundle = bundles[0]

        # Test bundle properties
        assert len(bundle.metadata) == 2


def test_convert_and_read_ifcb_vs_pif(
    ifcb_repo: Repository,
    ifcb_repo_path: Path,
    plain_ifcb_image_set: IFCBImageSet,
    plain_image_set_path: Path,
    tmp_path: Path,
):
    """Test that data converted from IFCB format can be read back with PifImageSet
    and matches the original data read with IFCBImageSet.
    """
    src_root = ifcb_repo_path
    dst_root = tmp_path

    # Convert the plain IFCB image set
    ifcb_repo.write(src_root, dst_root, repository_id=0, dry_run=False)

    # Read original data with IFCBImageSet
    original_metadata_list = []
    original_images_dict = {}

    with plain_ifcb_image_set:
        for work_unit in plain_ifcb_image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        metadata = bundle.metadata
                        original_metadata_list.append(metadata)
                        # Store images by image-name for comparison
                        for idx, row in metadata.iterrows():
                            assert isinstance(idx, int)
                            image_name = row["image-name"]
                            original_images_dict[image_name] = bundle.images[idx]

    # Read converted data with PifImageSet
    # PifImageSet expects data in raw/ subdirectory, so move the files there
    converted_path = dst_root / plain_image_set_path.relative_to(src_root)
    data_path = converted_path / "raw"
    data_path.mkdir(exist_ok=True)

    # Move parquet and lmdb files to raw/ subdirectory
    for parquet_file in iter_metadata_parquets(converted_path, recursive=False):
        shutil.move(str(parquet_file), str(data_path / parquet_file.name))
    for lmdb_dir in converted_path.glob("*.lmdb"):
        shutil.move(str(lmdb_dir), str(data_path / lmdb_dir.name))

    pif_image_set = PifImageSet.from_path(converted_path)

    converted_metadata_list = []
    converted_images_dict = {}

    with pif_image_set:
        for work_unit in pif_image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        metadata = bundle.metadata
                        assert (
                            "image-height" in metadata.columns
                            and "image-width" in metadata.columns
                        )
                        converted_metadata_list.append(metadata)
                        # Store images by image-name for comparison
                        for idx, row in metadata.iterrows():
                            image_name = row["image-name"]
                            lmdb_key = row["image-lmdb-key"]
                            converted_images_dict[image_name] = bundle.images[lmdb_key]

    # Combine all metadata DataFrames
    original_metadata = pd.concat(original_metadata_list, ignore_index=True)
    converted_metadata = pd.concat(converted_metadata_list, ignore_index=True)

    # Sort both by image-name for consistent comparison
    original_metadata = original_metadata.sort_values("image-name").reset_index(
        drop=True
    )
    converted_metadata = converted_metadata.sort_values("image-name").reset_index(
        drop=True
    )

    # Get the common image names (some bundles may be skipped during conversion)
    converted_image_names = set(converted_metadata["image-name"])

    # Verify at least some images were converted
    assert len(converted_metadata) > 0, "No images were converted"

    # Filter original to only include images that were converted
    original_metadata_filtered = original_metadata[
        original_metadata["image-name"].isin(converted_image_names)
    ].reset_index(drop=True)

    # Verify equal data frames, aside from cols added during write
    converted_metadata = converted_metadata.drop(columns=list(CONVERSION_COLS))

    # Every image set is written with the same fixed schema
    # (`METADATA_SCHEMA`), so the converted metadata also carries the
    # optional columns this reader does not produce. They have to be empty.
    unwritten = converted_metadata.columns.difference(
        original_metadata_filtered.columns
    )
    assert converted_metadata[unwritten].isna().all().all(), (
        f"columns the reader does not supply must be null, got values in "
        f"{unwritten[converted_metadata[unwritten].notna().any()].tolist()}"
    )

    # The converted metadata comes back in the canonical types of
    # `METADATA_SCHEMA`, which is the point of fixing the schema: a field
    # documented as a number is `double` in every PIF dataset, even where a
    # reader happened to produce `int64` for it, and a field documented as text is
    # pandas' string dtype rather than whatever the reader happened to use.
    # So cast the source to the canonical types before comparing values.
    canonical: dict[str, Any] = {
        field.name: pd.StringDtype()
        if pa.types.is_string(field.type)
        else field.type.to_pandas_dtype()
        for field in METADATA_SCHEMA
        if pa.types.is_string(field.type)
        or pa.types.is_floating(field.type)
        or pa.types.is_timestamp(field.type)
    }
    original_metadata_filtered = original_metadata_filtered.astype(
        {
            column: dtype
            for column, dtype in canonical.items()
            if column in original_metadata_filtered.columns
        }
    )

    pd.testing.assert_frame_equal(
        original_metadata_filtered.reset_index(drop=True),
        converted_metadata.drop(columns=unwritten).reset_index(drop=True),
        check_like=True,
    )

    # Verify images match (only for converted images)
    for image_name in converted_images_dict:
        assert image_name in original_images_dict, (
            f"Image {image_name} not found in original"
        )
        original_img = original_images_dict[image_name]
        converted_img = converted_images_dict[image_name]
        np.testing.assert_array_equal(
            original_img,
            converted_img,
            err_msg=f"Image mismatch for {image_name}",
        )


def test_write_complete_metadata_no_partly_missing_flag(
    tmp_path: Path, dummy_image_set: ImageSet
):
    """Writing a bundle with complete metadata produces no partly-missing flag."""
    src_root = dummy_image_set.path.parent
    dst_root = tmp_path / "out"
    report = dummy_image_set.write(src_root, dst_root, 0)
    assert report.flags == []
    assert report.missing_metadata_columns == []
    dst_path = dst_root / dummy_image_set.path.name
    settings = Settings(processed_settings_path(dst_path, ImageSet.SETTINGS_FILE_STEM))
    assert settings["conversion"]["partly-missing-columns"] == []


def test_write_leaves_the_reader_section_out_of_the_output(
    tmp_path: Path, dummy_image_set: ImageSet
):
    """The output is read as PIF, so it must not carry the raw data's reader section."""
    assert "generic" in dummy_image_set.settings
    dst_root = tmp_path / "out"
    dummy_image_set.write(dummy_image_set.path.parent, dst_root, 0)

    settings = Settings(
        processed_settings_path(
            dst_root / dummy_image_set.path.name, ImageSet.SETTINGS_FILE_STEM
        )
    )
    assert "generic" not in settings
    assert "generic" in dummy_image_set.settings
    validate_image_set_metadata(settings.data, raise_exception=True)


def test_write_leaves_the_redacted_fields_out_of_the_output(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    """The output lacks the redacted columns; its settings must not name them either,
    neither in the image set nor in the repository defaults it came from."""
    repository = next(iter(dummy_repository_catalog))
    repository.settings["image-set-defaults"] = {
        "image-set-redacted-fields": ["image-annotations"]
    }
    repository.settings.save()
    repository = next(iter(RepositoryCatalog(dummy_repository_catalog.path)))
    image_set = next(iter(repository))
    assert image_set.settings["meta"]["image-set-redacted-fields"] == [
        "image-annotations"
    ]

    dst_root = tmp_path / "out"
    repository.write(dummy_repository_catalog.path, dst_root, repository_id=0)

    dst_repository = dst_root / repository.path.name
    repository_settings = Settings(
        processed_settings_path(dst_repository, Repository.SETTINGS_FILE_STEM)
    )
    image_set_settings = Settings(
        processed_settings_path(
            dst_repository / image_set.path.name, ImageSet.SETTINGS_FILE_STEM
        )
    )
    assert "image-set-redacted-fields" not in repository_settings["image-set-defaults"]
    assert "image-set-redacted-fields" not in image_set_settings["meta"]
    assert "image-set-redacted-fields" in repository.settings["image-set-defaults"]


@pytest.mark.parametrize("split", [None, pd.NA, np.nan, "no-split"])
def test_an_image_without_a_valid_split_goes_to_the_default_lmdb(split: Any):
    """Converted data reads a missing `image-source-dataset-split` back as `pd.NA`,
    which is neither a split nor `None`."""
    default, train = object(), object()
    txns: Any = {None: default, DataSplit.TRAIN: train}
    select = WorkUnit._select_lmdb_by_split

    assert select(txns, pd.Series({"image-source-dataset-split": split})) is default
    assert select(txns, pd.Series({"image-name": "a.png"})) is default
    assert select(txns, pd.Series({"image-source-dataset-split": "train"})) is train


def test_write_leaves_the_image_defaults_out_of_the_output(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    """Conversion fills them into the metadata parquets, which the processed data
    is read from."""
    repository = next(iter(dummy_repository_catalog))
    repository.settings["image-defaults"] = {"image-pixel-size-um": 2.0}
    repository.settings.save()
    repository = next(iter(RepositoryCatalog(dummy_repository_catalog.path)))
    image_set = next(iter(repository))
    assert "image-defaults" in image_set.settings

    dst_root = tmp_path / "out"
    repository.write(dummy_repository_catalog.path, dst_root, repository_id=0)

    dst_repository = dst_root / repository.path.name
    repository_settings = Settings(
        processed_settings_path(dst_repository, Repository.SETTINGS_FILE_STEM)
    )
    image_set_settings = Settings(
        processed_settings_path(
            dst_repository / image_set.path.name, ImageSet.SETTINGS_FILE_STEM
        )
    )
    assert "image-defaults" not in repository_settings
    assert "image-defaults" not in image_set_settings
    assert "image-defaults" in repository.settings


def test_a_field_set_by_a_nan_default_converts_again_without_image_defaults(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_image_set_settings: dict[str, Any],
    dummy_bundle_metadata: pd.DataFrame,
    tmp_path: Path,
):
    """A field that no image has is declared by a NaN default in the raw settings;
    the converted metadata keeps its all-NaN column as float, so the processed data
    converts again without the default."""
    nan_defaults = {"image-latitude": float("nan"), "image-longitude": float("nan")}
    image_set, _ = make_dummy_image_set_and_bundle(
        image_set_settings={**dummy_image_set_settings, "image-defaults": nan_defaults},
        bundle_metadata=dummy_bundle_metadata.drop(columns=list(nan_defaults)),
    )
    first = tmp_path / "first"
    assert image_set.write_to(first).status == Status.SUCCESS

    with open_image_set(first, "pif") as processed:
        assert "image-defaults" not in processed.settings
        report = processed.write_to(tmp_path / "second")

    assert report.status == Status.SUCCESS
    (parquet,) = iter_metadata_parquets(tmp_path / "second")
    metadata = pd.read_parquet(parquet, columns=list(nan_defaults))
    assert len(metadata) == len(dummy_bundle_metadata)
    assert metadata.isna().all().all()
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in metadata.dtypes)


def test_converted_data_without_splits_converts_again_with_the_pif_reader(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    tmp_path: Path,
):
    """The PIF metadata has an `image-source-dataset-split` column even where the
    source had none, holding `pd.NA` for every image."""
    image_set, _ = make_dummy_image_set_and_bundle()
    first_report = image_set.write_to(tmp_path / "first")

    with open_image_set(tmp_path / "first", "pif") as processed:
        bundle = next(iter(next(iter(processed.work_units()))))
        with bundle:
            assert bundle.metadata["image-source-dataset-split"].isna().all()
        report = processed.write_to(tmp_path / "second")

    assert report.status == Status.SUCCESS
    assert report.num_samples_converted == first_report.num_samples_converted


def test_a_converted_catalog_is_read_from_its_json_settings(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    dst_root = tmp_path / "out"
    dummy_repository_catalog.write(dst_root)

    catalog = RepositoryCatalog(dst_root)
    (repository,) = catalog
    (image_set,) = repository
    assert catalog.processed
    assert repository.processed
    assert isinstance(image_set, PifImageSet)
    assert image_set.settings.path.suffix == ".json"
    assert not list(dst_root.rglob("*.toml"))


def _turn_settings_into_toml(root: Path) -> None:
    """Replace every JSON settings file under ``root`` by a TOML one."""
    settings_stems = (
        ImageSet.SETTINGS_FILE_STEM,
        Repository.SETTINGS_FILE_STEM,
        RepositoryCatalog.SETTINGS_FILE_STEM,
    )
    for stem in settings_stems:
        for json_path in list(root.rglob(f"{stem}.json")):
            Settings(json_path).save(raw_settings_path(json_path.parent, stem))
            json_path.unlink()


def test_processed_data_is_not_read_from_toml_settings(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    """Processed settings are JSON only: TOML settings in the output are neither read
    nor taken as a completed conversion."""
    dst_root = tmp_path / "out"
    dummy_repository_catalog.write(dst_root)
    _turn_settings_into_toml(dst_root)
    (image_set_path,) = dst_root.rglob(f"{ImageSet.SETTINGS_FILE_STEM}.toml")
    image_set_path = image_set_path.parent

    with pytest.raises(FileNotFoundError):
        open_image_set(image_set_path, "pif")
    assert not RepositoryCatalog(dst_root).processed
    assert ImageSet.check_conversion_completed(image_set_path) == (False, 0)


def test_a_raw_repository_of_type_pif_reads_its_image_sets_from_toml(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    """In a repository, its settings format decides the image sets' settings file,
    not the reader."""
    dst_root = tmp_path / "out"
    dummy_repository_catalog.write(dst_root)
    _turn_settings_into_toml(dst_root)

    (repository,) = RepositoryCatalog(dst_root)
    (image_set,) = repository
    assert not repository.processed
    assert isinstance(image_set, PifImageSet)
    assert image_set.settings.path.suffix == ".toml"


def test_a_processed_repository_of_another_type_reads_image_sets_from_json(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    dst_root = tmp_path / "out"
    dummy_repository_catalog.write(dst_root)
    (repository_path,) = dst_root.rglob(f"{Repository.SETTINGS_FILE_STEM}.json")
    repository_settings = Settings(repository_path)
    repository_settings["meta"]["repository-type"] = "null"
    repository_settings.save()

    (repository,) = RepositoryCatalog(dst_root)
    (image_set,) = repository
    assert isinstance(image_set, NullImageSet)
    assert image_set.settings.path.suffix == ".json"


def test_an_image_set_created_in_a_processed_repository_has_json_settings(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    dst_root = tmp_path / "out"
    dummy_repository_catalog.write(dst_root)
    (repository,) = RepositoryCatalog(dst_root)

    image_set = NullImageSet.create_at(repository.path / "new", repository, {})

    assert image_set.settings.path.suffix == ".json"
    assert image_set.path in [member.path for member in repository]


def test_a_nan_in_the_settings_fails_the_conversion_before_any_image_is_written(
    dummy_image_set: ImageSet, tmp_path: Path
):
    """The processed settings are saved at the very end of a conversion, as JSON,
    which has no NaN; a rerun would skip to the same point and fail again."""
    channel = dummy_image_set.settings["meta"]["image-set-channel"][0]
    channel["illumination"] = {"wavelength-nm": float("nan")}
    dst_path = tmp_path / "out"

    with pytest.raises(
        ValueError,
        match=r"image set dummy-image-set.*"
        r"meta\.image-set-channel\[0\]\.illumination\.wavelength-nm is nan",
    ):
        dummy_image_set.write_to(dst_path)

    assert not dst_path.exists()


def test_a_nan_in_the_repository_settings_fails_before_any_image_set_is_converted(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    repository = next(iter(dummy_repository_catalog))
    channel = {
        "name": "grayscale",
        "kind": "brightfield",
        "illumination": {"power-w": float("inf")},
    }
    repository.settings["image-set-defaults"] = {"image-set-channel": [channel]}
    dst_root = tmp_path / "out"

    with pytest.raises(
        ValueError,
        match=r"image-set-defaults\.image-set-channel\[0\]\.illumination\.power-w is inf",
    ):
        repository.write(dummy_repository_catalog.path, dst_root, repository_id=0)

    assert not dst_root.exists()


def test_a_catalog_is_not_written_into_itself(
    dummy_repository_catalog: RepositoryCatalog,
):
    """Its processed settings would land next to the raw ones it is read with."""
    catalog_path = dummy_repository_catalog.path

    with pytest.raises(ValueError, match="holds repository-catalog.toml"):
        dummy_repository_catalog.write(catalog_path)

    assert not processed_settings_path(
        catalog_path, RepositoryCatalog.SETTINGS_FILE_STEM
    ).exists()
    assert RepositoryCatalog(catalog_path).processed is False


def test_a_repository_is_not_written_into_itself(
    dummy_repository_catalog: RepositoryCatalog,
):
    repository = next(iter(dummy_repository_catalog))
    # Without image sets to write, nothing else stops the write before the
    # repository settings are saved.
    repository.settings["image-set-ids"] = {}

    with pytest.raises(ValueError, match="holds repository.toml"):
        repository.write(
            dummy_repository_catalog.path, dummy_repository_catalog.path, 0
        )

    assert not processed_settings_path(
        repository.path, Repository.SETTINGS_FILE_STEM
    ).exists()


def test_an_image_set_is_not_written_over_toml_settings(
    dummy_image_set: ImageSet, tmp_path: Path
):
    """A destination with raw TOML settings is refused before anything is written."""
    dst_path = tmp_path / "out"
    dst_path.mkdir()
    shutil.copy(dummy_image_set.settings.path, dst_path)

    with pytest.raises(ValueError, match="holds image-set.toml"):
        dummy_image_set.write_to(dst_path)

    assert not processed_settings_path(dst_path, ImageSet.SETTINGS_FILE_STEM).exists()


def test_write_partly_missing_metadata_sets_flag(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_bundle_metadata,
    tmp_path: Path,
):
    """Writing a bundle where one row has NaN latitude produces the partly-missing flag."""
    dummy_bundle_metadata.loc[0, "image-latitude"] = float("nan")
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata
    )

    src_root = image_set.path.parent
    dst_root = tmp_path / "out"
    report = image_set.write(src_root, dst_root, 0)

    # Image-set level report
    assert "partly-missing" in report.flags
    assert "image-latitude" in report.missing_metadata_columns

    dst_path = dst_root / image_set.path.name

    # conversion section
    settings = Settings(processed_settings_path(dst_path, ImageSet.SETTINGS_FILE_STEM))
    assert "image-latitude" in settings["conversion"]["partly-missing-columns"]


def _make_incomplete_image_set(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
) -> ImageSet:
    """Build an ImageSet whose single workunit drops one image (→ INCOMPLETE)."""
    img = create_dummy_images(1, 1)
    image_set, _ = make_dummy_image_set_and_bundle(images=img)
    return image_set


def test_incomplete_workunit_writes_sidecar_with_final_files(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    tmp_path: Path,
):
    """An INCOMPLETE WorkUnit produces final-named parquet/lmdb AND a status
    sidecar recording the INCOMPLETE status."""
    image_set = _make_incomplete_image_set(make_dummy_image_set_and_bundle)
    dst_root = tmp_path / "out"
    image_set.write(image_set.path.parent, dst_root, 0)

    dst_path = dst_root / image_set.path.name

    assert list(iter_metadata_parquets(dst_path, recursive=False))
    assert list(dst_path.glob("*.lmdb"))
    assert not list(dst_path.glob("*.parquet.temp"))
    assert not list(dst_path.glob("*.lmdb.temp"))

    sidecars = list(dst_path.glob("*.status.json"))
    assert len(sidecars) == 1
    assert not list(dst_path.glob("*.status.json.tmp"))

    payload = json.loads(sidecars[0].read_text())
    assert payload["status"] == Status.INCOMPLETE
    assert payload["num_samples_converted"] == 1


def test_restart_returns_true_prior_status_from_sidecar(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    tmp_path: Path,
):
    """A second write() after an INCOMPLETE run returns the stored INCOMPLETE
    status — not a blanket SKIPPED — so ImageSet aggregation sees real state."""
    image_set = _make_incomplete_image_set(make_dummy_image_set_and_bundle)
    src_root = image_set.path.parent
    dst_root = tmp_path / "out"

    first_report = image_set.write(src_root, dst_root, 0)
    assert first_report.status == Status.INCOMPLETE

    # second call — workunit should be re-entered and the sidecar consulted
    second_report = image_set.write(src_root, dst_root, 0)
    assert second_report.status == Status.INCOMPLETE
    assert second_report.num_samples_converted == 1


def test_final_files_without_sidecar_trigger_rerun(
    dummy_image_set: ImageSet,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """If final parquet/lmdb exist but no sidecar (legacy or crash mid-commit),
    the WorkUnit is re-run rather than silently skipped."""
    src_root = dummy_image_set.path.parent
    dst_root = tmp_path / "out"
    dummy_image_set.write(src_root, dst_root, 0)

    dst_path = dst_root / dummy_image_set.path.name
    # Simulate legacy / crash-mid-commit state: remove the sidecar AND clear
    # the ImageSet-level success marker so re-entry reaches the WorkUnit check.
    sidecar = next(dst_path.glob("*.status.json"))
    sidecar.unlink()
    settings = Settings(processed_settings_path(dst_path, ImageSet.SETTINGS_FILE_STEM))
    del settings["conversion"]
    settings.save()

    with caplog.at_level(logging.WARNING):
        report = dummy_image_set.write(src_root, dst_root, 0)
    assert "has final files but no status sidecar" in caplog.text

    # rerun produced a fresh sidecar with SUCCESS
    assert report.status == Status.SUCCESS
    assert next(dst_path.glob("*.status.json")).is_file()


def test_retry_statuses_reruns_incomplete_workunit(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    tmp_path: Path,
):
    """retry_statuses={INCOMPLETE} causes an already-committed INCOMPLETE WorkUnit
    to be re-run rather than skipped."""
    image_set = _make_incomplete_image_set(make_dummy_image_set_and_bundle)
    src_root = image_set.path.parent
    dst_root = tmp_path / "out"

    first_report = image_set.write(src_root, dst_root, 0)
    assert first_report.status == Status.INCOMPLETE

    dst_path = dst_root / image_set.path.name
    sidecar_before = next(dst_path.glob("*.status.json"))
    mtime_before = sidecar_before.stat().st_mtime

    # Re-run without retry — INCOMPLETE workunit should be skipped (sidecar unchanged)
    image_set.write(src_root, dst_root, 0)
    assert sidecar_before.stat().st_mtime == mtime_before

    # Re-run with retry_statuses={INCOMPLETE} — workunit should be re-run
    image_set.write(src_root, dst_root, 0, retry_statuses={Status.INCOMPLETE})
    second_sidecar = next(dst_path.glob("*.status.json"))
    assert second_sidecar.stat().st_mtime != mtime_before
    payload = json.loads(second_sidecar.read_text())
    assert payload["status"] == Status.INCOMPLETE  # still incomplete (same source data)


def test_success_andretry_statuses_does_not_rerun_success_workunit(
    dummy_image_set: ImageSet,
    tmp_path: Path,
):
    """Happy path: a fully successful WorkUnit writes a SUCCESS sidecar.
    and retry_statuses={INCOMPLETE} does not touch a SUCCESS workunit.
    """
    src_root = dummy_image_set.path.parent
    dst_root = tmp_path / "out"
    dummy_image_set.write(src_root, dst_root, 0)

    dst_path = dst_root / dummy_image_set.path.name
    sidecar = next(dst_path.glob("*.status.json"))
    mtime_before = sidecar.stat().st_mtime
    payload = json.loads(sidecar.read_text())
    assert payload["status"] == Status.SUCCESS
    assert payload["num_samples_converted"] == 2

    # Retry incomplete should not touch the SUCCESS sidecar
    dummy_image_set.write(src_root, dst_root, 0, retry_statuses={Status.INCOMPLETE})
    assert sidecar.stat().st_mtime == mtime_before


def test_early_break_writes_failed_sidecar_no_final_files(
    dummy_work_unit: SimpleWorkUnit,
    tmp_path: Path,
):
    """When a WorkUnit breaks early (lmdb key exhausted), a FAILED sidecar is
    written but .temp files are not promoted to final paths."""
    # lmdb_key_limit < lmdb_key_initial forces an immediate ExhaustedLMDBKeyRange break
    report = dummy_work_unit.write(
        dst_path=tmp_path,
        slug_filename="test-slug",
        lmdb_key_initial=10,
        lmdb_key_limit=5,
    )

    assert report.status == Status.FAILED

    sidecars = list(tmp_path.glob("*.status.json"))
    assert len(sidecars) == 1
    assert json.loads(sidecars[0].read_text())["status"] == Status.FAILED

    # .temp files left in place; no final parquet or lmdb
    assert not list(iter_metadata_parquets(tmp_path, recursive=False))
    assert not list(tmp_path.glob("*.lmdb"))
    assert list(tmp_path.glob("*.lmdb.temp"))


def test_a_work_unit_does_not_write_the_first_key_of_the_next_one(
    dummy_work_unit: SimpleWorkUnit,
    tmp_path: Path,
):
    report = dummy_work_unit.write(
        dst_path=tmp_path,
        slug_filename="test-slug",
        lmdb_key_initial=5,
        lmdb_key_limit=5,
    )

    assert report.status == Status.FAILED
    assert report.num_samples_converted == 0


def test_failed_workunit_always_rerun_on_restart(
    dummy_work_unit: SimpleWorkUnit,
    tmp_path: Path,
):
    """A FAILED WorkUnit is always re-run on restart — failure is assumed
    transient — regardless of retry_statuses."""
    first_report = dummy_work_unit.write(
        dst_path=tmp_path,
        slug_filename="test-slug",
        lmdb_key_initial=10,
        lmdb_key_limit=5,
    )
    assert first_report.status == Status.FAILED

    # Second call with a higher lmdb_key_limit — would succeed if re-run
    second_report = dummy_work_unit.write(
        dst_path=tmp_path,
        slug_filename="test-slug",
        lmdb_key_initial=10,
        lmdb_key_limit=100,
    )
    assert second_report.status == Status.SUCCESS


def test_dataset_splits_are_stored_in_separate_lmdb(
    tmp_path: Path,
    dummy_bundle_metadata: pd.DataFrame,
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
):
    dummy_bundle_metadata["image-source-dataset-split"] = ["train", "validation"]
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata
    )
    image_set.write(image_set.path.parent.parent, tmp_path, 0)
    lmdbs = list(tmp_path.glob("**/*.lmdb"))
    assert len(lmdbs) == 2  # one LMDB per split
    assert all(("train" in p.name) != ("validation" in p.name) for p in lmdbs)


def _stored_images_per_split(
    converted: Path,
) -> dict[DataSplit | None, dict[int, bytes]]:
    """The pixels of every image of a single work unit's conversion, by lmdb key, in
    the split whose lmdb file holds it. Pixels rather than the stored cframes,
    because a cframe also carries the image's metadata."""
    (parquet,) = iter_metadata_parquets(converted)
    stored = {}
    for split in (None, *DataSplit):
        path = images_lmdb_path(parquet, split)
        if not path.exists():
            continue
        with lmdb.open(str(path), readonly=True, max_dbs=2) as env:
            with env.begin(
                db=env.open_db(key=b"image_data", integerkey=True, create=False)
            ) as txn:
                stored[split] = {
                    int(np.frombuffer(key, dtype=np.uint64)[0]): np.asarray(
                        blosc2.ndarray_from_cframe(value, True)
                    ).tobytes()
                    for key, value in txn.cursor()
                }
    return stored


@pytest.mark.parametrize(
    "splits",
    [["train", "validation", None], ["train", "validation", "test"]],
    ids=["some-without-split", "all-with-split"],
)
def test_images_of_every_split_are_read_and_converted_again_with_the_pif_reader(
    tmp_path: Path,
    dummy_bundle_metadata: pd.DataFrame,
    dummy_image_set_settings: dict[str, Any],
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    splits: list[str | None],
):
    """The second case has no lmdb file for images without a split at all, as the
    writer removes the files it left empty."""
    third_image = dummy_bundle_metadata.iloc[[0]].assign(**{"image-name": "image3.png"})
    metadata = pd.concat([dummy_bundle_metadata, third_image], ignore_index=True)
    metadata["image-source-dataset-split"] = splits
    n_channels = len(dummy_image_set_settings["meta"]["image-set-channel"])
    images = create_dummy_images(len(metadata), n_channels)
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=metadata, images=images
    )
    image_set.write_to(tmp_path / "first")

    with open_image_set(tmp_path / "first", "pif") as processed:
        (bundle,) = processed.work_units()[0]
        with bundle:
            read = {
                name: bundle.images[int(key)]
                for key, name in bundle.metadata["image-name"].items()
            }
        report = processed.write_to(tmp_path / "second")

    originals = dict(zip(metadata["image-name"], images))
    assert read.keys() == originals.keys()
    for name, image in read.items():
        np.testing.assert_array_equal(image, originals[name])
    assert report.status == Status.SUCCESS
    first = _stored_images_per_split(tmp_path / "first")
    assert set(first) == {None if s is None else DataSplit(s) for s in splits}
    assert _stored_images_per_split(tmp_path / "second") == first


def test_workunit_write_records_checksums_in_sidecar(
    dummy_work_unit: SimpleWorkUnit,
    tmp_path: Path,
):
    """A successful WorkUnit.write records parquet/lmdb checksums in its
    status sidecar, matching the final files on disk."""
    dummy_work_unit.write(
        dst_path=tmp_path,
        slug_filename="test-slug",
        lmdb_key_initial=0,
        lmdb_key_limit=100,
    )

    sidecar = json.loads(next(tmp_path.glob("*.status.json")).read_text())
    parquet_path = next(tmp_path.glob("*meta*.parquet"))
    lmdb_data_path = next(tmp_path.glob("*.lmdb")) / "data.mdb"

    assert sidecar["parquet_checksum"]["path"] == parquet_path.name
    assert sidecar["parquet_checksum"]["size"] == parquet_path.stat().st_size
    assert (
        sidecar["lmdb_checksums"]["null"]["path"]
        == f"{lmdb_data_path.parent.name}/data.mdb"
    )
    assert sidecar["lmdb_checksums"]["null"]["size"] == lmdb_data_path.stat().st_size

    _, _, expected_checksum = checksum_file(parquet_path)
    assert sidecar["parquet_checksum"]["checksum"] == expected_checksum


def test_failed_workunit_has_no_checksums_in_sidecar(
    dummy_work_unit: SimpleWorkUnit,
    tmp_path: Path,
):
    """A FAILED WorkUnit with no final files records no checksums."""
    dummy_work_unit.write(
        dst_path=tmp_path,
        slug_filename="test-slug",
        lmdb_key_initial=10,
        lmdb_key_limit=5,
    )

    sidecar = json.loads(next(tmp_path.glob("*.status.json")).read_text())
    assert sidecar["parquet_checksum"] is None
    assert all(c is None for c in sidecar["lmdb_checksums"].values())


def test_image_set_write_produces_manifest_json(
    dummy_image_set: ImageSet,
    tmp_path: Path,
):
    """ImageSet.write aggregates per-WorkUnit checksums into a manifest.json
    that validate_manifest confirms matches the files on disk."""
    src_root = dummy_image_set.path.parent
    dst_root = tmp_path / "out"
    dummy_image_set.write(src_root, dst_root, 0)

    dst_path = dst_root / dummy_image_set.path.name
    manifest = Manifest.load(dst_path / "manifest.json")

    assert manifest.image_set_uuid == dummy_image_set.settings["meta"]["image-set-uuid"]
    assert {e.path for e in manifest.entries} == {
        p.relative_to(dst_path).as_posix()
        for p in [
            # Only the metadata parquet. TEMPORARY: the annotations table written
            # beside it is not carried in the manifest, so a plain `*.parquet`
            # here picks up whichever of the two the directory happens to yield
            # first and the test passes or fails by filesystem order. Widen this
            # back once the manifest covers annotations.
            next(dst_path.glob("*-meta-*.parquet")),
            next(dst_path.glob("*.lmdb")) / "data.mdb",
        ]
    }
    assert validate_manifest(dst_path, manifest) == []


def test_image_set_metadata_updated_if_source_data_splits_detected(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_bundle_metadata: pd.DataFrame,
):
    dummy_bundle_metadata["image-source-dataset-split"] = "train"
    img_set, _ = make_dummy_image_set_and_bundle(bundle_metadata=dummy_bundle_metadata)

    dest = img_set.path.parent / "out"
    img_set.write(img_set.path, dest, 0)

    dest_settings = Settings(processed_settings_path(dest, ImageSet.SETTINGS_FILE_STEM))
    assert dest_settings["meta"]["image-set-with-source-dataset-split"]


@pytest.mark.parametrize(
    ("column", "expect_warning"),
    [
        ("image-crop-x", False),
        ("image-width", False),
        ("bogus-column", True),
    ],
)
def test_dropped_columns_distinguish_reader_internal_from_unexpected(
    dummy_bundle_metadata: pd.DataFrame,
    dummy_image_set_settings: dict[str, Any],
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    caplog: pytest.LogCaptureFixture,
    column: str,
    expect_warning: bool,
):
    """All three are dropped, but only one of them is a mistake.

    A reader can carry `_INTERNAL_COLS` through `_metadata` on purpose -- its
    accessors read them off it -- and a `CONVERSION_COLS` one is dropped only to be
    recomputed from the images at write time, which `CPICSImageBundle` also
    reads from its own source metadata. Both stay at DEBUG. Any other unknown
    column is a typo or a stale field mapping, and is the one thing this log exists
    to surface.
    """
    ## setup: make columns survive generic reader's `select` filter
    dummy_image_set_settings["generic"]["bundle"]["meta"].setdefault("fields", {})[
        "select"
    ] = [
        column,
        *REQUIRED_COLS,
        *OPTIONAL_COLS,
    ]
    _, bundle = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata.assign(**{column: "x"})
    )

    with caplog.at_level(logging.DEBUG):
        metadata = bundle.metadata

    assert column not in metadata.columns
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert bool([r for r in warnings if column in r.getMessage()]) is expect_warning


def test_assign_metadata_with_defaults_does_not_mutate_its_input(
    dummy_bundle_metadata: pd.DataFrame,
):
    """Readers may cache `_metadata`, so the caller's frame has to survive intact."""
    metadata = dummy_bundle_metadata.drop(columns=["image-annotations"])
    before = metadata.copy()

    out = ImageBundle.assign_metadata_with_defaults(
        metadata,
        {
            "image-annotations": "default-label",  # adds a column
            "image-pixel-size-um": 2.0,  # fills an existing one
            "image-datetime": "2023-01-01T00:00:00+00:00",  # re-parsed in place before
            "image-realtime-fps": 4.0,  # adds a plain column
        },
    )

    pd.testing.assert_frame_equal(metadata, before)
    assert "image-annotations" not in metadata.columns
    assert out["image-annotations"].iloc[0] == [
        {"shape": Shape.WHOLE_IMAGE.value, "labels": ["default-label"]}
    ]


@pytest.mark.parametrize(
    ("default", "expected"),
    [
        ("one-label", ["one-label"]),
        (["one-label", "another"], ["one-label", "another"]),
    ],
    ids=["scalar", "array"],
)
def test_a_default_annotation_takes_a_label_or_an_array_of_them(
    dummy_bundle_metadata: pd.DataFrame, default: Any, expected: list[str]
):
    """Both spellings are what :ref:`image-set-image-defaults` documents, and both
    mean one ``whole_image`` annotation: a default applies to every image in the set,
    so a shape tied to one image cannot be expressed this way.
    """
    out = ImageBundle.assign_metadata_with_defaults(
        dummy_bundle_metadata.drop(columns=["image-annotations"]),
        {"image-annotations": default},
    )

    assert out["image-annotations"].iloc[0] == [
        {"shape": Shape.WHOLE_IMAGE.value, "labels": expected}
    ]


@pytest.mark.parametrize(
    "default",
    [
        [{"shape": Shape.MASK.value, "labels": ["a"], "plane": 0}],
        [],
        3,
        ["a", 3],
    ],
    ids=["canonical-form", "empty", "not-text", "mixed"],
)
def test_a_default_annotation_that_is_not_labels_is_named_as_such(
    dummy_bundle_metadata: pd.DataFrame, default: Any
):
    """Anything else is rejected here rather than silently stored as a label, which
    is what taking the `repr` of it would amount to.
    """
    with pytest.raises(ValueError, match="takes a label or a non-empty array"):
        ImageBundle.assign_metadata_with_defaults(
            dummy_bundle_metadata.drop(columns=["image-annotations"]),
            {"image-annotations": default},
        )


def test_metadata_does_not_mutate_the_readers_frame(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_bundle_metadata: pd.DataFrame,
):
    """Same invariant as above, for the steps `metadata` applies itself."""
    before = dummy_bundle_metadata.copy()
    _, bundle = make_dummy_image_set_and_bundle(bundle_metadata=dummy_bundle_metadata)

    converted = bundle.metadata

    pd.testing.assert_frame_equal(dummy_bundle_metadata, before)
    # the added columns still have to be there, just not in the caller's frame
    assert {"image-uuid", "image-region", "image-solartime"} <= set(converted.columns)


def test_missing_required_columns_are_named_rather_than_raising_keyerror(
    dummy_bundle_metadata: pd.DataFrame,
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
):
    """A reader that supplies no coordinates at all
    has to reach the check that lists every missing field at once."""
    _, bundle = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata.drop(
            columns=["image-latitude", "image-longitude"]
        ),
    )

    with pytest.raises(ValueError, match="Missing image metadata") as excinfo:
        bundle.metadata  # noqa: B018

    assert "image-latitude" in str(excinfo.value)
    assert "image-longitude" in str(excinfo.value)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(pd.Series([1.0, None], dtype=object), id="none-in-object"),
        pytest.param(pd.Series([1.0, pd.NA], dtype=pd.Float64Dtype()), id="pd-na"),
        # rejected on the dtype although these hold no `None` at all: the point is
        # that they *could*, and `float()` raises for either spelling
        pytest.param(pd.Series([1.0, 2.0], dtype=object), id="object-without-none"),
        pytest.param(
            pd.Series([1.0, 2.0], dtype=pd.Float64Dtype()), id="nullable-without-na"
        ),
        pytest.param(pd.Series([1, 2], dtype=pd.Int64Dtype()), id="nullable-int"),
    ],
)
def test_a_numeric_column_has_to_use_a_numpy_dtype(values: pd.Series):
    """`float()` raises for `None` and for `pd.NA` alike, so neither may reach the
    blosc2 metalayer build, which can name neither the column nor the reader.

    Enforced on the dtype rather than on the values, so the two are unrepresentable
    rather than merely absent -- a `float64` column stores `nan` for an assigned
    `None`. That rejects an `object` or nullable column holding perfectly good
    numbers, which is the intended trade: the reader casts once, and nothing
    downstream has to ask what a null in there might be spelled as.
    """
    metadata = pd.DataFrame({"image-depth-meters": values})

    with pytest.raises(ValueError, match="image-depth-meters"):
        ImageBundle._validate_numeric_dtypes(metadata)


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "int64"])
def test_a_numpy_numeric_column_passes_with_or_without_nan(dtype: str):
    """`np.nan` is the documented missing value and stays allowed; an integer column
    simply has no way to hold one."""
    values = [1.0, np.nan] if dtype.startswith("float") else [1, 2]
    ImageBundle._validate_numeric_dtypes(
        pd.DataFrame({"image-depth-meters": pd.Series(values, dtype=dtype)})
    )


def test_metadata_schema_covers_exactly_the_declared_columns():
    """The schema is the union of what readers may emit and what conversion adds.

    A column added to one side only is the failure this guards: an extra schema
    field is written all-null forever, a missing one is dropped by
    `_restrict_and_validate_metadata` or silently ignored by `_metadata_table`.

    `image-annotations` is the one declared exception, stated positively so that
    `_metadata_table`'s silent ignore cannot swallow a *new* mistake: a reader may
    supply it, but it is stored in the sibling annotations table rather than as a
    column of this schema.
    """
    assert (
        set(METADATA_SCHEMA.names) | ANNOTATION_COLS
        == REQUIRED_COLS | OPTIONAL_COLS | CONVERSION_COLS
    )
    assert ANNOTATION_COLS.isdisjoint(METADATA_SCHEMA.names)


def test_annotations_round_trip_through_the_fixed_schema(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_bundle_metadata: pd.DataFrame,
    dummy_repository_catalog: RepositoryCatalog,
    tmp_path: Path,
):
    """Annotations reach storage in two shapes, and both have to be right.

    Covers the four cases a bundle carries -- one label, explicitly unannotated
    (`[]`), absent, and several labels on one annotation -- on the flat annotations
    table *and* on the blosc2 metalayer.
    """

    metadata = pd.concat([dummy_bundle_metadata] * 2, ignore_index=True)
    metadata["image-annotations"] = pd.Series(
        [
            [{"labels": ["a"], "shape": Shape.WHOLE_IMAGE.value}],
            [],
            np.nan,
            [{"labels": ["b", "c"], "shape": Shape.WHOLE_IMAGE.value}],
        ],
        dtype=object,
    )
    image_set, _ = make_dummy_image_set_and_bundle(bundle_metadata=metadata)

    report = image_set.write(dummy_repository_catalog.path, tmp_path, 0, dry_run=False)
    assert report.status == Status.SUCCESS

    meta_parquet = next(iter_metadata_parquets(tmp_path))
    written = pq.read_table(meta_parquet)
    assert "image-annotations" not in written.schema.names, (
        "annotations belong in the sibling table, not in the metadata parquet"
    )

    table = pq.read_table(annotations_parquet_path(meta_parquet))
    assert table.schema.equals(ANNOTATION_SCHEMA)
    keys = written.column("image-lmdb-key").to_pylist()
    assert nest_annotations(table) == {
        # rows 1 and 2 -- the empty array and the absent value -- contribute no rows
        # at all, which is how "no annotations" is spelled here
        keys[0]: [{"shape": Shape.WHOLE_IMAGE.value, "labels": ["a"]}],
        keys[3]: [{"shape": Shape.WHOLE_IMAGE.value, "labels": ["b", "c"]}],
    }

    stored = []
    env = lmdb.open(
        str(next(tmp_path.rglob("*.lmdb"))), readonly=True, max_dbs=2, lock=False
    )
    try:
        with env.begin(db=env.open_db(key=b"image_data", integerkey=True)) as txn:
            for _, value in txn.cursor():
                array = blosc2.ndarray_from_cframe(bytes(value))
                stored.append(array.schunk.meta["image-annotations"])
                del array
    finally:
        env.close()
    assert stored[0] == [{"labels": ["a"], "shape": Shape.WHOLE_IMAGE.value}]
    assert stored[1] is None
    assert stored[2] is None
    # several labels of one annotation stay one annotation here as well, which the
    # table can only say through a shared `annotation-index`
    assert stored[3] == [{"labels": ["b", "c"], "shape": Shape.WHOLE_IMAGE.value}]


def test_empty_annotations_fall_back_to_the_image_set_default(
    dummy_bundle_metadata: pd.DataFrame,
    dummy_image_set_settings: dict[str, Any],
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
):
    """An empty array means "no annotation", so it has to take the default."""
    dummy_image_set_settings.setdefault("image-defaults", {})["image-annotations"] = (
        "default-label"
    )
    metadata = dummy_bundle_metadata.assign(
        **{"image-annotations": pd.Series([[], np.nan], dtype=object)}
    )
    _, bundle = make_dummy_image_set_and_bundle(
        bundle_metadata=metadata, image_set_settings=dummy_image_set_settings
    )

    default = [{"shape": Shape.WHOLE_IMAGE.value, "labels": ["default-label"]}]
    assert bundle.metadata["image-annotations"].tolist() == [default, default]


@pytest.mark.parametrize(
    ("values", "match", "parse_dates"),
    [
        pytest.param(
            ["2023-01-01 10:00:00", "2023-01-02 10:00:00"],
            "datetime dtype",
            False,
            id="text",
        ),
        pytest.param([np.nan, np.nan], "datetime dtype", False, id="all-empty"),
        pytest.param(
            pd.to_datetime(["2023-01-01 10:00:00", "2023-01-02 10:00:00"]),
            "in UTC",
            True,
            id="tz-naive",
        ),
    ],
)
def test_datetime_columns_are_checked_like_image_datetime(
    dummy_bundle_metadata: pd.DataFrame,
    dummy_image_set_settings: dict[str, Any],
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    values: Any,
    match: str,
    parse_dates: bool,
):
    """Every column stored as a timestamp needs to have the right dtype and timezone.

    Only ``image-datetime`` is parsed by the reader itself, so any other timestamp
    column arrives as the text it was written as unless the reader is told to parse
    it. That is the difference between the two checks here: without
    ``convert_dates`` even a well-formed timestamp reaches the check as `object`
    and fails on the dtype, which is what the `text` and `all-empty` cases rely on;
    with it the column keeps the tz-awareness it was written with, which is the only
    way to put a tz-naive datetime column in front of the timezone check.
    """
    if parse_dates:
        dummy_image_set_settings["generic"]["bundle"]["meta"]["reader"] = {
            "json": {"convert_dates": ["image-bin-datetime-start"]}
        }
    _, bundle = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata.assign(
            **{"image-bin-datetime-start": values}
        ),
        image_set_settings=dummy_image_set_settings,
    )

    with pytest.raises(ValueError, match=f"image-bin-datetime-start.*{match}"):
        bundle.metadata  # noqa: B018


def test_schema_mismatch_names_the_column_it_could_not_convert():
    """In case of schema mismatch pyarrow reports a dtype pair, or a single value it
    choked on, without saying which of the 34 columns it was reading. For a corrupt
    cell that value can be thousands of characters long. Ensure error message is informative.
    """
    metadata = pd.DataFrame(
        {
            "image-name": pd.Series(["a", "b"], dtype=pd.StringDtype()),
            # what `expression = "obj_acquisid"` yields, EcoTaxa's own example
            "image-bin-id": pd.Series([599628, 547471]),
        }
    )

    with pytest.raises(ValueError, match="`image-bin-id` does not fit") as excinfo:
        SimpleWorkUnit._metadata_table(metadata)

    assert "int64" in str(excinfo.value) and "string" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, pa.ArrowException)


def test_a_schema_mismatch_leaves_no_images_behind(
    dummy_bundle_metadata: pd.DataFrame,
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_repository_catalog: RepositoryCatalog,
    tmp_path: Path,
):
    """A bundle that cannot be stored must fail before its images are written.

    Otherwise its images sit in the work unit's lmdb, which a later good bundle
    then publishes, and the dataset carries images no metadata row refers to. The
    second bundle here is what makes that visible: without the check the run
    succeeds and the lmdb holds twice the images the parquet accounts for.
    """
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=[
            # `image-bin-id` is declared `string`, and an int64 column does not
            # convert to one -- EcoTaxa's `expression = "obj_acquisid"` case
            dummy_bundle_metadata.assign(**{"image-bin-id": [1, 2]}),
            dummy_bundle_metadata,
        ],
    )

    report = image_set.write(dummy_repository_catalog.path, tmp_path, 0, dry_run=False)

    assert report.num_samples_converted == len(dummy_bundle_metadata)
    written = pq.read_table(next(iter_metadata_parquets(tmp_path)))
    lmdb_path = images_lmdb_path(next(iter_metadata_parquets(tmp_path)))
    with lmdb.open(str(lmdb_path), readonly=True, max_dbs=2) as env:
        with env.begin(
            db=env.open_db(key=b"image_data", integerkey=True, create=False)
        ) as txn:
            stored_images = txn.stat()["entries"]

    assert stored_images == written.num_rows, (
        "the failed bundle's images stayed in the published lmdb"
    )


def test_conversion_does_not_depend_on_filesystem_order(
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_bundle_metadata: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """The same source has to convert to the same keys on any machine.

    Discovery lists directories via `.glob()` etc., and such is not necessarily
    deterministic in order, so the same conversion is rerun here with every listing reversed.
    """
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=[
            dummy_bundle_metadata.assign(**{"image-name": ["a1.png", "a2.png"]}),
            dummy_bundle_metadata.assign(**{"image-name": ["b1.png", "b2.png"]}),
        ],
    )

    def convert(dst: Path) -> tuple[list[str], list[str], list[int]]:
        dst.mkdir()
        image_set.write(image_set.path.parent, dst, 0)
        frame = pq.read_table(next(iter_metadata_parquets(dst))).to_pandas()
        return (
            sorted(p.name for p in dst.rglob("*.parquet")),
            frame["image-name"].tolist(),
            frame["image-lmdb-key"].tolist(),
        )

    in_order = convert(tmp_path / "in-order")

    real_glob, real_iterdir = Path.glob, Path.iterdir
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern, **kw: iter(list(real_glob(self, pattern, **kw))[::-1]),
    )
    monkeypatch.setattr(
        Path, "iterdir", lambda self: iter(list(real_iterdir(self))[::-1])
    )

    assert convert(tmp_path / "reversed") == in_order


def test_image_hash_is_the_sha256_of_the_stored_image(
    dummy_bundle_metadata: pd.DataFrame,
    make_dummy_image_set_and_bundle: Callable[..., tuple[ImageSet, ImageBundle]],
    dummy_repository_catalog: RepositoryCatalog,
    tmp_path: Path,
):
    """Anyone holding the LMDB value can check it against the metadata."""
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=[dummy_bundle_metadata]
    )

    def convert(dst: Path) -> dict[int, str]:
        dst.mkdir()
        image_set.write(dummy_repository_catalog.path, dst, 0, dry_run=False)
        parquet = next(iter_metadata_parquets(dst))
        frame = pq.read_table(parquet).to_pandas()
        with lmdb.open(str(images_lmdb_path(parquet)), readonly=True, max_dbs=2) as env:
            with env.begin(
                db=env.open_db(key=b"image_data", integerkey=True, create=False)
            ) as txn:
                stored = {
                    int(np.frombuffer(key, dtype=np.uint64)[0]): hashlib.sha256(
                        value
                    ).hexdigest()
                    for key, value in txn.cursor()
                }
        assert dict(zip(frame["image-lmdb-key"], frame["image-hash-sha256"])) == stored
        return stored

    hashes = convert(tmp_path / "first")

    assert len(set(hashes.values())) == len(dummy_bundle_metadata)
    assert convert(tmp_path / "second") == hashes, (
        "converting the same source again has to give the same hashes"
    )


def test_image_hash_covers_the_image_uuid():
    """iFDO requires the hash to cover the UUID; the stored frame's header carries it."""
    image = np.zeros((1, 3, 3), dtype=np.uint8)
    metadata = pd.Series(
        {
            "image-datetime": "2023-01-01T15:17:00+00:00",
            "image-region": "North Atlantic Ocean",
            "image-depth-meters": 7.5,
            "image-pixel-size-um": 1.0,
        }
    )
    image_set_meta = {"image-set-channel": ["gray"]}

    def stored_hash(image_uuid: str) -> str:
        metadata["image-uuid"] = image_uuid
        frame = WorkUnit.convert_image_metadata_to_blosc2_cframe(
            image, metadata, image_set_meta
        )
        return hashlib.sha256(frame).hexdigest()

    first_uuid = uuid4().hex
    assert stored_hash(first_uuid) == stored_hash(first_uuid)
    assert stored_hash(first_uuid) != stored_hash(uuid4().hex)


@pytest.mark.parametrize(
    ("raw_family", "written", "warns"),
    [(" uvp5 ", "UVP5", False), ("other", "Other", False), ("IFC", "Other", True)],
)
def test_write_maps_the_sensor_family_in_the_output_only(
    dummy_image_set: ImageSet,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    raw_family: str,
    written: str,
    warns: bool,
):
    """The output names the canonical SensorFamily, while the raw settings, which
    readers may still use, keep the free text."""
    dummy_image_set.settings["meta"]["image-set-sensor-family"] = raw_family
    dst_root = tmp_path / "out"
    with caplog.at_level(logging.WARNING):
        dummy_image_set.write(dummy_image_set.path.parent, dst_root, 0)

    settings = Settings(
        processed_settings_path(
            dst_root / dummy_image_set.path.name, ImageSet.SETTINGS_FILE_STEM
        )
    )
    assert settings["meta"]["image-set-sensor-family"] == written
    assert dummy_image_set.settings["meta"]["image-set-sensor-family"] == raw_family
    assert ("Unrecognized image-set-sensor-family" in caplog.text) is warns


def test_dry_run_warns_of_an_unrecognized_sensor_family(
    dummy_image_set: ImageSet, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    dummy_image_set.settings["meta"]["image-set-sensor-family"] = "IFC"
    with caplog.at_level(logging.WARNING):
        dummy_image_set.write(
            dummy_image_set.path.parent, tmp_path / "out", 0, dry_run=True
        )
    assert "Unrecognized image-set-sensor-family 'IFC'" in caplog.text


def test_write_maps_the_sensor_family_of_the_repository_defaults(
    tmp_path: Path, dummy_repository_catalog: RepositoryCatalog
):
    repository = next(iter(dummy_repository_catalog))
    repository.settings["image-set-defaults"] = {"image-set-sensor-family": "uvp6"}
    repository.settings.save()
    repository = next(iter(RepositoryCatalog(dummy_repository_catalog.path)))

    dst_root = tmp_path / "out"
    repository.write(dummy_repository_catalog.path, dst_root, repository_id=0)

    settings = Settings(
        processed_settings_path(
            dst_root / repository.path.name, Repository.SETTINGS_FILE_STEM
        )
    )
    assert settings["image-set-defaults"]["image-set-sensor-family"] == "UVP6"
    assert (
        repository.settings["image-set-defaults"]["image-set-sensor-family"] == "uvp6"
    )
