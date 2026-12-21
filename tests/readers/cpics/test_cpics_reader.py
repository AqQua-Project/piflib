import shutil

import numpy as np
import pandas as pd
import pytest

from piflib.readers.cpics import CPICSImageBundle, CPICSImageSet


def test_cpics_bundle_can_be_created(cpics_bundle):
    assert cpics_bundle is not None


def test_raw_metadata_is_read_correctly(cpics_bundle):
    expected_columns = [
        "datetime",
        "image_fn",
        "x",
        "y",
        "width",
        "height",
    ]
    assert all(col in cpics_bundle.raw_metadata.columns for col in expected_columns)
    assert len(cpics_bundle.raw_metadata) > 0


def test_roicoords_ctd_columns_are_not_read(cpics_bundle):
    """The trailing CTD columns of a .roicoords.txt file are not read, because PIF
    has no fields for them."""
    roicoords = cpics_bundle._read_raw_roicoords()

    assert len(roicoords) > 0
    assert not {
        "temperature",
        "conductivity",
        "pressure",
        "salinity",
        "ctd_date",
        "ctd_time",
    } & set(roicoords.columns)


def test_metadata_keys_and_image_keys_align(cpics_bundle):
    assert cpics_bundle.metadata.index.difference(cpics_bundle.images.keys()).empty


def test_images_can_be_accessed_by_key(cpics_bundle):
    for idx, key in enumerate(cpics_bundle.images.keys()):
        assert isinstance(img := cpics_bundle.images[key], np.ndarray)
        assert img.shape[0] == 3  # Ensure image is RGB
        assert img.shape[0] * img.shape[1] > 0  # Ensure image is not empty
        if idx == 5:  # Check first 5 images
            break


def test_tar_files_found_without_year_folder(
    cpics_image_set_path, cpics_repo, cpics_bundle, tmp_path
):
    """Tars directly below data_path as {YYYYMMDD}/{YYYYMMDD}_{HH}00 (no year level)."""
    flat_set_path = tmp_path / "cpics_image_set"
    shutil.copytree(cpics_image_set_path, flat_set_path)
    raw = flat_set_path / "raw"
    for year_dir in raw.glob("[0-9][0-9][0-9][0-9]"):
        for day_dir in year_dir.iterdir():
            day_dir.rename(raw / day_dir.name)
        year_dir.rmdir()

    flat_set = CPICSImageSet.from_path(flat_set_path, cpics_repo)
    flat_bundle = CPICSImageBundle(raw / "ROICoords" / "sample.roicoords.txt", flat_set)

    assert len(cpics_bundle.raw_metadata) > 0
    assert len(flat_bundle.raw_metadata) == len(cpics_bundle.raw_metadata)
    assert flat_bundle.raw_metadata["_tar_fn"].str.startswith(str(raw)).all()


def test_image_set_can_be_created(cpics_image_set_path, cpics_repo):
    image_set = CPICSImageSet.from_path(cpics_image_set_path, cpics_repo)
    assert len(image_set.work_units()) > 0


def test_work_units_structure_cpics(cpics_image_set):
    """Test that work units are created correctly for CPICS data."""
    work_units = list(cpics_image_set.work_units())
    assert len(work_units) > 0

    # Check that work units contain CPICSImageBundle
    for wu in work_units:
        for bundle in wu:
            assert len(bundle.images) > 0
            assert len(bundle.metadata) > 0


def test_bundle_types_cpics(cpics_image_set):
    """Test that the correct bundle types are created."""

    # Check CPICS bundles
    work_units = list(cpics_image_set.work_units())
    for wu in work_units:
        for bundle in wu:
            assert isinstance(bundle, CPICSImageBundle)


# Tests for extra metadata sources and their integration
# 1. CSV metadata
def test_csv_metadata_is_loaded(cpics_image_set):
    """Test that CSV metadata is loaded at image-set level."""
    csv_metadata = cpics_image_set._csv_metadata
    assert csv_metadata is not None
    assert len(csv_metadata) > 0
    # Check that configured fields are present (including filename column)
    expected_fields = ["filename", "lat", "lon", "temp", "salinity", "depth"]
    for field in expected_fields:
        assert field in csv_metadata.columns


def test_csv_metadata_merged_with_roicoords(cpics_bundle):
    """Test that CSV metadata is merged with roicoords on filename."""
    raw_metadata = cpics_bundle.raw_metadata

    # Check that CSV fields are present in raw_metadata
    csv_fields = ["lat", "lon", "temp", "salinity", "depth"]
    for field in csv_fields:
        assert field in raw_metadata.columns

    # Check that at least some rows have CSV data (not all NaN)
    assert raw_metadata["lat"].notna().any(), "CSV latitude should be merged"
    assert raw_metadata["lon"].notna().any(), "CSV longitude should be merged"


def test_csv_metadata_matching_on_filename(cpics_bundle):
    """Test that CSV metadata matches correctly on filename."""
    raw_metadata = cpics_bundle.raw_metadata

    # Test data: first roicoords row has filename "20240101_120000.001.1.jpg", which exists in CSV
    first_row = raw_metadata.iloc[0]
    assert first_row["image_fn"] == "20240101_120000.001.1.jpg"
    assert pd.notna(first_row["lat"]), "First row should match CSV on filename"
    assert first_row["lat"] == pytest.approx(45.12345678, rel=1e-6)
    assert first_row["lon"] == pytest.approx(-30.12345678, rel=1e-6)


def test_csv_position_mapped_to_image_metadata(cpics_bundle):
    """CSV lat/lon/depth end up in image-latitude/-longitude/-depth-meters."""
    raw = cpics_bundle.raw_metadata
    meta = cpics_bundle._metadata

    for col in ["image-latitude", "image-longitude", "image-depth-meters"]:
        assert col in meta.columns
        assert pd.api.types.is_float_dtype(meta[col])

    first = meta.loc[raw.index[0]]
    assert first["image-latitude"] == pytest.approx(45.12345678, rel=1e-6)
    assert first["image-longitude"] == pytest.approx(-30.12345678, rel=1e-6)
    assert first["image-depth-meters"] == pytest.approx(11.33739166, rel=1e-6)


def test_metadata_without_syslog_omits_fps(cpics_bundle, monkeypatch):
    """Without syslog there is no fps: the column is absent, not an empty object."""
    monkeypatch.setattr(
        CPICSImageBundle, "_load_syslog_metadata", lambda self: pd.DataFrame()
    )
    cpics_bundle.__dict__.pop("raw_metadata", None)  # drop cached value

    meta = cpics_bundle._metadata
    assert len(meta) > 0
    assert "image-realtime-fps" not in meta.columns


@pytest.fixture
def copied_cpics_set_path(cpics_image_set_path, tmp_path):
    """A copy of the CPICS test image set, for tests that edit its files."""
    path = tmp_path / "cpics_image_set"
    shutil.copytree(cpics_image_set_path, path)
    return path


def _bundle_metadata(image_set_path, repo):
    image_set = CPICSImageSet.from_path(image_set_path, repo)
    bundle = CPICSImageBundle(
        image_set_path / "raw" / "ROICoords" / "sample.roicoords.txt", image_set
    )
    return bundle._metadata.set_index("image-name")


def _edit_csv_positions(image_set_path, **lat_by_filename):
    csv_path = image_set_path / "raw" / "CPICSExtraVariables.csv"
    csv = pd.read_csv(csv_path, dtype={"lat": object})
    for filename, lat in lat_by_filename.items():
        csv.loc[csv["filename"] == filename, "lat"] = lat
    csv.to_csv(csv_path, index=False)


def test_csv_columns_not_in_csv_fields_are_dropped(copied_cpics_set_path, cpics_repo):
    """Without any configured field in the CSV, its lat/lon/depth are still left
    out instead of overriding the position defaults."""
    toml_path = copied_cpics_set_path / "image-set.toml"
    toml = toml_path.read_text()
    configured = 'csv-fields = ["lat", "lon", "temp", "salinity", "depth"]'
    assert configured in toml
    toml_path.write_text(toml.replace(configured, 'csv-fields = ["temperature"]'))

    image_set = CPICSImageSet.from_path(copied_cpics_set_path, cpics_repo)
    assert image_set._csv_metadata is not None
    assert list(image_set._csv_metadata.columns) == ["filename"]
    meta = _bundle_metadata(copied_cpics_set_path, cpics_repo)
    for col in ["image-latitude", "image-longitude", "image-depth-meters"]:
        assert col not in meta.columns


def test_unreadable_csv_latitude_drops_position_with_warning(
    copied_cpics_set_path, cpics_repo, caplog
):
    """A comma-decimal latitude is no number: it is counted in a warning, and the
    position goes unknown in both coordinates so no default fills in half of it."""
    _edit_csv_positions(copied_cpics_set_path, **{"20240101_120000.001.1.jpg": "45,1"})

    meta = _bundle_metadata(copied_cpics_set_path, cpics_repo)

    first = meta.loc["20240101_120000.001.1.jpg"]
    assert pd.isna(first["image-latitude"])
    assert pd.isna(first["image-longitude"])
    assert first["image-depth-meters"] == pytest.approx(11.33739166, rel=1e-6)
    assert meta.loc["20240101_130000.001.1.png", "image-latitude"] == pytest.approx(
        45.23456789, rel=1e-6
    )
    assert "1 values of CSV column lat are not numbers" in caplog.text
    assert "1 CSV positions have only one of latitude and longitude" in caplog.text


def test_out_of_range_csv_position_is_dropped_with_warning(
    copied_cpics_set_path, cpics_repo, caplog
):
    _edit_csv_positions(copied_cpics_set_path, **{"20240101_120000.001.1.jpg": "95"})

    meta = _bundle_metadata(copied_cpics_set_path, cpics_repo)

    first = meta.loc["20240101_120000.001.1.jpg"]
    assert pd.isna(first["image-latitude"])
    assert pd.isna(first["image-longitude"])
    assert "1 CSV positions are out of range" in caplog.text
    assert "only one of latitude and longitude" not in caplog.text


# 2. Syslog metadata
def test_syslog_metadata_is_loaded(cpics_bundle):
    """Test that syslog metadata is loaded and parsed."""
    syslog_metadata = cpics_bundle._load_syslog_metadata()
    assert syslog_metadata is not None
    assert len(syslog_metadata) > 0

    # Check required columns
    required_columns = ["timestamp", "elapsed-time", "total-images", "haul_id", "fps"]
    for col in required_columns:
        assert col in syslog_metadata.columns


def test_syslog_haul_tracking(cpics_bundle):
    """Test that hauls are tracked correctly from 'RBR Monitor Started' events."""
    syslog_metadata = cpics_bundle._load_syslog_metadata()

    # Test data has one "RBR Monitor Started" event, so all entries should be in haul_id=1
    assert (syslog_metadata["haul_id"] == 1).all(), "All entries should be in haul 1"


def test_syslog_fps_calculation(cpics_bundle):
    """Test that FpS is calculated correctly (cumulative for first, incremental for subsequent)."""
    syslog_metadata = cpics_bundle._load_syslog_metadata()

    # First entry: 00:01:00 elapsed, 752 images
    # Expected FpS: 752 / 60 = 12.533...
    first_entry = syslog_metadata.iloc[0]
    expected_fps_first = 752 / 60.0
    assert first_entry["fps"] == pytest.approx(expected_fps_first, rel=1e-3)

    # Second entry: 00:01:15 elapsed, 975 images (test data has at least two entries)
    assert len(syslog_metadata) > 1, "Test data must have at least two syslog entries"
    second_entry = syslog_metadata.iloc[1]
    expected_fps_second = (975 - 752) / (75 - 60)
    assert second_entry["fps"] == pytest.approx(expected_fps_second, rel=1e-3)


def test_syslog_intervals_calculated(cpics_bundle):
    """Test that time intervals are calculated correctly for syslog entries."""
    syslog_metadata = cpics_bundle._load_syslog_metadata()
    syslog_with_intervals = cpics_bundle._calculate_syslog_intervals(syslog_metadata)

    assert "interval_start" in syslog_with_intervals.columns
    assert "interval_end" in syslog_with_intervals.columns

    # First entry: interval should be [timestamp - elapsed_time, timestamp]
    first_entry = syslog_with_intervals.iloc[0]
    expected_start = first_entry["timestamp"] - pd.Timedelta(seconds=60)
    assert first_entry["interval_start"] == expected_start
    assert first_entry["interval_end"] == first_entry["timestamp"]

    # Second entry: interval should be [first_entry_timestamp, second_entry_timestamp]
    assert len(syslog_with_intervals) > 1, (
        "Test data must have at least two syslog entries"
    )
    second_entry = syslog_with_intervals.iloc[1]
    assert second_entry["interval_start"] == first_entry["timestamp"]
    assert second_entry["interval_end"] == second_entry["timestamp"]


def test_syslog_fps_matched_to_roicoords(cpics_bundle):
    """Test that FpS values are correctly matched to roicoords timestamps."""
    raw_metadata = cpics_bundle.raw_metadata

    # Check that fps column exists
    assert "fps" in raw_metadata.columns

    # Check that at least some rows have FpS values (not all NaN)
    assert raw_metadata["fps"].notna().any(), "Some FpS values should be matched"

    # Test data: first roicoords timestamp 2024-01-01 12:00:00 falls in first syslog interval
    # [11:59:01.944, 12:00:01.944], so it should get FpS 752/60
    first_roicoords = raw_metadata.iloc[0]
    assert pd.notna(first_roicoords["fps"]), "First row should have matched FpS"
    expected_fps = 752 / 60.0
    assert first_roicoords["fps"] == pytest.approx(expected_fps, rel=1e-3)


# 3. Integration tests
def test_csv_and_syslog_metadata_both_present(cpics_bundle):
    """Test that both CSV and syslog metadata are present in raw_metadata."""
    raw_metadata = cpics_bundle.raw_metadata

    # CSV fields
    csv_fields = ["lat", "lon", "temp", "salinity", "depth"]
    for field in csv_fields:
        assert field in raw_metadata.columns

    # Syslog FpS
    assert "fps" in raw_metadata.columns


def test_fps_in_final_metadata(cpics_bundle):
    """Test that FpS appears in final metadata as image-realtime-fps."""
    metadata = cpics_bundle.metadata

    assert "image-realtime-fps" in metadata.columns

    # Check that at least some rows have FpS values
    assert metadata["image-realtime-fps"].notna().any(), (
        "Some FpS values should be in final metadata"
    )


def test_csv_fields_in_raw_metadata(cpics_bundle):
    """Test that CSV fields are accessible in raw_metadata (they may not be in final metadata if not mapped)."""
    raw_metadata = cpics_bundle.raw_metadata

    # These fields should be in raw_metadata after CSV merge
    csv_fields = ["lat", "lon", "temp", "salinity", "depth"]
    for field in csv_fields:
        assert field in raw_metadata.columns


# 4. Edge case tests
def test_syslog_no_match_returns_nan(cpics_bundle):
    """Test that roicoords timestamps outside all intervals get NaN FpS."""
    raw_metadata = cpics_bundle.raw_metadata

    assert "fps" in raw_metadata.columns

    # Get syslog metadata to determine intervals
    syslog_metadata = cpics_bundle._load_syslog_metadata()
    assert syslog_metadata is not None and len(syslog_metadata) > 0, (
        "Test data must provide syslog metadata for this test."
    )
    syslog_with_intervals = cpics_bundle._calculate_syslog_intervals(syslog_metadata)

    # Find the overall time range covered by syslog intervals
    min_interval_start = syslog_with_intervals["interval_start"].min()
    max_interval_end = syslog_with_intervals["interval_end"].max()

    # Verify that timestamps outside all intervals have NaN fps
    timestamps_outside = raw_metadata[
        (raw_metadata["datetime"] < min_interval_start)
        | (raw_metadata["datetime"] > max_interval_end)
    ]

    for idx in timestamps_outside.index:
        assert pd.isna(raw_metadata.loc[idx, "fps"]), (
            f"Timestamp {raw_metadata.loc[idx, 'datetime']} outside intervals should have NaN fps"
        )

    # Verify that matched values are numeric
    matched_mask = (raw_metadata["datetime"] >= min_interval_start) & (
        raw_metadata["datetime"] <= max_interval_end
    )
    assert matched_mask.any(), "Test data should have roicoords within syslog intervals"
    matched_values = raw_metadata.loc[matched_mask, "fps"]
    non_nan_values = matched_values.dropna()
    assert len(non_nan_values) > 0, "Some matched rows should have non-NaN fps"
    assert all(isinstance(v, int | float | np.number) for v in non_nan_values), (
        "Non-NaN fps values should be numeric"
    )

    # Get syslog metadata to determine intervals
    syslog_metadata = cpics_bundle._load_syslog_metadata()
    assert syslog_metadata is not None and len(syslog_metadata) > 0, (
        "Test data must provide syslog metadata for this test."
    )
    syslog_with_intervals = cpics_bundle._calculate_syslog_intervals(syslog_metadata)

    # Find the overall time range covered by syslog intervals
    min_interval_start = syslog_with_intervals["interval_start"].min()
    max_interval_end = syslog_with_intervals["interval_end"].max()

    # Verify that timestamps outside all intervals have NaN fps
    timestamps_outside = raw_metadata[
        (raw_metadata["datetime"] < min_interval_start)
        | (raw_metadata["datetime"] > max_interval_end)
    ]

    for idx in timestamps_outside.index:
        assert pd.isna(raw_metadata.loc[idx, "fps"]), (
            f"Timestamp {raw_metadata.loc[idx, 'datetime']} outside intervals should have NaN fps"
        )

    # Verify that matched values are numeric
    matched_mask = (raw_metadata["datetime"] >= min_interval_start) & (
        raw_metadata["datetime"] <= max_interval_end
    )
    assert matched_mask.any(), "Test data should have roicoords within syslog intervals"
    matched_values = raw_metadata.loc[matched_mask, "fps"]
    non_nan_values = matched_values.dropna()
    assert len(non_nan_values) > 0, "Some matched rows should have non-NaN fps"
    assert all(isinstance(v, int | float | np.number) for v in non_nan_values), (
        "Non-NaN fps values should be numeric"
    )


# 5. Class-label annotation tests
def test_annotation_metadata_is_loaded(cpics_image_set):
    """Test that class-label annotation CSV is loaded at image-set level."""
    annotation_metadata = cpics_image_set._annotation_metadata
    assert len(annotation_metadata) > 0
    assert "image_fn" in annotation_metadata.columns
    assert "_annotation_label" in annotation_metadata.columns


def test_annotation_metadata_drops_duplicates(cpics_image_set):
    """Test data has a duplicate image entry that should be deduplicated, keeping
    the first occurrence."""
    annotation_metadata = cpics_image_set._annotation_metadata
    assert not annotation_metadata["image_fn"].duplicated().any()

    first_match = annotation_metadata[
        annotation_metadata["image_fn"] == "20240101_120000.001.1.jpg"
    ]
    assert len(first_match) == 1
    assert first_match["_annotation_label"].iloc[0] == "copepods"


def test_annotation_metadata_merged_with_roicoords(cpics_bundle):
    """Test that class-label annotations are merged with roicoords on filename."""
    raw_metadata = cpics_bundle.raw_metadata
    assert "_annotation_label" in raw_metadata.columns
    assert raw_metadata["_annotation_label"].notna().any()

    matched = raw_metadata.set_index("image_fn")["_annotation_label"]
    assert matched["20240101_120000.001.1.jpg"] == "copepods"
    assert matched["20240101_120001.002.1.jpg"] == "copepods"
    assert matched["20240101_130000.001.1.png"] == "polychaetes"
    assert pd.isna(matched["20240101_130001.002.1.png"])


def test_annotations_in_final_metadata(cpics_bundle):
    """Test that class labels appear in final metadata as image-annotations, in the
    documented array-of-mappings format after normalization."""
    metadata = cpics_bundle.metadata

    assert "image-annotations" in metadata.columns

    raw_metadata = cpics_bundle.raw_metadata
    fn_to_index = {
        fn: idx for idx, fn in zip(raw_metadata.index, raw_metadata["image_fn"])
    }

    labeled = metadata.loc[
        fn_to_index["20240101_120000.001.1.jpg"], "image-annotations"
    ]
    assert labeled == [{"shape": "whole_image", "labels": ["copepods"]}]

    # unlabelled images are null, not an empty array: an empty array would claim
    # the image was annotated with nothing, and would count as a set value when
    # `[image-defaults]` fills the gaps
    unlabeled = metadata.loc[
        fn_to_index["20240101_130001.002.1.png"], "image-annotations"
    ]
    assert unlabeled is None or (isinstance(unlabeled, float) and pd.isna(unlabeled))


def test_csv_missing_match_returns_nan(cpics_bundle):
    """Test that roicoords entries without CSV matches get NaN for CSV fields."""
    raw_metadata = cpics_bundle.raw_metadata

    # Verify CSV fields exist
    csv_fields = ["lat", "lon", "temp", "salinity", "depth"]
    for field in csv_fields:
        assert field in raw_metadata.columns

    # Get CSV metadata to determine which entries should match (test data provides CSV)
    csv_metadata = cpics_bundle.image_set._csv_metadata
    assert csv_metadata is not None, (
        "Test data must provide CSV metadata for this test."
    )

    csv_match_values = csv_metadata["filename"].dropna()
    csv_match_set = set(csv_match_values)
    unmatched_mask = ~raw_metadata["image_fn"].isin(csv_match_set)

    # Verify that unmatched entries have NaN for all CSV fields
    for idx in raw_metadata[unmatched_mask].index:
        for field in csv_fields:
            assert pd.isna(raw_metadata.loc[idx, field]), (
                f"Unmatched entry {idx} (match value: {raw_metadata.loc[idx, 'image_fn']}) should have NaN for {field}"
            )

    # Verify non-NaN values are numeric (if any exist)
    for field in csv_fields:
        non_nan_values = raw_metadata[field].dropna()
        if len(non_nan_values) > 0:
            assert all(
                isinstance(v, int | float | np.number) for v in non_nan_values
            ), f"Non-NaN {field} values should be numeric"


def test_cpics_image_set_constructor_with_empty_config(
    empty_config_image_set_path, dummy_repository
):
    """Verify that CPICSImageSet constructor does not fail on empty configuration."""

    # Constructor should not fail on empty configuration
    image_set = CPICSImageSet.from_path(empty_config_image_set_path, dummy_repository)

    assert isinstance(image_set, CPICSImageSet)
