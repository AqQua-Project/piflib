import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from ifcb.data.adc import SCHEMA_VERSION_1, SCHEMA_VERSION_2

from piflib.core.base import SimpleWorkUnit
from piflib.readers.ifcb import (
    FilesetIFCBImageBundle,
    IFCBImageSet,
    ZipArchiveWorkUnit,
    ZipIFCBImageBundle,
)


def test_zip_bin_can_be_used_as_image_bundle(plain_ifcb_image_set):
    _ = ZipIFCBImageBundle(
        plain_ifcb_image_set.data_path / "IFCB1_2006_189_050524.zip",
        image_set=plain_ifcb_image_set,
    )


def test_fileset_bin_can_be_used_as_image_bundle(plain_ifcb_image_set):
    _ = FilesetIFCBImageBundle(
        plain_ifcb_image_set.data_path / "IFCB1_2006_161_045357",
        image_set=plain_ifcb_image_set,
    )


def test_raw_metadata_is_read_correctly(fileset_bundle):
    ifcb_raw_fields = {
        col for col in dir(SCHEMA_VERSION_1) if not col.startswith("_")
    } | {col for col in dir(SCHEMA_VERSION_2) if not col.startswith("_")}
    ifcb_raw_fields.add("image-name")
    assert fileset_bundle.raw_metadata.columns.difference(ifcb_raw_fields).empty

    assert len(fileset_bundle.raw_metadata) > 0


def test_metadata_is_read_correctly_with_defaultlatlong(fileset_bundle):
    assert fileset_bundle.metadata["image-latitude"].iloc[0] == 40.875
    assert fileset_bundle.metadata["image-longitude"].iloc[0] == -68.4375
    assert fileset_bundle.metadata["image-region"].iloc[0] == "NWCS"


def test_metadata_is_read_correctly_with_latlong(fileset_bundle_latlong):
    assert fileset_bundle_latlong.metadata["image-latitude"].iloc[0] == 64.4863
    assert fileset_bundle_latlong.metadata["image-longitude"].iloc[0] == -131.4375
    assert pd.isna(fileset_bundle_latlong.metadata["image-region"].iloc[0])


def test_metadata_keys_and_image_keys_align(fileset_bundle):
    assert fileset_bundle.metadata.index.difference(fileset_bundle.images.keys()).empty


def test_metadata_is_complete(fileset_bundle):
    assert len(fileset_bundle.metadata) == len(fileset_bundle.raw_metadata)


def test_images_can_be_accessed_by_key(fileset_bundle):
    for idx, key in enumerate(fileset_bundle.images.keys()):
        assert isinstance(img := fileset_bundle.images[key], np.ndarray)
        assert img.shape[0] == 1  # channel dimension (greyscale)
        assert img.shape[1] * img.shape[2] > 0  # Ensure image is not empty
        if idx == 10:  # Check first 10 images
            break


def test_image_set_can_be_created_from_bundles_of_different_types(plain_ifcb_image_set):
    zip_read = False
    fileset_read = False
    for wu in plain_ifcb_image_set.work_units():
        for bundle in wu:
            assert isinstance(bundle, ZipIFCBImageBundle | FilesetIFCBImageBundle)
            if isinstance(bundle, ZipIFCBImageBundle):
                zip_read = True
            elif isinstance(bundle, FilesetIFCBImageBundle):
                fileset_read = True
    assert zip_read
    assert fileset_read


def test_image_set_can_be_created_from_zipped_bins(zipped_ifcb_image_set):
    bundle_count = 0
    for wu in zipped_ifcb_image_set.work_units():  # bundles, in this case days
        for bundle in wu:
            for idx, (img_idx, img) in enumerate(bundle.images.items()):
                assert img.shape[0] * img.shape[1] > 0
                assert img_idx in bundle.metadata.index
                if idx == 3:  # Check first 3 images
                    break
            bundle_count += 1
    assert bundle_count == 10


@patch("piflib.readers.ifcb.zipfile.ZipFile")
@patch("piflib.readers.ifcb.tempfile.TemporaryDirectory")
def test_work_unit_closes_resources(temp_mock, zip_mock, zipped_ifcb_image_set):
    work_unit = ZipArchiveWorkUnit(
        [zipped_ifcb_image_set.data_path / "D20211118.zip"], zipped_ifcb_image_set
    )
    info1 = zipfile.ZipInfo("IFCB1_20211118_000001.roi")
    info1.file_size = 123
    info2 = zipfile.ZipInfo("IFCB1_20211118_000001.hdr")
    info2.file_size = 456
    info3 = zipfile.ZipInfo("IFCB1_20211118_000001.adc")
    info3.file_size = 789

    zip_mock.return_value.__enter__.return_value.infolist.return_value = [
        info1,
        info2,
        info3,
    ]
    iteration = iter(work_unit)
    next(iteration)  # yield
    temp_mock.assert_called_once()
    zip_mock.assert_called_once()
    temp_mock.return_value.__exit__.assert_not_called()
    zip_mock.return_value.__exit__.assert_not_called()
    work_unit.close()
    temp_mock.return_value.cleanup.assert_called_once()
    zip_mock.return_value.close.assert_called_once()


def test_metadata_generation(plain_ifcb_image_set):
    """Test that metadata is generated correctly with UUIDs."""
    # Get first bundle from first work unit
    work_units = list(plain_ifcb_image_set.work_units())
    assert len(work_units) > 0

    bundle = next(iter(work_units[0]))
    metadata = bundle.metadata

    # Check that UUIDs are generated
    assert all(metadata["image-uuid"].notna())
    assert len(metadata["image-uuid"].unique()) == len(metadata)


def test_bundle_types(plain_ifcb_image_set, zipped_ifcb_image_set):
    """Test that the correct bundle types are created."""
    from piflib.readers.ifcb import FilesetIFCBImageBundle, ZipIFCBImageBundle

    # Check plain IFCB bundles - may contain both types due to mixed data
    plain_work_units = list(plain_ifcb_image_set.work_units())
    bundle_types = set()
    for wu in plain_work_units:
        for bundle in wu:
            bundle_types.add(type(bundle))

    # Should contain at least FilesetIFCBImageBundle for the .roi/.adc/.hdr files
    assert FilesetIFCBImageBundle in bundle_types

    # Check zipped IFCB bundles
    zipped_work_units = list(zipped_ifcb_image_set.work_units())
    bundle_types = set()
    for wu in zipped_work_units:
        for bundle in wu:
            bundle_types.add(type(bundle))

    # Should contain a ZipIFCBImageBundle
    assert ZipIFCBImageBundle in bundle_types


def test_work_units_structure(plain_ifcb_image_set, zipped_ifcb_image_set):
    """Test that work units are created correctly for both plain and zipped data."""
    # Test plain IFCB work units
    plain_work_units = list(plain_ifcb_image_set.work_units())
    assert len(plain_work_units) > 0
    assert all(isinstance(wu, SimpleWorkUnit) for wu in plain_work_units)

    # Test zipped IFCB work units
    zipped_work_units = list(zipped_ifcb_image_set.work_units())
    assert len(zipped_work_units) > 0
    assert all(isinstance(wu, ZipArchiveWorkUnit) for wu in zipped_work_units)


def test_metadata_is_read_correctly_from_sb(sb_ifcb_image_set):
    fileset_bundle = FilesetIFCBImageBundle(
        sb_ifcb_image_set.data_path / "D20270302T035433_IFCB999",
        image_set=sb_ifcb_image_set,
    )
    assert fileset_bundle.metadata["image-latitude"].iloc[0] == 12.8801
    assert fileset_bundle.metadata["image-depth-meters"].iloc[0] == 3


def test_metadata_is_read_correctly_from_scs(scs_ifcb_image_set):
    """Nearest-timestamp SCS CSV lookup with longitude wrap-around."""
    for wu in scs_ifcb_image_set.work_units():
        for bundle in wu:
            meta = bundle.metadata
            assert np.isclose(meta["image-latitude"].iloc[0], 64.4863)
            assert np.isclose(meta["image-longitude"].iloc[0], -131.4375)


def test_metadata_is_read_correctly_with_skip(plain_ifcb_image_set):
    skip_deactivated = len(plain_ifcb_image_set.work_units())
    plain_ifcb_image_set.settings.data["ifcb"]["mapping"]["skip"] = "skip"
    _ = plain_ifcb_image_set.bundles_to_skip
    del plain_ifcb_image_set.bundles_to_skip
    skip_activated = len(plain_ifcb_image_set.work_units())
    assert skip_deactivated == skip_activated + 1


def test_bundle_length_is_zero_for_empty_csv(tmp_path, zip_bundle):
    """Test that a bundle with an empty CSV (bin.adc) file has length 0 (handled pd.errors.EmptyDataError)."""
    with zip_bundle:
        new_zip_path = tmp_path / "empty_adc.zip"
        with zipfile.ZipFile(new_zip_path, "w") as zf:  # create copy of zip bin
            for name in zip_bundle.bin._zip.namelist():
                if name.endswith(".csv"):  # write an empty CSV (adc) file
                    zf.writestr(name, "")
                else:  # copy other files as-is
                    zf.writestr(name, zip_bundle.bin._zip.read(name))
    bundle_wo_csv = ZipIFCBImageBundle(
        new_zip_path, image_set=zip_bundle.image_set
    )  # need to create new bundle as csv content is read during initialization
    assert len(bundle_wo_csv) == 0


def test_ifcb_image_set_constructor_with_empty_config(
    empty_config_image_set_path, dummy_repository
):
    """Verify that IFCBImageSet constructor does not fail on empty configuration."""

    image_set = IFCBImageSet.from_path(empty_config_image_set_path, dummy_repository)

    assert isinstance(image_set, IFCBImageSet)
