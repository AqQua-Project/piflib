import mlcroissant as mlc

from piflib.core import REQUIRED_COLS


def test_image_metadata_can_be_read_as_croissant_record_sets(
    processed_repository_catalog,
):
    dataset = mlc.Dataset(processed_repository_catalog.path / "pif_croissant.json")
    records = dataset.records(record_set="image-meta")
    assert (record := next(iter(records))), (
        "Expected at least one record in the 'image-meta' record set."
    )
    assert not REQUIRED_COLS - record.keys()


def test_image_set_metadata_can_be_read_as_croissant_record_set(
    processed_repository_catalog,
):
    dataset = mlc.Dataset(processed_repository_catalog.path / "pif_croissant.json")
    records = list(dataset.records(record_set="image-set-meta"))
    assert len(records) == 1, "Expected one record per processed image set."
    record = records[0]
    assert record["image-set-name"] == b"dummy-image-set"
    assert record["image-set-num-items"] == 2
    assert record["image-set-conversion-status"] == b"success"
