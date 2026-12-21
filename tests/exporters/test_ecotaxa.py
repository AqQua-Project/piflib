import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import PIL.Image
import pytest
from pyecotaxa.archive import Archive

from piflib.cli import main
from piflib.core import open_image_set
from piflib.exporters import ecotaxa

RAW_IFCB_SET = (
    Path(__file__).resolve().parents[1]
    / "data-repo-catalog"
    / "ifcb"
    / "plain-ifcb-image-set"
)

SET_META = {
    "image-set-name": "Zooscan Test",
    "image-set-uuid": "ac8ab17b866e505b92a12c114a8dd83d",
    "image-set-sensor": "Zooscan",
}


def _metadata(annotations=None) -> pd.DataFrame:
    keys = pd.Index([5, 6], name="image-lmdb-key")
    return pd.DataFrame(
        {
            "image-name": pd.array(["30704/1.jpg", "30704/2.jpg"], dtype="string"),
            "image-uuid": pd.array(["u1", "u2"], dtype="string"),
            "image-datetime": pd.to_datetime(
                ["2015-11-10 19:10:00", "2020-01-02 03:04:05"], utc=True
            ),
            "image-latitude": np.array([-8.5, 10.0], dtype=np.float32),
            "image-longitude": np.array([-35.0, 20.0], dtype=np.float32),
            "image-depth-meters": np.array([0.5, 20.0], dtype=np.float32),
            "image-pixel-size-um": np.array([10.6, 10.6], dtype=np.float32),
            "image-realtime-fps": np.array([np.nan, np.nan], dtype=np.float32),
            "image-bin-id": pd.array(["599628", pd.NA], dtype="string"),
            "image-lmdb-key": keys,
            "image-hash-sha256": pd.array(["a" * 64, "b" * 64], dtype="string"),
            "image-annotations": annotations
            or [[{"shape": "whole_image", "labels": ["Copepoda"]}], None],
        },
        index=keys,
    )


def test_core_fields():
    tsv = ecotaxa.to_ecotaxa_tsv(_metadata(), SET_META)

    assert list(tsv["img_file_name"]) == ["5.png", "6.png"]
    assert list(tsv["img_rank"]) == [0, 0]
    assert list(tsv["object_id"]) == ["u1", "u2"]
    assert list(tsv["object_date"]) == ["20151110", "20200102"]
    assert list(tsv["object_time"]) == ["191000", "030405"]
    assert list(tsv["object_lat"]) == pytest.approx([-8.5, 10.0])
    assert list(tsv["object_lon"]) == pytest.approx([-35.0, 20.0])
    assert list(tsv["object_depth_min"]) == pytest.approx([0.5, 20.0])
    assert list(tsv["object_depth_max"]) == pytest.approx([0.5, 20.0])


def test_sample_acquisition_process_ids():
    tsv = ecotaxa.to_ecotaxa_tsv(_metadata(), SET_META)

    # image-bin-id where present, the image set name otherwise
    assert list(tsv["sample_id"]) == ["599628", "zooscan-test"]
    assert list(tsv["acq_id"]) == list(tsv["sample_id"])
    assert list(tsv["process_id"]) == list(tsv["sample_id"])


def test_free_columns():
    tsv = ecotaxa.to_ecotaxa_tsv(_metadata(), SET_META)

    assert list(tsv["object_pixel_size_um"]) == pytest.approx([10.6, 10.6])
    assert list(tsv["object_name"]) == ["30704/1.jpg", "30704/2.jpg"]
    assert "object_realtime_fps" not in tsv.columns  # all-null columns are dropped
    assert "object_annotations" not in tsv.columns
    # the hash is of the stored blosc2 frame, not of the exported PNG
    assert "object_hash_sha256" not in tsv.columns
    # columns mapped to dedicated fields are not repeated as free columns
    for mapped in ("uuid", "latitude", "longitude", "datetime", "depth_meters"):
        assert f"object_{mapped}" not in tsv.columns
    assert (tsv["sample_set_name"] == "Zooscan Test").all()
    assert (tsv["acq_set_sensor"] == "Zooscan").all()
    assert "sample_set_handle" not in tsv.columns  # missing image set fields skipped


@pytest.mark.parametrize("status", ecotaxa.ANNOTATION_STATUSES)
def test_annotation_status(status):
    tsv = ecotaxa.to_ecotaxa_tsv(_metadata(), SET_META, status)

    assert tsv["object_annotation_category"].iloc[0] == "Copepoda"
    assert tsv["object_annotation_status"].iloc[0] == status
    assert pd.isna(tsv["object_annotation_category"].iloc[1])
    assert pd.isna(tsv["object_annotation_status"].iloc[1])


def test_mask_annotations_are_not_exported():
    annotations = [[{"shape": "mask", "labels": ["Copepoda"], "object-id": 1}], None]
    tsv = ecotaxa.to_ecotaxa_tsv(_metadata(annotations), SET_META)

    assert tsv["object_annotation_category"].isna().all()
    assert tsv["object_annotation_status"].isna().all()


def test_invalid_annotation_status():
    with pytest.raises(ValueError, match="annotation_status"):
        ecotaxa.to_ecotaxa_tsv(_metadata(), SET_META, "dubious")


def _decode(png: bytes) -> PIL.Image.Image:
    return PIL.Image.open(io.BytesIO(png))


def test_encode_grayscale():
    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    [png] = ecotaxa.encode_image(image)

    decoded = _decode(png)
    assert decoded.mode == "L"
    assert decoded.size == (3, 4)  # PIL size is width x height
    np.testing.assert_array_equal(np.asarray(decoded), image[0])


def test_encode_rgb():
    image = np.zeros((3, 4, 5), dtype=np.uint8)
    image[0] = 255
    [png] = ecotaxa.encode_image(image)

    decoded = _decode(png)
    assert decoded.mode == "RGB"
    assert decoded.size == (5, 4)
    assert decoded.getpixel((0, 0)) == (255, 0, 0)


def test_encode_two_channels_gives_one_png_per_rank():
    image = np.stack([np.zeros((4, 4)), np.full((4, 4), 7)]).astype(np.uint8)
    pngs = ecotaxa.encode_image(image)

    assert len(pngs) == 2
    np.testing.assert_array_equal(np.asarray(_decode(pngs[1])), image[1])


def test_encode_uint16_is_rescaled():
    image = np.array([[[0, 1000], [2000, 4000]]], dtype=np.uint16)
    [png] = ecotaxa.encode_image(image)

    decoded = np.asarray(_decode(png))
    assert decoded.dtype == np.uint8
    assert decoded.min() == 0
    assert decoded.max() == 255


def test_encode_constant_image():
    image = np.full((1, 2, 2), 3.5, dtype=np.float32)
    [png] = ecotaxa.encode_image(image)

    assert (np.asarray(_decode(png)) == 0).all()


@pytest.fixture(scope="module")
def pif_image_set_path(tmp_path_factory):
    """The raw IFCB test set converted to PIF (several bundles), with its number
    of images.
    """
    raw = tmp_path_factory.mktemp("raw") / RAW_IFCB_SET.name
    shutil.copytree(RAW_IFCB_SET, raw)
    # Standalone, the set does not get the copyright default of its test repository.
    settings = raw / "image-set.toml"
    settings.write_text(
        settings.read_text().replace(
            "[meta]\n", '[meta]\nimage-set-copyright = "Max Mustermann"\n', 1
        )
    )
    pif = tmp_path_factory.mktemp("pif") / RAW_IFCB_SET.name
    with open_image_set(raw, "ifcb") as image_set:
        report = image_set.write_to(pif)
    return pif, report.num_samples_converted


@pytest.fixture
def pif_image_set(pif_image_set_path):
    path, n_images = pif_image_set_path
    with open_image_set(path, "pif") as image_set:
        yield image_set, n_images


def _read_archive(path: Path) -> tuple[str, pd.DataFrame, set[str]]:
    with Archive(path) as archive:
        archive.validate()
        [(tsv_name, tsv)] = list(archive.iter_tsv())
        return tsv_name, tsv, set(archive.members())


def test_write_archive(pif_image_set, tmp_path):
    image_set, n_images = pif_image_set
    assert n_images > 0

    paths = ecotaxa.export_ecotaxa(image_set, tmp_path)

    assert [path.name for path in paths] == ["plain-ifcb-image-set.zip"]
    tsv_name, tsv, members = _read_archive(paths[0])
    assert tsv_name == "ecotaxa_plain-ifcb-image-set.tsv"
    assert len(tsv) == n_images
    assert set(tsv["img_file_name"]) <= members
    assert tsv["object_id"].is_unique


def test_write_archive_splits(pif_image_set, tmp_path):
    image_set, n_images = pif_image_set
    max_objects = 5
    assert n_images > max_objects

    paths = ecotaxa.export_ecotaxa(image_set, tmp_path, max_objects=max_objects)

    n_archives = -(-n_images // max_objects)  # ceiling division
    assert [path.name for path in paths] == [
        f"plain-ifcb-image-set-{i}.zip" for i in range(1, n_archives + 1)
    ]
    sizes = [len(_read_archive(path)[1]) for path in paths]
    assert sum(sizes) == n_images
    assert all(size == max_objects for size in sizes[:-1])


def test_export_from_path(pif_image_set_path, tmp_path):
    path, n_images = pif_image_set_path

    [archive] = ecotaxa.export_ecotaxa(path, tmp_path, annotation_status="validated")

    assert archive == tmp_path / "plain-ifcb-image-set.zip"
    assert len(_read_archive(archive)[1]) == n_images


@pytest.mark.parametrize("max_objects", [0, -1])
def test_invalid_max_objects(pif_image_set_path, tmp_path, max_objects):
    with pytest.raises(ValueError, match="max_objects"):
        ecotaxa.export_ecotaxa(pif_image_set_path[0], tmp_path, max_objects=max_objects)


def test_cli(pif_image_set_path, tmp_path, capsys):
    path, n_images = pif_image_set_path
    out = tmp_path / "out"

    exit_code = main(
        ["export-ecotaxa", str(path), "--out", str(out), "--max-objects", "5"]
    )

    assert exit_code == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == -(-n_images // 5)
    archives = sorted(out.glob("*.zip"))
    assert printed == [f"wrote {archive}" for archive in archives]
    assert sum(len(_read_archive(archive)[1]) for archive in archives) == n_images


def test_cli_rejects_a_directory_without_image_set(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(["export-ecotaxa", str(tmp_path), "--out", str(tmp_path / "out")])
    assert excinfo.value.code == 2
