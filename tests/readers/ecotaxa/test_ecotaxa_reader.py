import csv
import functools
import io
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import PIL.Image
import pytest

from piflib.core import (
    Repository,
    RepositoryCatalog,
    base,
    open_image_set,
    register_reader,
)
from piflib.core.enums import Shape
from piflib.readers.common.ecotaxa import (
    InstrumentRules,
    number_in,
    rules_for_sensor_family,
)
from piflib.readers.ecotaxa import EcoTaxaImageBundle, EcoTaxaImageSet

ZOOSCAN = "zooscan-unsplit-export"
ZOOCAM = "zoocam-unsplit-export"
PLANKTOSCOPE = "planktoscope-split-by-sample"


@pytest.fixture
def ecotaxa_ui_repo(
    dummy_repository_catalog: RepositoryCatalog, repo_catalog_path: Path
) -> Repository:
    return Repository.from_path(
        repo_catalog_path / "EcoTaxa_UI", dummy_repository_catalog
    )


def _read_image_set(repo: Repository, name: str):
    image_set = EcoTaxaImageSet.from_path(repo.path / name, repo)
    bundles = [b for unit in image_set.work_units() for b in unit]
    return image_set, bundles


def _read_rewritten_copy(
    repo: Repository,
    name: str,
    rewrite: Callable[[bytes], bytes],
    tmp_path: Path,
    image: bytes | None = None,
) -> list[EcoTaxaImageBundle]:
    """Read a copy of an image set in which each TSV is replaced by ``rewrite(tsv)``
    and, if given, each image by `image`."""
    source = repo.path / name
    copy = shutil.copytree(
        source, tmp_path / name, ignore=shutil.ignore_patterns("*.zip")
    )
    (export,) = (source / "raw").glob("export_*.zip")
    with (
        zipfile.ZipFile(export) as src,
        zipfile.ZipFile(copy / "raw" / export.name, "w") as dst,
    ):
        for info in src.infolist():
            data = src.read(info)
            if info.filename.endswith(".tsv"):
                data = rewrite(data)
            elif image is not None and not info.is_dir():
                data = image
            dst.writestr(info, data)
    image_set = EcoTaxaImageSet.from_path(copy)
    return [b for unit in image_set.work_units() for b in unit]


def test_planktoscope(ecotaxa_ui_repo: Repository):
    _, bundles = _read_image_set(ecotaxa_ui_repo, PLANKTOSCOPE)

    # One TSV per sample
    assert len(bundles) == 2
    by_len = {len(b): b for b in bundles}
    assert set(by_len) == {1, 2}

    # Calibrated instrument (process_pixel = 0.76): pixel size is taken over as is (µm).
    calibrated = by_len[1].metadata
    assert calibrated["image-pixel-size-um"].tolist() == pytest.approx([0.76])

    # 0.75 is the factory value of an uncalibrated PlanktoScope, which is
    # approximately right and therefore kept.
    uncalibrated = by_len[2]._metadata
    assert uncalibrated["image-pixel-size-um"].tolist() == pytest.approx([0.75] * 2)

    # Mapping of the remaining fields
    assert calibrated["image-name"].iloc[0] == (
        "site_a_sample_2/2023-10-26_13-16-56-871878_0.jpg"
    )
    assert calibrated["image-latitude"].iloc[0] == 57.0
    assert calibrated["image-longitude"].iloc[0] == 11.0
    assert calibrated["image-depth-meters"].iloc[0] == 0.0
    assert str(calibrated["image-datetime"].iloc[0]) == "2023-10-26 14:00:00+00:00"
    assert uncalibrated["image-depth-meters"].tolist() == [1.5, 1.5]
    # (-90, 0) may well stand for an unknown position, but not in every project, so
    # it is taken as given.
    assert uncalibrated["image-latitude"].tolist() == [-90.0, -90.0]
    assert uncalibrated["image-longitude"].tolist() == [0.0, 0.0]
    assert uncalibrated["image-annotations"].iloc[0] == [
        {"labels": ["Rotifera X"], "shape": Shape.WHOLE_IMAGE.value}
    ]

    # Images are read individually
    image = by_len[2].images[0]
    assert image.shape == (3, 136, 167)
    assert image.dtype == np.uint8


def test_zooscan(ecotaxa_ui_repo: Repository):
    _, bundles = _read_image_set(ecotaxa_ui_repo, ZOOSCAN)

    assert len(bundles) == 1
    (bundle,) = bundles
    metadata = bundle.metadata

    # The export has a second image of a_4_tot_1_7 (img_rank 1), which is skipped.
    assert len(metadata) == 2
    # process_particle_pixel_size_mm = 0.0106 mm, ZooProcess -> 10.6 µm
    assert metadata["image-pixel-size-um"].tolist() == pytest.approx([10.6] * 2)
    assert metadata["image-source-area-um"].tolist() == pytest.approx(
        [320754 * 10.6**2, 474528 * 10.6**2]
    )

    assert metadata["image-name"].tolist() == [
        "export__TSV_99902_20240610_1400/a_4_tot_1_5.jpg",
        "export__TSV_99902_20240610_1400/a_4_tot_1_7.jpg",
    ]
    assert metadata["image-latitude"].tolist() == pytest.approx([12.3456789012] * 2)
    assert metadata["image-longitude"].tolist() == pytest.approx([-24.6813579136] * 2)
    # The net filtered 34.3 m³, of which half (sub_part 2) was scanned.
    assert metadata["image-bin-id"].tolist() == ["example_sample/d1_abc"] * 2
    assert metadata["image-bin-volume-liters"].tolist() == pytest.approx([17150.0] * 2)

    # Grayscale instrument: the RGB-encoded JPEG is reduced to one channel
    assert bundle.images[0].shape == (1, 103, 159)


def test_flowcam_pixel_size_is_taken_as_micrometers():
    rules = rules_for_sensor_family("FlowCam VS-IV")
    assert rules.pixel_size_um is not None
    raw = pd.DataFrame(
        {
            "process_pixel": ["0.73", "1.82"],
            "process_software": ["zooprocess_pid_to_ecotaxa_8.03_2021/11/10"] * 2,
        }
    )

    assert rules.pixel_size_um(raw).tolist() == pytest.approx([0.73, 1.82])


def test_unknown_instrument_is_read_at_face_value(ecotaxa_ui_repo: Repository):
    image_set = EcoTaxaImageSet.from_path(
        ecotaxa_ui_repo.path / ZOOSCAN, ecotaxa_ui_repo
    )
    image_set.settings["meta"]["image-set-sensor-family"] = "SomethingElse"
    image_set.settings["meta"]["image-set-sensor"] = "SomethingElse"
    image_set.settings["image-defaults"] = {
        **image_set.settings["image-defaults"],
        "image-pixel-size-um": 5.0,
    }

    (bundle,) = [b for unit in image_set.work_units() for b in unit]

    # Not computed from process_particle_pixel_size_mm
    assert image_set.instrument_rules == InstrumentRules()
    assert bundle.metadata["image-pixel-size-um"].tolist() == [5.0] * 2


def test_zoocam_pixel_size_from_image_defaults(ecotaxa_ui_repo: Repository):
    _, bundles = _read_image_set(ecotaxa_ui_repo, ZOOCAM)

    # Unsplit export: one TSV and one image folder, both named like the export.
    (bundle,) = bundles
    metadata = bundle.metadata

    assert len(metadata) == 3
    # ZooCam has no pixel size in the TSV, it comes from [image-defaults].
    assert metadata["image-pixel-size-um"].tolist() == pytest.approx([10.3] * 3)
    assert metadata["image-name"].iloc[0] == (
        "export__TSV_99901_20240610_1400/CRUISE01_WP2_1_1.jpg"
    )
    assert metadata["image-latitude"].iloc[0] == 55.1234
    assert metadata["image-depth-meters"].iloc[0] == 46.5
    assert bundle.images[0].shape[0] == 1


def test_tsv_is_split_into_chunks(
    ecotaxa_ui_repo: Repository, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("piflib.readers.ecotaxa.CHUNK_OBJECTS", 1)
    _, bundles = _read_image_set(ecotaxa_ui_repo, ZOOSCAN)

    assert [len(b) for b in bundles] == [1, 1]
    assert [b.metadata["image-name"].tolist() for b in bundles] == [
        ["export__TSV_99902_20240610_1400/a_4_tot_1_5.jpg"],
        ["export__TSV_99902_20240610_1400/a_4_tot_1_7.jpg"],
    ]
    assert bundles[1].images[0].shape == (1, 223, 216)


def test_byte_order_mark_and_types_row_are_skipped(
    ecotaxa_ui_repo: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _, (plain,) = _read_image_set(ecotaxa_ui_repo, ZOOSCAN)
    expected = plain.metadata

    def add_bom_and_types_row(tsv: bytes) -> bytes:
        header, _, rows = tsv.partition(b"\n")
        n_columns = header.count(b"\t") + 1
        types_row = b"\t".join([b'"[t]"'] * (n_columns - 1) + [b'"[f]"'])
        return b"\xef\xbb\xbf" + header + b"\n" + types_row + b"\n" + rows

    monkeypatch.setattr("piflib.readers.ecotaxa.CHUNK_OBJECTS", 1)
    bundles = _read_rewritten_copy(
        ecotaxa_ui_repo, ZOOSCAN, add_bom_and_types_row, tmp_path
    )

    assert [len(b) for b in bundles] == [1, 1]
    for column in ["image-name", "image-datetime", "image-pixel-size-um"]:
        values = [value for b in bundles for value in b.metadata[column]]
        assert values == expected[column].tolist()


def test_rows_are_records_not_lines(
    ecotaxa_ui_repo: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A quoted value can contain line breaks, and blank lines are no rows."""
    _, (plain,) = _read_image_set(ecotaxa_ui_repo, ZOOSCAN)
    expected_names = plain.metadata["image-name"].tolist()

    def add_line_break_and_blank_lines(tsv: bytes) -> bytes:
        tsv = tsv.replace(b'"Tomopteridae"', b'"Tomo\npteridae"', 1)
        header, *rows = tsv.rstrip(b"\n").split(b"\n")
        return b"\n".join([header, b"", *rows[:3], b"", b"  ", rows[3], b"", b""])

    monkeypatch.setattr("piflib.readers.ecotaxa.CHUNK_OBJECTS", 1)
    bundles = _read_rewritten_copy(
        ecotaxa_ui_repo, ZOOSCAN, add_line_break_and_blank_lines, tmp_path
    )

    assert [len(b) for b in bundles] == [1, 1]
    metadata = [b.metadata for b in bundles]
    assert [name for m in metadata for name in m["image-name"]] == expected_names
    labels = [a[0]["labels"] for m in metadata for a in m["image-annotations"]]
    assert labels == [["Tomo\npteridae"], ["Tomopteridae"]]
    assert bundles[1].images[0].shape == (1, 223, 216)


def test_compact_and_missing_times_are_read_in_one_bundle(
    ecotaxa_ui_repo: Repository, tmp_path: Path
):
    """EcoTaxa writes dates and times as ``20231026`` and ``140000`` (or ``1400``) too;
    a missing time means noon. The third row is a second image of the second object,
    which is skipped."""

    def use_compact_and_missing_times(tsv: bytes) -> bytes:
        rows = list(csv.reader(io.StringIO(tsv.decode()), delimiter="\t"))
        date, time = rows[0].index("object_date"), rows[0].index("object_time")
        for row, new_time in zip(rows[1:], ["0930", "", "140000"], strict=True):
            row[date] = "20231026"
            row[time] = new_time
        text = io.StringIO()
        csv.writer(text, delimiter="\t", lineterminator="\n").writerows(rows)
        return text.getvalue().encode()

    (bundle,) = _read_rewritten_copy(
        ecotaxa_ui_repo, ZOOSCAN, use_compact_and_missing_times, tmp_path
    )

    assert bundle.metadata["image-datetime"].tolist() == [
        pd.Timestamp("2023-10-26 09:30:00", tz="UTC"),
        pd.Timestamp("2023-10-26 12:00:00", tz="UTC"),
    ]


def _palette_png() -> bytes:
    image = PIL.Image.new("P", (8, 6), color=1)
    image.putpalette([0, 0, 0, 200, 200, 200])
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_palette_image_gives_intensities_not_palette_indices(
    ecotaxa_ui_repo: Repository, tmp_path: Path
):
    (bundle,) = _read_rewritten_copy(
        ecotaxa_ui_repo, ZOOSCAN, lambda tsv: tsv, tmp_path, image=_palette_png()
    )

    assert (bundle.images[0] == 200).all()


def test_bundle_reads_images_again_after_closing(ecotaxa_ui_repo: Repository):
    _, (bundle,) = _read_image_set(ecotaxa_ui_repo, ZOOSCAN)
    bundle.images[0]

    bundle.close()

    assert bundle.images[0].shape == (1, 103, 159)


class _OwnZooScanRules(EcoTaxaImageSet):
    """The way the documentation shows to bring rules of one's own."""

    @functools.cached_property
    def instrument_rules(self) -> InstrumentRules:
        own = InstrumentRules(pixel_size_um=number_in("acq_sub_part"))
        return own.then(rules_for_sensor_family("ZooScan"))


def test_a_registered_subclass_brings_its_own_rules(
    repo_catalog_path: Path, isolate_registrations
):
    isolate_registrations(base._READERS)
    register_reader("ecotaxa_own_rules", _OwnZooScanRules)

    image_set = open_image_set(
        repo_catalog_path / "EcoTaxa_UI" / ZOOSCAN, "ecotaxa_own_rules"
    )
    (bundle,) = [b for unit in image_set.work_units() for b in unit]
    metadata = bundle.metadata

    # The own rule wins, and the family's other rules still apply.
    assert metadata["image-pixel-size-um"].tolist() == [2.0, 2.0]
    assert metadata["image-bin-volume-liters"].tolist() == pytest.approx([17150.0] * 2)


# --- Self-made exports ----------------------------------------------------------

_COLUMNS = [
    "img_file_name",
    "img_rank",
    "object_id",
    "object_lat",
    "object_lon",
    "object_date",
    "object_time",
    "object_depth_min",
    "object_depth_max",
    "object_annotation_status",
    "object_annotation_category",
]

_IMAGE_SET_TOML = """
[meta]
image-set-name = "Self-made export"
image-set-uuid = "4b1e0b8c3a8f4f0e9d7c2a6b5e4d3c21"
image-set-spectral-resolution = "grayscale"

[[meta.image-set-channel]]
name = "Grayscale"
kind = "brightfield"
inverted = false

[image-defaults]
image-pixel-size-um = 10.0
"""


def _row(object_id: str, rank: int = 0) -> list[str]:
    return [
        f"images/{object_id}_{rank}.jpg",
        str(rank),
        object_id,
        "54.1",
        "7.9",
        "2021-06-01",
        "10:00:00",
        "0",
        "10",
        "validated",
        "copepod",
    ]


def _tsv(rows: list[list[str]]) -> str:
    return "".join("\t".join(values) + "\n" for values in [_COLUMNS, *rows])


def _jpeg() -> bytes:
    buf = io.BytesIO()
    PIL.Image.new("L", (8, 6)).save(buf, format="JPEG")
    return buf.getvalue()


def _make_export(
    path: Path, tsvs: dict[str, str], *, extra: tuple[str, ...] = ()
) -> EcoTaxaImageSet:
    """An image set at `path` with an export of `tsvs` (by file name), an image for
    every row, and the files `extra` with junk in them."""
    (path / "raw").mkdir(parents=True)
    (path / "image-set.toml").write_text(_IMAGE_SET_TOML)
    with zipfile.ZipFile(path / "raw" / "export_1_20240101_0000.zip", "w") as z:
        for name, text in tsvs.items():
            z.writestr(f"export/{name}", text)
            for line in text.splitlines()[1:]:
                z.writestr(f"export/{line.split(chr(9))[0]}", _jpeg())
        for name in extra:
            z.writestr(name, b"junk")
    return EcoTaxaImageSet.from_path(path)


def test_only_the_lowest_ranked_image_of_an_object_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("piflib.readers.ecotaxa.CHUNK_OBJECTS", 1)
    rows = [_row("a", 2), _row("a", 1), _row("a", 3), _row("b", 0), _row("b", 1)]
    image_set = _make_export(tmp_path, {"ecotaxa_a.tsv": _tsv(rows)})

    bundles = image_set._bundles

    # The images of an object are not split between bundles either.
    assert [len(b) for b in bundles] == [1, 1]
    assert [b.metadata["image-name"].iloc[0] for b in bundles] == [
        "images/a_1.jpg",
        "images/b_0.jpg",
    ]


def test_resource_forks_of_macos_are_no_tsvs(tmp_path: Path):
    image_set = _make_export(
        tmp_path,
        {"ecotaxa_a.tsv": _tsv([_row("a")])},
        extra=("__MACOSX/export/._ecotaxa_a.tsv",),
    )

    assert [b.tsv_name for b in image_set._bundles] == ["export/ecotaxa_a.tsv"]


def test_export_must_be_unique(tmp_path: Path):
    image_set = _make_export(tmp_path, {"ecotaxa_a.tsv": _tsv([_row("a")])})
    (image_set.data_path / "export_2_20240101_0000.zip").write_bytes(b"")
    with pytest.raises(ValueError, match="found export_1_.*, export_2_"):
        image_set.work_units()

    for export in image_set.data_path.iterdir():
        export.unlink()
    with pytest.raises(ValueError, match="found none"):
        EcoTaxaImageSet.from_path(tmp_path).work_units()
