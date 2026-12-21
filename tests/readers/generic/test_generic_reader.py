import io
import logging
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import PIL.Image
import pytest

import piflib.readers.common.preprocessing as preprocessing_functions
from piflib.core.enums import Shape
from piflib.readers.common.file_trees import Match, Subtree
from piflib.readers.common.utils import (
    preprocessed_metadata_path,
    workunit_name_from_path,
)
from piflib.readers.generic import (
    GenericImageBundle,
    GenericImageSet,
    GenericWorkUnit,
    _discover_image_files,
    _keep_directories_and_archives,
)

logger = logging.getLogger(__name__)


def test_generic_reader(generic_repo):
    with generic_repo:
        found_image_set = False
        logger.info("generic reader: testing repo %s", generic_repo)
        for image_set in generic_repo:
            found_image_set = True
            try:
                with image_set:
                    logger.info("generic reader: testing image set %s", image_set)
                    found_workunit = False
                    for work_unit in image_set.work_units():
                        found_workunit = True
                        with work_unit:
                            found_bundle = False
                            for image_bundle in work_unit:
                                found_bundle = True
                                with image_bundle:
                                    # Access metadata and images
                                    image_bundle.metadata  # check if passes validation
                                    assert len(image_bundle) > 0
                                    assert len(image_bundle.images) > 0
                                    for i in image_bundle.images:
                                        assert image_bundle.images[i] is not None
                                    if (
                                        sel := image_set.settings.get("generic", {})
                                        .get("bundle", {})
                                        .get("meta", {})
                                        .get("fields", {})
                                        .get("select", False)
                                    ):
                                        # only some bundles of a set are
                                        # annotated, and one may lack the column
                                        checked = [
                                            col
                                            for col in sel
                                            if col != "image-annotations"
                                        ]
                                        assert not (
                                            image_bundle.metadata[checked]
                                            .isna()
                                            .all()  # True per column if all-NA
                                            .any()  # True if any column all-NA
                                        )

                            assert found_bundle, "no image bundle found"
                        assert found_workunit, "no workunit found"
            except Exception as e:
                e.add_note(
                    f"Exception occurred for image set '{image_set.settings['meta']['image-set-name']}'.",
                )
                raise e
        assert found_image_set, "no image set found"


def test_generic_reader_metadata_extraction(generic_repo):
    image_set = generic_repo.find("ifcb_class_roi_station_csv")
    with image_set:
        for work_unit in image_set.work_units():
            with work_unit:
                for image_bundle in work_unit:
                    with image_bundle:
                        metadata = image_bundle.metadata
                        assert "image-datetime" in metadata.columns
                        assert "image-annotations" in metadata.columns
                    break


def test_flowcam_mosaic_cropping(generic_repo):
    """Verify FlowCAM mosaic on-the-fly cropping: crop shape, unique image-names,
    glob-exclude, and annotation merge across differently named join columns
    ("Particle ID" in the primary metadata vs "Id" in the LabelChecker export)."""
    found_bundle = False
    image_set = generic_repo.find("flowcam_mosaic_crops")
    with image_set:
        for work_unit in image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    found_bundle = True
                    with bundle:
                        # 2 particles in the CSV, not 1 mosaic TIF
                        assert len(bundle) == 2, (
                            f"expected 2 particles, got {len(bundle)}"
                        )

                        # image-name must be unique per particle
                        names = bundle.metadata["image-name"]
                        assert names.nunique() == 2, (
                            "image-name values must be unique per particle"
                        )

                        # Each cropped image should be (3, 30, 30), not (3, 30, 60)
                        for key in bundle.images:
                            img = bundle.images[key]
                            assert img.shape == (3, 30, 30), (
                                f"expected crop shape (3, 30, 30), got {img.shape}"
                            )

                        metadata = bundle.metadata.sort_values(
                            "image-name"
                        ).reset_index(drop=True)
                        assert "image-annotations" in metadata.columns

                        # Particle ID 1: no LabelTrue entry -> stays unset
                        unlabeled = metadata.iloc[0]["image-annotations"]
                        assert unlabeled is None or (
                            isinstance(unlabeled, float) and pd.isna(unlabeled)
                        )

                        # Particle ID 2: manually validated label, joined via the
                        # differently named "Id" column in LabelChecker
                        labeled = metadata.iloc[1]["image-annotations"]
                        assert labeled == [
                            {
                                "shape": Shape.WHOLE_IMAGE.value,
                                "labels": ["Cyanobacteria_filament"],
                            }
                        ]
    assert found_bundle, "no image bundle found"


def test_flowcam_labelchecker_annotation_merge(generic_repo):
    """Verify LabelChecker's LabelTrue column is merged in as image-annotations,
    joined by Id, and that particles without a manually validated label stay unset."""
    found_bundle = False
    image_set = generic_repo.find("flowcam_labelchecker")
    with image_set:
        for work_unit in image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    found_bundle = True
                    with bundle:
                        metadata = bundle.metadata.sort_values(
                            "image-name"
                        ).reset_index(drop=True)
                        assert "image-annotations" in metadata.columns
                        assert len(metadata) == 2

                        # Id 1: manually validated label -> whole-image annotation
                        labeled = metadata.iloc[0]["image-annotations"]
                        assert labeled == [
                            {
                                "shape": Shape.WHOLE_IMAGE.value,
                                "labels": ["BacAstfor_3192686"],
                            }
                        ]

                        # Id 2: no LabelTrue entry -> stays unset, not an error
                        unlabeled = metadata.iloc[1]["image-annotations"]
                        assert unlabeled is None or (
                            isinstance(unlabeled, float) and pd.isna(unlabeled)
                        )
    assert found_bundle, "no image bundle found"


def test_flowcam_sample_table_preprocessed_annotation_merge(
    repo_catalog_path, dummy_repository
):
    """Verify a FlowCAM per-particle annotation csv (shared across all
    bundles, keyed by "Id") is split per bundle during preprocessing and merged
    in as image-annotations via metadata-location = "preprocessed", joined on
    image-name."""
    image_set_path = repo_catalog_path / "generic" / "flowcam_sample_table_annotations"
    with GenericImageSet.from_path(image_set_path, dummy_repository) as image_set:
        (work_unit,) = image_set.work_units()
        with work_unit:
            # The bundles share the workunit's extracted temp dir, which is cleaned
            # up once `WorkUnit.__iter__` is exhausted, so the iterator is kept
            # alive rather than drained up front.
            bundle_iter = iter(work_unit)
            bundles = {}
            for _ in range(2):
                b = next(bundle_iter)
                bundles[b.bundle_name] = b

            # SMP006 has one labelled particle (Item 1) and one unlabelled (Item 2)
            with bundles["SMP006.2007-02-23.040.B1+D1"] as bundle:
                metadata = bundle.metadata.sort_values("image-name").reset_index(
                    drop=True
                )
                assert "image-annotations" in metadata.columns

                labeled = metadata.iloc[0]["image-annotations"]
                assert labeled == [
                    {"shape": Shape.WHOLE_IMAGE.value, "labels": ["TestLabel1"]}
                ]

                unlabeled = metadata.iloc[1]["image-annotations"]
                assert unlabeled is None or (
                    isinstance(unlabeled, float) and pd.isna(unlabeled)
                )

            # SMP051 has no rows in the annotation csv, so no annotation file; the
            # column is still there for the field mapping to resolve
            with bundles["SMP051.2007-03-08.040.B1+D1"] as bundle:
                metadata = bundle.metadata
                assert "image-annotations" in metadata.columns
                assert metadata["image-annotations"].isna().all()


def test_generic_image_set_constructor_with_empty_config(
    empty_config_image_set_path, dummy_repository
):
    """Verify that GenericImageSet constructor does not fail on empty configuration."""
    image_set = GenericImageSet.from_path(empty_config_image_set_path, dummy_repository)

    assert isinstance(image_set, GenericImageSet)


def test_sample_sheet_depth_stays_positive_down(generic_repo):
    """The deployment sheet gives trap depth positive down, e.g. 20 for 20 m."""
    n_bundles = 0
    image_set = generic_repo.find("geltrap_sample_zips_xlsx")
    with image_set:
        for work_unit in image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        n_bundles += 1
                        assert (bundle.metadata["image-depth-meters"] > 0).all()
    assert n_bundles, "no image bundle found"


def _sample_table_archive(path: Path, csv_name: str, rows: str) -> Path:
    """A FlowCAM sample-table archive: one workunit directory holding one directory per
    bundle, and the shared annotation csv at `csv_name`."""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("WU/S1/S1_1.jpg", b"")
        zf.writestr("WU/S2/S2_1.jpg", b"")
        zf.writestr(csv_name, rows)
    return path


def test_particle_annotations_are_written_only_for_bundles_in_the_archive(
    tmp_path, caplog
):
    archive = _sample_table_archive(
        tmp_path / "samples.zip",
        "WU/annotations.csv",
        "Id,Label,Item,Class\nS1_1,S1,1,a\nS3_1,S3,1,b\nX_1,,1,c\n",
    )

    with caplog.at_level(logging.WARNING):
        preprocessing_functions._split_particle_annotations(
            archive, "WU/annotations.csv", tmp_path
        )

    def annotation_file(bundle: str) -> Path:
        return preprocessed_metadata_path(
            tmp_path, workunit_name_from_path(Path("WU")), bundle, "annotations.csv"
        )

    assert pd.read_csv(annotation_file("S1")).to_dict("records") == [
        {"image-name": "S1_1.jpg", "Class": "a"}
    ]
    assert not annotation_file("S3").exists()
    assert "1 bundle(s) named in 'Label' are not in samples.zip" in caplog.text
    assert "dropping 1 row(s) without the 'Label'" in caplog.text


def test_particle_annotations_matching_no_bundle_are_refused(tmp_path):
    """A csv outside the workunit directory would have its files written where no
    bundle looks for them, and the set converted without a single annotation."""
    archive = _sample_table_archive(
        tmp_path / "samples.zip",
        "annotations.csv",
        "Id,Label,Item,Class\nS1_1,S1,1,a\n",
    )

    with pytest.raises(ValueError, match="none of the 1 bundle"):
        preprocessing_functions._split_particle_annotations(
            archive, "annotations.csv", tmp_path
        )


def _assert_bundles_extracted_one_at_a_time(
    image_set, temp_root: Path, monkeypatch, n_bundles: int
) -> None:
    """Read every bundle of ``image_set`` with temporary directories created
    in ``temp_root``, asserting that while a bundle is read, only its own files
    are on disk, and that ``n_bundles`` bundles were read."""
    with image_set:
        work_units = image_set.work_units()
        monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
        read = 0
        for work_unit in work_units:
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        assert len(bundle.images) > 0
                        assert all(bundle.images[i] is not None for i in bundle.images)
                        # A bundle archive is extracted once more, from where
                        # it was extracted out of the workunit.
                        own = {bundle._on_disk, bundle._actual_path}
                        on_disk = [p for p in temp_root.rglob("*") if p.is_file()]
                        assert on_disk, f"bundle {bundle.bundle_name} was not extracted"
                        foreign = [
                            p
                            for p in on_disk
                            if not any(p == d or d in p.parents for d in own)
                        ]
                        assert not foreign, (
                            f"files besides those of bundle {bundle.bundle_name} "
                            f"are on disk while it is read, e.g. {foreign[0]}"
                        )
                        read += 1
    assert list(temp_root.iterdir()) == []
    assert read == n_bundles


@pytest.mark.parametrize(
    ("image_set_name", "n_bundles"),
    [
        # zip workunits whose bundles are directories
        ("Zooscan", 4),
        # tar.gz workunits whose bundles are tar files
        ("dspc_targz_tar_bundles", 2),
    ],
)
def test_glob_bundles_are_extracted_one_at_a_time(
    generic_repo, tmp_path, monkeypatch, image_set_name, n_bundles
):
    """A workunit archive must never be unpacked as a whole: each bundle is
    extracted on its own and removed again before the next one is read, as
    unpacking large archives exhausts disk space and inodes."""
    _assert_bundles_extracted_one_at_a_time(
        generic_repo.find(image_set_name), tmp_path, monkeypatch, n_bundles
    )


def test_an_unclosed_bundle_is_removed_when_the_next_is_requested(
    generic_repo, tmp_path, monkeypatch
):
    image_set = generic_repo.find("Zooscan")
    with image_set:
        work_unit = image_set.work_units()[0]
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        with work_unit:
            bundles = iter(work_unit)
            first = next(bundles)
            assert first.images[next(iter(first.images))] is not None
            extracted_to = first._actual_path
            assert extracted_to.is_dir()
            next(bundles)
            assert not extracted_to.exists()


def test_a_closed_bundle_is_removed_and_extracted_again_when_read(
    generic_repo, tmp_path, monkeypatch
):
    image_set = generic_repo.find("Zooscan")
    with image_set:
        work_unit = image_set.work_units()[0]
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        with work_unit:
            bundles = iter(work_unit)
            bundle = next(bundles)
            with bundle:
                first = bundle.images[next(iter(bundle.images))]
                assert list(tmp_path.iterdir())
            assert list(tmp_path.iterdir()) == []
            with bundle:
                assert (bundle.images[next(iter(bundle.images))] == first).all()
                assert list(tmp_path.iterdir())
            assert list(tmp_path.iterdir()) == []


def test_bundles_are_reported_under_their_names(generic_repo, tmp_path):
    image_set = generic_repo.find("Zooscan")
    with image_set:
        work_unit = image_set.work_units()[0]
        report = work_unit.write(tmp_path, "slug", 0, 10**6, dry_run=True)
    assert report.bundle_reports is not None
    assert [r.id for r in report.bundle_reports] == [
        "smp_20080401_d016_1",
        "smp_20080401_d025_1",
    ]


@pytest.mark.parametrize("archive_file", ["Zooscan_1", "Zooscan_1.tar"])
def test_the_shared_archive_has_to_be_a_zip(generic_repo, monkeypatch, archive_file):
    image_set = generic_repo.find("Zooscan")
    monkeypatch.setattr(
        image_set,
        "generic_config",
        {
            **image_set.generic_config,
            "format": "archive",
            "archive-file": archive_file,
            "workunits": {"glob": "*"},
        },
    )
    with pytest.raises(ValueError, match="archive-file has to be a zip archive"):
        image_set._create_archive_work_units()


def test_only_directories_and_archives_are_workunits_or_bundles(caplog):
    names = ["b1/", "b2.zip", "b3.tar.gz", "b4.cyz", "README.txt", "meta.csv"]
    matches = [Match(n.rstrip("/"), n.endswith("/")) for n in names]
    with caplog.at_level(logging.WARNING):
        kept = _keep_directories_and_archives(matches)
    assert [m.path for m in kept] == ["b1", "b2.zip", "b3.tar.gz", "b4.cyz"]
    assert "skipping 2 glob matches that are neither" in caplog.text
    b5 = Match("b5.dat", False)
    assert _keep_directories_and_archives([b5], format_type="zip") == [b5]


def _read_bundles(work_unit: GenericWorkUnit) -> list[tuple[str, list[str]]]:
    """Each bundle's name and the image names its metadata lists, after
    loading every image from the bundle's extracted files."""
    bundles = []
    with work_unit:
        for bundle in work_unit:
            with bundle:
                assert all(bundle.images[i] is not None for i in bundle.images)
                bundles.append(
                    (bundle.bundle_name, sorted(bundle.metadata["image-name"]))
                )
    return bundles


def test_bundle_glob_in_a_workunit_that_is_an_archive_in_the_shared_archive(
    generic_repo, tmp_path
):
    image_set = generic_repo.find("Zooscan")
    source = image_set.data_path / "Zooscan_1.zip"
    shared = tmp_path / "shared.zip"
    with zipfile.ZipFile(shared, "w") as zf:
        zf.write(source, "inner/Zooscan_1.zip")

    with image_set:
        image_set.preprocess()
        expected = _read_bundles(GenericWorkUnit(source, image_set, {}))
        assert expected
        nested = GenericWorkUnit(
            shared, image_set, {}, archive_at="inner/Zooscan_1.zip"
        )
        assert _read_bundles(nested) == expected


def _workunit_tar(
    path: Path,
    names: list[str],
    escaping_link: str | None = None,
) -> Path:
    """A tar of empty files ``names``, and if given, a symlink
    ``escaping_link`` pointing out of wherever the tar is extracted to."""
    with tarfile.open(path, "w") as tf:
        for name in names:
            tf.addfile(tarfile.TarInfo(name), io.BytesIO(b""))
        if escaping_link:
            link = tarfile.TarInfo(escaping_link)
            link.type = tarfile.SYMTYPE
            link.linkname = "/etc/passwd"
            tf.addfile(link)
    return path


def test_a_bundle_that_cannot_be_extracted_fails_on_its_own(generic_repo, tmp_path):
    # The "data" extraction filter refuses the link, which fails bundle b2.
    archive = _workunit_tar(
        tmp_path / "workunit.tar", ["b1/x.png", "b3/z.png"], escaping_link="b2/escape"
    )
    work_unit = GenericWorkUnit(archive, generic_repo.find("Zooscan"), {})
    work_unit.bundle_config = {"glob": "*"}
    extracted = {}
    for bundle in work_unit:
        with bundle:
            try:
                extracted[bundle.bundle_name] = bundle._actual_path.is_dir()
            except tarfile.FilterError:
                extracted[bundle.bundle_name] = False
    assert extracted == {"b1": True, "b2": False, "b3": True}


def test_a_tar_workunit_read_as_one_bundle_is_read_from_its_extracted_files(
    generic_repo, tmp_path
):
    archive = _workunit_tar(tmp_path / "cruise_01.tar", ["a/x.png", "a/y.png"])
    work_unit = GenericWorkUnit(archive, generic_repo.find("Zooscan"), {})
    work_unit.bundle_config = {"images": {"extension": ".png"}}
    with work_unit:
        bundles = iter(work_unit)
        with next(bundles) as bundle:
            assert bundle.path == archive
            # The image names are found in the bundle's extracted files.
            assert sorted(bundle.raw_metadata["image-name"]) == ["a/x.png", "a/y.png"]
        assert next(bundles, None) is None


def test_a_bundle_glob_matching_nothing_is_reported(generic_repo, tmp_path, caplog):
    archive = _workunit_tar(tmp_path / "workunit.tar", ["b1/x.png"])
    work_unit = GenericWorkUnit(archive, generic_repo.find("Zooscan"), {})
    work_unit.bundle_config = {"glob": "nothing*"}
    with caplog.at_level(logging.WARNING):
        assert list(work_unit) == []
    assert "glob 'nothing*' matched no bundle" in caplog.text


def test_split_from_preprocessed_streams_the_bundles_preprocessing_wrote(
    generic_repo, generic_repo_path, tmp_path
):
    name = "isiis_jpeg_frame_dirs_geo_3"
    shutil.copytree(generic_repo_path / name, tmp_path / name)
    toml = tmp_path / name / "image-set.toml"
    toml.write_text(
        toml.read_text()
        .replace(
            'args = { variant = "jpeg-frame-dirs" }',
            'args = { variant = "jpeg-frame-dirs", bundles-per-archive = 2 }',
        )
        .replace(
            "[generic.bundle.meta]",
            "[generic.bundle]\nsplit-from-preprocessed = true\n\n[generic.bundle.meta]",
        )
    )
    split_set = GenericImageSet.from_path(tmp_path / name, generic_repo)

    def images_by_workunit(image_set):
        with image_set:
            return {
                wu._workunit_name: _read_bundles(wu) for wu in image_set.work_units()
            }

    split = images_by_workunit(split_set)
    whole = images_by_workunit(generic_repo.find(name))
    assert split.keys() == whole.keys()
    for workunit, bundles in split.items():
        assert len(bundles) == 2
        assert all(images for _, images in bundles)
        assert (
            sorted(i for _, images in bundles for i in images) == whole[workunit][0][1]
        )


def test_split_from_preprocessed_rejects_nested_workunit(generic_repo):
    image_set = generic_repo.find("Zooscan")
    work_unit = GenericWorkUnit(
        image_set.data_path / "Zooscan_1.zip",
        image_set,
        {},
        archive_at="Zooscan_1/",
    )
    work_unit.bundle_config = {"split-from-preprocessed": True}
    with pytest.raises(ValueError, match="not supported for workunits inside"):
        next(iter(work_unit))


def _read_all(image_set) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    metadata, images = [], {}
    with image_set:
        for work_unit in image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        md = bundle.metadata
                        metadata.append(md)
                        for key in bundle.images:
                            images[md.loc[key, "image-name"]] = bundle.images[key]
    columns = ["image-name", "image-datetime", "image-latitude", "image-longitude"]
    return (
        pd.concat(metadata)[columns].sort_values("image-name").reset_index(drop=True),
        images,
    )


# Values the dedicated PlanktonImager reader (internal tools) produces for this data;
# the GPS fix of each image comes from its EXIF GPS time and position.
_PLANKTON_IMAGER_EXPECTED = [
    ("0030+N00000000", "2024-10-15T00:30:00", 55.492360833333336, 15.446545833333333),
    ("0030+N00000001", "2024-10-15T00:30:00", 55.492360833333336, 15.446545833333333),
    ("0030+N00000002", "2024-10-15T00:30:00", 55.492360833333336, 15.446545833333333),
    ("0040+N00000788", "2024-10-15T00:40:05", 55.500513166666664, 15.400849000000001),
    ("0040+N00024233", "2024-10-15T00:43:35", 55.50327716666666, 15.385007),
    ("0040+N00037075", "2024-10-15T00:45:39", 55.50489016666667, 15.375627833333333),
    ("0050+N00016067", "2024-10-15T00:52:39", 55.510179, 15.343823666666667),
    ("0050+N00045791", "2024-10-15T00:57:22", 55.513699, 15.322328666666667),
    ("0050+N00062979", "2024-10-15T00:59:58", 55.515585333333334, 15.310894666666666),
]


def test_plankton_imager_metadata_from_exif_tags(generic_repo):
    metadata, images = _read_all(generic_repo.find("PlanktonImager"))

    expected = pd.DataFrame(
        _PLANKTON_IMAGER_EXPECTED,
        columns=["image-name", "image-datetime", "image-latitude", "image-longitude"],
    )
    expected["image-name"] = (
        "RawImages/pi2.2024-10-15." + expected["image-name"] + ".tif"
    )
    expected["image-datetime"] = pd.to_datetime(expected["image-datetime"], utc=True)
    pd.testing.assert_frame_equal(metadata, expected)
    assert sorted(images) == list(expected["image-name"])


@pytest.mark.parametrize(
    ("meta_config", "shared", "source"),
    [
        ({"metadata-file": "meta.csv"}, "image-latitude", "the tabular metadata"),
        ({"fields": {"image-latitude": "lat"}}, "image-latitude", "the field mappings"),
        (
            {
                "metadata-from-filename": r"(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})_"
                r"(?P<hour>\d{2})(?P<minute>\d{2})"
            },
            "image-datetime",
            "the filenames",
        ),
    ],
)
def test_image_tags_cannot_share_a_field_with_another_source(
    tmp_path, generic_repo, meta_config, shared, source
):
    # the image carries no tags: the conflict is in the configuration
    PIL.Image.new("L", (4, 4)).save(tmp_path / "20200102_0304.jpg")
    pd.DataFrame(
        {"image-name": ["20200102_0304.jpg"], "image-latitude": [53.0]}
    ).to_csv(tmp_path / "meta.csv", index=False)
    bundle = GenericImageBundle(
        Subtree(tmp_path),
        generic_repo.find("PlanktonImager"),
        {
            "images": {"extension": ".jpg"},
            "meta": {"metadata-from-image-tags": True, **meta_config},
        },
    )
    with pytest.raises(
        ValueError, match=rf"\['{shared}'\] would be read from .*{source}"
    ):
        bundle.raw_metadata


def test_discover_image_files_honours_recursive(tmp_path):
    (tmp_path / "RawImages" / "day").mkdir(parents=True)
    for name in ["Background.tif", "RawImages/a.tif", "RawImages/day/b.tif"]:
        (tmp_path / name).touch()

    def found(images_config):
        return sorted(
            str(p.relative_to(tmp_path))
            for p in _discover_image_files(tmp_path, images_config)
        )

    assert found({"extension": ".tif", "glob": "RawImages/*.tif"}) == [
        "RawImages/a.tif"
    ]
    assert found({"extension": ".tif", "glob": "day/*.tif", "recursive": True}) == [
        "RawImages/day/b.tif"
    ]
    assert found({"extension": ".tif", "recursive": False}) == ["Background.tif"]


def test_discover_image_files_returns_files_only(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ["y.jpg", "sub/x.jpg"]:
        (tmp_path / name).touch()

    def found(images_config):
        return [
            p.relative_to(tmp_path).as_posix()
            for p in _discover_image_files(tmp_path, images_config)
        ]

    assert found({"extension": ".jpg"}) == ["sub/x.jpg", "y.jpg"]
    assert found({"extension": ".jpg", "glob": "*", "recursive": True}) == [
        "sub/x.jpg",
        "y.jpg",
    ]


def test_a_field_cannot_come_from_both_the_filenames_and_the_tabular_metadata(
    tmp_path, generic_repo
):
    PIL.Image.new("L", (4, 4)).save(tmp_path / "20200102_0304.png")
    pd.DataFrame(
        {"image-name": ["20200102_0304.png"], "image-datetime": ["2020-01-02"]}
    ).to_csv(tmp_path / "meta.csv", index=False)
    bundle = GenericImageBundle(
        Subtree(tmp_path),
        generic_repo.find("ifcb_class_roi_station_csv"),
        {
            "images": {"extension": ".png"},
            "meta": {
                "metadata-file": "meta.csv",
                "metadata-from-filename": r"(?P<year>\d{4})(?P<month>\d{2})"
                r"(?P<day>\d{2})_(?P<hour>\d{2})(?P<minute>\d{2})",
            },
        },
    )
    with pytest.raises(
        ValueError,
        match=r"\['image-datetime'\] would be read from both the image files and "
        "the tabular metadata",
    ):
        bundle.raw_metadata


def test_a_bundle_without_any_datetime_needs_no_timezone(generic_repo):
    bundle = GenericImageBundle(
        Subtree(Path()), generic_repo.find("PlanktonImager"), {"meta": {}}
    )
    bundle.__dict__["raw_metadata"] = pd.DataFrame(
        {"image-name": ["a.tif"], "image-datetime": [pd.NaT]}
    )
    datetimes = bundle._metadata["image-datetime"]
    assert datetimes.isna().all()
    assert str(datetimes.dtype) == "datetime64[ns, UTC]"
