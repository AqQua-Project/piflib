import slugify

from piflib.core import Repository, Settings, open_image_set
from piflib.core.base import UnknownRepositoryTypeError
from piflib.core.status import Status
from piflib.readers.generic import GenericImageSet

import pytest


def _parquet_names(directory):
    return sorted(p.name for p in directory.glob("*.parquet"))


def test_open_image_set_needs_no_repository(dummy_image_set):
    image_set = open_image_set(dummy_image_set.path, "generic")

    assert isinstance(image_set, GenericImageSet)
    assert image_set.repository is None


def test_open_image_set_rejects_unknown_reader(dummy_image_set):
    with pytest.raises(UnknownRepositoryTypeError, match="Unknown reader 'nope'"):
        open_image_set(dummy_image_set.path, "nope")


def test_standalone_image_set_is_written(dummy_image_set, tmp_path):
    with open_image_set(dummy_image_set.path, "generic") as image_set:
        report = image_set.write_to(tmp_path / "out")

    assert report.status == Status.SUCCESS
    assert _parquet_names(tmp_path / "out")


@pytest.mark.parametrize("subdirectory", [".", "converted"])
def test_write_to_refuses_a_destination_inside_the_image_set(
    dummy_image_set, subdirectory
):
    settings_path = dummy_image_set.path / "image-set.toml"
    settings_before = settings_path.read_text()

    with open_image_set(dummy_image_set.path, "generic") as image_set:
        with pytest.raises(ValueError, match="into itself"):
            image_set.write_to(dummy_image_set.path / subdirectory)

    assert settings_path.read_text() == settings_before
    assert not (dummy_image_set.path / subdirectory / "reports").exists()


def test_write_to_checks_the_number_of_workers_before_writing(
    dummy_image_set, tmp_path
):
    with open_image_set(dummy_image_set.path, "generic") as image_set:
        with pytest.raises(ValueError, match="n_workers"):
            image_set.write_to(tmp_path / "out", n_workers=0)

    assert not (tmp_path / "out").exists()


def test_write_to_accepts_a_string_path(dummy_image_set, tmp_path):
    with open_image_set(dummy_image_set.path, "generic") as image_set:
        image_set.write_to(str(tmp_path / "out"))

    assert _parquet_names(tmp_path / "out")


def test_standalone_output_names_only_lack_the_repository_prefix(
    dummy_image_set, tmp_path
):
    repository_slug = slugify.slugify(
        dummy_image_set.repository.settings["meta"]["repository-name"]
    )
    dummy_image_set.write_to(tmp_path / "with-parent")
    with open_image_set(dummy_image_set.path, "generic") as image_set:
        image_set.write_to(tmp_path / "standalone")

    with_parent = _parquet_names(tmp_path / "with-parent")
    assert all(name.startswith(f"{repository_slug}-") for name in with_parent)
    assert _parquet_names(tmp_path / "standalone") == [
        name.removeprefix(f"{repository_slug}-") for name in with_parent
    ]


def test_write_keeps_the_path_relative_to_the_source_root(dummy_image_set, tmp_path):
    dummy_image_set.write(dummy_image_set.path.parent, tmp_path, 0)

    assert _parquet_names(tmp_path / dummy_image_set.path.name)


def test_only_an_image_set_with_a_parent_inherits_repository_defaults(
    dummy_image_set, tmp_path
):
    default = {"image-set-region": "Baltic Sea"}
    repository = Repository(
        tmp_path,
        Settings(
            tmp_path / "repository.toml",
            data={
                "meta": {"repository-name": "defaults"},
                "image-set-defaults": default,
            },
        ),
    )

    with_parent = GenericImageSet.from_path(dummy_image_set.path, repository)
    standalone = open_image_set(dummy_image_set.path, "generic")

    assert with_parent.settings["meta"]["image-set-region"] == "Baltic Sea"
    assert "image-set-region" not in standalone.settings["meta"]
