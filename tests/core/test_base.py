import pathlib
from datetime import time
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import tomlkit

from piflib.core import Repository, RepositoryCatalog, open_image_set
from piflib.core.base import (
    FilesystemObject,
    ImageSet,
    Settings,
    processed_settings_path,
    raw_settings_path,
)
from piflib.readers.generic import GenericImageSet


def test_locking(tmp_path: pathlib.Path):
    """Test that locking works as expected."""

    # Test lock with a directory
    tmp_dir = tmp_path / "dir"
    tmp_dir.mkdir()
    with FilesystemObject(tmp_dir).lock():
        # Trying to lock the same path again should raise an error
        with pytest.raises(OSError):
            with FilesystemObject(tmp_dir).lock():
                pass

    # Test lock with a file
    tmp_file = tmp_path / "file.txt"
    tmp_file.touch()

    with FilesystemObject(tmp_file).lock():
        # Trying to lock the same path again should raise an error
        with pytest.raises(OSError):
            with FilesystemObject(tmp_file).lock():
                pass


def test_repository_catalog_find(
    dummy_repository_catalog: RepositoryCatalog, dummy_repository: Repository
):
    """Test that a repository can be found in the catalog."""
    repo_name = dummy_repository.path.name

    # Find the repository by name
    found_repository = dummy_repository_catalog.find(repo_name)

    # Check if the found repository matches the created one
    assert found_repository.path == dummy_repository.path

    with pytest.raises(FileNotFoundError):
        # Try to find a non-existent repository
        dummy_repository_catalog.find("non_existent_repository")


def test_generic_image_set_creation(dummy_repository, dummy_image_set_settings):
    """Test that a generic image set can be created."""

    GenericImageSet.create_at(
        dummy_repository.path / "dummy-image-set",
        dummy_repository,
        dummy_image_set_settings,
    )
    with open(dummy_repository.path / "dummy-image-set" / "image-set.toml") as f:
        settings = tomlkit.load(f)
    assert settings.get("meta", {}).get("image-set-name") == "dummy-image-set"


def test_no_metadata_image_set(dummy_repository):
    """Test that an image set with no metadata can be instantiated."""

    # Create a truly empty image set
    image_set_dir = dummy_repository.path / "no-metadata-image-set"
    image_set_dir.mkdir()
    image_set_dir.joinpath("image-set.toml").touch()

    # Load the image set
    image_set = dummy_repository.find("no-metadata-image-set")
    assert isinstance(image_set, GenericImageSet)


def test_raw_data_is_not_read_from_json_settings(dummy_repository: Repository):
    """Raw settings are TOML only; a JSON one, as processed data has, is not read."""
    image_set_path = next(iter(dummy_repository)).path
    toml_path = raw_settings_path(image_set_path, ImageSet.SETTINGS_FILE_STEM)
    Settings(toml_path).save(
        processed_settings_path(image_set_path, ImageSet.SETTINGS_FILE_STEM)
    )
    toml_path.unlink()

    assert not dummy_repository.processed
    assert not list(dummy_repository)
    with pytest.raises(FileNotFoundError):
        open_image_set(image_set_path, "generic")


def test_a_catalog_with_both_raw_and_processed_settings_is_refused(
    dummy_repository_catalog: RepositoryCatalog,
):
    path = dummy_repository_catalog.path
    stem = RepositoryCatalog.SETTINGS_FILE_STEM
    Settings(raw_settings_path(path, stem)).save(processed_settings_path(path, stem))

    with pytest.raises(ValueError, match="both"):
        RepositoryCatalog(path)


def test_a_repository_created_in_a_processed_catalog_has_json_settings(
    tmp_path: pathlib.Path,
):
    catalog = RepositoryCatalog.create_at(tmp_path, {}, processed=True)

    repository = Repository.create_at(
        tmp_path / "repo", catalog, {"meta": {"repository-type": "pif"}}
    )

    assert repository.settings.path.suffix == ".json"
    assert [member.path for member in RepositoryCatalog(tmp_path)] == [repository.path]


def test_json_settings_refuse_nan(tmp_path: pathlib.Path):
    """JSON has no NaN; Python's json would write one anyway, as invalid JSON."""
    path = tmp_path / "image-set.json"

    with pytest.raises(ValueError, match="meta.image-set-num-items is nan"):
        Settings(path, {"meta": {"image-set-num-items": float("nan")}}).save()

    assert not path.exists()


@pytest.mark.parametrize("suffix", [".json", ".toml"])
def test_settings_interrupted_while_saving_keep_the_previous_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, suffix: str
):
    """A save killed halfway, or read by another process halfway, must not leave a
    truncated settings file that cannot be read."""
    path = tmp_path / f"repository-catalog{suffix}"
    Settings(path, {"meta": {"name": "old"}}).save()
    write_text = pathlib.Path.write_text

    def write_half_and_die(self: pathlib.Path, text: str, *args, **kwargs):
        write_text(self, text[: len(text) // 2], *args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(pathlib.Path, "write_text", write_half_and_die)
    with pytest.raises(KeyboardInterrupt):
        Settings(path, {"meta": {"name": "new" * 100}}).save()
    monkeypatch.undo()

    assert Settings(path)["meta"] == {"name": "old"}
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_include_exclude(
    dummy_repository_catalog: RepositoryCatalog,
    dummy_repository: Repository,
    dummy_image_set_settings: dict[str, Any],
):
    # Create a hierarchy of repositories and image sets
    for i in range(5):
        repo_name = f"repo_{i}"
        repository = dummy_repository.create_at(
            dummy_repository_catalog.path / repo_name,
            dummy_repository_catalog,
            dummy_repository.settings,
        )

        for j in range(5):
            settings = dummy_image_set_settings.copy()
            settings["meta"]["image-set-name"] = f"image_set_{j}"
            GenericImageSet.create_at(
                repository.path / f"image_set_{j}",
                repository,
                settings,
            )

    # Test `*/...`
    dummy_repository_catalog.inclusion_patterns = ["*/image_set_1"]
    dummy_repository_catalog.exclusion_patterns = []

    for repo in dummy_repository_catalog:
        for image_set in repo:
            assert image_set.path.name == "image_set_1", (
                f"Unexpected {image_set.path.name}"
            )

    # Test individual repo name
    dummy_repository_catalog.inclusion_patterns = ["repo_1"]
    dummy_repository_catalog.exclusion_patterns = []

    for repo in dummy_repository_catalog:
        assert repo.path.name == "repo_1", f"Unexpected {repo.path.name}"
        n_image_sets = sum(1 for _ in repo)
        assert n_image_sets == 5, f"Unexpected number of image sets: {n_image_sets}"

    # Test individual image set name (fully qualified)
    dummy_repository_catalog.inclusion_patterns = ["repo_1/image_set_1"]
    dummy_repository_catalog.exclusion_patterns = []

    for repo in dummy_repository_catalog:
        assert repo.path.name == "repo_1", f"Unexpected {repo.path.name}"
        for image_set in repo:
            assert image_set.path.name == "image_set_1", (
                f"Unexpected {image_set.path.name}"
            )

    # Test `**/...`
    dummy_repository_catalog.inclusion_patterns = ["**/image_set_1"]
    dummy_repository_catalog.exclusion_patterns = []

    n_image_sets_found = 0
    for repo in dummy_repository_catalog:
        for image_set in repo:
            assert image_set.path.name == "image_set_1", (
                f"Unexpected {image_set.path.name}"
            )
            n_image_sets_found += 1
    assert n_image_sets_found == 5, (
        f"Unexpected number of image sets: {n_image_sets_found}"
    )

    # Show that matching goes from left to right, so with just an image set name,
    # we won't find anything.
    dummy_repository_catalog.inclusion_patterns = ["image_set_1"]
    dummy_repository_catalog.exclusion_patterns = []

    n_image_sets_found = sum(
        1 for repo in dummy_repository_catalog for image_set in repo
    )

    assert n_image_sets_found == 0


def test_members_view_is_lazy_and_iterable(dummy_repository):
    """Test that members() returns a lazy, sized view over members."""
    n_already_existing = len(dummy_repository.members())
    # Create a few image sets to iterate over.
    for i in range(3):
        image_set_name = f"members-view-{i}"
        GenericImageSet.create_at(
            dummy_repository.path / image_set_name,
            dummy_repository,
            {"meta": {"image-set-name": image_set_name}},
        )

    dummy_repository._create_member_from_path = Mock(
        wraps=dummy_repository._create_member_from_path
    )

    members_view = dummy_repository.members()

    # Building the view and asking for its size should not instantiate members.
    assert len(members_view) == n_already_existing + 3
    assert dummy_repository._create_member_from_path.call_count == 0

    # Members are instantiated only when iterating over the promises.
    members = list(members_view)
    assert len(members) == n_already_existing + 3
    assert all(isinstance(member, ImageSet) for member in members)
    assert (
        dummy_repository._create_member_from_path.call_count == n_already_existing + 3
    )


def test_solartime(zooscan_image_set):
    found_bundle = False
    with zooscan_image_set:
        for work_unit in zooscan_image_set.work_units():
            with work_unit:
                for image_bundle in work_unit:
                    found_bundle = True
                    with image_bundle:
                        # 13:01 UTC on 6 Dec 2012 at 140.3 degrees east: 9 h 21 min
                        # ahead by longitude, and the sundial is about 9 min ahead of
                        # the clock in early December.
                        solartime = image_bundle.metadata.at[1, "image-solartime"]
                        assert (
                            time(hour=22, minute=30, second=53)
                            < solartime
                            < time(hour=22, minute=31, second=3)
                        )
                        # stored with "[s]" precision; the stored type is
                        # `time32[ms]` only because parquet has no seconds one
                        assert solartime.microsecond == 0
    assert found_bundle


def test_items_pairs_each_metadata_row_with_its_image(zooscan_image_set):
    with zooscan_image_set:
        expected = []
        for work_unit in zooscan_image_set.work_units():
            with work_unit:
                for bundle in work_unit:
                    with bundle:
                        for key, row in bundle.metadata.iterrows():
                            expected.append((row["image-name"], bundle.images[key]))
        actual = [
            (row["image-name"], image) for row, image in zooscan_image_set.items()
        ]
    assert len(actual) == len(expected) > 0
    for (name, image), (expected_name, expected_image) in zip(actual, expected):
        assert name == expected_name
        assert image.ndim == 3
        np.testing.assert_array_equal(image, expected_image)


def test_toml_keep_comments(tmp_path: pathlib.Path):
    path = tmp_path / "test.toml"
    path.write_text("# this is a comment\na = 42")
    settings = Settings(path)
    settings["b"] = 1337
    settings.save()
    text = path.read_text()
    assert text == "# this is a comment\na = 42\nb = 1337\n"


def test_toml_removed_section_takes_the_comment_above_it(tmp_path: pathlib.Path):
    path = tmp_path / "test.toml"
    path.write_text(
        "# file comment\n"
        "[meta]\n"
        "name = 1  # about name\n"
        "# inside meta\n"
        "\n"
        "# about dropped\n"
        "[dropped]\n"
        "# inside dropped\n"
        "x = 1\n"
        "\n"
        "[kept]\n"
        "# inside kept\n"
        "y = 2\n"
    )
    settings = Settings(path)
    out = tmp_path / "out.toml"

    Settings(path, {k: v for k, v in settings.items() if k != "dropped"}).save(out)

    assert out.read_text() == (
        "# file comment\n"
        "[meta]\n"
        "name = 1  # about name\n"
        "# inside meta\n"
        "\n"
        "[kept]\n"
        "# inside kept\n"
        "y = 2\n"
    )


def test_toml_removed_key_takes_the_comment_above_it(tmp_path: pathlib.Path):
    path = tmp_path / "test.toml"
    path.write_text("a = 1\n# about b\nb = 2\n# about c\nc = 3\n")
    settings = Settings(path)
    del settings["b"]

    settings.save()

    assert path.read_text() == "a = 1\n# about c\nc = 3\n"
