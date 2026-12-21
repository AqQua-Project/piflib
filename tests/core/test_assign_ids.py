import uuid
from pathlib import Path

import pytest
import tomlkit

from piflib.core import (
    Repository,
    RepositoryCatalog,
    Settings,
    assign_ids,
    lmdb_key_initial,
)
from piflib.core.base import ImageSet, raw_settings_path

ALPHA_UUID = "a1fa0000000000000000000000000000"
A1_UUID = "a1000000000000000000000000000000"
B1_UUID = "b1000000000000000000000000000000"


def _write_toml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomlkit.dumps(data))


def _read_toml(path: Path) -> dict:
    return tomlkit.loads(path.read_text()).unwrap()


def _image_set(repository_path: Path, name: str, image_set_uuid: str | None) -> None:
    meta = {"image-set-name": name}
    if image_set_uuid is not None:
        meta["image-set-uuid"] = image_set_uuid
    _write_toml(
        raw_settings_path(repository_path / name, ImageSet.SETTINGS_FILE_STEM),
        {"meta": meta},
    )


@pytest.fixture
def catalog_path(tmp_path) -> Path:
    """A raw catalog in which only repository ``alpha`` and its image set ``a1``
    have IDs, and image set ``a2`` has no UUID yet."""
    root = tmp_path / "catalog"
    _write_toml(
        raw_settings_path(root, RepositoryCatalog.SETTINGS_FILE_STEM),
        {"repository-ids": {ALPHA_UUID: 3}},
    )
    _write_toml(
        raw_settings_path(root / "alpha", Repository.SETTINGS_FILE_STEM),
        {
            "meta": {
                "repository-name": "alpha",
                "repository-type": "null",
                "repository-uuid": ALPHA_UUID,
            },
            "image-set-defaults": {"image-set-copyright": "Alpha"},
            "image-set-ids": {A1_UUID: 5},
        },
    )
    _image_set(root / "alpha", "a1", A1_UUID)
    _image_set(root / "alpha", "a2", None)
    _write_toml(
        raw_settings_path(root / "beta", Repository.SETTINGS_FILE_STEM),
        {"meta": {"repository-name": "beta", "repository-type": "null"}},
    )
    _image_set(root / "beta", "b1", B1_UUID)
    _image_set(root / "beta", "b2", "b2000000000000000000000000000000")
    return root


def _settings_files(root: Path) -> dict[Path, str]:
    return {path: path.read_text() for path in sorted(root.rglob("*.toml"))}


def test_new_ids_count_on_and_existing_ones_stay(catalog_path):
    assigned = assign_ids(RepositoryCatalog(catalog_path))

    beta_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, "beta").hex
    assert _read_toml(catalog_path / "repository-catalog.toml")["repository-ids"] == {
        ALPHA_UUID: 3,
        beta_uuid: 4,
    }
    alpha = _read_toml(catalog_path / "alpha" / "repository.toml")
    a2_uuid = _read_toml(catalog_path / "alpha" / "a2" / "image-set.toml")["meta"][
        "image-set-uuid"
    ]
    assert alpha["image-set-ids"] == {A1_UUID: 5, a2_uuid: 6}
    beta = _read_toml(catalog_path / "beta" / "repository.toml")
    assert beta["image-set-ids"] == {
        B1_UUID: 0,
        "b2000000000000000000000000000000": 1,
    }
    assert assigned == {
        catalog_path / "alpha" / "a2": 6,
        catalog_path / "beta": 4,
        catalog_path / "beta" / "b1": 0,
        catalog_path / "beta" / "b2": 1,
    }


def test_the_repository_uuid_is_saved(catalog_path):
    """Otherwise it would be derived from the repository name, and renaming the
    repository would lose its ID."""
    assign_ids(RepositoryCatalog(catalog_path))

    meta = _read_toml(catalog_path / "beta" / "repository.toml")["meta"]
    assert meta["repository-uuid"] == uuid.uuid5(uuid.NAMESPACE_DNS, "beta").hex


def test_a_new_image_set_uuid_is_saved_without_the_repository_defaults(
    catalog_path,
):
    assign_ids(RepositoryCatalog(catalog_path))

    meta = _read_toml(catalog_path / "alpha" / "a2" / "image-set.toml")["meta"]
    assert set(meta) == {"image-set-name", "image-set-uuid"}
    assert uuid.UUID(meta["image-set-uuid"])


def test_assigning_again_changes_nothing(catalog_path):
    assign_ids(RepositoryCatalog(catalog_path))
    before = _settings_files(catalog_path)

    assert assign_ids(RepositoryCatalog(catalog_path)) == {}
    assert _settings_files(catalog_path) == before


def test_a_dry_run_writes_nothing(catalog_path):
    before = _settings_files(catalog_path)

    assigned = assign_ids(RepositoryCatalog(catalog_path), dry_run=True)

    assert catalog_path / "beta" in assigned
    assert _settings_files(catalog_path) == before


def test_the_catalog_in_memory_has_the_new_ids_for_converting_it(catalog_path):
    catalog = RepositoryCatalog(catalog_path)
    assign_ids(catalog)

    assert len(catalog.settings["repository-ids"]) == 2


def test_new_ids_do_not_fill_gaps(catalog_path):
    """An ID that was taken out of the table may still be in converted data."""
    assign_ids(RepositoryCatalog(catalog_path, inclusion_patterns=["alpha"]))

    alpha = _read_toml(catalog_path / "alpha" / "repository.toml")
    assert sorted(alpha["image-set-ids"].values()) == [5, 6]


def test_only_the_selected_members_get_ids(catalog_path):
    assigned = assign_ids(RepositoryCatalog(catalog_path, exclusion_patterns=["beta"]))

    assert list(assigned) == [catalog_path / "alpha" / "a2"]
    assert "image-set-ids" not in _read_toml(catalog_path / "beta" / "repository.toml")


def _add_image_set_named_a2(root: Path) -> None:
    _write_toml(
        raw_settings_path(root / "beta" / "b3", ImageSet.SETTINGS_FILE_STEM),
        {"meta": {"image-set-name": "a2"}},
    )


def _add_image_set_with_the_uuid_of_a1(root: Path) -> None:
    _image_set(root / "beta", "b3", A1_UUID)


def _add_image_set_without_name(root: Path) -> None:
    _write_toml(
        raw_settings_path(root / "beta" / "b3", ImageSet.SETTINGS_FILE_STEM),
        {"meta": {"image-set-uuid": "b3000000000000000000000000000000"}},
    )


def _copy_repository_alpha(root: Path) -> None:
    """A second repository with the name and UUID of alpha."""
    path = raw_settings_path(root / "alpha2", Repository.SETTINGS_FILE_STEM)
    path.parent.mkdir()
    path.write_text((root / "alpha" / "repository.toml").read_text())


def _drop_the_name_of_beta(root: Path) -> None:
    _write_toml(
        root / "beta" / "repository.toml", {"meta": {"repository-type": "null"}}
    )


def _add_to_table(root: Path, settings_file: str, table: str, value) -> None:
    path = root / settings_file
    settings = _read_toml(path)
    settings[table]["c0000000000000000000000000000000"] = value
    _write_toml(path, settings)


def _let_the_ids_run_out(root: Path) -> None:
    _write_toml(
        root / "repository-catalog.toml",
        {"repository-ids": {ALPHA_UUID: RepositoryCatalog.MAX_REPO_ID - 1}},
    )


@pytest.mark.parametrize(
    ("break_catalog", "message"),
    [
        (_add_image_set_named_a2, "image set name 'a2' is shared"),
        (_add_image_set_with_the_uuid_of_a1, f"image set UUID '{A1_UUID}' is shared"),
        (_add_image_set_without_name, "sets no meta.image-set-name"),
        (_copy_repository_alpha, "repository name 'alpha' is shared"),
        (_copy_repository_alpha, f"repository UUID '{ALPHA_UUID}' is shared"),
        (_drop_the_name_of_beta, "sets no meta.repository-name"),
        (
            lambda root: _add_to_table(
                root, "alpha/repository.toml", "image-set-ids", 5
            ),
            r"assigns the IDs \[5\] more than once",
        ),
        (
            lambda root: _add_to_table(
                root, "repository-catalog.toml", "repository-ids", 3
            ),
            r"assigns the IDs \[3\] more than once",
        ),
        (_let_the_ids_run_out, "have to stay below"),
    ],
)
def test_nothing_is_written_if_ids_cannot_be_assigned(
    catalog_path, break_catalog, message
):
    break_catalog(catalog_path)
    before = _settings_files(catalog_path)

    with pytest.raises(ValueError, match=message):
        assign_ids(RepositoryCatalog(catalog_path))
    assert _settings_files(catalog_path) == before


@pytest.mark.parametrize("value", [-1, 1.5, True, "3"])
def test_existing_ids_have_to_be_integers_of_at_least_0(catalog_path, value):
    _add_to_table(catalog_path, "alpha/repository.toml", "image-set-ids", value)
    before = _settings_files(catalog_path)

    with pytest.raises(ValueError, match="no integers of at least 0"):
        assign_ids(RepositoryCatalog(catalog_path))
    assert _settings_files(catalog_path) == before


def test_new_ids_follow_the_paths(catalog_path):
    for name in ["c", "a", "b"]:
        _image_set(catalog_path / "beta", name, None)

    assigned = assign_ids(RepositoryCatalog(catalog_path, inclusion_patterns=["beta"]))

    beta = catalog_path / "beta"
    assert [assigned[beta / name] for name in ["a", "b", "b1", "b2", "c"]] == [
        0,
        1,
        2,
        3,
        4,
    ]


def test_a_repository_without_image_sets_gets_an_empty_table(catalog_path):
    """Converting a catalog stops at a repository without ``[image-set-ids]``."""
    _write_toml(
        raw_settings_path(catalog_path / "gamma", Repository.SETTINGS_FILE_STEM),
        {"meta": {"repository-name": "gamma", "repository-type": "null"}},
    )

    assign_ids(RepositoryCatalog(catalog_path))

    assert _read_toml(catalog_path / "gamma" / "repository.toml")["image-set-ids"] == {}


def test_an_empty_image_set_uuid_is_replaced(catalog_path):
    _image_set(catalog_path / "beta", "b3", "")

    assign_ids(RepositoryCatalog(catalog_path))

    meta = _read_toml(catalog_path / "beta" / "b3" / "image-set.toml")["meta"]
    assert uuid.UUID(meta["image-set-uuid"])
    beta = _read_toml(catalog_path / "beta" / "repository.toml")
    assert "" not in beta["image-set-ids"]


def test_a_repository_on_its_own_gets_image_set_ids(catalog_path):
    path = catalog_path / "beta"
    repository = Repository(
        path, Settings(raw_settings_path(path, Repository.SETTINGS_FILE_STEM))
    )

    assert assign_ids(repository) == {path / "b1": 0, path / "b2": 1}
    assert repository.settings["image-set-ids"] == {
        B1_UUID: 0,
        "b2000000000000000000000000000000": 1,
    }
    meta = _read_toml(path / "repository.toml")["meta"]
    assert meta["repository-uuid"] == uuid.uuid5(uuid.NAMESPACE_DNS, "beta").hex


def test_processed_data_gets_no_ids(processed_repository_catalog):
    with pytest.raises(ValueError, match="processed data"):
        assign_ids(processed_repository_catalog)


def test_lmdb_key_initial_is_where_the_catalog_conversion_starts_an_image_set():
    assert lmdb_key_initial(0, 0) == 0
    assert lmdb_key_initial(2, 3) == 2 * 2**49 + 3 * 2**32
    assert lmdb_key_initial(0, Repository.MAX_IMAGE_SET_ID - 1) < lmdb_key_initial(1, 0)


@pytest.mark.parametrize(
    ("repository_id", "image_set_id"),
    [
        (-1, 0),
        (RepositoryCatalog.MAX_REPO_ID, 0),
        (0, -1),
        (0, Repository.MAX_IMAGE_SET_ID),
    ],
)
def test_lmdb_key_initial_refuses_ids_out_of_range(repository_id, image_set_id):
    with pytest.raises(ValueError, match="out of range"):
        lmdb_key_initial(repository_id, image_set_id)
