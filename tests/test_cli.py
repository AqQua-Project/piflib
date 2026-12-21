from types import SimpleNamespace

import pytest

from piflib.cli import main
from piflib.core import ImageSet, Repository, Settings, lmdb_key_initial
from piflib.core.base import raw_settings_path
from piflib.core.status import Status
from piflib.readers import generic


def _parquets(directory):
    return sorted(directory.glob("*.parquet"))


def test_convert_writes_the_image_set(dummy_image_set, tmp_path, capsys):
    exit_code = main(
        [
            "convert",
            str(dummy_image_set.path),
            "--reader",
            "generic",
            "--out",
            str(tmp_path / "out"),
        ]
    )

    assert exit_code == 0
    assert _parquets(tmp_path / "out")
    assert capsys.readouterr().out.startswith("success: ")


def test_converting_again_counts_as_success(dummy_image_set, tmp_path, capsys):
    args = [
        "convert",
        str(dummy_image_set.path),
        "--reader",
        "generic",
        "--out",
        str(tmp_path / "out"),
    ]
    assert main(args) == 0
    capsys.readouterr()

    assert main(args) == 0
    assert capsys.readouterr().out.startswith("skipped: ")


def test_dry_run_writes_nothing(dummy_image_set, tmp_path):
    exit_code = main(
        [
            "convert",
            str(dummy_image_set.path),
            "--reader",
            "generic",
            "--out",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert not _parquets(tmp_path / "out")


def test_invalid_image_set_settings_are_reported_without_traceback(tmp_path, capsys):
    image_set_path = tmp_path / "broken"
    image_set_path.mkdir()
    (image_set_path / "image-set.toml").write_text(
        '[meta]\nimage-set-name = "broken"\n'
    )

    exit_code = main(
        [
            "convert",
            str(image_set_path),
            "--reader",
            "generic",
            "--out",
            str(tmp_path / "out"),
        ]
    )

    assert exit_code == 1
    assert "error: Could not validate settings" in capsys.readouterr().err


def test_directory_without_image_set_toml_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["convert", str(tmp_path), "--reader", "generic", "--out", str(tmp_path)])

    assert exc_info.value.code == 2
    assert "image-set.toml" in capsys.readouterr().err


@pytest.mark.parametrize("reader", ["nope", "null"])
def test_unknown_or_unconvertible_reader_is_a_usage_error(tmp_path, reader):
    with pytest.raises(SystemExit) as exc_info:
        main(["convert", str(tmp_path), "--reader", reader, "--out", str(tmp_path)])

    assert exc_info.value.code == 2


@pytest.mark.parametrize("out", [".", "converted"])
def test_output_inside_the_image_set_is_a_usage_error(dummy_image_set, out):
    settings_path = dummy_image_set.path / "image-set.toml"
    settings_before = settings_path.read_text()

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "convert",
                str(dummy_image_set.path),
                "--reader",
                "generic",
                "--out",
                str(dummy_image_set.path / out),
            ]
        )

    assert exc_info.value.code == 2
    assert settings_path.read_text() == settings_before
    assert not (dummy_image_set.path / "reports").exists()
    assert not (dummy_image_set.path / out / "reports").exists()


def test_no_workers_is_a_usage_error_that_writes_nothing(dummy_image_set, tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "convert",
                str(dummy_image_set.path),
                "--reader",
                "generic",
                "--out",
                str(tmp_path / "out"),
                "-w",
                "0",
            ]
        )

    assert exc_info.value.code == 2
    assert not (tmp_path / "out").exists()


def test_a_faulty_plugin_is_reported_without_traceback(
    install_packages, dummy_image_set, tmp_path, capsys
):
    install_packages(generic._PREPROCESSING, "pkg-c", broken="no_such_module:func")
    dummy_image_set.settings["generic"]["preprocessing"] = {
        "func": "broken",
        "in-files": {},
        "args": {},
    }
    dummy_image_set.settings.save()

    exit_code = main(
        [
            "convert",
            str(dummy_image_set.path),
            "--reader",
            "generic",
            "--out",
            str(tmp_path / "out"),
        ]
    )

    assert exit_code == 1
    assert (
        "error: Cannot load the installed preprocessing function 'broken'"
        in capsys.readouterr().err
    )


def _convert_args(image_set, tmp_path, *options):
    return [
        "convert",
        str(image_set.path),
        "--reader",
        "generic",
        "--out",
        str(tmp_path / "out"),
        *options,
    ]


@pytest.fixture
def converted_key(monkeypatch):
    """The ``lmdb_key_initial`` that ``piflib convert`` converts with."""
    keys = []

    def write_to(self, dst_path, lmdb_key_initial=0, **kwargs):
        keys.append(lmdb_key_initial)
        return SimpleNamespace(status=Status.SUCCESS, num_samples_converted=0)

    monkeypatch.setattr(ImageSet, "write_to", write_to)
    return keys


def test_convert_starts_the_keys_where_the_catalog_would(
    dummy_image_set, tmp_path, converted_key
):
    args = _convert_args(
        dummy_image_set, tmp_path, "--repository-id", "2", "--image-set-id", "3"
    )

    assert main(args) == 0
    assert converted_key == [lmdb_key_initial(2, 3)]


def test_convert_takes_repository_0_by_default(
    dummy_image_set, tmp_path, converted_key
):
    assert main(_convert_args(dummy_image_set, tmp_path, "--image-set-id", "3")) == 0
    assert converted_key == [lmdb_key_initial(0, 3)]


@pytest.mark.parametrize(
    "options",
    [
        ["--repository-id", "1"],
        ["--image-set-id", "1", "--lmdb-key-initial", "5"],
        ["--image-set-id", str(Repository.MAX_IMAGE_SET_ID)],
    ],
)
def test_convert_refuses_unusable_ids(dummy_image_set, tmp_path, options):
    with pytest.raises(SystemExit) as exc_info:
        main(_convert_args(dummy_image_set, tmp_path, *options))
    assert exc_info.value.code == 2


def _drop_image_set_ids(repository):
    settings = Settings(repository.settings.path)
    del settings["image-set-ids"]
    settings.save()


def test_assign_ids_writes_the_ids_of_a_catalog(dummy_repository_catalog, capsys):
    repository = next(iter(dummy_repository_catalog))
    _drop_image_set_ids(repository)

    assert main(["assign-ids", str(dummy_repository_catalog.path)]) == 0

    assert capsys.readouterr().out == "assigned new IDs: 1\n"
    assert "image-set-ids" in Settings(repository.settings.path)


def test_assign_ids_takes_a_single_repository(dummy_repository_catalog, capsys):
    repository = next(iter(dummy_repository_catalog))
    _drop_image_set_ids(repository)

    assert main(["assign-ids", str(repository.path), "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert out == "dry run, would assign new IDs: 1\n"
    assert "image-set-ids" not in Settings(repository.settings.path)


def test_assign_ids_without_settings_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        main(["assign-ids", str(tmp_path)])
    assert exc_info.value.code == 2


def test_assign_ids_reports_duplicates_without_traceback(
    dummy_repository_catalog, capsys
):
    repository = next(iter(dummy_repository_catalog))
    copy = repository.path / "copy"
    copy.mkdir()
    image_set = next(iter(repository))
    raw_settings_path(copy, ImageSet.SETTINGS_FILE_STEM).write_text(
        image_set.settings.path.read_text()
    )

    assert main(["assign-ids", str(dummy_repository_catalog.path)]) == 1
    assert "image set UUID" in capsys.readouterr().err
