import logging
from pathlib import Path
from typing import Any

import pytest

from piflib.core.plugins import PluginError

from piflib.readers import generic
from piflib.readers.generic import (
    GenericImageSet,
    preprocessing_names,
    register_preprocessing,
)

_calls: list[tuple[dict, dict, Path]] = []


# Module-level, so that its source can be read for the cache hash.
def _record_call(in_files: dict, args: dict, output_dir: Path) -> None:
    _calls.append((in_files, args, output_dir))


@pytest.fixture
def registered_preprocessing(isolate_registrations):
    isolate_registrations(generic._PREPROCESSING)
    _calls.clear()


@pytest.fixture
def install_preprocessing(install_plugins):
    return lambda **funcs: install_plugins(generic._PREPROCESSING, **funcs)


def _image_set_with_preprocessing(
    path: Path, repository, func: str, **args
) -> GenericImageSet:
    (path / "raw").mkdir(exist_ok=True)
    return GenericImageSet.create_at(
        path,
        repository,
        {
            "meta": {},
            "generic": {
                "format": "single",
                "bundle": {"file": ""},
                "preprocessing": {"func": func, "in-files": {}, "args": args},
            },
        },
    )


def _reopen(image_set: GenericImageSet, repository) -> GenericImageSet:
    return GenericImageSet.from_path(image_set.path, repository)


def test_a_function_gets_the_directory_the_reader_reads_from(
    registered_preprocessing, tmp_path, dummy_repository
):
    register_preprocessing("record", _record_call)
    image_set = _image_set_with_preprocessing(tmp_path, dummy_repository, "record")

    image_set.preprocess()

    [(_, _, output_dir)] = _calls
    assert output_dir == image_set.data_path / ".preprocessed"
    assert output_dir.is_dir()


def test_preprocessing_is_skipped_while_function_and_args_are_unchanged(
    registered_preprocessing, tmp_path, dummy_repository
):
    register_preprocessing("record", _record_call)
    image_set = _image_set_with_preprocessing(tmp_path, dummy_repository, "record")

    image_set.preprocess()
    _reopen(image_set, dummy_repository).preprocess()

    assert len(_calls) == 1


def test_preprocessing_runs_again_when_the_stored_hash_differs(
    registered_preprocessing, tmp_path, dummy_repository
):
    register_preprocessing("record", _record_call)
    image_set = _image_set_with_preprocessing(tmp_path, dummy_repository, "record")
    image_set.preprocess()
    cache_path = image_set.preprocessing_output_dir / ".cache" / "record.hash"
    cache_path.write_text("outdated_hash")

    _reopen(image_set, dummy_repository).preprocess()

    assert len(_calls) == 2
    assert cache_path.read_text() != "outdated_hash"


def test_a_function_without_readable_source_runs_every_time(
    registered_preprocessing, tmp_path, dummy_repository, caplog
):
    namespace: dict[str, Any] = {"calls": _calls}
    exec("def typed_in(in_files, args, output_dir): calls.append(None)", namespace)
    register_preprocessing("typed_in", namespace["typed_in"])
    image_set = _image_set_with_preprocessing(tmp_path, dummy_repository, "typed_in")

    with caplog.at_level(logging.WARNING):
        image_set.preprocess()
        _reopen(image_set, dummy_repository).preprocess()

    assert len(_calls) == 2
    assert "cannot read the source of preprocessing function typed_in" in caplog.text


def test_public_functions_of_the_preprocessing_module_are_built_in():
    names = preprocessing_names()

    assert "preprocess_zooscan" in names
    assert "preprocess_day_of_year_filenames" in names
    assert generic._PREPROCESSING.get("preprocess_zooscan").__name__ == (
        "preprocess_zooscan"
    )


@pytest.mark.parametrize(
    "name", ["_validate_in_files", "preprocessed_metadata_path", "partial", "nope"]
)
def test_only_preprocessing_functions_can_be_named(name, tmp_path, dummy_repository):
    image_set = _image_set_with_preprocessing(tmp_path, dummy_repository, name)

    with pytest.raises(ValueError, match="Unknown preprocessing function"):
        image_set.preprocess()


def test_an_installed_function_is_found_by_name(
    install_preprocessing, registered_preprocessing, tmp_path, dummy_repository
):
    install_preprocessing(record=f"{__name__}:_record_call")
    image_set = _image_set_with_preprocessing(tmp_path, dummy_repository, "record")

    image_set.preprocess()

    assert "record" in preprocessing_names()
    assert len(_calls) == 1


def test_an_installed_function_does_not_replace_a_builtin_one(
    install_preprocessing, caplog
):
    install_preprocessing(preprocess_zooscan=f"{__name__}:_record_call")

    assert generic._PREPROCESSING.get("preprocess_zooscan") is not _record_call
    assert "preprocess_zooscan" in preprocessing_names()
    assert "Ignoring the installed preprocessing function" in caplog.text


def test_an_installed_function_must_be_callable(install_preprocessing):
    install_preprocessing(record=f"{__name__}:_calls")

    with pytest.raises(PluginError, match="is not callable"):
        generic._PREPROCESSING.get("record")


def test_a_function_provided_by_two_packages_is_not_used(install_packages):
    install_packages(generic._PREPROCESSING, "pkg-a", record=f"{__name__}:_record_call")
    install_packages(generic._PREPROCESSING, "pkg-b", record="builtins:print")

    with pytest.raises(PluginError, match="several installed packages"):
        generic._PREPROCESSING.get("record")


def test_registering_a_name_again_replaces_the_function(registered_preprocessing):
    register_preprocessing("record", print)
    register_preprocessing("record", _record_call)

    assert generic._PREPROCESSING.get("record") is _record_call


def test_a_builtin_or_installed_name_cannot_be_registered(
    install_preprocessing, registered_preprocessing
):
    install_preprocessing(record=f"{__name__}:_record_call")

    for name in ["preprocess_zooscan", "record"]:
        with pytest.raises(ValueError, match=f"'{name}' already exists"):
            register_preprocessing(name, _record_call)


def test_only_a_callable_can_be_registered(registered_preprocessing):
    with pytest.raises(TypeError, match="is not callable"):
        register_preprocessing("record", "not a function")  # pyright: ignore[reportArgumentType]
