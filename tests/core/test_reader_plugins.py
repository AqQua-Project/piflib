import pytest
from pydantic import BaseModel

from piflib.cli import main
from piflib.core import (
    RepositoryCatalog,
    base,
    open_image_set,
    reader_class,
    reader_names,
    register_reader,
)
from piflib.core.base import Settings
from piflib.core.plugins import PluginError
from piflib.core.settings_schema import MODEL_CONFIG, ImageSetSettings
from piflib.readers.generic import GenericImageSet


class _MyFormat(BaseModel):
    model_config = MODEL_CONFIG
    frame_rate: float


class _MyFormatSettings(ImageSetSettings):
    myformat: _MyFormat | None = None


class _MyFormatImageSet(GenericImageSet):
    SETTINGS_MODEL = _MyFormatSettings


def test_a_reader_validates_its_own_settings_section(dummy_image_set, tmp_path):
    dummy_image_set.settings["myformat"] = {"frame-rate": 25.0}
    dummy_image_set.settings.save()

    with _MyFormatImageSet.from_path(dummy_image_set.path) as image_set:
        image_set.write_to(tmp_path / "out")

    with GenericImageSet.from_path(dummy_image_set.path) as image_set:
        with pytest.raises(ValueError, match="myformat"):
            image_set.write_to(tmp_path / "rejected")


def test_a_reader_settings_section_is_checked(dummy_image_set, tmp_path):
    dummy_image_set.settings["myformat"] = {"frame-rate": "fast"}
    dummy_image_set.settings.save()

    with _MyFormatImageSet.from_path(dummy_image_set.path) as image_set:
        with pytest.raises(ValueError, match="frame-rate"):
            image_set.write_to(tmp_path / "out")


@pytest.fixture
def registered_readers(isolate_registrations):
    isolate_registrations(base._READERS)


class _MyImageSet(GenericImageSet):
    pass


def test_a_registered_reader_is_found_by_name(registered_readers, dummy_image_set):
    register_reader("myformat", _MyImageSet)

    assert "myformat" in reader_names()
    assert isinstance(open_image_set(dummy_image_set.path, "myformat"), _MyImageSet)


def _image_sets_of_type(repository, repository_type: str) -> list:
    settings = Settings(repository.settings.path)
    settings["meta"]["repository-type"] = repository_type
    settings.save()
    catalog = RepositoryCatalog(repository.path.parent)
    return [image_set for repository in catalog for image_set in repository]


def test_a_registered_reader_reads_its_repositories(
    registered_readers, dummy_repository
):
    register_reader("myformat", _MyImageSet)

    image_sets = _image_sets_of_type(dummy_repository, "myformat")

    assert image_sets
    assert all(isinstance(image_set, _MyImageSet) for image_set in image_sets)


@pytest.fixture
def install_readers(install_plugins):
    return lambda **readers: install_plugins(base._READERS, **readers)


def test_an_installed_reader_reads_its_repositories(install_readers, dummy_repository):
    install_readers(myformat=f"{__name__}:_MyImageSet")

    image_sets = _image_sets_of_type(dummy_repository, "myformat")

    assert "myformat" in reader_names()
    assert image_sets
    assert all(isinstance(image_set, _MyImageSet) for image_set in image_sets)


def test_an_installed_reader_converts_on_the_command_line(
    install_readers, dummy_image_set, tmp_path
):
    install_readers(myformat=f"{__name__}:_MyImageSet")

    exit_code = main(
        [
            "convert",
            str(dummy_image_set.path),
            "--reader",
            "myformat",
            "--out",
            str(tmp_path / "out"),
        ]
    )

    assert exit_code == 0


def test_an_installed_reader_does_not_replace_a_builtin_one(install_readers, caplog):
    install_readers(generic=f"{__name__}:_MyImageSet")

    assert reader_class("generic") is GenericImageSet
    assert "Ignoring the installed reader 'generic'" in caplog.text


def test_a_broken_installed_reader_fails_only_its_own_lookup(install_readers):
    install_readers(
        broken="no_such_module:BrokenImageSet", myformat=f"{__name__}:_MyImageSet"
    )

    assert reader_class("myformat") is _MyImageSet
    assert "broken" in reader_names()
    with pytest.raises(PluginError, match="'broken'"):
        reader_class("broken")


def test_registering_a_name_again_replaces_the_reader(registered_readers):
    register_reader("myformat", GenericImageSet)
    register_reader("myformat", _MyImageSet)

    assert base.reader_class("myformat") is _MyImageSet


def test_a_builtin_reader_name_cannot_be_registered(registered_readers):
    with pytest.raises(ValueError, match="'generic' already exists"):
        register_reader("generic", _MyImageSet)


def test_only_an_image_set_can_be_registered(registered_readers):
    with pytest.raises(TypeError, match="not an ImageSet subclass"):
        register_reader("myformat", dict)  # pyright: ignore[reportArgumentType]
