import tomlkit

from piflib.core.settings_schema import (
    validate_image_set_metadata,
    validate_repository_metadata,
)


def test_valid_repository_metadata(request):
    metadata = tomlkit.loads(
        (request.path.parent / "repository.toml").read_text()
    ).unwrap()
    validate_repository_metadata(metadata)


def test_valid_image_set_metadata(request):
    metadata = tomlkit.loads(
        (request.path.parent / "image_set.toml").read_text()
    ).unwrap()
    validate_image_set_metadata(metadata)
