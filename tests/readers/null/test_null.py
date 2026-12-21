import pytest

from piflib.readers.null import NullImageSet


def test_null_image_set_work_units_raises_not_implemented(null_repository):
    image_set = null_repository.find("NullImageSet")

    assert isinstance(image_set, NullImageSet)

    assert image_set.settings.get("meta", {}).get("image-set-name") == "NullImageSet"

    with pytest.raises(NotImplementedError):
        image_set.work_units()


def test_null_image_set_constructor_with_empty_config(
    empty_config_image_set_path, dummy_repository
):
    """Verify that NullImageSet constructor does not fail on empty configuration."""
    image_set = NullImageSet.from_path(empty_config_image_set_path, dummy_repository)

    assert isinstance(image_set, NullImageSet)
