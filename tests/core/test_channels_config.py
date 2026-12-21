import blosc2
import numpy as np
import pytest

from piflib.core.base import WorkUnit
from tests.conftest import create_dummy_images


def test_convert_image_metadata_to_blosc2_cframe_with_channels(dummy_image_bundle):
    """Test that channels configuration is read from metadata."""
    image = dummy_image_bundle.images[0]
    image_set_meta = dummy_image_bundle.image_set.settings["meta"]

    # Test the method
    result = WorkUnit.convert_image_metadata_to_blosc2_cframe(
        image,
        dummy_image_bundle.metadata.iloc[0],
        image_set_meta,
    )

    # Verify it returns bytes (blosc2 cframe)
    assert isinstance(result, bytes)
    assert len(result) > 0

    # Verify that the data can be read back
    array = blosc2.ndarray_from_cframe(result, True)
    assert np.array_equal(array, image)

    # Verify metadata is accessible
    assert hasattr(array, "meta")
    assert "image-channels" in array.meta
    assert array.meta["image-channels"] == image_set_meta["image-set-channel"]

    # Also verify other metadata is still there
    assert "image-datetime" in array.meta
    assert "image-region" in array.meta
    assert "image-depth-meters" in array.meta
    assert "image-pixel-size-um" in array.meta
    assert "image-uuid" in array.meta


def test_validate_metadata_missing_channels(dummy_image_bundle):
    """Test that error is thrown when channels is missing from image-defaults."""
    dummy_image_bundle.image_set.settings["meta"].pop("image-set-channel", None)

    # Test that _validate_metadata raises the expected error
    with pytest.raises(
        ValueError,
        match="Missing image set metadata: {'image-set-channel'}",
    ):
        dummy_image_bundle.metadata


def test_select_channels_all_have_source_index_reorders_channels(
    make_dummy_image_set_and_bundle, dummy_image_set_settings, dummy_bundle_metadata
):
    # Create a dummy image set and bundle with the image and no channel reader configuration
    dummy_image_set_settings["meta"]["image-set-channel"] = [
        {
            "name": "out0",
            "kind": "brightfield",
            "reader": {"source-channel-index": 2},
        },
        {
            "name": "out1",
            "kind": "brightfield",
            "reader": {"source-channel-index": 0},
        },
        {
            "name": "out2",
            "kind": "brightfield",
            "reader": {"source-channel-index": 1},
        },
    ]
    imgs = create_dummy_images(len(dummy_bundle_metadata), 3)
    _, bundle = make_dummy_image_set_and_bundle(
        dummy_image_set_settings, dummy_bundle_metadata, imgs
    )

    with bundle:
        # Check that the output channels are reordered according to the source-channel-index
        assert np.array_equal(bundle.images[0], imgs[0][[2, 0, 1]])


def test_select_channels_some_have_source_index_and_some_do_not_raises_error(
    dummy_image_set, dummy_image_bundle
):
    dummy_image_set.settings["meta"]["image-set-channel"] = [
        {
            "name": "out0",
            "kind": "brightfield",
            "reader": {"source-channel-index": 2},
        },
        {
            "name": "out1",
            "kind": "brightfield",
        },
        {
            "name": "out2",
            "kind": "brightfield",
            "reader": {"source-channel-index": 1},
        },
    ]

    with dummy_image_bundle:
        with pytest.raises(ValueError, match="source-channel-index"):
            _ = dummy_image_bundle.images[0]


def test_raises_if_number_of_channels_does_not_match_image_shape(
    dummy_image_set_settings, make_dummy_image_set_and_bundle
):
    dummy_image_set_settings["meta"]["image-set-channel"] = [
        {"name": "r", "kind": "brightfield"},
        {"name": "g", "kind": "brightfield"},
        {"name": "b", "kind": "brightfield"},
    ]

    _, bundle = make_dummy_image_set_and_bundle(
        dummy_image_set_settings,
        images=create_dummy_images(1, 1),  # need only one image to test
    )

    with bundle:
        with pytest.raises(
            ValueError,
            match="channels",
        ):
            _ = bundle.images[0]


def test_auto_fix_single_channel_rgb(make_dummy_image_set_and_bundle):
    image = np.random.randint(0, 255, (1, 10, 12), dtype=np.uint8)
    image = np.repeat(
        image, 3, axis=0
    )  # Make it 3 channels by repeating the single channel
    _, bundle = make_dummy_image_set_and_bundle(images=[image])

    with bundle:
        out = bundle.images[0]

    assert out.shape[0] == 1
