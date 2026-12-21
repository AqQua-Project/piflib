import typing
from uuid import UUID, uuid5

import pandas as pd
import pytest
import tomlkit
from pydantic import BaseModel, ValidationError

from piflib.core import (
    ANNOTATION_COLS,
    GEOSPATIAL_EXPLORATION_COLS,
    RepositoryCatalog,
)
from piflib.core.metadata_schema import OPTIONAL_COLS
from piflib.core.settings_schema import (
    CpicsBundleMetadata,
    Generic,
    GenericBundle,
    GenericBundleMeta,
    GenericBundleMetaFields,
    GenericWorkunits,
    ImageSetSettings,
    IfcbMapping,
    ImageDefaults,
    MODEL_CONFIG,
    RedactableColumn,
    _fields_marked,
    extract_required_keys,
    validate_image_set_metadata,
    validate_repository_metadata,
)


def test_uuid5_is_generated(dummy_image_bundle):
    """Test that UUID5 is generated based on the image set UUID."""
    image_set_uuid = UUID(
        dummy_image_bundle.image_set.settings["meta"]["image-set-uuid"]
    )
    for uuid, image_name in dummy_image_bundle.metadata[
        ["image-uuid", "image-name"]
    ].itertuples(index=False):
        assert uuid5(image_set_uuid, image_name).hex == uuid


def test_region_is_generated(dummy_image_bundle):
    """Test that region is generated based on the image set region."""
    assert "image-region" in dummy_image_bundle.metadata.columns


def test_region_is_unknown_for_invalid_coordinates(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata
):
    """Test that region is 'Unknown' for invalid coordinates."""
    dummy_bundle_metadata.loc[0, "image-latitude"] = 999.0  # invalid latitude
    _, bundle = make_dummy_image_set_and_bundle(bundle_metadata=dummy_bundle_metadata)
    assert pd.isna(bundle.metadata.loc[0, "image-region"])


def test_metadata_raises_if_missing_required_fields(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata
):
    """Test that metadata raises an error if required fields are missing.

    Named rather than a `KeyError` from whichever computed step happens to touch
    the column first: that one names a single column and no image set.
    """
    faulty_metadata = dummy_bundle_metadata.drop(columns="image-depth-meters")
    _, bundle = make_dummy_image_set_and_bundle(bundle_metadata=faulty_metadata)
    with pytest.raises(ValueError, match="image-depth-meters"):
        bundle.metadata


def test_metadata_redaction_no_restriction(dummy_image_bundle):
    """Test that redacted fields and data-sharing.allow* flags are observed.
    Test case 1: everything is allowed
    """
    assert "image-annotations" in dummy_image_bundle.metadata.columns


def test_metadata_redaction_if_annotations_not_allowed(dummy_image_bundle):
    """Test that redacted fields and data-sharing.allow* flags are observed.
    Test case 2: annotations are removed if allow-annotations = False
    """
    img_set_settings = dummy_image_bundle.image_set.settings
    img_set_settings.setdefault("data-sharing", {})["allow-annotations"] = False
    img_set_settings["meta"]["image-set-redacted-fields"] = []
    for col in ANNOTATION_COLS:
        assert col not in dummy_image_bundle.metadata.columns


def test_metadata_redaction_if_geospatial_not_allowed(
    dummy_image_set_settings, dummy_bundle_metadata, make_dummy_image_set_and_bundle
):
    """Test that redacted fields and data-sharing.allow* flags are observed.
    Test case 3: geospatial fields are removed if allow-geospatial-exploration = False
    """
    dummy_bundle_metadata["image-bin-volume-liters"] = 1.0
    dummy_bundle_metadata["image-bin-id"] = "ID1"
    dummy_image_set_settings.setdefault("data-sharing", {})[
        "allow-geospatial-exploration"
    ] = False
    dummy_image_set_settings["meta"]["image-set-redacted-fields"] = []
    _, bundle = make_dummy_image_set_and_bundle(
        dummy_image_set_settings, dummy_bundle_metadata
    )
    for col in GEOSPATIAL_EXPLORATION_COLS:
        assert col not in bundle.metadata.columns


def test_metadata_redaction_if_custom_fields_redacted(dummy_image_bundle):
    """Test that redacted fields and data-sharing.allow* flags are observed.
    Test case 4: fields in image-set-redacted-fields are removed
    """
    img_set_settings = dummy_image_bundle.image_set.settings
    img_set_settings.setdefault("data-sharing", {})["allow-annotations"] = True
    img_set_settings["meta"]["image-set-redacted-fields"] = ["image-annotations"]
    assert "image-annotations" not in dummy_image_bundle.metadata.columns


def test_every_optional_column_can_be_redacted():
    assert set(typing.get_args(RedactableColumn)) == OPTIONAL_COLS


def test_redacted_bin_columns_are_dropped(
    dummy_image_set_settings, dummy_bundle_metadata, make_dummy_image_set_and_bundle
):
    """Without `[data-sharing]`, an image set withholds columns with
    `image-set-redacted-fields` alone."""
    dummy_bundle_metadata["image-bin-volume-liters"] = 1.0
    dummy_bundle_metadata["image-bin-id"] = "ID1"
    del dummy_image_set_settings["aqqua-internal"]
    del dummy_image_set_settings["data-sharing"]
    dummy_image_set_settings["meta"]["image-set-redacted-fields"] = ["image-bin-id"]
    _, bundle = make_dummy_image_set_and_bundle(
        dummy_image_set_settings, dummy_bundle_metadata
    )
    assert "image-bin-id" not in bundle.metadata.columns
    assert "image-bin-volume-liters" in bundle.metadata.columns


def test_required_columns_cannot_be_redacted(aqqua_image_set_metadata):
    aqqua_image_set_metadata["meta"]["image-set-redacted-fields"] = ["image-latitude"]
    with pytest.raises(ValueError, match="image-set-redacted-fields"):
        validate_image_set_metadata(aqqua_image_set_metadata)


def test_invalid_split_value_raises(dummy_image_bundle):
    dummy_image_bundle.image_set.settings.setdefault("image-defaults", {})[
        "image-source-dataset-split"
    ] = "invalid"
    with pytest.raises(ValueError, match="image-source-dataset-split"):
        with dummy_image_bundle:
            dummy_image_bundle.metadata


@pytest.mark.parametrize(
    "data, match",
    [
        # format=archive requires archive-file and workunits
        ({"format": "archive"}, "archive-file.*required"),
        ({"format": "archive", "archive-file": "data.zip"}, "workunits.*required"),
        # format=filesystem requires workunits
        ({"format": "filesystem"}, "workunits.*required"),
        # format=single requires bundle and bundle.file
        ({"format": "single"}, "bundle.*required"),
        (
            {
                "format": "single",
                "bundle": {"glob": "*.zip", "images": {"extension": ".png"}},
            },
            "bundle.file.*required",
        ),
    ],
)
def test_generic_format_dependencies(data, match):
    with pytest.raises(ValidationError, match=match):
        Generic.model_validate(data)


def test_generic_workunits_requires_glob():
    with pytest.raises(ValidationError, match="(?s)glob.*[Rr]equired"):
        GenericWorkunits.model_validate({})


def test_generic_bundle_meta_preprocessed_requires_metadata_file():
    with pytest.raises(ValidationError, match="metadata-file.*required"):
        GenericBundleMeta.model_validate({"metadata-location": "preprocessed"})


def test_generic_bundle_requires_images():
    with pytest.raises(ValidationError, match="(?s)images.*[Rr]equired"):
        GenericBundle.model_validate({"glob": "*.zip"})


@pytest.mark.parametrize(
    "data",
    [
        {"image-crop-x": "col_x"},
        {"image-crop-x": "col_x", "image-crop-y": "col_y"},
        {"image-crop-x": "col_x", "image-crop-y": "col_y", "image-crop-width": "col_w"},
    ],
)
def test_generic_crop_fields_partial_raises(data):
    with pytest.raises(ValidationError, match="image-crop-\\*"):
        GenericBundleMetaFields.model_validate(data)


def test_generic_crop_fields_all_set_ok():
    GenericBundleMetaFields.model_validate(
        {
            "image-crop-x": "x",
            "image-crop-y": "y",
            "image-crop-width": "w",
            "image-crop-height": "h",
        }
    )


@pytest.mark.parametrize(
    "data, match",
    [
        # csv-file set but no bin-col
        (
            {
                "csv-file": "meta.csv",
                "fields": {
                    "image-latitude": {"source-type": "hdr", "source-name": "lat"}
                },
            },
            "bin-col.*required",
        ),
        # field uses csv but no csv-file
        (
            {
                "fields": {
                    "image-latitude": {"source-type": "csv", "source-name": "lat"}
                }
            },
            "csv-file.*required",
        ),
        # field uses sb but no seabass-metadata
        (
            {"fields": {"image-latitude": {"source-type": "sb", "source-name": "lat"}}},
            "seabass-metadata.*required",
        ),
        # field uses timeseries-csv but no timeseries-csv config
        (
            {
                "fields": {
                    "image-latitude": {
                        "source-type": "timeseries-csv",
                        "source-name": "latitude",
                    }
                }
            },
            "timeseries-csv.*required",
        ),
    ],
)
def test_ifcb_mapping_source_dependencies(data, match):
    with pytest.raises(ValidationError, match=match):
        IfcbMapping.model_validate(data)


@pytest.mark.parametrize(
    "model, data",
    [
        (ImageDefaults, {"image-altitude-meters": -10}),
        (GenericBundleMetaFields, {"image-altitude-meters": "Depth_m"}),
        (GenericBundleMetaFields, {"select": ["image-name", "image-altitude-meters"]}),
        (
            GenericBundleMetaFields,
            {"select-from-bundle-defaults": ["image-altitude-meters"]},
        ),
        (
            IfcbMapping,
            {
                "fields": {
                    "image-altitude-meters": {
                        "source-type": "hdr",
                        "source-name": "depth",
                    }
                }
            },
        ),
    ],
)
def test_image_altitude_meters_points_to_image_depth_meters(model, data):
    with pytest.raises(ValidationError, match="image-depth-meters.*flip the sign"):
        model.model_validate(data)


@pytest.mark.parametrize(
    "fields, match",
    [
        (["total-images"], "elapsed-time"),
        (["elapsed-time"], "total-images"),
        ([], "elapsed-time"),
    ],
)
def test_cpics_bundle_metadata_syslog_fields(fields, match):
    with pytest.raises(ValidationError, match=match):
        CpicsBundleMetadata.model_validate(
            {
                "syslog-file": "log.txt",
                "syslog-fields": fields,
            }
        )


def test_valid_metadata_config_files(repo_catalog_path):
    repo_catalog = RepositoryCatalog(repo_catalog_path, exclusion_patterns=["Null/*"])
    for repo in repo_catalog:
        with repo:
            assert (
                repo.settings["meta"]["repository-uuid"]
                in repo_catalog.settings["repository-ids"]
            ), (
                f"uuid for repository {repo.settings['meta']['repository-name']} "
                f"not in repository catalog {repo_catalog}"
            )

            validate_repository_metadata(repo.settings.data)
            for image_set in repo:
                assert (
                    image_set.settings["meta"]["image-set-uuid"]
                    in repo.settings["image-set-ids"]
                ), (
                    f"uuid for image set {image_set.settings['meta']['image-set-name']} "
                    f"not in repository {repo}"
                )
                validate_image_set_metadata(image_set.settings.data)


### Tests for extract_required_keys
def test_extract_required_keys_with_optional():
    """Test that optional fields are excluded."""

    class MyModel(BaseModel):
        model_config = MODEL_CONFIG
        first_name: str
        age: int | None = None
        email: str

    assert set(extract_required_keys(MyModel)) == {("first-name",), ("email",)}


def test_extract_required_keys_nested_dict():
    """Test extraction of required keys from nested models."""

    class Profile(BaseModel):
        bio: str
        avatar: str | None = None

    class User(BaseModel):
        name: str
        profile: Profile

    class Root(BaseModel):
        user: User

    assert set(extract_required_keys(Root)) == {
        ("user", "name"),
        ("user", "profile", "bio"),
    }


def test_extract_required_keys_nested_model():
    """Test extraction from a model containing another required model."""

    class InnerModel(BaseModel):
        id: int

    class Root(BaseModel):
        data: InnerModel
        timestamp: str

    assert set(extract_required_keys(Root)) == {("data", "id"), ("timestamp",)}


def test_validate_image_set_metadata_can_ignore_required_fields():
    partial_metadata = {
        "meta": {},
    }

    with pytest.raises(ValueError, match="Could not validate settings"):
        validate_image_set_metadata(partial_metadata)

    validate_image_set_metadata(partial_metadata, ignore_required_fields=True)

    wrong_type_metadata = {
        **partial_metadata,
        "meta": {
            "image-set-uuid": "not-a-uuid",
        },
    }
    with pytest.raises(ValueError, match="image-set-uuid"):
        validate_image_set_metadata(wrong_type_metadata, ignore_required_fields=True)

    extra_field_metadata = {
        **partial_metadata,
        "meta": {"unexpected-field": "boom"},
    }
    with pytest.raises(ValueError, match="unexpected-field"):
        validate_image_set_metadata(extra_field_metadata, ignore_required_fields=True)


@pytest.fixture
def aqqua_image_set_metadata(request) -> dict:
    path = request.path.parents[1] / "valid_metadata_example" / "image_set.toml"
    metadata = tomlkit.loads(path.read_text()).unwrap()
    assert metadata["aqqua-internal"] is True
    return metadata


@pytest.fixture
def plain_image_set_metadata(aqqua_image_set_metadata) -> dict:
    """The valid AqQua example, made into an image set that is not part of AqQua."""
    metadata = aqqua_image_set_metadata
    del metadata["aqqua-internal"]
    del metadata["data-sharing"]
    return metadata


def test_plain_image_set_needs_no_data_sharing(plain_image_set_metadata):
    validate_image_set_metadata(plain_image_set_metadata)


def test_plain_image_set_rejects_data_sharing(aqqua_image_set_metadata):
    del aqqua_image_set_metadata["aqqua-internal"]
    with pytest.raises(ValueError, match="only allowed if 'aqqua-internal' is set"):
        validate_image_set_metadata(aqqua_image_set_metadata)


def test_aqqua_image_set_is_valid(aqqua_image_set_metadata):
    validate_image_set_metadata(aqqua_image_set_metadata)


def test_aqqua_image_set_requires_data_sharing(aqqua_image_set_metadata):
    del aqqua_image_set_metadata["data-sharing"]
    with pytest.raises(ValueError, match="required if 'aqqua-internal' is set"):
        validate_image_set_metadata(aqqua_image_set_metadata)


@pytest.mark.parametrize(
    "key",
    [
        "dsf-response-id",
        "dsf-dataset-id",
        "allow-geospatial-exploration",
        "allow-annotations",
    ],
)
def test_aqqua_image_set_requires_each_data_sharing_key(aqqua_image_set_metadata, key):
    del aqqua_image_set_metadata["data-sharing"][key]
    with pytest.raises(ValueError, match=f"data-sharing.{key}: Field required"):
        validate_image_set_metadata(aqqua_image_set_metadata)


def test_aqqua_requirements_count_as_required_fields(aqqua_image_set_metadata):
    del aqqua_image_set_metadata["data-sharing"]
    validate_image_set_metadata(aqqua_image_set_metadata, ignore_required_fields=True)


def test_plain_image_set_withholds_nothing(
    dummy_image_set_settings, dummy_bundle_metadata, make_dummy_image_set_and_bundle
):
    """Without `[data-sharing]`, only the redacted fields are withheld."""
    dummy_image_set_settings.pop("aqqua-internal")
    dummy_image_set_settings.pop("data-sharing")
    dummy_bundle_metadata["image-bin-volume-liters"] = 1.0
    dummy_bundle_metadata["image-bin-id"] = "ID1"
    dummy_image_set_settings["meta"]["image-set-redacted-fields"] = []
    _, bundle = make_dummy_image_set_and_bundle(
        dummy_image_set_settings, dummy_bundle_metadata
    )
    assert bundle.annotations_allowed
    for col in ANNOTATION_COLS | GEOSPATIAL_EXPLORATION_COLS:
        if col in dummy_bundle_metadata.columns:
            assert col in bundle.metadata.columns


@pytest.mark.parametrize(
    "old_key", ["image-set-external-contact", "image-set-internal-contact"]
)
def test_removed_contact_keys_are_rejected(aqqua_image_set_metadata, old_key):
    aqqua_image_set_metadata["meta"][old_key] = "someone@example.com"
    with pytest.raises(ValueError, match=old_key):
        validate_image_set_metadata(aqqua_image_set_metadata)


def test_image_set_contact_is_accepted(aqqua_image_set_metadata):
    aqqua_image_set_metadata["meta"]["image-set-contact"] = "someone@example.com"
    validate_image_set_metadata(aqqua_image_set_metadata)


def test_only_data_sharing_is_marked_aqqua_internal():
    assert _fields_marked(ImageSetSettings, "aqqua_internal") == ["data_sharing"]
