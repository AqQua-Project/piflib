"""Tests for the image-set.toml schema rules that no test data exercises: the test
catalog only holds configs meant to validate, so these check the rejections, against
the sub-models directly.
"""

import datetime
from collections.abc import Mapping
from typing import Any, Literal, get_args, get_origin

import pyarrow as pa
import pytest

from piflib.core.metadata_schema import (
    ANNOTATION_COLS,
    CALCULATED_COLS,
    CONVERSION_COLS,
    METADATA_SCHEMA,
    OPTIONAL_COLS,
    REQUIRED_COLS,
)
from piflib.core.settings_schema import (
    Channel,
    CpicsImageSetMetadata,
    GenericBundleMetaAnnotations,
    ImageMetadata,
    collect_validation_errors,
)


def _annotations(**overrides) -> dict:
    """A minimal valid ``[generic.bundle.meta.annotations]`` block."""
    return {
        "glob": "LabelChecker*.csv",
        "join-column": "Particle ID",
        "label-column": "LabelTrue",
    } | overrides


def test_annotations_minimal_config_is_valid():
    assert collect_validation_errors(GenericBundleMetaAnnotations, _annotations()) == []


def test_annotations_accept_differently_named_key_columns():
    config = _annotations(**{"annotation-join-column": "Id"})
    assert collect_validation_errors(GenericBundleMetaAnnotations, config) == []


@pytest.mark.parametrize("missing", ["join-column", "label-column"])
def test_annotations_require_both_join_and_label_column(missing):
    config = _annotations()
    del config[missing]

    errors = collect_validation_errors(GenericBundleMetaAnnotations, config)

    assert any(missing in error for error in errors), errors


def test_annotations_require_a_file_or_a_glob():
    """Annotations are never derived from filenames, so one of the two has to
    name the file -- unlike the primary metadata, which can do without both."""
    config = _annotations()
    del config["glob"]

    errors = collect_validation_errors(GenericBundleMetaAnnotations, config)

    assert any("'glob' or 'metadata-file' is required" in error for error in errors), (
        errors
    )


def test_annotations_accept_metadata_file_instead_of_glob():
    config = _annotations(**{"metadata-file": "LabelChecker.csv"})
    del config["glob"]
    assert collect_validation_errors(GenericBundleMetaAnnotations, config) == []


def test_annotations_preprocessed_location_requires_metadata_file():
    """A preprocessed file is written by us under a known name; a glob there
    would silently match whatever the preprocessing function left behind."""
    config = _annotations(**{"metadata-location": "preprocessed"})
    del config["glob"]

    errors = collect_validation_errors(GenericBundleMetaAnnotations, config)

    assert any("'metadata-file' is required" in error for error in errors), errors


def test_annotations_reject_unknown_metadata_location():
    config = _annotations(**{"metadata-location": "somewhere-else"})

    errors = collect_validation_errors(GenericBundleMetaAnnotations, config)

    assert any("metadata-location" in error for error in errors), errors


def test_annotations_reject_unknown_keys():
    """`extra="forbid"` is what turns a typo into an error instead of a key that
    is silently never read."""
    config = _annotations(**{"lable-column": "LabelTrue"})

    errors = collect_validation_errors(GenericBundleMetaAnnotations, config)

    assert any("lable-column" in error for error in errors), errors


def test_cpics_annotation_fields_are_optional():
    config = {"csv-file": "CPICSExtraVariables.csv", "csv-fields": ["lat", "lon"]}
    assert collect_validation_errors(CpicsImageSetMetadata, config) == []


def test_cpics_annotation_fields_are_valid_together():
    config = {
        "annotation-file": "class_labels.csv",
        "annotation-image-column": "image",
        "annotation-label-column": "class",
    }
    assert collect_validation_errors(CpicsImageSetMetadata, config) == []


@pytest.mark.parametrize(
    "given",
    ["annotation-file", "annotation-image-column", "annotation-label-column"],
)
def test_cpics_annotation_fields_are_all_or_none(given):
    """Any one of them alone means the other two were forgotten: the file would
    be read with a column name of `None`, or not read at all."""
    errors = collect_validation_errors(CpicsImageSetMetadata, {given: "something"})

    assert any("must either all be set or none" in error for error in errors), errors


def test_image_metadata_model_matches_fixed_arrow_schema():
    """Check ImageMetadata agrees with METADATA_SCHEMA and related column sets.

    Eventually, METADATA_SCHEMA and related definitions could be replaced
    by inspecting ImageMetadata directly.
    """
    model_fields = {field.alias: field for field in ImageMetadata.model_fields.values()}
    schema_fields = {field.name: field for field in METADATA_SCHEMA}

    assert set(model_fields) == set(schema_fields)
    assert set(model_fields) | ANNOTATION_COLS == (
        REQUIRED_COLS | OPTIONAL_COLS | CONVERSION_COLS
    )
    assert ANNOTATION_COLS.isdisjoint(model_fields)

    for name, schema_field in schema_fields.items():
        model_field = model_fields[name]
        annotation_types = get_args(model_field.annotation) or (model_field.annotation,)
        extra: Mapping[str, Any] = model_field.json_schema_extra  # type: ignore

        # ToDo: Ideally, a Literal should correspond to a categorical Arrow type
        if pa.types.is_string(schema_field.type):
            assert any(
                annotation is str
                or (
                    get_origin(annotation) is Literal
                    and all(isinstance(value, str) for value in get_args(annotation))
                )
                for annotation in annotation_types
            )
        elif pa.types.is_float32(schema_field.type):
            assert float in annotation_types
        elif pa.types.is_integer(schema_field.type):
            assert int in annotation_types
        elif pa.types.is_timestamp(schema_field.type):
            assert datetime.datetime in annotation_types
            assert schema_field.type.unit == "ns"
            assert schema_field.type.tz == "UTC"
        elif pa.types.is_time32(schema_field.type):
            assert datetime.time in annotation_types
            assert schema_field.type.unit == "ms"
        else:
            pytest.fail(f"Unhandled Arrow type for {name}: {schema_field.type}")

        assert extra["pipeline_required"] is (name in REQUIRED_COLS)
        assert extra["metadata_origin"] == (
            "calculated"
            if name in CALCULATED_COLS
            else "conversion"
            if name in CONVERSION_COLS
            else "reader"
        )
        assert isinstance(extra["ifdo_compatible"], bool | str)


@pytest.mark.parametrize("kind", ["brightfield", "darkfield", "phase-contrast"])
def test_channel_accepts_kind(kind):
    assert collect_validation_errors(Channel, {"name": "Grayscale", "kind": kind}) == []


def test_channel_rejects_unknown_kind():
    errors = collect_validation_errors(Channel, {"name": "Grayscale", "kind": "sepia"})
    assert [error.split(":")[0] for error in errors] == ["kind"]
