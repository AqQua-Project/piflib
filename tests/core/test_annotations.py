"""The `image-annotations` model: what it accepts, what it rejects, what it returns.

The contract these pin down: code producers emit the canonical array-of-mappings, the
shorthands exist for hand-written TOML and preprocessed CSV only, and what comes back
out is always plain Python -- because the value is handed to blosc2 as an image metalayer,
whose serializer takes nothing else.
"""

import io
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piflib.core.annotations import (
    ANNOTATION_SCHEMA,
    flatten_annotations,
    nest_annotations,
    validate_annotation_column,
    validate_normalize_annotations,
)
from piflib.core.artifacts import (
    annotations_parquet_path,
    iter_metadata_parquets,
)
from piflib.core.enums import Shape
from piflib.readers.pif import PifImageBundle, PifImageSet

WHOLE = Shape.WHOLE_IMAGE.value
MASK = Shape.MASK.value


# --------------------------------------------------------------------------------
# the canonical form
# --------------------------------------------------------------------------------


def test_canonical_form_passes_through_unchanged():
    entries = [
        {"shape": WHOLE, "labels": ["Copepoda"]},
        {"shape": MASK, "labels": ["Copepoda"], "object-id": 1},
    ]

    assert validate_normalize_annotations(entries) == entries


def test_a_null_channel_is_dropped_rather_than_written():
    """So that a re-read is identical to what was written: an entry with no object id
    is an entry with no `object-id` key, not one holding null."""
    assert validate_normalize_annotations([{"shape": WHOLE, "labels": ["a"]}]) == [
        {"shape": WHOLE, "labels": ["a"]}
    ]


def test_a_null_labels_is_kept_on_a_mask():
    """`None` there is meaningful -- "annotated, class unknown" -- not absent. The
    object's extent is still stored in the mask array."""
    assert validate_normalize_annotations(
        [{"shape": MASK, "labels": None, "object-id": 4}]
    ) == [{"shape": MASK, "labels": None, "object-id": 4}]


# --------------------------------------------------------------------------------
# the flat spellings, for the formats that cannot nest: TOML and csv
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Copepoda", [{"shape": WHOLE, "labels": ["Copepoda"]}]),
        (["a", "b"], [{"shape": WHOLE, "labels": ["a", "b"]}]),
    ],
)
def test_flat_spellings_expand(value, expected):
    """`image-annotations = "Copepoda"` in `[image-defaults]` is an affordance for
    people editing config; requiring the full form there would be far noisier. A csv
    cell has no choice at all -- it holds one scalar."""
    assert validate_normalize_annotations(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3, ["3"]),
        (np.int64(3), ["3"]),
        (3.0, ["3"]),
        (np.float64(3.0), ["3"]),
        (2.5, ["2.5"]),
        ([{"shape": WHOLE, "labels": [1, np.float64(2.0)]}], ["1", "2"]),
    ],
)
def test_numeric_class_ids_are_read_as_labels(value, expected):
    """A csv column holding nothing but class ids reads back as numbers, and as
    floats once one cell is empty; rejecting them would fail the whole bundle."""
    assert validate_normalize_annotations(value) == [
        {"shape": WHOLE, "labels": expected}
    ]


def test_a_metadata_csv_of_class_ids_round_trips_to_the_ids():
    frame = pd.DataFrame(
        {"image-name": ["a.png", "b.png"], "image-annotations": [3, None]}
    )
    read_back = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
    assert read_back["image-annotations"].dtype == np.float64

    assert [
        validate_normalize_annotations(cell) for cell in read_back["image-annotations"]
    ] == [[{"shape": WHOLE, "labels": ["3"]}], None]


def test_a_metadata_csv_round_trip_keeps_the_label_and_the_absence():
    """What a preprocessing function may write to a metadata csv, and what the reader
    gets back: the label survives as a label, and an unannotated row as `None`.
    """
    frame = pd.DataFrame(
        {"image-name": ["a.png", "b.png"], "image-annotations": ["Copepoda", None]}
    )
    read_back = pd.read_csv(io.StringIO(frame.to_csv(index=False)))

    assert [
        validate_normalize_annotations(cell) for cell in read_back["image-annotations"]
    ] == [
        [{"shape": WHOLE, "labels": ["Copepoda"]}],
        None,  # the empty cell comes back as `NaN`; a csv cannot spell `None`
    ]


def test_the_text_of_a_nested_value_is_rejected_not_read_as_a_label():
    """A producer that writes the canonical form to a csv gets its `repr` back out.
    Read as a label that would silently make the whole array the text of one label,
    so it fails instead and names what to do about it.
    """
    frame = pd.DataFrame(
        {"image-annotations": [[{"labels": ["Copepoda"], "shape": WHOLE}]]}
    )
    read_back = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
    cell = read_back["image-annotations"].iloc[0]
    assert isinstance(cell, str)  # `to_csv` wrote the `repr`

    with pytest.raises(
        ValueError, match="should only contain the label itself, not serialized json"
    ):
        validate_normalize_annotations(cell)


@pytest.mark.parametrize(
    "missing", [None, [], np.array([], dtype=object), float("nan"), pd.NA]
)
def test_every_spelling_of_missing_becomes_none(missing):
    """Five spellings reach this from csv, `to_pandas()`, nullable columns and
    readers with nothing to say. Downstream gets one thing to test for.
    """
    assert validate_normalize_annotations(missing) is None


# --------------------------------------------------------------------------------
# what a DataFrame round trip does to an otherwise valid entry
# --------------------------------------------------------------------------------


def test_numpy_spellings_are_accepted_and_returned_as_plain_python():
    """Not a shorthand -- the same entry, spelled the way pandas hands it back.

    The assertion that matters is the type check: everything here is eventually
    handed to blosc2 as a metalayer, and that serializer raises
    `can not serialize 'numpy.ndarray' object` on anything else.
    """
    round_tripped = np.array(
        [
            {
                "shape": MASK,
                "labels": np.array(["Copepoda"], dtype=object),
                "object-id": 1.0,  # float once the column holds any null
            }
        ],
        dtype=object,
    )

    out = validate_normalize_annotations(round_tripped)

    assert out == [{"shape": MASK, "labels": ["Copepoda"], "object-id": 1}]
    assert out is not None
    entry = out[0]
    assert type(entry["labels"]) is list
    assert all(type(label) is str for label in entry["labels"])
    assert type(entry["object-id"]) is int
    assert type(entry["shape"]) is str


def test_a_nan_object_id_reads_as_no_object_id():
    """`NaN` is what a null int32 becomes in an object column."""
    assert validate_normalize_annotations(
        [{"shape": WHOLE, "labels": ["a"], "object-id": np.nan}]
    ) == [{"shape": WHOLE, "labels": ["a"]}]


# --------------------------------------------------------------------------------
# rejections
# --------------------------------------------------------------------------------


def test_a_mask_requires_an_object_id():
    with pytest.raises(ValueError, match="requires an integer `object-id`"):
        validate_normalize_annotations([{"shape": MASK, "labels": ["a"]}])


def test_an_object_id_is_meaningless_off_a_mask():
    with pytest.raises(ValueError, match="meaningless on a 'whole_image'"):
        validate_normalize_annotations(
            [{"shape": WHOLE, "labels": ["a"], "object-id": 1}]
        )


def test_only_a_mask_may_carry_no_labels():
    """Every other shape with no label says nothing at all."""
    with pytest.raises(ValueError, match="may carry no labels"):
        validate_normalize_annotations([{"shape": WHOLE, "labels": None}])


def test_an_empty_label_list_is_the_same_as_none():
    """One spelling of "no labels" reaches storage, so `[]` collapses first -- and is
    then accepted or rejected purely on whether the shape allows none."""
    assert validate_normalize_annotations(
        [{"shape": MASK, "labels": [], "object-id": 1}]
    ) == [{"shape": MASK, "labels": None, "object-id": 1}]
    with pytest.raises(ValueError, match="may carry no labels"):
        validate_normalize_annotations([{"shape": WHOLE, "labels": []}])


def test_a_key_outside_the_data_layout_is_rejected():
    """Dropping it silently is what the old conversion did, and it lost the only
    part of a `polygon` annotation that carried information."""
    with pytest.raises(ValueError, match="polygon"):
        validate_normalize_annotations(
            [{"shape": WHOLE, "labels": ["a"], "polygon": [[1, 2]]}]
        )


def test_an_unknown_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        validate_normalize_annotations([{"shape": "sausage", "labels": ["a"]}])


def test_a_lone_entry_has_to_be_wrapped_in_an_array():
    """A cell is an *array* of entries, so a bare mapping is a malformed cell rather
    than a shorthand for an array of one. The flat spellings exist for TOML and for a
    tabular cell, neither of which can express a mapping in the first place."""
    with pytest.raises(ValueError, match="unexpected form"):
        validate_normalize_annotations({"shape": WHOLE, "labels": ["a"]})


# --------------------------------------------------------------------------------
# column-level
# --------------------------------------------------------------------------------


def test_a_bad_cell_fails_the_column():
    column = pd.Series(
        [
            [{"shape": WHOLE, "labels": ["a"]}],
            [{"shape": MASK, "labels": ["b"]}],  # no object id
        ],
        dtype=object,
    )

    with pytest.raises(ValueError, match="requires an integer `object-id`"):
        validate_annotation_column(column)


# --------------------------------------------------------------------------------
# the flat table
# --------------------------------------------------------------------------------


def roundtrip(per_image: dict[int, list[dict] | None]) -> dict[int, list[dict]]:
    table = flatten_annotations(list(per_image), list(per_image.values()))
    return nest_annotations(table)


@pytest.mark.parametrize(
    "entries",
    [
        pytest.param([{"shape": WHOLE, "labels": ["a"]}], id="one-label"),
        pytest.param([{"shape": WHOLE, "labels": ["a", "b"]}], id="two-labels"),
        pytest.param(
            [{"shape": MASK, "labels": ["a"], "object-id": 1}], id="labelled-mask"
        ),
        pytest.param(
            [{"shape": MASK, "labels": None, "object-id": 1}], id="unlabelled-mask"
        ),
        pytest.param(
            [
                {"shape": WHOLE, "labels": ["a", "b"]},
                {"shape": MASK, "labels": ["a"], "object-id": 1},
                {"shape": MASK, "labels": None, "object-id": 2},
            ],
            id="mixed",
        ),
    ],
)
def test_flatten_and_nest_are_inverses(entries):
    assert roundtrip({7: entries}) == {7: entries}


def test_an_image_with_no_annotations_contributes_no_rows():
    """And so is simply absent when nested back -- there is no empty-versus-null
    distinction left to get wrong on this side."""
    table = flatten_annotations(
        [1, 2, 3], [None, [{"shape": WHOLE, "labels": ["a"]}], None]
    )

    assert table.num_rows == 1
    assert nest_annotations(table) == {2: [{"shape": WHOLE, "labels": ["a"]}]}


def test_grouping_survives_the_round_trip():
    """One annotation with two labels is not two annotations with one label each.
    Nothing in the pipeline distinguishes them *today*, which is exactly why the
    table has to: it is the anchor a per-annotation field would hang off."""
    together = [{"shape": WHOLE, "labels": ["a", "b"]}]
    apart = [{"shape": WHOLE, "labels": ["a"]}, {"shape": WHOLE, "labels": ["b"]}]

    assert roundtrip({1: together}) == {1: together}
    assert roundtrip({1: apart}) == {1: apart}
    assert flatten_annotations([1], [together]).column(
        "annotation-index"
    ).to_pylist() == [0, 0]
    assert flatten_annotations([1], [apart]).column("annotation-index").to_pylist() == [
        0,
        1,
    ]


def test_label_order_is_preserved():
    entries = [{"shape": WHOLE, "labels": ["zeta", "alpha", "mu"]}]

    assert roundtrip({1: entries}) == {1: entries}


def test_an_unlabelled_object_keeps_its_row():
    """So the mask objects stay derivable from the table alone -- dropping the row
    would leave an id in the mask array that nothing in the table accounts for."""
    table = flatten_annotations(
        [1], [[{"shape": MASK, "labels": None, "object-id": 4}]]
    )

    assert table.to_pylist() == [
        {
            "image-lmdb-key": 1,
            "annotation-index": 0,
            "shape": MASK,
            "object-id": 4,
            "label": None,
        }
    ]


def test_nesting_returns_plain_python():
    """The assertion the whole representation change exists for: `to_pylist` hands
    back builtins, so nothing needs coercing before blosc2 serialises it."""
    table = flatten_annotations(
        [1], [[{"shape": MASK, "labels": ["a"], "object-id": 1}]]
    )

    entry = nest_annotations(table)[1][0]

    assert type(entry["shape"]) is str
    assert type(entry["object-id"]) is int
    assert type(entry["labels"]) is list
    assert all(type(label) is str for label in entry["labels"])


def test_flatten_without_an_annotation_column_is_empty():
    table = flatten_annotations([1, 2], None)

    assert table.num_rows == 0
    assert table.schema.equals(ANNOTATION_SCHEMA)
    assert nest_annotations(table) == {}


# --------------------------------------------------------------------------------
# writing the table
# --------------------------------------------------------------------------------


def annotated(metadata: pd.DataFrame, *per_image: Any) -> pd.DataFrame:
    """The shared bundle metadata, cut to one row per given value and annotated.

    One argument per image, each a whole ``image-annotations`` cell -- so `None`
    is an image with no annotations, and the count sets how big the bundle is.
    """
    return metadata.head(len(per_image)).assign(
        **{"image-annotations": pd.Series(per_image, dtype=object)}
    )


def written_table(out: Path):
    """The one annotations table under `out`, or `None` if none was written."""
    meta = next(iter_metadata_parquets(out))
    path = annotations_parquet_path(meta)
    return pq.read_table(path) if path.is_file() else None


def test_the_table_is_written_beside_the_metadata_parquet(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=annotated(
            dummy_bundle_metadata,
            [{"shape": WHOLE, "labels": ["a", "b"]}],
            [{"shape": WHOLE, "labels": ["c"]}],
        )
    )
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path.parent, out, 0)

    table = written_table(out)
    assert table is not None
    assert table.schema.equals(ANNOTATION_SCHEMA)
    assert table.column("label").to_pylist() == ["a", "b", "c"]

    # the metadata parquet carries no annotation column of its own any more
    meta = next(iter_metadata_parquets(out))
    frame = pq.read_table(meta).to_pandas()
    assert "image-annotations" not in frame.columns

    # two labels of one annotation, then one of another, keyed to the right images
    keys = frame["image-lmdb-key"].tolist()
    assert nest_annotations(table) == {
        keys[0]: [{"shape": WHOLE, "labels": ["a", "b"]}],
        keys[1]: [{"shape": WHOLE, "labels": ["c"]}],
    }


def test_no_annotations_means_no_file(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    """Like `mask_data`, which is created by the first mask actually written: an
    image set with nothing to say leaves no trace of the feature."""
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=annotated(dummy_bundle_metadata, None, None)
    )
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path.parent, out, 0)

    assert written_table(out) is None
    # and the empty file does not confuse artefact discovery
    assert len(list(iter_metadata_parquets(out))) == 1


def test_a_redacted_image_set_writes_no_table(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    """The column is dropped before it reaches here, so there is nothing to flatten
    and the writer is never constructed."""
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=annotated(
            dummy_bundle_metadata, [{"shape": WHOLE, "labels": ["a"]}]
        )
    )
    image_set.settings["meta"]["image-set-redacted-fields"] = ["image-annotations"]
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path.parent, out, 0)

    assert written_table(out) is None


def test_a_rerun_after_redaction_removes_the_previous_table(
    make_dummy_image_set_and_bundle,
    dummy_bundle_metadata,
    dummy_image_set_settings,
    tmp_path,
):
    """The one genuinely new piece of cleanup. Without it the first run's labels sit
    next to the second run's redacted output, which is the opposite of redaction.

    Two separate image-set objects rather than one mutated in place: a re-run is a
    fresh process, and building it that way avoids depending on exactly which of the
    bundle's cached properties would have to be invalidated.
    """
    metadata = annotated(dummy_bundle_metadata, [{"shape": WHOLE, "labels": ["a"]}])
    out = tmp_path / "out"
    out.mkdir()

    first, _ = make_dummy_image_set_and_bundle(bundle_metadata=metadata)
    first.write(first.path.parent, out, 0)
    assert written_table(out) is not None

    # the policy changes and the same image set is converted again, into the same
    # output directory and so over the same file names
    shutil.rmtree(first.path)
    # the default image-set name puts the second one at the same path, which is
    # what makes it the *same* image set converted again
    dummy_image_set_settings["data-sharing"]["allow-annotations"] = False
    dummy_image_set_settings["meta"]["image-set-redacted-fields"] = [
        "image-annotations"
    ]
    second, _ = make_dummy_image_set_and_bundle(
        image_set_settings=dummy_image_set_settings, bundle_metadata=metadata
    )
    # a re-conversion has to get past both skip checks: the image-set one reads
    # `conversion.status` out of the *destination* settings, the work-unit one its
    # status sidecar
    for stale in [*out.rglob("*.status.json"), *out.rglob("image-set.json")]:
        stale.unlink()
    second.write(second.path.parent, out, 0)

    assert written_table(out) is None


def test_a_dry_run_writes_neither_parquet(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=annotated(
            dummy_bundle_metadata, [{"shape": WHOLE, "labels": ["a"]}]
        )
    )
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path.parent, out, 0, dry_run=True)

    assert not list(out.rglob("*.parquet"))


# --------------------------------------------------------------------------------
# reading it back
# --------------------------------------------------------------------------------


def test_the_reader_reads_the_annotations_out_of_the_table(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    """The table is the only stored copy the reader has -- ``image-annotations`` is
    not a column of ``METADATA_SCHEMA``, so the metadata parquet carries none.

    Shown by editing the table after the write: what comes back has to be the edit,
    not what the bundle was converted from.
    """
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=annotated(
            dummy_bundle_metadata, [{"shape": WHOLE, "labels": ["as-converted"]}]
        )
    )
    out = tmp_path / "out"
    out.mkdir()
    image_set.write(image_set.path.parent, out, 0)

    meta = next(iter_metadata_parquets(out))
    table = pq.read_table(annotations_parquet_path(meta))
    edited = table.set_column(
        table.schema.get_field_index("label"),
        "label",
        pa.array(["from-table"], type=pa.string()),
    )
    pq.write_table(edited, annotations_parquet_path(meta))

    converted = PifImageSet.from_path(out / image_set.path.name)
    bundle = PifImageBundle(meta, converted, 0)
    assert bundle.raw_metadata["image-annotations"].iloc[0] == [
        {"shape": WHOLE, "labels": ["from-table"]}
    ]


def test_an_absent_table_leaves_the_column_off(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    """A work unit that stored no annotations has no file, which the reader reads as
    "no annotations" rather than as an error -- the same shape as `masks` returning
    `None` when there is no `mask_data` sub-database."""
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=annotated(dummy_bundle_metadata, None, None)
    )
    out = tmp_path / "out"
    out.mkdir()
    image_set.write(image_set.path.parent, out, 0)

    meta = next(iter_metadata_parquets(out))
    assert not annotations_parquet_path(meta).is_file()

    converted = PifImageSet.from_path(out / image_set.path.name)
    bundle = PifImageBundle(meta, converted, 0)

    # the column is left off entirely rather than filled with nulls, which is what
    # both `_restrict_and_validate_metadata` and the metalayer builder branch on
    assert "image-annotations" not in bundle.raw_metadata.columns
    # and the bundle still converts, with no annotations of any kind
    assert "image-annotations" not in bundle.metadata.columns
