"""An annotation says what an image, or one object in it, was labelled as. The stored
form is documented in :ref:`image-annotations`; this module is the single definition
of it.

The rule is **producers emit the canonical form and this module validates it**. The
canonical form is an array of mappings::

    [{"shape": "whole_image", "labels": ["Copepoda"]},
     {"shape": "mask", "labels": ["Copepoda"], "object-id": 1}]

with two exceptions: hand-written TOML and preprocessed CSV may use shorthands:
``image-annotations = "Copepoda"``

Validation happens at the boundary and the result is immediately dumped back to plain
`dict`s -- see :py:func:`validate_normalize_annotations`.
"""

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
from pydantic import (
    BaseModel,
    ConfigDict,
    RootModel,
    ValidationError,
    model_validator,
)

from piflib.core.enums import Shape

__all__ = [
    "ANNOTATION_SCHEMA",
    "Annotation",
    "AnnotationList",
    "flatten_annotations",
    "nest_annotations",
    "validate_normalize_annotations",
    "validate_annotation_column",
]

#: The sibling parquet table annotations are stored in, one row per **label**.
#: - ``image-lmdb-key`` to match with image and metadata.
#: - ``annotation-index`` says which annotation of that image a row belongs to. Two
#:   rows sharing it are two labels of *one* annotation, which is otherwise
#:   indistinguishable from two annotations carrying one label each.
#: - ``object-id`` is null unless ``shape`` is ``mask``. It is the pixel value the
#:   object has in the sibling mask array, unique across that array's planes -- which
#:   plane holds it is a packing detail and deliberately not recorded.
#: - ``label`` can be null for an annotated mask object without a class.
ANNOTATION_SCHEMA = pa.schema(
    [
        ("image-lmdb-key", pa.int64()),
        ("annotation-index", pa.int32()),
        ("shape", pa.string()),
        ("object-id", pa.int32()),
        ("label", pa.string()),
    ]
)


def _label_text(label: Any) -> str:
    """A label as text, a whole-number float as the integer it is: a csv column of
    numeric class ids reads back as float64 once one of its cells is empty.
    """
    if (
        isinstance(label, numbers.Real)
        and not isinstance(label, bool)
        and float(label).is_integer()
    ):
        return str(int(float(label)))
    return str(label)


def _dash_alias(field_name: str) -> str:
    return field_name.replace("_", "-")


_config = ConfigDict(alias_generator=_dash_alias, populate_by_name=True, extra="forbid")


class Annotation(BaseModel):
    """One annotated shape and the labels it carries."""

    model_config = _config

    shape: Shape
    #: `None` means "annotated, but no class is known", only if shape is mask or polygon.
    labels: list[str] | None = None
    #: Pixel value identifying this object in the sibling mask array, unique across
    #: its planes and never 0, which is background. Required on a mask, otherwise
    #: `None`
    object_id: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        """Accept what pandas and numpy may hand back for an otherwise valid entry."""
        if not isinstance(value, Mapping):
            return value
        out = dict(value)

        labels = out.get("labels")
        if isinstance(labels, list | tuple | np.ndarray):
            out["labels"] = [_label_text(label) for label in labels]

        value_ = out.get("object-id")
        if isinstance(value_, float) and math.isnan(value_):
            out["object-id"] = None
        return out

    @model_validator(mode="after")
    def _check(self) -> "Annotation":
        if self.shape is Shape.MASK:
            if self.object_id is None:
                raise ValueError(
                    "a 'mask' annotation names one object of the image's mask array "
                    "and therefore requires an integer `object-id`"
                )
            if self.object_id < 1:
                raise ValueError(
                    f"mask `object-id` {self.object_id} is not a valid object: 0 is "
                    "background in the mask array, so an object's id starts at 1"
                )
        elif self.object_id is not None:
            raise ValueError(
                f"`object-id` names an object of a mask array, so it is meaningless "
                f"on a '{self.shape.value}' annotation"
            )

        if self.labels == []:
            self.labels = None
        if self.labels is None and self.shape not in [Shape.MASK, Shape.POLYGON]:
            raise ValueError(
                "only a 'mask' or 'polygon' annotation may carry no labels,"
                f"a '{self.shape.value}' annotation with no label says nothing at all."
            )
        return self

    def as_stored_dict(self) -> dict[str, Any]:
        """This entry as the plain `dict` that reaches storage."""
        entry: dict[str, Any] = {"shape": self.shape.value, "labels": self.labels}
        if self.object_id is not None:
            entry["object-id"] = self.object_id
        return entry


class AnnotationList(RootModel[list[Annotation] | None]):
    """A whole ``image-annotations`` cell: the canonical array, or `None` for an image
    with no annotations.
    """

    root: list[Annotation] | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_cell(cls, value: Any) -> Any:
        """Bring one cell to the canonical form. Two edge cases:

        **shorthands**:
          - TOML, hand-written or generated, ``image-annotations = ["Copepoda", "Eggs"]``
          - csv, where a cell holds one scalar, "Copepoda" -- or a number, for a
            column of numeric class ids

        **missing-values**:
          - `None`, readers are expected to use this
          - `NaN`, what `read_csv` produces for empty values
        """
        if pd.isna(value) is True:
            return None
        if isinstance(value, str):
            if value.lstrip().startswith(("[", "{")):
                raise ValueError(
                    "if provided as a string, `image-annotations` should only contain the "
                    f"label itself, not serialized json ({value!r})"
                )
            return [{"shape": Shape.WHOLE_IMAGE.value, "labels": [value]}]
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            return [{"shape": Shape.WHOLE_IMAGE.value, "labels": [_label_text(value)]}]
        if isinstance(value, Mapping):
            raise ValueError(f"annotation {value} has unexpected form")
        if isinstance(value, list | tuple | np.ndarray):
            entries = list(value)
            if not entries:
                return None
            if all(isinstance(entry, str) for entry in entries):
                # a plain list of labels, treated as one whole-image annotation
                return [{"shape": Shape.WHOLE_IMAGE.value, "labels": entries}]
            return entries
        return value


def validate_normalize_annotations(value: Any) -> list[dict] | None:
    """Validate one ``image-annotations`` cell and return it as plain `dict`s.

    All the rules live on :py:class:`AnnotationList` and :py:class:`Annotation`;
    this is the boundary that applies them.
    """
    try:
        annotations = AnnotationList.model_validate(value).root
    except ValidationError as e:
        raise ValueError(f"invalid `image-annotations` {value}: {e}") from e

    if annotations is None:
        return None
    return [annotation.as_stored_dict() for annotation in annotations]


def validate_annotation_column(values: Sequence[Any] | pd.Series) -> None:
    """Check a whole ``image-annotations`` column, one cell at a time.

    The gate for a column that is already canonical -- entries derived during
    conversion, say -- so the normalized form is dropped rather than returned. Use
    :py:func:`validate_normalize_annotations` where the value is wanted.
    """
    for value in values:
        validate_normalize_annotations(value)


def flatten_annotations(
    keys: Iterable[int], annotations: Iterable[Any] | None
) -> pa.Table:
    """Flatten a bundle's annotations into :py:data:`ANNOTATION_SCHEMA` rows.

    `keys` are the images' ``image-lmdb-key`` values and `annotations` their
    (already validated) entries, in the same order. `annotations` may be `None` for
    a bundle carrying no annotation column at all.

    One row per label, and one row with a null `label` for an annotated object that
    has none -- never zero rows for an entry that exists, or a mask object would
    vanish from the table while its pixels stayed in the mask array.

    Exact inverse of :py:func:`nest_annotations`.
    """
    lmdb_keys: list[int] = []
    indices: list[int] = []
    shapes: list[str] = []
    object_ids: list[int | None] = []
    labels: list[str | None] = []

    if annotations is not None:
        for key, entries in zip(keys, annotations, strict=True):
            if entries is None or (isinstance(entries, float) and math.isnan(entries)):
                continue
            for index, entry in enumerate(cast(Sequence[dict], entries)):
                # `or [None]`: an entry with no labels is still an entry
                for label in entry.get("labels") or [None]:
                    lmdb_keys.append(int(key))
                    indices.append(index)
                    shapes.append(entry["shape"])
                    object_ids.append(entry.get("object-id"))
                    labels.append(label)

    return pa.Table.from_arrays(
        [
            pa.array(lmdb_keys, type=pa.int64()),
            pa.array(indices, type=pa.int32()),
            pa.array(shapes, type=pa.string()),
            pa.array(object_ids, type=pa.int32()),
            pa.array(labels, type=pa.string()),
        ],
        schema=ANNOTATION_SCHEMA,
    )


def nest_annotations(table: pa.Table) -> dict[int, list[dict]]:
    """Rebuild per-image annotation entries from :py:data:`ANNOTATION_SCHEMA` rows.

    `to_pylist` rather than `to_pandas`: this is the whole reason the representation
    changed. Arrow hands back plain `int`/`str`/`None`, so nothing needs coercing
    before the result is handed to blosc2 as a metalayer -- where `to_pandas` would
    reintroduce object-dtype `ndarray`s and float `object-id` values.

    Ordering is recovered asymmetrically, and deliberately so: entry order comes from
    the recorded ``annotation-index``, so a query engine that reorders rows cannot
    scramble it, while label order within an entry comes from row order, which
    survives parquet but not an arbitrary re-sort.

    Exact inverse of :py:func:`flatten_annotations`.
    """
    per_image: dict[int, dict[int, dict]] = {}
    for row in table.to_pylist():
        entry = per_image.setdefault(row["image-lmdb-key"], {}).setdefault(
            row["annotation-index"],
            {"shape": row["shape"], "labels": None, "object-id": row["object-id"]},
        )
        if row["label"] is not None:
            entry["labels"] = (entry["labels"] or []) + [row["label"]]

    nested: dict[int, list[dict]] = {}
    for key, entries in per_image.items():
        rebuilt = []
        for _, entry in sorted(entries.items()):
            out = {"shape": entry["shape"], "labels": entry["labels"]}
            if entry["object-id"] is not None:
                out["object-id"] = entry["object-id"]
            rebuilt.append(out)
        nested[key] = rebuilt
    return nested
