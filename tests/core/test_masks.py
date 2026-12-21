"""Per-object segmentation masks: normalization, conversion and storage.

The design these tests pin down: preprocessing pairs images with mask files *by
name only*, and conversion reads the raw mask, normalizes it, and derives the
``plane`` mapping of ``image-annotations`` from the array it is about to store.
Nothing counts objects twice, so nothing can disagree about how many there are.
"""

import copy
from pathlib import Path
from typing import Any, override

import blosc2
import lmdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from piflib.core.annotations import (
    nest_annotations,
    validate_normalize_annotations,
)
from piflib.core.artifacts import (
    annotations_parquet_path,
    images_lmdb_path,
    iter_metadata_parquets,
)
from piflib.core.base import (
    MaskAccessor,
    NoValidImagesInBundle,
    WorkUnit,
    open_image_set,
)
from piflib.core.enums import Shape
from piflib.core.masks import (
    MASK_ID_DTYPE,
    NORMALIZERS,
    MaskNormalizationError,
    _pack_by_descending_area,
    get_normalizer,
    normalize_instance_labels,
    normalize_one_plane_per_object,
)
from piflib.core.settings_schema import (
    GenericBundleMasks,
    collect_validation_errors,
)
from tests.conftest import MASK_SUFFIX

# --------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------


#: The spatial shape `create_dummy_images` gives a bundle's images. A mask has to
#: match the image it belongs to, which `WorkUnit` checks before storing it.
DUMMY_IMAGE_SHAPE = (3, 3)


def read_metalayer(raw: bytes, key: str) -> Any:
    """Read one metalayer off a stored cframe.

    Both the buffer and the decoded array have to stay alive across the read:
    blosc2 3.x parses metalayers lazily from the source buffer, and handing it a
    temporary yields an *empty* metalayer rather than an error.
    """
    array = blosc2.ndarray_from_cframe(raw, True)
    value = array.schunk.meta[key]
    del array
    return value


def normalized_entries(annotations: Any) -> list[dict]:
    entries = validate_normalize_annotations(annotations)
    assert entries is not None
    return entries


def mask_object_ids(annotations: Any) -> list[int]:
    """The `object-id` values of a row's mask annotations, sorted."""
    return sorted(
        entry["object-id"]
        for entry in normalized_entries(annotations)
        if entry["shape"] == Shape.MASK.value
    )


def array_object_ids(array: Any) -> list[int]:
    """The object ids present in a stored mask array, sorted."""
    return sorted(set(np.unique(np.asarray(array[:])).tolist()) - {0})


def has_mask_db(out: Path) -> bool:
    """Whether any lmdb file of a conversion carries a `mask_data` sub-database."""
    found = False
    for parquet in iter_metadata_parquets(out):
        env = lmdb.open(
            str(images_lmdb_path(parquet)), readonly=True, max_dbs=2, readahead=False
        )
        try:
            env.open_db(b"mask_data", integerkey=True, create=False)
            found = True
        except lmdb.NotFoundError:
            pass
        env.close()
    return found


def stored_rows(out: Path):
    """Yield (parquet row, image cframe, mask cframe or None) for a conversion.

    `image-annotations` is not a column of the metadata parquet; it is reassembled
    from the sibling annotations table and put back on the row, so the tests below
    can go on asking each row what it is annotated as. That makes this helper depend
    on `nest_annotations` -- `test_the_stored_table_is_what_it_looks_like` reads the
    table with plain pyarrow instead, so the two cannot agree by construction alone.
    """
    for parquet in iter_metadata_parquets(out):
        frame = pq.read_table(parquet).to_pandas()
        ann_path = annotations_parquet_path(parquet)
        nested = nest_annotations(pq.read_table(ann_path)) if ann_path.is_file() else {}
        frame["image-annotations"] = [
            nested.get(int(key)) for key in frame["image-lmdb-key"]
        ]
        lmdb_path = images_lmdb_path(parquet)
        env = lmdb.open(str(lmdb_path), readonly=True, max_dbs=2, readahead=False)
        image_db = env.open_db(b"image_data", integerkey=True, create=False)
        try:
            mask_db = env.open_db(b"mask_data", integerkey=True, create=False)
        except lmdb.NotFoundError:
            mask_db = None
        with env.begin(db=image_db) as txn:
            for _, row in frame.iterrows():
                key = np.uint64(int(row["image-lmdb-key"]))
                mask = txn.get(key, db=mask_db) if mask_db is not None else None
                yield row, bytes(txn.get(key)), None if mask is None else bytes(mask)
        env.close()


# --------------------------------------------------------------------------------
# the normalizer registry
# --------------------------------------------------------------------------------


def test_unknown_norm_type_names_the_known_ones():
    with pytest.raises(KeyError) as excinfo:
        get_normalizer("no-such-layout")
    note = excinfo.value.__notes__[0]
    assert "no-such-layout" in note
    for known in NORMALIZERS:
        assert known in note


def test_an_unusable_masks_table_fails_settings_validation():
    """`ImageSet.write` validates the settings before converting anything, which is
    where a wrong `norm-type` belongs -- left to `get_normalizer` above it surfaces
    as a bundle failure and aborts only once `error_tolerance` bundles have failed.

    Enforced by `norm_type`'s `Literal` type rather than a custom validator, so the
    message (and the set of valid choices) is whatever pydantic generates for it.
    """
    unknown = collect_validation_errors(
        GenericBundleMasks, {"norm-type": "no-such-layout"}
    )
    assert len(unknown) == 1
    for known in NORMALIZERS:
        assert known in unknown[0]

    assert not collect_validation_errors(
        GenericBundleMasks, {"norm-type": "instance-labels"}
    )


def test_class_ids_are_rejected_outside_instance_labels():
    errors = collect_validation_errors(
        GenericBundleMasks,
        {"norm-type": "one-plane-per-object", "class-ids": {"Copepoda": 1}},
    )
    assert len(errors) == 1
    assert "instance-labels" in errors[0]


@pytest.mark.parametrize("name", sorted(NORMALIZERS))
def test_normalizer_returns_none_when_nothing_is_segmented(name):
    """`None`, never a zero-length array: `_validate_mask` rejects the latter, and a
    mask with no objects would otherwise be stored under an lmdb key nothing points
    at."""
    empty = np.zeros((3, 8, 8), dtype=np.uint8)

    assert get_normalizer(name)(empty) is None


def test_instance_labels_treats_ids_as_authoritative():
    mask = np.zeros((1, 10, 10), dtype=np.uint16)
    mask[0, 0:2, 0:2] = 1  # 4 px
    mask[0, 5:9, 5:9] = 2  # 16 px

    result = normalize_instance_labels(mask)

    assert result is not None

    out, labels = result

    # the two ids do not overlap, so they pack into one plane, largest numbered first
    assert out.shape == (1, 10, 10)
    assert [int((out == object_id).sum()) for object_id in (1, 2)] == [16, 4]
    assert labels == {}


def test_one_plane_per_object_drops_empty_planes():
    mask = np.zeros((3, 10, 10), dtype=np.uint8)
    mask[0, 0:2, 0:2] = 1
    mask[2, 0:5, 0:5] = 1  # plane 1 stays empty

    result = normalize_one_plane_per_object(mask)

    assert result is not None

    out, labels = result

    # the small object sits inside the large one, so they cannot share a plane
    assert out.shape == (2, 10, 10)
    assert [int((out == object_id).sum()) for object_id in (1, 2)] == [25, 4]
    assert labels == {}


def test_instance_labels_names_a_class_by_id():
    mask = np.zeros((1, 10, 10), dtype=np.uint16)
    mask[0, 0:2, 0:2] = 1  # id 1, 4 px -> "Diatom"
    mask[0, 5:9, 5:9] = 2  # id 2, 16 px -> "Copepoda"

    result = normalize_instance_labels(mask, class_ids={"Diatom": 1, "Copepoda": 2})

    assert result is not None

    out, labels = result

    # ids are reassigned by descending area: the 16-px object becomes id 1
    assert [int((out == object_id).sum()) for object_id in (1, 2)] == [16, 4]
    assert labels == {1: ["Copepoda"], 2: ["Diatom"]}


def test_instance_labels_with_class_ids_leaves_unmatched_ids_unlabelled():
    mask = np.zeros((1, 10, 10), dtype=np.uint16)
    mask[0, 0:2, 0:2] = 5  # not in class_ids

    result = normalize_instance_labels(mask, class_ids={"Copepoda": 1})

    assert result is not None

    out, labels = result

    assert out.shape == (1, 10, 10)
    assert labels == {}


def test_one_plane_per_object_rejects_an_id_mask():
    """Silently binarizing object ids would merge every object into one plane."""
    mask = np.zeros((2, 10, 10), dtype=np.uint16)
    mask[0, 0:3, 0:3] = 4

    with pytest.raises(ValueError, match="instance-labels"):
        normalize_one_plane_per_object(mask)


@pytest.mark.parametrize("name", sorted(NORMALIZERS))
def test_normalizer_rejects_a_2d_mask(name):
    with pytest.raises(ValueError, match="3-D"):
        get_normalizer(name)(np.zeros((8, 8), dtype=np.uint8))


# --------------------------------------------------------------------------------
# deriving the annotations from the mask array
# --------------------------------------------------------------------------------


def whole_image(*labels: str) -> list[dict]:
    return [{"shape": Shape.WHOLE_IMAGE.value, "labels": list(labels)}]


def nm(shape: tuple[int, int, int]) -> np.ndarray:
    """A valid mask of `shape`: one object per plane, each filling it edge to edge.

    A full plane overlaps every other, so this is exactly what the packer produces
    for `shape[0]` identical footprints -- and the shortest way to write an array
    holding that many objects.
    """
    return np.stack(
        [
            np.full(shape[1:], object_id, MASK_ID_DTYPE)
            for object_id in range(1, shape[0] + 1)
        ]
    )


def test_one_mask_entry_per_object_is_appended():
    entries = WorkUnit._mask_annotation_entries(nm((3, 4, 4)), whole_image("Copepoda"))

    assert [e["shape"] for e in entries] == [
        Shape.WHOLE_IMAGE.value,
        Shape.MASK.value,
        Shape.MASK.value,
        Shape.MASK.value,
    ]
    assert [e["object-id"] for e in entries if e["shape"] == Shape.MASK.value] == [
        1,
        2,
        3,
    ]
    # nothing here knows what any object is, so none of them carries a class
    assert all(e["labels"] is None for e in entries if e["shape"] == Shape.MASK.value)


def test_mask_entries_use_the_normalizer_derived_labels_when_given():
    entries = WorkUnit._mask_annotation_entries(
        nm((3, 4, 4)), None, object_labels={1: ["Copepoda"], 3: ["Diatom"]}
    )

    mask_entries = {e["object-id"]: e["labels"] for e in entries}
    assert mask_entries == {1: ["Copepoda"], 2: None, 3: ["Diatom"]}


def test_a_mask_without_labels_to_inherit_is_stored_unlabelled():
    """An object with no class is still an annotation -- its extent says "something is
    here" -- so it is stored with `labels: None` rather than failing the row.

    `None` and not `[]`: the two say the same thing and only `None` can be read back
    out of a blosc2 metalayer before 4.2.
    """
    entries = WorkUnit._mask_annotation_entries(nm((1, 4, 4)), None)

    assert entries == [{"shape": Shape.MASK.value, "labels": None, "object-id": 1}]


# --------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------


def validate_mask(mask: np.ndarray) -> np.ndarray | None:
    """Run `mask` through a `MaskAccessor`'s own validation."""

    class _Accessor(MaskAccessor):
        @override
        def _get_mask(self, key: int) -> np.ndarray | None:
            return mask

    return _Accessor.__new__(_Accessor)[0]


def test_declared_object_ids_must_match_the_array_on_re_conversion():
    """Re-converting a PIF image set: the row already carries its mask entries,
    so they have to describe the array rather than be appended to.

    Checked against the ids and not the plane layout: the packer may legitimately
    place the same objects differently on a second pass.
    """
    annotations = whole_image("C") + [
        {"shape": Shape.MASK.value, "labels": ["C"], "object-id": 1},
        {"shape": Shape.MASK.value, "labels": ["C"], "object-id": 2},
    ]

    WorkUnit._check_mask_consistency(nm((2, 4, 4)), annotations, (1, 4, 4), 0)
    # same two objects, packed into one plane instead of two: still valid
    packed = np.zeros((1, 4, 4), MASK_ID_DTYPE)
    packed[0, :2] = 1
    packed[0, 2:] = 2
    WorkUnit._check_mask_consistency(packed, annotations, (1, 4, 4), 0)

    with pytest.raises(ValueError, match="must be exactly the ids"):
        WorkUnit._check_mask_consistency(nm((3, 4, 4)), annotations, (1, 4, 4), 0)


def test_a_mask_annotation_without_a_mask_array_fails():
    annotations = whole_image("C") + [
        {"shape": Shape.MASK.value, "labels": ["C"], "object-id": 1}
    ]
    with pytest.raises(ValueError, match="no mask is available"):
        WorkUnit._check_mask_consistency(None, annotations, (1, 4, 4), 0)


def test_a_mask_must_match_the_image_spatially():
    with pytest.raises(ValueError, match="spatial dimensions"):
        WorkUnit._check_mask_consistency(nm((1, 8, 8)), whole_image("C"), (1, 4, 4), 0)


def test_an_empty_mask_array_is_rejected():
    with pytest.raises(ValueError, match="no planes"):
        validate_mask(np.zeros((0, 4, 4), MASK_ID_DTYPE))


def test_a_mask_of_the_wrong_dtype_is_rejected():
    """Every `MaskAccessor` is validated in `__getitem__`, so the stored format is
    enforced there -- a reader returning its own arrays has nothing else to fail
    against."""
    with pytest.raises(ValueError, match="float64"):
        validate_mask(np.ones((1, 4, 4), np.float64))

    # uint8 would silently cap the ids at 255
    with pytest.raises(ValueError, match="uint8"):
        validate_mask(np.ones((1, 4, 4), np.uint8))


def test_object_ids_must_be_numbered_from_one_without_gaps():
    """A gap means objects were dropped after they were numbered, which would leave
    the annotations describing objects the array no longer holds."""
    gapped = np.zeros((1, 4, 4), MASK_ID_DTYPE)
    gapped[0, 0] = 1
    gapped[0, 2] = 3  # 2 is missing

    with pytest.raises(ValueError, match="numbered from 1 without gaps"):
        validate_mask(gapped)


def test_an_id_on_two_planes_is_rejected():
    """An id names one object. The same id twice is either two objects that cannot be
    told apart, or one that should have been packed into a single plane."""
    split = np.zeros((2, 4, 4), MASK_ID_DTYPE)
    split[0, 0] = 1
    split[1, 2] = 1

    with pytest.raises(ValueError, match="more than one"):
        validate_mask(split)


def test_a_plane_with_no_object_is_rejected():
    """A plane exists only to separate overlapping objects, so an empty one is either
    a packing bug or an object that lost its pixels."""
    instances = nm((3, 4, 4))
    instances[1] = 0

    with pytest.raises(ValueError, match=r"planes \[1\] at index 0 hold no object"):
        validate_mask(instances)


def test_no_mask_and_no_mask_annotation_is_fine():
    WorkUnit._check_mask_consistency(None, whole_image("C"), (1, 4, 4), 0)
    WorkUnit._check_mask_consistency(None, None, (1, 4, 4), 0)


def test_a_mask_is_stored_as_one_chunk():
    """Chunking by plane would lift the size limit below, at ~60 us of encode time
    per plane on every image written. These masks hold a handful of objects and are
    read whole, so they stay one chunk."""
    mask = nm((4, 8, 8))

    array = blosc2.ndarray_from_cframe(
        WorkUnit.convert_mask_to_blosc2_cframe(mask), True
    )

    assert tuple(array.chunks) == (4, 8, 8)
    assert np.array_equal(np.asarray(array), mask)


def test_a_mask_too_large_for_one_block_says_so():
    """blosc2 rejects a block of 2**29 bytes with a bare `RuntimeError: Could not
    build empty array`, which names neither the mask nor the limit. Reachable only
    from a full-frame instance mask -- 127 objects on a 2048 x 2048 frame -- which
    wants a packed encoding rather than a bigger block, so the message says that.

    `broadcast_to` gives an array with the right `nbytes` and no allocation; the
    check reads the shape, never the data.
    """
    oversized = np.broadcast_to(np.zeros((1, 8, 8), np.uint8), (2**23, 8, 8))
    assert oversized.nbytes == 2**29

    with pytest.raises(ValueError, match="block limit"):
        WorkUnit.convert_mask_to_blosc2_cframe(oversized)


# --------------------------------------------------------------------------------
# the sharing policy
# --------------------------------------------------------------------------------


def two_objects() -> np.ndarray:
    """A mask source holding two objects, one binary plane each, both full.

    What `one-plane-per-object` is given on disk; the packer turns two overlapping
    footprints back into the two-plane array of object ids that gets stored.
    """
    return np.ones((2, *DUMMY_IMAGE_SHAPE), np.uint8)


def test_annotations_allowed_follows_the_sharing_policy(
    make_dummy_image_set_and_bundle, dummy_image_set_settings
):
    # redacting image-annotations and clearing allow-annotations is what makes the
    # bundle say no; the two are set here rather than inherited from the fixture
    dummy_image_set_settings["data-sharing"]["allow-annotations"] = False
    dummy_image_set_settings["meta"]["image-set-redacted-fields"] = [
        "image-annotations"
    ]
    _, bundle = make_dummy_image_set_and_bundle(
        image_set_settings=copy.deepcopy(dummy_image_set_settings),
        image_set_name="restricted",
    )
    assert bundle.annotations_allowed is False

    dummy_image_set_settings["data-sharing"]["allow-annotations"] = True
    dummy_image_set_settings["meta"].pop("image-set-redacted-fields")
    _, allowed = make_dummy_image_set_and_bundle(
        image_set_settings=copy.deepcopy(dummy_image_set_settings),
        image_set_name="open",
    )
    assert allowed.annotations_allowed is True


def test_masks_are_not_written_and_not_resurrected_when_annotations_are_redacted(
    make_dummy_image_set_and_bundle, dummy_image_set_settings, tmp_path
):
    """The sharp edge of deriving annotations during conversion: a redacted image set
    has `image-annotations` dropped by `_apply_field_restrictions`, and nothing may
    put it back."""
    dummy_image_set_settings["data-sharing"]["allow-annotations"] = False
    dummy_image_set_settings["meta"]["image-set-redacted-fields"] = [
        "image-annotations"
    ]
    image_set, _ = make_dummy_image_set_and_bundle(
        image_set_settings=dummy_image_set_settings,
        masks=[two_objects(), None],
    )
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path, out, 0)

    rows = list(stored_rows(out))
    assert rows, "expected the image set to convert"
    assert all(mask is None for _, _, mask in rows), "masks leaked past redaction"
    for row, _, _ in rows:
        assert row.get("image-annotations") is None or pd.isna(
            row.get("image-annotations")
        )
    # the sub-database is created by the first mask actually written, so a file that
    # stores none stays indistinguishable from one written before mask support
    assert not has_mask_db(out)


def test_masks_are_written_only_for_the_images_that_have_them(
    make_dummy_image_set_and_bundle, tmp_path
):
    # only the first image has a mask, so the sparse path is exercised too
    image_set, _ = make_dummy_image_set_and_bundle(masks=[two_objects(), None])
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path, out, 0)

    rows = list(stored_rows(out))
    assert len(rows) == 2
    with_mask = [(row, mask) for row, _, mask in rows if mask is not None]
    assert len(with_mask) == 1, "only the first image has a mask"

    assert has_mask_db(out), "the sub-database is created by the first mask written"

    row, mask = with_mask[0]
    assert mask_object_ids(row["image-annotations"]) == [1, 2]
    array = blosc2.ndarray_from_cframe(mask, True)
    assert array.shape == (2, *DUMMY_IMAGE_SHAPE)

    # the maskless row keeps its whole-image label and declares no objects
    maskless = next(row for row, _, mask in rows if mask is None)
    assert mask_object_ids(maskless["image-annotations"]) == []
    assert normalized_entries(maskless["image-annotations"])[0]["labels"] == [
        "speciesB"
    ]


def test_the_pif_reader_finds_masks_in_any_split_lmdb(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    """The mask is in the `validation` file, while the `train` file, opened before
    it, has no `mask_data` sub-database at all."""
    dummy_bundle_metadata["image-source-dataset-split"] = ["validation", "train"]
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata, masks=[two_objects(), None]
    )
    image_set.write_to(tmp_path / "out")

    with open_image_set(tmp_path / "out", "pif") as processed:
        (bundle,) = processed.work_units()[0]
        with bundle:
            assert bundle.masks is not None
            masks = {
                name: bundle.masks[int(key)]
                for key, name in bundle.metadata["image-name"].items()
            }

    assert array_object_ids(masks["image1.png"]) == [1, 2]
    assert masks["image2.png"] is None


def test_an_unlabelled_object_survives_storage(
    make_dummy_image_set_and_bundle, dummy_bundle_metadata, tmp_path
):
    """The point of storing `None` rather than `[]`: it has to come back.

    Both copies are checked -- the parquet column and the blosc2 metalayer -- because
    the empty list this replaces fails on the metalayer *read*, after a write that
    looked like it succeeded.
    """
    # mask objects never carry a class, regardless of the row's own annotations
    image_set, _ = make_dummy_image_set_and_bundle(
        bundle_metadata=dummy_bundle_metadata.assign(
            **{"image-annotations": pd.Series([None, None], dtype=object)}
        ),
        masks=[two_objects(), None],
    )
    out = tmp_path / "out"
    out.mkdir()

    image_set.write(image_set.path, out, 0)

    row, image, mask = next((r, i, m) for r, i, m in stored_rows(out) if m is not None)
    entries = normalized_entries(row["image-annotations"])
    assert [e["labels"] for e in entries] == [None, None]
    assert mask_object_ids(row["image-annotations"]) == [1, 2]
    # the mask array is stored regardless: the extent is the annotation
    assert blosc2.ndarray_from_cframe(mask, True).shape == (2, *DUMMY_IMAGE_SHAPE)
    # and the metalayer copy reads back, which `labels: []` would not
    assert [e["labels"] for e in read_metalayer(image, "image-annotations")] == [
        None,
        None,
    ]


# --------------------------------------------------------------------------------
# how a failing mask is reported
# --------------------------------------------------------------------------------


def test_an_unreadable_mask_file_drops_only_its_row(make_dummy_image_set_and_bundle):
    """A mask that cannot be *read* says nothing about the rest of the bundle, so it
    is handled exactly like an unreadable image: drop the row, keep going."""
    image_set, bundle = make_dummy_image_set_and_bundle(
        masks=[two_objects(), two_objects()]
    )
    # both mask files go missing, which is the readable failure a truncated or
    # half-copied file would raise at the same point
    for mask_file in image_set.data_path.rglob(f"*{MASK_SUFFIX}.tif"):
        mask_file.unlink()

    with pytest.raises(NoValidImagesInBundle):
        # every row fails here because every mask is gone; what the test pins is
        # that the rows are *dropped* rather than the exception escaping
        WorkUnit._write_images(None, bundle, 0, dry_run=True)


def test_a_mask_that_cannot_be_normalized_fails_the_bundle(
    make_dummy_image_set_and_bundle,
):
    """Normalization failing is a configuration error -- wrong `norm-type`, a class
    id missing from `class-labels` -- and the same failure waits for every other row.
    Dropping rows one by one would report it as thousands of unreadable images."""
    # `one-plane-per-object` wants a binary mask, so object ids are the wrong
    # layout for it -- the configuration error this reports
    _, bundle = make_dummy_image_set_and_bundle(
        masks=[np.full((2, *DUMMY_IMAGE_SHAPE), 7, np.uint8), None],
    )

    with pytest.raises(MaskNormalizationError):
        WorkUnit._write_images(None, bundle, 0, dry_run=True)


def test_objects_are_numbered_largest_first():
    """`object-id` is stored, so the numbering is part of what gets written rather
    than an implementation detail."""
    small = np.zeros((6, 6), bool)
    small[0:1, 0:1] = True  # 1 px, inside `large`
    large = np.zeros((6, 6), bool)
    large[0:4, 0:4] = True  # 16 px

    result = _pack_by_descending_area([(small, []), (large, [])])

    assert result is not None

    out, labels = result

    assert out.dtype == MASK_ID_DTYPE
    assert [int((out == object_id).sum()) for object_id in (1, 2)] == [16, 1]
    assert labels == {}


def test_objects_that_do_not_overlap_share_a_plane():
    """The reason ids replaced one plane per object: an image of well-separated
    objects is a single plane however many of them there are."""
    footprints = []
    for row in range(5):
        footprint = np.zeros((12, 12), bool)
        footprint[row * 2, 0 : row + 1] = True
        footprints.append((footprint, []))

    result = _pack_by_descending_area(footprints)

    assert result is not None

    out, _ = result

    assert out.shape == (1, 12, 12)
    assert sorted(set(np.unique(out).tolist())) == [0, 1, 2, 3, 4, 5]


def test_packing_is_independent_of_the_order_objects_arrive_in():
    """Re-conversion checks the stored ids against a freshly packed array, so two
    runs over the same objects have to number them identically -- including objects
    of equal area, which is why the tie is broken on position."""
    footprints = []
    for index in range(6):
        footprint = np.zeros((10, 10), bool)
        footprint[index, index] = True  # all 1 px: area alone cannot order these
        footprints.append((footprint, []))

    result = _pack_by_descending_area(footprints)

    assert result is not None

    forward, _ = result
    result = _pack_by_descending_area(footprints[::-1])
    assert result is not None
    backward, _ = result

    assert np.array_equal(forward, backward)


def test_object_labels_are_assigned_to_the_final_id():
    """Labels travel with their footprint through the reordering, so they land on
    whatever id the footprint ends up with rather than the position it arrived in."""
    small = np.zeros((6, 6), bool)
    small[0:1, 0:1] = True  # 1 px
    large = np.zeros((6, 6), bool)
    large[0:4, 0:4] = True  # 16 px

    result = _pack_by_descending_area([(small, ["a"]), (large, ["b"])])

    assert result is not None

    _, labels = result

    # the 16-px object becomes id 1, the 1-px object id 2, regardless of arrival order
    assert labels == {1: ["b"], 2: ["a"]}


def test_a_mask_with_no_objects_normalizes_to_none():
    """Not an error: a substantial share of real images have nothing segmented on
    the configured channels."""
    assert _pack_by_descending_area([]) is None
    assert normalize_instance_labels(np.zeros((1, 4, 4), np.uint16)) is None
