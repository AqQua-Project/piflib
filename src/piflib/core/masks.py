"""Normalization of instrument segmentation masks to the PIF mask format.

Instruments store masks in whatever layout their segmentation happened to produce: a
single plane of integer object ids, one binary plane per object. Conversion reads that
raw mask *as-is* and reduces it here to the one format PIF stores:

    an ``N x H x W`` ``uint16`` array in which every object is a distinct non-zero
    value, unique across the planes and numbered from 1; 0 is background.

Objects that do not overlap share a plane, so ``N`` is the deepest overlap in the
image rather than its object count. Which plane an id ended up on is not recorded
anywhere and carries no meaning.

Which reduction applies is named per image set by ``[generic.bundle.masks] norm-type``
and looked up in :py:data:`NORMALIZERS`. Registry keys describe the *source layout*,
never the instrument that happens to produce it -- two instruments writing a plane of
object ids want the same normalizer whatever else differs between them.

Everything here is a pure function of an array, plus any plain data (such as
``normalize_instance_labels``'s ``class_ids``) the layout needs to interpret it: no I/O,
no config objects. Reading and cropping the raw mask is the accessor's job (see
:py:class:`~piflib.readers.generic.GenericMaskAccessor`), which matters because
the ids assigned here have to be the ids of the array that actually gets stored.
"""

import functools
import logging
from collections.abc import Callable, Mapping

import numpy as np

logger = logging.getLogger(__name__)

MASK_ID_DTYPE = np.uint16
MASK_MAX_OBJECTS = int(np.iinfo(MASK_ID_DTYPE).max)


class MaskNormalizationError(Exception):
    """A raw mask could not be reduced to the PIF format.

    Deliberately not a `ValueError`/`KeyError`/`IndexError`: those are what
    :py:meth:`WorkUnit._write_images` catches around reading an image, where the
    answer is to drop the row and carry on. A reduction that fails says nothing
    about the individual file -- it is the ``norm-type`` or the channel indices being
    wrong for this image set, and the same failure is
    waiting for every other row. Failing the bundle reports that once, instead of
    logging "dropping image" for each of a few thousand images and then blaming
    `NoValidImagesInBundle`.

    Raised by :py:class:`~piflib.readers.generic.GenericMaskAccessor` around
    the normalizer call, so the normalizers themselves stay plain functions that
    raise the obvious exception.
    """


Normalizer = Callable[..., tuple[np.ndarray, dict[int, list[str]]] | None]


def _pack_by_descending_area(
    footprints: list[tuple[np.ndarray, list[str]]],
) -> tuple[np.ndarray, dict[int, list[str]]] | None:
    """Number binary footprints by descending area and pack them into planes.

    Each object goes into the first plane none of whose pixels it touches, so objects
    that do not overlap share one and a new plane is opened only for an object that
    overlaps something on every existing one. An image of well-separated objects is a
    single plane however many there are, which is the whole reason ids replaced one
    plane per object.

    First-fit over the descending-area order rather than a real graph colouring: the
    minimum number of planes is an NP-hard colouring of the overlap graph, worth
    nothing here because the count is already tiny and the packing is not stored.

    What *is* promised is determinism, which re-conversion depends on: the ids are
    stored and re-checked, so the same footprints have to number the same way whatever
    order they arrive in. Equal areas are therefore broken on the position of the
    object's first pixel rather than left to the caller's ordering.

    Each footprint carries its own (possibly empty) labels, assigned to its final id
    in the same pass that numbers it -- the only point past which "final id" means
    anything.

    `None` if there are no objects.
    """
    if not footprints:
        return None
    if len(footprints) > MASK_MAX_OBJECTS:
        raise ValueError(
            f"a mask holds {len(footprints)} objects, more than the "
            f"{MASK_MAX_OBJECTS} that {np.dtype(MASK_ID_DTYPE).name} ids can number"
        )

    ordered = sorted(
        (
            (np.asarray(footprint, dtype=bool), labels)
            for footprint, labels in footprints
        ),
        key=lambda item: (-int(item[0].sum()), int(np.argmax(item[0]))),
    )

    planes: list[np.ndarray] = []
    labels_by_id: dict[int, list[str]] = {}
    for object_id, (footprint, labels) in enumerate(ordered, start=1):
        target = next((p for p in planes if not p[footprint].any()), None)
        if target is None:
            target = np.zeros(footprint.shape, dtype=MASK_ID_DTYPE)
            planes.append(target)
        target[footprint] = object_id
        if labels:
            labels_by_id[object_id] = labels

    return np.stack(planes), labels_by_id


def _require_3d(mask: np.ndarray) -> None:
    """A raw mask is read as ``N x H x W`` whatever ``N`` means for the layout."""
    if mask.ndim != 3:
        raise ValueError(
            f"a raw mask must be a 3-D N x H x W array, got shape {mask.shape}"
        )


def _labels_for_value(value: int, class_ids: Mapping[str, int] | None) -> list[str]:
    if not class_ids:
        return []
    return [label for label, class_id in class_ids.items() if class_id == value]


def normalize_instance_labels(
    mask: np.ndarray, class_ids: Mapping[str, int] | None = None
) -> tuple[np.ndarray, dict[int, list[str]]] | None:
    """A single plane of integer object ids, ``0`` being background.

    The ids are authoritative, so an object is exactly the pixels sharing one id,
    unioned over the leading axis for a source that repeats one segmentation across
    channels -- ids stay comparable across them.

    That union is also what keeps the footprints 2-D, which the packer requires: the
    planes it returns are its own, so a leading axis carried in from the raw array
    would come back out as a fourth dimension.

    `class_ids` names the class of a raw id value, for an instrument that encodes an
    object's class in its id rather than storing it separately. A value matching no
    entry, or given no mapping at all, inherits nothing and is stored unlabelled.
    """
    _require_3d(mask)

    # One pass over the array per id. Same caveat as the grouping above: this is
    # written for a crop holding a few objects, and a mask holding thousands wants
    # a single scatter keyed by `np.unique(..., return_inverse=True)` instead.
    return _pack_by_descending_area(
        [
            (np.any(mask == value, axis=0), _labels_for_value(int(value), class_ids))
            for value in np.unique(mask)
            if value
        ]
    )


def normalize_one_plane_per_object(
    mask: np.ndarray,
) -> tuple[np.ndarray, dict[int, list[str]]] | None:
    """One binary plane per object, which is the packing's own output layout undone."""
    _require_3d(mask)
    non_binary = set(np.unique(mask)) - {0, 1}
    if non_binary:
        raise ValueError(
            f"{normalize_one_plane_per_object.__name__!r} expects a binary mask, but it also "
            f"holds {sorted(non_binary)[:5]}; a mask of object ids wants "
            f"'instance-labels' instead"
        )
    # planes that are empty carry no object and would otherwise be stored, and
    # annotated, as objects with no pixels
    return _pack_by_descending_area(
        [(plane.astype(bool), []) for plane in mask if plane.any()]
    )


#: Known mask source layouts.
NORMALIZERS: dict[str, Normalizer] = {
    "instance-labels": normalize_instance_labels,
    "one-plane-per-object": normalize_one_plane_per_object,
}


def get_normalizer(name: str, class_ids: Mapping[str, int] | None = None) -> Normalizer:
    """Look up a normalizer by its ``norm-type`` name.

    `class_ids` is bound onto ``"instance-labels"`` as its optional keyword
    argument; whichever settings model validates a reader's masks config is what
    rejects it being given alongside any other norm-type, so a mismatch never
    reaches here.
    """
    try:
        base = NORMALIZERS[name]
    except KeyError as e:
        e.add_note(
            f"unknown mask norm-type {name!r}, expected one of: "
            f"{', '.join(sorted(NORMALIZERS))}"
        )
        raise
    return base if class_ids is None else functools.partial(base, class_ids=class_ids)
