"""Assigning the repository and image set IDs that converting a catalog needs.

:meth:`~piflib.core.RepositoryCatalog.write` gives each image set an LMDB key range
that follows from the ID of its repository (``[repository-ids]`` in
``repository-catalog.toml``) and its own ID (``[image-set-ids]`` in
``repository.toml``), see :func:`~piflib.core.lmdb_key_initial`. :func:`assign_ids`
fills these tables in.
"""

import itertools
import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from piflib.core.base import (
    ImageSet,
    Repository,
    RepositoryCatalog,
    Settings,
    raw_settings_path,
)

logger = logging.getLogger(__name__)


class _ImageSetIdentity(NamedTuple):
    """What assigning IDs needs to know of an image set."""

    path: Path
    name: str
    uuid: str
    #: False for a UUID made up for the assignment, which is still to be saved in the
    #: image set's settings.
    uuid_saved: bool


def assign_ids(
    collection: RepositoryCatalog | Repository, dry_run: bool = False
) -> dict[Path, int]:
    """Give each selected repository of a catalog that has no ID in
    ``[repository-ids]``, and each selected image set that has none in its
    repository's ``[image-set-ids]``, a new one.

    ``collection`` is a catalog, or a single repository whose image sets get IDs.
    Existing IDs are kept, and new ones count on from the highest ID in the table,
    without filling gaps: the ID of an entry that was taken out may still be in
    converted data. A repository without ``[image-set-ids]`` gets the table, even an
    empty one. The IDs are keyed by UUID, so an image set without an
    ``image-set-uuid`` first gets a random one in its ``image-set.toml``, and a
    repository's ``repository-uuid`` is written to its ``repository.toml`` if it is
    not there yet. Image set names and UUIDs have to be unique across the whole
    collection. Nothing is written unless all IDs can be assigned.

    The IDs determine the LMDB keys of the converted data and have to stay the same
    for good: assign them in the original raw data, not in a copy, and keep the
    changed settings files.

    Args:
        collection: The raw catalog or repository whose members get IDs. Its
            inclusion and exclusion patterns select the members.
        dry_run: Only log what would be assigned, and write nothing.

    Returns:
        The new IDs by the path of their repository or image set.

    Raises:
        ValueError: If the collection holds processed data, a repository of a
            catalog or an image set has no name, two repositories or two image sets
            share a name or UUID, an existing ID is not an integer of at least 0, two
            have the same ID, or the IDs would run out.
    """
    if collection.processed:
        raise ValueError(
            f"{collection.settings.path} holds processed data; IDs are assigned in "
            "the raw data before converting it"
        )
    if isinstance(collection, Repository):
        identities = _image_set_identities(collection)
        _refuse_duplicates(_image_set_duplicates(identities), collection.path)
        return _save_image_set_ids(
            collection,
            identities,
            _new_image_set_ids(collection, identities),
            dry_run,
        )
    return _assign_catalog_ids(collection, dry_run)


def _assign_catalog_ids(catalog: RepositoryCatalog, dry_run: bool) -> dict[Path, int]:
    # Sorted, so that new IDs follow the paths rather than the order the file system
    # lists the directories in.
    repositories = sorted(catalog, key=lambda repository: repository.path)
    for repository in repositories:
        if not repository.settings.get("meta", {}).get("repository-name"):
            raise ValueError(f"{repository.settings.path} sets no meta.repository-name")
    repository_uuids = [
        str(repository.settings["meta"]["repository-uuid"])
        for repository in repositories
    ]
    identities = [_image_set_identities(repository) for repository in repositories]
    _refuse_duplicates(
        _duplicates(
            "repository name",
            (
                (repository.settings["meta"]["repository-name"], repository.path)
                for repository in repositories
            ),
        )
        + _duplicates(
            "repository UUID",
            zip(repository_uuids, (repository.path for repository in repositories)),
        )
        + _image_set_duplicates(itertools.chain.from_iterable(identities)),
        catalog.path,
    )
    new_repository_ids = _new_ids(
        catalog.settings.get("repository-ids") or {},
        repository_uuids,
        RepositoryCatalog.MAX_REPO_ID,
        f"[repository-ids] of {catalog.settings.path}",
    )
    new_image_set_ids = [
        _new_image_set_ids(repository, repository_identities)
        for repository, repository_identities in zip(repositories, identities)
    ]

    assigned = {}
    for repository, repository_uuid, repository_identities, new_ids in zip(
        repositories, repository_uuids, identities, new_image_set_ids
    ):
        assigned |= _save_image_set_ids(
            repository, repository_identities, new_ids, dry_run
        )
        if (new_id := new_repository_ids.get(repository_uuid)) is not None:
            logger.info("Assigning ID %d to repository %s", new_id, repository.path)
            assigned[repository.path] = new_id
    if new_repository_ids and not dry_run:
        saved = Settings(catalog.settings.path)
        saved.setdefault("repository-ids", {}).update(new_repository_ids)
        saved.save()
        catalog.settings.setdefault("repository-ids", {}).update(new_repository_ids)
    return assigned


def _image_set_identities(repository: Repository) -> list[_ImageSetIdentity]:
    """The names and UUIDs of the selected image sets in the order of their paths,
    with a new UUID for each one that has none."""
    identities = []
    for image_set in sorted(repository, key=lambda image_set: image_set.path):
        meta = image_set.settings.get("meta", {})
        if not (name := meta.get("image-set-name")):
            raise ValueError(f"{image_set.settings.path} sets no meta.image-set-name")
        saved_uuid = meta.get("image-set-uuid")
        identities.append(
            _ImageSetIdentity(
                image_set.path,
                name,
                str(saved_uuid) if saved_uuid else uuid.uuid4().hex,
                uuid_saved=bool(saved_uuid),
            )
        )
    return identities


def _new_image_set_ids(
    repository: Repository, identities: Iterable[_ImageSetIdentity]
) -> dict[str, int]:
    return _new_ids(
        repository.settings.get("image-set-ids") or {},
        (identity.uuid for identity in identities),
        Repository.MAX_IMAGE_SET_ID,
        f"[image-set-ids] of {repository.settings.path}",
    )


def _save_image_set_ids(
    repository: Repository,
    identities: Iterable[_ImageSetIdentity],
    new_ids: Mapping[str, int],
    dry_run: bool,
) -> dict[Path, int]:
    """Save the new image set UUIDs and IDs; return the IDs by image set path."""
    assigned = {}
    for identity in identities:
        if not identity.uuid_saved:
            logger.info(
                "Adding image-set-uuid %s to image set %s", identity.uuid, identity.path
            )
            if not dry_run:
                # Not the image set's own settings: they hold the repository's
                # defaults, which are not to be written into its file.
                image_set_settings = Settings(
                    raw_settings_path(identity.path, ImageSet.SETTINGS_FILE_STEM)
                )
                image_set_settings.setdefault("meta", {})["image-set-uuid"] = (
                    identity.uuid
                )
                image_set_settings.save()
        if (new_id := new_ids.get(identity.uuid)) is not None:
            logger.info("Assigning ID %d to image set %s", new_id, identity.path)
            assigned[identity.path] = new_id

    saved = Settings(repository.settings.path)
    saved_meta = saved.setdefault("meta", {})
    repository_uuid = repository.settings["meta"].get("repository-uuid")
    # Without it in the file, the UUID is derived from the repository name anew each
    # time, so renaming the repository would cost it its catalog ID.
    save_repository_uuid = (
        repository_uuid is not None and "repository-uuid" not in saved_meta
    )
    # Repository.write refuses a repository without the table, which would stop the
    # conversion of its catalog, even if the repository has no image sets yet.
    save_table = "image-set-ids" not in saved
    if dry_run or not (new_ids or save_repository_uuid or save_table):
        return assigned
    if save_repository_uuid:
        saved_meta["repository-uuid"] = repository_uuid
    saved.setdefault("image-set-ids", {}).update(new_ids)
    repository.settings.setdefault("image-set-ids", {}).update(new_ids)
    saved.save()
    return assigned


def _new_ids(
    assigned: Mapping[str, int], keys: Iterable[str], limit: int, table: str
) -> dict[str, int]:
    """IDs for those of ``keys`` that ``assigned`` has none for.

    New IDs count on from the highest assigned one rather than filling gaps: the ID of
    an entry that was taken out of the table may still be in converted data.
    """
    # bool is an int subclass, but true is no ID.
    if invalid := sorted(
        (str(key), value)
        for key, value in assigned.items()
        if isinstance(value, bool) or not isinstance(value, int) or value < 0
    ):
        raise ValueError(
            f"{table} has IDs that are no integers of at least 0: {invalid}"
        )
    counts = Counter(assigned.values())
    if duplicated := sorted(id_ for id_, count in counts.items() if count > 1):
        raise ValueError(f"{table} assigns the IDs {duplicated} more than once")
    next_id = max(assigned.values(), default=-1) + 1
    new_ids: dict[str, int] = {}
    for key in keys:
        if key not in assigned:
            new_ids[key] = next_id
            next_id += 1
    if new_ids and next_id > limit:
        raise ValueError(
            f"{table} would need IDs up to {next_id - 1}, but they have to stay "
            f"below {limit}"
        )
    return new_ids


def _duplicates(what: str, values: Iterable[tuple[str, Path]]) -> list[str]:
    """Descriptions of the values that several paths share, for an error message."""
    paths_by_value: defaultdict[str, list[Path]] = defaultdict(list)
    for value, path in values:
        paths_by_value[value].append(path)
    return [
        f"{what} {value!r} is shared by {', '.join(str(path) for path in paths)}"
        for value, paths in sorted(paths_by_value.items())
        if len(paths) > 1
    ]


def _image_set_duplicates(identities: Iterable[_ImageSetIdentity]) -> list[str]:
    identities = list(identities)
    return _duplicates(
        "image set name", ((identity.name, identity.path) for identity in identities)
    ) + _duplicates(
        "image set UUID", ((identity.uuid, identity.path) for identity in identities)
    )


def _refuse_duplicates(duplicates: Sequence[str], where: Path) -> None:
    if duplicates:
        raise ValueError(
            f"Cannot assign IDs in {where}:\n"
            + "\n".join(f"- {duplicate}" for duplicate in duplicates)
        )
