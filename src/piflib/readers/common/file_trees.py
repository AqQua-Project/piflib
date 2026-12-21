"""File trees to read workunits and bundles from: directories, and zip and tar
archives read one part at a time.

A glob finds the same matches in an archive's member listing as ``Path.glob``
finds once the archive is extracted. So a large archive does not have to be
extracted as a whole: each matched part is extracted on its own, when it is
first used (see :class:`_ArchiveSubtree`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import logging
import os
import tarfile
import tempfile
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _Glob:
    """The ``glob`` and ``recursive`` of a config section, parsed once for
    searching the file system and archive listings alike."""

    parts: tuple[str, ...]
    directories_only: bool

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> _Glob:
        try:
            glob = str(config["glob"])
        except KeyError as e:
            e.add_note(f"missing glob pattern in config {config}")
            raise
        path = PurePosixPath(glob)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"glob {glob!r} has to stay below the directory it searches, "
                "so it cannot start with '/' or contain '..'"
            )
        if not path.parts:
            raise ValueError(f"glob {glob!r} matches nothing below the directory")
        parts = ("**", *path.parts) if config.get("recursive") else path.parts
        # As in ``Path.glob``, a trailing "/" only matches directories.
        return cls(parts, directories_only=glob.endswith("/"))

    def __str__(self) -> str:
        return "/".join(self.parts) + ("/" if self.directories_only else "")

    def matches(self, parts: Sequence[str]) -> bool:
        """Whether path components match, with ``**`` matching any number of
        them, as in ``Path.glob``."""
        return _glob_match(parts, self.parts)


def _glob_match(parts: Sequence[str], pattern: Sequence[str]) -> bool:
    if not pattern:
        return not parts
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(_glob_match(parts[i:], rest) for i in range(len(parts) + 1))
    return (
        bool(parts)
        and fnmatch.fnmatchcase(parts[0], head)
        and _glob_match(parts[1:], rest)
    )


def discover_paths_by_pattern(config: dict[str, Any], base_path: Path) -> list[Path]:
    """Discover the workunits or bundles below ``base_path`` with the ``glob``
    and ``recursive`` of a config section: directories and files, each read
    with everything below it.

    Returns the matches to read (see :func:`_select_matches`), sorted, so that
    the order does not depend on the file system.
    """
    return [path for _, path in _discover(config, base_path)]


def discover_files_by_pattern(config: dict[str, Any], base_path: Path) -> list[Path]:
    """Discover the files below ``base_path`` with the ``glob`` and
    ``recursive`` of a config section, such as a bundle's image files.

    Unlike :func:`discover_paths_by_pattern`, a matched directory is not
    returned, and the files inside it are kept: each file is read on its own,
    so no match is read as part of another. Like there, macOS Finder metadata
    is skipped, and the files are sorted.
    """
    glob = _Glob.from_config(config)
    found = {
        parts: path
        for parts, path in _glob_on_disk(glob, base_path).items()
        if path.is_file()
    }
    files = [found[parts] for parts in _skip_macos_metadata(sorted(found), base_path)]
    logger.debug("discovered files in %s with pattern %s: %s", base_path, glob, files)
    return files


def _discover(
    config: dict[str, Any], base_path: Path
) -> list[tuple[tuple[str, ...], Path]]:
    """:func:`discover_paths_by_pattern`, with the path components of each
    match below ``base_path``."""
    glob = _Glob.from_config(config)
    found = _glob_on_disk(glob, base_path)
    selected = [
        (parts, found[parts]) for parts in _select_matches(sorted(found), base_path)
    ]
    logger.debug(
        "discovered paths in %s with pattern %s: %s", base_path, glob, selected
    )
    return selected


def _glob_on_disk(glob: _Glob, base_path: Path) -> dict[tuple[str, ...], Path]:
    """The matches of ``glob`` below ``base_path``, by their path components
    below it, without ``base_path`` itself (see :func:`_select_matches`)."""
    # The components are cut from the path strings, and the paths ``glob``
    # returns are kept, because ``relative_to`` and rebuilding the paths cost
    # several times the search itself for bundles with millions of images.
    prefix = os.path.join(base_path, "")
    return {
        tuple(str(p).removeprefix(prefix).split(os.sep)): p
        for p in base_path.glob(str(glob))
        if p != base_path
    }


def _is_macos_metadata(parts: Sequence[str]) -> bool:
    return any(c in ("__MACOSX", ".DS_Store") or c.startswith("._") for c in parts)


def _skip_macos_metadata(
    matches: Sequence[tuple[str, ...]], where: object
) -> list[tuple[str, ...]]:
    """The glob matches, given as path components below the searched directory
    ``where``, without macOS Finder metadata.

    Archives created on macOS carry a ``__MACOSX`` tree (zip), AppleDouble
    ``._*`` files (zip and tar) named after the files they describe, and
    ``.DS_Store`` files, which match the same globs as the data but cannot be
    read like it.
    """
    kept, macos_metadata = [], []
    for m in matches:
        (macos_metadata if _is_macos_metadata(m) else kept).append(m)
    if macos_metadata:
        logger.info(
            "%s: skipping %d macOS metadata files among %d glob matches, e.g. %s",
            where,
            len(macos_metadata),
            len(matches),
            "/".join(macos_metadata[0]),
        )
    return kept


def _select_matches(
    matches: Iterable[tuple[str, ...]], where: object
) -> list[tuple[str, ...]]:
    """Of the glob matches, given as path components below the searched
    directory ``where``, keep the workunits or bundles to read: each once,
    and neither the searched directory itself, nor macOS Finder metadata (see
    :func:`_skip_macos_metadata`), nor a match inside another match.

    ``Path.glob`` matches the searched directory itself for "**", and reading
    it would read every other match again. A matched directory, whether a
    workunit or a bundle, is read with its whole subtree (images are
    discovered recursively), so keeping a match inside it would read the same
    images twice.
    """
    kept = _skip_macos_metadata([m for m in dict.fromkeys(matches) if m], where)
    matched = set(kept)
    outermost, nested = [], []
    for m in kept:
        is_nested = any(m[:i] in matched for i in range(1, len(m)))
        (nested if is_nested else outermost).append(m)
    if nested:
        logger.warning(
            "%s: skipping %d of %d glob matches that lie inside another match, e.g. %s",
            where,
            len(nested),
            len(kept),
            "/".join(nested[0]),
        )
    return outermost


def detect_data_format(path: Path) -> str:
    """Detect archive format from file extension.

    Args:
        path: Path to check

    Returns:
        Format string: 'zip', 'tar', 'cyz', or 'directory'
    """
    suffixes = [s.lower() for s in path.suffixes]
    if ".zip" in suffixes:
        format = "zip"
    elif ".tar" in suffixes or ".tgz" in suffixes:
        # [".tar", ".tar.gz", ".tar.bz2", ".tgz"]
        format = "tar"
    elif ".cyz" in suffixes:
        format = "cyz"
    else:
        format = "directory"
    logger.debug(
        "detected format from path %s (suffix: %s): %s", path, suffixes, format
    )
    return format


def _extract_cyz(source: Path, dest_dir: Path) -> None:
    """Unpack the imaged particles of a CytoSense ``.cyz`` file into ``dest_dir``.

    Every particle's arrival time is put into the file name, which is what lets
    ``metadata-from-filename`` recover ``image-datetime`` without a separate
    metadata source. The time is the instrument clock; use ``timezone`` in
    ``[generic.bundle.meta]`` to say which one that is.
    """
    # Local import: `pycyz` is the optional "cyz" extra, so only image sets that
    # actually hold .cyz data require it to be installed.
    try:
        from pycyz import read_cyz
    except ImportError as e:
        e.add_note(
            f"Reading {source} requires pycyz. Install it with the 'cyz' extra, "
            "e.g. `uv sync --extra cyz`."
        )
        raise

    # `read_cyz` is annotated to take a str
    cyz = read_cyz(str(source), skip_particles=False)
    for particle in cyz.imaged_particles:
        arrival = particle.time_of_arrival
        name = (
            f"particle-{particle.id}_{arrival:%Y%m%dT%H%M%S}_"
            f"{arrival.microsecond:06d}.jpg"
        )
        (dest_dir / name).write_bytes(particle.image_data)

    # potential option for later, if GPS information from cyz files should be used:
    # set metadata-file = "metadata.csv" in toml
    # write metadata.csv file here:
    # rows = []
    # ... rows.append({"image-name": name, "image-datetime": arrival.isoformat(sep=" ")})
    # metadata = pd.DataFrame(rows)
    # scale = cyz.image_scale_um_per_pixel
    # metadata["image-pixel-size-um"] = scale
    # metadata.to_csv(dest_dir / metadata.csv, index=False)

    logger.debug(
        "extracted %d imaged particles (of %d recorded) from %s",
        len(cyz.imaged_particles),
        len(cyz.particles),
        source,
    )


def extract_archive(
    format_type: str, source_dir: Path, dest_dir: Path, recursive=False
):
    """Extract archive, if recursive is set, check output for archives and extract
    those, too.
    """
    try:
        logger.debug(
            "extracting archive %s of type %s to %s (recursively: %s)",
            source_dir,
            format_type,
            dest_dir,
            recursive,
        )
        if format_type == "zip":
            with zipfile.ZipFile(source_dir, "r") as zf:
                zf.extractall(dest_dir)
        elif format_type == "tar":
            with tarfile.open(source_dir, "r:*") as tf:
                tf.extractall(dest_dir, filter="data")
        elif format_type == "cyz":
            _extract_cyz(source_dir, dest_dir)
        else:
            raise ValueError(f"invalid archive format {format_type}")
        logger.debug("extracted files: %s", list(dest_dir.rglob("*")))
        if recursive:
            for path in list(dest_dir.rglob("*")):
                format = detect_data_format(path)
                if format != "directory":
                    extract_archive(format, path, path.parent, False)
    except Exception as e:
        e.add_note(f"Cannot extract archive {source_dir}!")
        raise


class _Member(NamedTuple):
    """An archive member, by the path components extraction gives it below the
    destination (empty when it has none, see :func:`_archive_members`)."""

    parts: tuple[str, ...]
    is_dir: bool


def _archive_members(
    entries: Iterable[tuple[str, bool]], archive: object
) -> list[_Member]:
    """The members of an archive, given as name and whether it is a directory.

    Tarfile's "data" filter and zipfile both drop a leading "/" when extracting,
    and "." and empty components vanish, so a member's path is taken the same
    way. A ".." component is resolved by tarfile but dropped by zipfile, so
    such a member lands in a different place depending on the format; it gets
    no path, so it is never matched and never extracted.
    """
    members, outside = [], []
    for name, is_dir in entries:
        parts = PurePosixPath(name.lstrip("/")).parts
        if ".." in parts:
            outside.append(name)
            parts = ()
        members.append(_Member(parts, is_dir))
    if outside:
        logger.warning(
            "%s: skipping %d members with '..' in their path, e.g. %s",
            archive,
            len(outside),
            outside[0],
        )
    return members


type _Extract = Callable[[str, Sequence[int]], None]


@contextlib.contextmanager
def _open_member_archive(
    path: Path, format_type: str
) -> Iterator[tuple[list[_Member], _Extract]]:
    """Open a tar or zip archive to extract selected members from.

    Yields its members (see :func:`_archive_members`) and
    ``extract(dest, indices)``, which extracts the members at the given
    positions into ``dest``.
    """
    if format_type == "tar":
        with tarfile.open(path, "r:*") as tf:
            infos = tf.getmembers()

            def extract_tar(dest: str, indices: Sequence[int]) -> None:
                tf.extractall(dest, members=[infos[i] for i in indices], filter="data")

            yield (
                _archive_members(((m.name, m.isdir()) for m in infos), path),
                extract_tar,
            )
    elif format_type == "zip":
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()

            def extract_zip(dest: str, indices: Sequence[int]) -> None:
                zf.extractall(dest, members=[names[i] for i in indices])

            yield (
                _archive_members(((n, n.endswith("/")) for n in names), path),
                extract_zip,
            )
    else:
        raise ValueError(f"cannot extract single members of a {format_type} archive")


def _rebase_members(members: Sequence[_Member], root: str) -> list[_Member]:
    """The members with their paths taken below ``root``, in the same positions.

    A member outside ``root``, or ``root`` itself, gets no path, so like a
    member without one from :func:`_archive_members`, no glob matches it.
    """
    root_parts = PurePosixPath(root).parts
    n = len(root_parts)
    return [
        m._replace(parts=m.parts[n:] if m.parts[:n] == root_parts else ())
        for m in members
    ]


class Match(NamedTuple):
    """A glob match in a :class:`FileTree`: its path below the tree's root, in
    POSIX form without a trailing "/", and whether it is a directory."""

    path: str
    is_dir: bool


def _glob_archive_listing(
    members: Sequence[_Member], config: dict[str, Any], where: object
) -> dict[Match, list[int]]:
    """Group an archive's members into the matches of the ``glob`` and
    ``recursive`` of a config section, as ``Path.glob`` would find them in the
    extracted archive. ``where`` names the searched archive in log messages.

    Neither ``tarfile`` nor ``zipfile.Path.glob`` can be used to match: tar has
    no central directory to glob, and ``zipfile.Path.glob`` deviates from
    ``Path.glob`` differently in each Python version (Python 3.12 misses
    directories and matches the searched directory itself, both versions need
    "**/" to cross at least one directory). Instead, the pattern is matched
    against each member path and each directory above one, which is what
    ``Path.glob`` would see in the extracted tree: listings need not contain
    the directories themselves (tars written from a file list, zips written
    without directory entries). Each member joins the match it lies in, of
    those kept by :func:`_select_matches`.

    Returns each match with the positions of the members it covers. Both are
    in archive order, so extracting one match after another reads forward
    through an archive that stores each match's members together. That
    matters as a tar has no index, and a ``.tar.gz`` cannot seek backward
    without decompressing again from the start.
    """
    glob = _Glob.from_config(config)
    # Without "**" only paths as deep as the pattern can match; leaving out the
    # other prefixes keeps listings of millions of members cheap.
    depth = None if "**" in glob.parts else len(glob.parts)

    def prefix_lengths(parts: tuple[str, ...]) -> Iterable[int]:
        if depth is None:
            return range(1, len(parts) + 1)
        return [depth] if len(parts) >= depth else []

    candidates: dict[tuple[str, ...], None] = {}
    directories = set()
    for parts, is_dir in members:
        for i in prefix_lengths(parts):
            candidates[parts[:i]] = None
            if i < len(parts) or is_dir:
                directories.add(parts[:i])
    matches = [
        c
        for c in candidates
        if (c in directories or not glob.directories_only) and glob.matches(c)
    ]
    selected = _select_matches(matches, f"{where} (glob {glob})")
    groups: dict[tuple[str, ...], list[int]] = {m: [] for m in selected}
    match_lengths = sorted({len(m) for m in selected})
    for index, (parts, _) in enumerate(members):
        for i in match_lengths:
            if i > len(parts):
                break
            if (group := groups.get(parts[:i])) is not None:
                group.append(index)
                break
    return {
        Match("/".join(m), m in directories): indices for m, indices in groups.items()
    }


class Subtree:
    """A part of a :class:`FileTree` to read: a directory, or an archive file
    in the tree.

    ``path`` names the part for reports and messages: the directory or
    archive the tree was opened from, joined with the part's path inside it.
    :meth:`materialize` returns where the part's files are on disk, and
    :meth:`cleanup` removes what was put there.

    The files of this class are on disk already, at ``on_disk``, by default
    at ``path``, so nothing is put on disk or removed. Parts of an archive are
    extracted when they are first used, see :class:`_ArchiveSubtree`.
    """

    def __init__(self, path: Path, on_disk: Path | None = None):
        self.path = path
        self._on_disk = on_disk or path

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({str(self.path)!r})"

    def materialize(self) -> Path:
        return self._on_disk

    def cleanup(self) -> None:
        pass


class _ArchiveSubtree(Subtree):
    """A part of an archive, extracted to a temporary directory when it is
    first used, and removed again on :meth:`cleanup`.

    Extracting a part only when it is used makes a member that cannot be
    extracted fail the reader of this part, not the listing of all parts, so
    the other parts can still be read.
    """

    def __init__(self, path: Path, extract: Callable[[Path], Path]):
        """``extract`` puts the part's files into the empty directory it is
        given and returns where they are."""
        super().__init__(path)
        self._extract = extract
        self._tmp: tempfile.TemporaryDirectory | None = None
        self._extracted_to: Path | None = None

    def materialize(self) -> Path:
        if self._extracted_to is None:
            tmp = tempfile.TemporaryDirectory()
            try:
                self._extracted_to = self._extract(Path(tmp.name))
            except BaseException:
                tmp.cleanup()
                raise
            self._tmp = tmp
        return self._extracted_to

    def cleanup(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
            self._extracted_to = None


class FileTree(ABC):
    """A directory or archive whose parts are found by glob and read as
    :class:`Subtree` objects. Open one with :func:`open_file_tree`."""

    def __init__(self, path: Path):
        """``path`` is where the tree was opened from; its subtrees are named
        below it."""
        self.path = path

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({str(self.path)!r})"

    @abstractmethod
    def glob(self, config: dict[str, Any]) -> dict[Match, Subtree]:
        """The matches of the ``glob`` and ``recursive`` of a config section
        that are read (those kept by :func:`_select_matches`), sorted, each
        with its part of the tree."""

    @abstractmethod
    def whole(self) -> Subtree:
        """The whole tree as one part."""


class DirectoryTree(FileTree):
    """A directory, read in place."""

    def __init__(self, root: Path, path: Path | None = None):
        """``root`` is the directory on disk; ``path`` names it when it is not
        the source itself, as for an archive that was extracted to ``root``."""
        super().__init__(path or root)
        self._root = root

    def glob(self, config: dict[str, Any]) -> dict[Match, Subtree]:
        found = {}
        for parts, on_disk in _discover(config, self._root):
            match = Match("/".join(parts), on_disk.is_dir())
            found[match] = Subtree(self.path / match.path, on_disk=on_disk)
        return found

    def whole(self) -> Subtree:
        return Subtree(self.path, on_disk=self._root)


class ArchiveTree(FileTree):
    """A zip or tar archive, or a directory inside one, whose parts are
    extracted one at a time from its member listing."""

    def __init__(
        self,
        path: Path,
        members: Sequence[_Member],
        extract: _Extract,
        root: str = "",
    ):
        """``members`` and ``extract`` come from :func:`_open_member_archive`;
        ``root`` is the directory inside the archive that forms the tree."""
        super().__init__(path / root)
        self._members = _rebase_members(members, root)
        self._extract = extract
        self._root = root

    def glob(self, config: dict[str, Any]) -> dict[Match, Subtree]:
        return {
            match: self._subtree(match.path, indices)
            for match, indices in _glob_archive_listing(
                self._members, config, self
            ).items()
        }

    def whole(self) -> Subtree:
        return self._subtree("", [i for i, m in enumerate(self._members) if m.parts])

    def subtrees_by_member_names(
        self, names_by_subtree: dict[str, set[str]]
    ) -> dict[str, Subtree]:
        """One subtree per entry of ``names_by_subtree``, of the members with
        the listed names (as the preprocessing metadata lists the images of a
        bundle), so that each subtree is named by its key.

        Each subtree's members are extracted to their paths in the archive,
        as one subtree's members need not share a directory.
        """
        return {
            name: _ArchiveSubtree(self.path / name, self._extractor("", indices))
            for name, indices in _members_by_name(
                self._members, names_by_subtree, self
            ).items()
        }

    def _subtree(self, path: str, indices: list[int]) -> Subtree:
        return _ArchiveSubtree(self.path / path, self._extractor(path, indices))

    def _extractor(self, path: str, indices: list[int]) -> Callable[[Path], Path]:
        def extract(dest: Path) -> Path:
            self._extract(str(dest), indices)
            # Members keep their full paths in the archive.
            return dest / self._root / path

        return extract


def _members_by_name(
    members: Sequence[_Member], names_by_group: dict[str, set[str]], where: object
) -> dict[str, list[int]]:
    """Group an archive's members by name, as the preprocessing metadata of
    each group lists them in ``names_by_group``. ``where`` names the archive
    in log messages.

    Returns the positions of each group's members, in archive order so
    extracting one group after another reads forward through the archive.
    """
    # Preprocessing names tar members with ``lstrip("./")``. Normalizing both
    # sides the same way keeps the names matching wherever that strip removes
    # more than a leading "./" (e.g. from ".hidden").
    group_of = {
        name.lstrip("./"): group
        for group, names in names_by_group.items()
        for name in names
    }
    groups: dict[str, list[int]] = {group: [] for group in names_by_group}
    found = set()
    for index, member in enumerate(members):
        name = "/".join(member.parts).lstrip("./")
        if (group := group_of.get(name)) is not None:
            groups[group].append(index)
            found.add(name)
    missing_by_group: dict[str, list[str]] = {}
    for name in group_of.keys() - found:
        missing_by_group.setdefault(group_of[name], []).append(name)
    for group, missing in missing_by_group.items():
        logger.warning(
            "%s: %d of %d images listed in the preprocessing metadata of %s "
            "are not in the archive, e.g. %s",
            where,
            len(missing),
            len(names_by_group[group]),
            group,
            missing[0],
        )
    return groups


@contextlib.contextmanager
def open_file_tree(path: Path, archive_at: str = "") -> Iterator[FileTree]:
    """Open a directory or an archive file as a :class:`FileTree`.

    With ``archive_at``, the tree is the directory (ending in "/") or archive
    file at that path inside the zip archive ``path``. Zip and tar archives are
    read from their member listing; a cyz file, which has no members to
    extract one at a time, is extracted as a whole.
    """
    if not archive_at:
        with _open_file_tree(path, path) as tree:
            yield tree
        return
    if detect_data_format(path) != "zip":
        raise ValueError(
            f"cannot open {archive_at!r} inside {path}, which is not a zip archive"
        )
    with _open_member_archive(path, "zip") as (members, extract):
        if archive_at.endswith("/"):
            yield ArchiveTree(path, members, extract, root=archive_at)
            return
        target = PurePosixPath(archive_at).parts
        with tempfile.TemporaryDirectory() as tmp:
            extract(tmp, [i for i, m in enumerate(members) if m.parts == target])
            with _open_file_tree(Path(tmp, *target), path / archive_at) as tree:
                yield tree


@contextlib.contextmanager
def _open_file_tree(on_disk: Path, path: Path) -> Iterator[FileTree]:
    """Open the directory or archive file ``on_disk`` as the tree named ``path``."""
    format_type = detect_data_format(on_disk)
    if format_type in ("tar", "zip"):
        with _open_member_archive(on_disk, format_type) as (members, extract):
            yield ArchiveTree(path, members, extract)
    elif format_type == "directory":
        yield DirectoryTree(on_disk, path=path)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            extract_archive(format_type, on_disk, Path(tmp))
            yield DirectoryTree(Path(tmp), path=path)
