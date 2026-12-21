"""Command line interface: ``piflib convert``, ``piflib assign-ids`` and
``piflib export-ecotaxa``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from piflib.core.base import (
    ImageSet,
    Repository,
    RepositoryCatalog,
    Settings,
    lmdb_key_initial,
    open_image_set,
    raw_settings_path,
    reader_class,
    reader_names,
    setup_logging,
)
from piflib.core.ids import assign_ids
from piflib.core.plugins import PluginError
from piflib.core.status import Status
from piflib.exporters.ecotaxa import (
    ANNOTATION_STATUSES,
    DEFAULT_MAX_OBJECTS,
    export_ecotaxa,
)
from piflib.readers.pif import PifImageSet

# A conversion that was skipped was already done, which is as good as a success.
_OK_STATUSES = frozenset({Status.SUCCESS, Status.SKIPPED})

_CATALOG_SETTINGS = raw_settings_path(Path(), RepositoryCatalog.SETTINGS_FILE_STEM).name
_REPOSITORY_SETTINGS = raw_settings_path(Path(), Repository.SETTINGS_FILE_STEM).name


def _convertible_readers() -> list[str]:
    # "null" marks data that is not readable yet and cannot be converted.
    return [name for name in reader_names() if name != "null"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piflib",
        description="Convert plankton imaging data to PIF and export it.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    convert = commands.add_parser(
        "convert",
        help="convert a single image set",
        description=(
            "Convert the image set in IMAGE_SET (a directory containing an "
            f"{ImageSet.settings_path(Path()).name}, or an "
            f"{PifImageSet.settings_path(Path()).name} for the pif reader) and write "
            "the result into OUT."
        ),
    )
    convert.add_argument("image_set", metavar="IMAGE_SET", type=Path)
    convert.add_argument(
        "--reader",
        required=True,
        choices=_convertible_readers(),
        help="the reader that interprets the image set",
    )
    convert.add_argument(
        "--out", required=True, type=Path, help="directory to write the output into"
    )
    convert.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="number of parallel workers (default: %(default)s, i.e. sequential)",
    )
    convert.add_argument(
        "--dry-run", action="store_true", help="go through the data but write nothing"
    )
    convert.add_argument(
        "--retry-status",
        action="append",
        type=Status,
        choices=[Status.INCOMPLETE, Status.EMPTY],
        default=[],
        help=(
            "also redo work units that previously ended with this status "
            "(failed ones are always redone); may be repeated"
        ),
    )
    keys = convert.add_mutually_exclusive_group()
    keys.add_argument(
        "--lmdb-key-initial",
        type=int,
        help=(
            "start of the LMDB key range; only matters if the output is later "
            "combined with other image sets (default: 0)"
        ),
    )
    keys.add_argument(
        "--image-set-id",
        type=int,
        help=(
            "start the LMDB key range where a catalog conversion would for the image "
            "set with this ID (its entry in [image-set-ids] of its repository.toml)"
        ),
    )
    convert.add_argument(
        "--repository-id",
        type=int,
        help=(
            "with --image-set-id: the ID of the image set's repository (its entry "
            "in [repository-ids] of the repository-catalog.toml; default: 0)"
        ),
    )
    convert.add_argument(
        "-v", "--verbose", action="store_true", help="debug logging and tracebacks"
    )

    assign_ids = commands.add_parser(
        "assign-ids",
        help="assign the repository and image set IDs that catalog conversion needs",
        description=(
            "Give each repository and image set in PATH (a raw repository catalog, "
            f"i.e. a directory containing a {_CATALOG_SETTINGS}, or a single "
            f"repository, containing a {_REPOSITORY_SETTINGS}) that has "
            "no ID yet a new one, and write the IDs into the settings files. "
            "Existing IDs are kept, and new ones count on from the highest. Image "
            "sets without an image-set-uuid get one. "
            "The IDs have to stay the same for good: assign them in the original raw "
            "data, not in a copy, and keep the changed files."
        ),
    )
    assign_ids.add_argument("path", metavar="PATH", type=Path)
    assign_ids.add_argument(
        "--include",
        action="append",
        metavar="PATTERN",
        help="only the members of PATH that match this glob pattern; may be repeated",
    )
    assign_ids.add_argument(
        "--exclude",
        action="append",
        metavar="PATTERN",
        help="leave out the members of PATH that match this glob pattern; may be repeated",
    )
    assign_ids.add_argument(
        "--dry-run",
        action="store_true",
        help="log what would be assigned, but write nothing",
    )
    assign_ids.add_argument(
        "-v", "--verbose", action="store_true", help="debug logging and tracebacks"
    )

    export = commands.add_parser(
        "export-ecotaxa",
        help="export a converted image set as EcoTaxa import archives",
        description=(
            "Write the PIF image set in IMAGE_SET (the output of 'piflib convert') "
            "as EcoTaxa import archives into OUT."
        ),
    )
    export.add_argument("image_set", metavar="IMAGE_SET", type=Path)
    export.add_argument(
        "--out", required=True, type=Path, help="directory to write the archives into"
    )
    export.add_argument(
        "--max-objects",
        type=int,
        default=DEFAULT_MAX_OBJECTS,
        help=(
            "split the image set into several archives of at most this many images "
            "(default: %(default)s)"
        ),
    )
    export.add_argument(
        "--annotation-status",
        choices=ANNOTATION_STATUSES,
        default="predicted",
        help=(
            "EcoTaxa status of the exported labels (default: %(default)s). The PIF "
            "does not record whether a label was made by a human, so use "
            "'validated' only for image sets whose labels are known to be "
            "human-checked."
        ),
    )
    export.add_argument(
        "-v", "--verbose", action="store_true", help="debug logging and tracebacks"
    )
    return parser


def _convert(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        image_set_class = reader_class(args.reader)
    except PluginError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not image_set_class.exists_at(args.image_set):
        parser.error(
            f"{args.image_set} does not contain an "
            f"{image_set_class.settings_path(args.image_set).name}"
        )
    if args.workers < 1:
        parser.error(f"--workers must be at least 1, got {args.workers}")
    if args.out.resolve().is_relative_to(args.image_set.resolve()):
        parser.error(f"--out must lie outside the image set {args.image_set}")
    if args.image_set_id is not None:
        try:
            key = lmdb_key_initial(args.repository_id or 0, args.image_set_id)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.repository_id is not None:
        parser.error("--repository-id needs --image-set-id")
    else:
        key = args.lmdb_key_initial or 0

    setup_logging(args.verbose)
    try:
        with open_image_set(args.image_set, reader=args.reader) as image_set:
            report = image_set.write_to(
                args.out,
                key,
                dry_run=args.dry_run,
                n_workers=args.workers,
                verbose=args.verbose,
                retry_statuses=frozenset(args.retry_status),
            )
    except (ValueError, PluginError) as exc:
        if args.verbose:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if report.status == Status.SKIPPED:
        print(f"skipped: already converted ({report.num_samples_converted} samples)")
    else:
        print(f"{report.status}: {report.num_samples_converted} samples converted")
    return 0 if report.status in _OK_STATUSES else 1


def _assign_ids(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    setup_logging(args.verbose)
    try:
        if RepositoryCatalog.exists_at(args.path):
            collection = RepositoryCatalog(args.path, args.include, args.exclude)
        elif Repository.exists_at(args.path):
            settings = Settings(
                raw_settings_path(args.path, Repository.SETTINGS_FILE_STEM)
            )
            collection = Repository(args.path, settings, args.include, args.exclude)
        else:
            parser.error(
                f"{args.path} contains neither a {_CATALOG_SETTINGS} nor a "
                f"{_REPOSITORY_SETTINGS}"
            )
        assigned = assign_ids(collection, dry_run=args.dry_run)
    except (ValueError, PluginError) as exc:
        if args.verbose:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1

    action = "dry run, would assign" if args.dry_run else "assigned"
    print(f"{action} new IDs: {len(assigned)}")
    return 0


def _export_ecotaxa(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not PifImageSet.exists_at(args.image_set):
        parser.error(
            f"{args.image_set} does not contain an "
            f"{PifImageSet.settings_path(args.image_set).name}"
        )
    if args.max_objects < 1:
        parser.error("--max-objects must be at least 1")

    setup_logging(args.verbose)
    try:
        paths = export_ecotaxa(
            args.image_set,
            args.out,
            max_objects=args.max_objects,
            annotation_status=args.annotation_status,
        )
    except (ValueError, PluginError) as exc:
        if args.verbose:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for path in paths:
        print(f"wrote {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {
        "convert": _convert,
        "assign-ids": _assign_ids,
        "export-ecotaxa": _export_ecotaxa,
    }
    return commands[args.command](args, parser)
