"""
Checksums for conversion output files, and an aggregated per-ImageSet
manifest built from them, so a converted dataset can later be validated for
completeness.

``ManifestEntry`` is embedded directly into the existing WorkUnit status
sidecar (see ``WorkUnitReport.parquet_checksum`` / ``.lmdb_checksum`` in
``core/reporting.py``) rather than living in a separate file — the
sidecar is already the atomically-committed source of truth for "what this
WorkUnit produced".

The ImageSet-level ``manifest.json`` is built by ``aggregate_manifest`` from
those sidecars.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

#: Files up to this size are hashed in full ("sha256"); larger files are
#: hashed over a fixed-size sample instead ("sha256-sampled") so validating a
#: multi-GB LMDB file stays cheap.
FULL_HASH_MAX_BYTES = 8 * 1024 * 1024  # 8 MiB
#: Size of each sampled chunk (start / middle / end) for "sha256-sampled".
SAMPLE_BYTES = 1 * 1024 * 1024  # 1 MiB


def _sha256_full(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_sampled(path: Path, size: int) -> str:
    # Mix in the size so truncation/growth is caught even if the sampled
    # bytes happen to coincide (e.g. a run of zero pages in a sparse file).
    h = hashlib.sha256()
    h.update(str(size).encode())
    with open(path, "rb") as f:
        for offset in (0, (size - SAMPLE_BYTES) // 2, size - SAMPLE_BYTES):
            f.seek(offset)
            h.update(f.read(SAMPLE_BYTES))
    return h.hexdigest()


def checksum_file(path: Path, algorithm: str | None = None) -> tuple[int, str, str]:
    """Return ``(size, algorithm, hexdigest)`` for *path*.

    If *algorithm* is not given, it is picked from the file's current size
    (full ``sha256`` up to ``FULL_HASH_MAX_BYTES``, ``sha256-sampled``
    beyond). Pass the algorithm explicitly (e.g. during validation, using the
    value recorded in a ``ManifestEntry``) so a later change to the size
    threshold can't turn a legitimate file into a false "checksum-mismatch".
    """
    size = path.stat().st_size
    if algorithm is None:
        algorithm = "sha256" if size <= FULL_HASH_MAX_BYTES else "sha256-sampled"
    if algorithm == "sha256":
        digest = _sha256_full(path)
    elif algorithm == "sha256-sampled":
        digest = _sha256_sampled(path, size)
    else:
        raise ValueError(f"unknown checksum algorithm: {algorithm!r}")
    return size, algorithm, digest


@dataclass
class ManifestEntry:
    """One tracked output file.

    Attributes:
        path: Path relative to the ImageSet output directory (POSIX separators).
        size: File size in bytes at the time of hashing.
        algorithm: ``"sha256"`` or ``"sha256-sampled"`` (see ``checksum_file``).
        checksum: Hex digest.
    """

    path: str
    size: int
    algorithm: str
    checksum: str

    @classmethod
    def from_file(cls, file_path: Path, *, relative_to: Path) -> Self:
        size, algorithm, checksum = checksum_file(file_path)
        return cls(
            path=file_path.relative_to(relative_to).as_posix(),
            size=size,
            algorithm=algorithm,
            checksum=checksum,
        )


@dataclass
class Manifest:
    """Aggregated ImageSet-level manifest of tracked output files."""

    image_set_uuid: str
    generated: str  # ISO-8601 UTC timestamp
    entries: list[ManifestEntry] = field(default_factory=list)

    def dumps(self) -> str:
        return json.dumps(
            {
                "image_set_uuid": self.image_set_uuid,
                "generated": self.generated,
                "entries": [vars(e) for e in self.entries],
            },
            indent=2,
        )

    @classmethod
    def loads(cls, s: str) -> Self:
        d = json.loads(s)
        return cls(
            image_set_uuid=d["image_set_uuid"],
            generated=d["generated"],
            entries=[ManifestEntry(**e) for e in d["entries"]],
        )

    def save(self, path: Path) -> None:
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(self.dumps())
        tmp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.loads(path.read_text())


def aggregate_manifest(image_set_dir: Path, image_set_uuid: str) -> Manifest:
    """Build a Manifest from the ``parquet_checksum`` / ``lmdb_checksum``
    fields of every ``*.status.json`` sidecar in *image_set_dir*.
    """
    entries: list[ManifestEntry] = []
    for sidecar_path in sorted(image_set_dir.glob("*.status.json")):
        d = json.loads(sidecar_path.read_text())
        if d["parquet_checksum"] is not None:
            entries.append(ManifestEntry(**d["parquet_checksum"]))
        for lmdb_entry in d["lmdb_checksums"].values():
            if lmdb_entry is not None:
                entries.append(ManifestEntry(**lmdb_entry))
    return Manifest(
        image_set_uuid=image_set_uuid,
        generated=datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat(),
        entries=entries,
    )


@dataclass
class ValidationMismatch:
    """One discrepancy found between a manifest entry and the file on disk."""

    path: str
    reason: str  # "missing" | "size-mismatch" | "checksum-mismatch"
    expected: str | None = None
    actual: str | None = None


def validate_manifest(
    image_set_dir: Path, manifest: Manifest
) -> list[ValidationMismatch]:
    """Recompute checksums for every entry in *manifest* and report mismatches."""
    mismatches: list[ValidationMismatch] = []
    for entry in manifest.entries:
        file_path = image_set_dir / entry.path
        if not file_path.is_file():
            mismatches.append(ValidationMismatch(entry.path, "missing"))
            continue
        size = file_path.stat().st_size
        if size != entry.size:
            mismatches.append(
                ValidationMismatch(
                    entry.path, "size-mismatch", str(entry.size), str(size)
                )
            )
            continue
        _, _, checksum = checksum_file(file_path, algorithm=entry.algorithm)
        if checksum != entry.checksum:
            mismatches.append(
                ValidationMismatch(
                    entry.path, "checksum-mismatch", entry.checksum, checksum
                )
            )
    return mismatches
