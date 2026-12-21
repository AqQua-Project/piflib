"""
Classes and helpers for reporting the outcome of data conversion.

The ``Report`` / ``WorkUnitReport`` hierarchy is used in two distinct ways:

* **Audit log** (``reports/*.jsonl`` in each ImageSet output directory) —
  ``DoJsonReport`` appends one JSON line per WorkUnit per run.  Multiple runs
  accumulate into the same directory, preserving the full retry history.
  Useful for debugging and observability.

* **Status sidecar** (``<slug>-meta-<id>.status.json`` next to each parquet) —
  ``WorkUnitReport.dumps()`` / ``WorkUnitReport.loads()`` are used by
  ``WorkUnit.write()`` to atomically commit the outcome of a WorkUnit and to
  read it back on restart.  Only the *current* committed state is stored; the
  sidecar is overwritten on each successful commit.

These two uses are intentionally separate: the reports answer
"what happened over time?", the sidecar answers "what is committed right now?".

Classes:
    ErrorReport: Dataclass for capturing error details.
    Report: Dataclass for representing a report with no child elements.
    WorkUnitReport: Subclass of Report for handling reports of work units.
    DoReport: Abstract base class for reporting mechanisms.
    DoJsonReport: Implementation of DoReport for JSON-based reporting.
"""

import json
import traceback
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self, override

from piflib.core.enums import DataSplit
from piflib.core.manifest import ManifestEntry
from piflib.core.status import Status


@dataclass
class ErrorReport:
    """
    Dataclass for capturing error details.

    Attributes:
        type: The type of the exception.
        message: The error message.
        traceback: The traceback of the exception, if available.
    """

    type: str
    message: str
    traceback: str | None = None

    @classmethod
    def from_exception(cls, e: Exception, limit: int | None = None) -> Self:
        """
        Create an ErrorReport instance from an exception.

        Args:
            e: The exception to capture.
            limit: The maximum number of stack trace entries to include.

        Returns:
            An ErrorReport instance containing details of the exception.
        """
        tb_str = "".join(traceback.format_exception(e, limit=limit))
        return cls(
            type=type(e).__name__,
            message=str(e),
            traceback=tb_str,
        )


@dataclass
class Report:
    """
    Dataclass for representing a generic report.

    `Report` is the common payload used at all conversion levels
    (bundle/work-unit/image-set). Parent levels aggregate their result from the
    reports of their direct children.

    Attributes:
        id: Identifier of the reported unit.
            In practice this is typically the bundle name, work-unit key, or
            image-set UUID.
        status: Outcome at this level.
            For parent levels this is derived from child reports (see
            ``WorkUnitReport.from_bundle_reports`` and ImageSet aggregation in
            ``base.py``).
        num_samples_converted: Count of successfully written image samples.

            - Bundle level: number of images written for that bundle
              (possibly reduced if invalid images were dropped).
            - WorkUnit level: sum of bundle ``num_samples_converted``,
              independent of overall work-unit status.
            - ImageSet level: sum of work-unit ``num_samples_converted``,
              independent of overall image-set status.

            This is additive across hierarchy levels.
        message: Optional human-readable context (e.g. skip reason,
            incompleteness details).
        error: Optional structured error for failure states.
        flags: Extensible list of flag strings attached to this report
            (e.g. ``"partly-missing"``).
        missing_metadata_columns: Sorted list of column names that contained
            NaN/NA/NaT values in the bundle metadata, ``[]`` if all
            metadata was complete. Set together with the ``"partly-missing"``
            flag.
    """

    id: str
    status: Status
    num_samples_converted: int = 0
    message: str | None = None
    error: ErrorReport | None = None
    flags: list[str] = field(default_factory=list)
    missing_metadata_columns: list[str] = field(default_factory=list)

    def dumps(self) -> str:
        """
        Serialize the report to a JSON string.

        Returns:
            A JSON string representation of the report.
        """
        return json.dumps(asdict(self))

    @classmethod
    def loads(cls, s: str) -> Self:
        """
        Deserialize a report from a JSON string produced by ``dumps``.

        Rehydrates the nested ``ErrorReport`` (if present). Subclasses that
        nest other dataclasses override this to rehydrate their children.
        """
        d = json.loads(s)
        return cls._from_dict(d)

    @classmethod
    def _from_dict(cls, d: dict) -> Self:
        if d.get("error") is not None:
            d["error"] = ErrorReport(**d["error"])
        if "status" in d and not isinstance(d["status"], Status):
            d["status"] = Status(d["status"])
        return cls(**d)

    @property
    def is_success(self) -> bool:
        """
        Check if the report indicates success.

        Returns:
            True if the status is SUCCESS, False otherwise.
        """
        return self.status == Status.SUCCESS

    @property
    def is_empty(self) -> bool:
        """
        Check if the report indicates an empty result.

        Returns:
            True if the status is EMPTY, False otherwise.
        """
        return self.status == Status.EMPTY

    @property
    def is_failure(self) -> bool:
        """
        Check if the report indicates failure.

        Returns:
            True if the status is FAILED, False otherwise.
        """
        return self.status == Status.FAILED

    @classmethod
    def success(
        cls,
        id: str,
        num_samples_converted: int,
        missing_metadata_columns: list[str] | None = None,
    ) -> Self:
        """
        Create a success report.

        Args:
            id: The identifier of the report.
            num_samples_converted: The number of images successfully processed.
            missing_metadata_columns: Sorted list of column names that contained
                NaN/NA/NaT values in the bundle metadata. When non-empty, the
                ``"partly-missing"`` flag is set automatically.

        Returns:
            A Report instance with SUCCESS status.
        """
        missing_metadata_columns = missing_metadata_columns or []
        return cls(
            id,
            Status.SUCCESS,
            num_samples_converted,
            flags=["partly-missing"] if missing_metadata_columns else [],
            missing_metadata_columns=missing_metadata_columns,
        )

    @classmethod
    def failure(
        cls, id: str, error: ErrorReport, num_samples_converted: int = 0
    ) -> Self:
        """
        Create a failure report.

        Args:
            id: The identifier of the report.
            error: The ErrorReport instance capturing the error details.

        Returns:
            A Report instance with FAILED status.
        """
        return cls(
            id, Status.FAILED, num_samples_converted=num_samples_converted, error=error
        )

    @classmethod
    def skipped(
        cls, id: str, num_samples_converted: int = 0, message: str | None = None
    ) -> Self:
        """
        Create a skipped report.

        Args:
            id: The identifier of the report.
            num_samples_converted: The number of images that have already been converted in a previous run.
            message: An optional message explaining why the conversion was skipped.

        Returns:
            A Report instance with SKIPPED status.
        """
        return cls(
            id,
            Status.SKIPPED,
            num_samples_converted=num_samples_converted,
            message=message,
        )

    @classmethod
    def empty(cls, id: str) -> Self:
        """
        Create an empty report.

        Args:
            id: The identifier of the report.

        Returns:
            A Report instance with EMPTY status.
        """
        return cls(id, Status.EMPTY)

    @classmethod
    def incomplete(
        cls,
        id: str,
        num_samples_converted: int,
        message: str | None = None,
        missing_metadata_columns: list[str] | None = None,
    ) -> Self:
        """
        Create an incomplete report.

        Args:
            id: The identifier of the report.
            num_samples_converted: The number of images successfully processed.
            message: An optional message explaining the incomplete status.
            missing_metadata_columns: Sorted list of column names that contained
                NaN/NA/NaT values in the bundle metadata. When non-empty, the
                ``"partly-missing"`` flag is set automatically.

        Returns:
            A Report instance with INCOMPLETE status.
        """
        missing_metadata_columns = missing_metadata_columns or []
        return cls(
            id,
            Status.INCOMPLETE,
            num_samples_converted,
            message=message,
            flags=["partly-missing"] if missing_metadata_columns else [],
            missing_metadata_columns=missing_metadata_columns,
        )


@dataclass
class WorkUnitReport(Report):
    """
    Subclass of Report for handling reports of work units.

    A work-unit report nests bundle-level reports and summarizes them into a
    single status/count pair.

    Attributes:
        bundle_reports: A list of reports associated with the work unit.
        parquet_checksum: Checksum of the final parquet file, set once it has
            been written (``None`` for WorkUnits with no final files, e.g.
            FAILED or EMPTY). Used to build the ImageSet-level manifest.
        lmdb_checksums: Checksum of the final LMDB ``data.mdb`` file for each dataset split,
        set alongside ``parquet_checksum``.
    """

    bundle_reports: list[Report] | None = None
    parquet_checksum: ManifestEntry | None = None
    lmdb_checksums: dict[DataSplit | None, ManifestEntry | None] = field(
        default_factory=lambda: {s: None for s in list(DataSplit) + [None]}
    )

    @classmethod
    @override
    def _from_dict(cls, d: dict) -> Self:
        if d.get("bundle_reports") is not None:
            d["bundle_reports"] = [Report._from_dict(br) for br in d["bundle_reports"]]
        if d.get("parquet_checksum") is not None:
            d["parquet_checksum"] = ManifestEntry(**d["parquet_checksum"])
        if d.get("lmdb_checksum") is not None:
            d["lmdb_checksum"] = ManifestEntry(**d["lmdb_checksum"])
        return super()._from_dict(d)

    @classmethod
    def from_bundle_reports(
        cls, id: str, reports: list[Report], error: ErrorReport | None = None
    ) -> Self:
        """
        Create a WorkUnitReport from bundle reports.

        Aggregation semantics used by conversion code:

        - ``num_samples_converted`` is the sum of child bundle counts.
        - If ``error`` is provided, status is ``FAILED`` regardless of children.
        - Else status is ``SUCCESS`` only if every child report is ``SUCCESS``.
        - Else status is ``INCOMPLETE`` (including when any child is SKIPPED,
            EMPTY, FAILED, or INCOMPLETE without a work-unit-level hard failure).

        This mirrors image-set aggregation in ``base.py`` where work-unit
        reports are summed and image-set status becomes SUCCESS only if all
        work-units are SUCCESS, EMPTY only if all are EMPTY, and otherwise
        INCOMPLETE (except explicit early FAILURE in the parallel path).

        Args:
            id: The identifier of the work unit.
            reports: A list of reports associated with the work unit.
            error: An optional error report.

        Returns:
            A WorkUnitReport instance summarizing the bundle reports.
        """
        num_samples_converted = 0
        success = error is None
        for report in reports:
            num_samples_converted += report.num_samples_converted
            success &= report.is_success

        if error is not None or (
            len(reports) != 0 and all(report.is_failure for report in reports)
        ):
            status = Status.FAILED
            if error is None:
                messages = "; ".join(
                    f"{r.id}: {r.error.message if r.error else 'no error'}"
                    for r in reports
                )
                error = ErrorReport(type="AggregatedFailure", message=messages)
        elif all(report.is_empty for report in reports) or len(reports) == 0:
            status = Status.EMPTY
        elif success:
            status = Status.SUCCESS
        else:
            status = Status.INCOMPLETE

        missing_cols = sorted(
            {col for r in reports for col in r.missing_metadata_columns}
        )

        return cls(
            id,
            status=status,
            num_samples_converted=num_samples_converted,
            bundle_reports=reports,
            error=error,
            flags=["partly-missing"] if missing_cols else [],
            missing_metadata_columns=missing_cols,
        )

    @classmethod
    def skipped_with_reports(
        cls, id: str, bundle_reports: list[Report], message: str | None = None
    ) -> Self:
        """
        Create a skipped WorkUnitReport with associated bundle reports.

        Args:
            id: The identifier of the work unit.
            bundle_reports: A list of reports associated with the work unit.
            message: An optional message explaining why the operation was skipped.

        Returns:
            A WorkUnitReport instance with SKIPPED status.
        """
        return cls(
            id, status=Status.SKIPPED, message=message, bundle_reports=bundle_reports
        )


class DoReport(ABC):
    """
    Abstract base class for reporting mechanisms.

    Methods:
        report: Abstract method for reporting.
    """

    @abstractmethod
    def report(self, report_id: str, report: Report) -> None:
        """
        Abstract method for reporting.

        Args:
            report_id: The identifier of the report.
            report: The Report instance to be reported.
        """
        pass

    @abstractmethod
    def write_summary(self, report_id: str, report: Report) -> None:
        """
        Write the final, top-level report for a run (e.g. an ImageSet's
        overall outcome), as opposed to the per-child entries appended via
        ``report``/``__call__``.

        Args:
            report_id: The identifier of the report.
            report: The Report instance to be written.
        """
        pass

    def __call__(self, report_id: str, report: Report) -> None:
        """
        Call the report method.

        Args:
            report_id: The identifier of the report.
            report: The Report instance to be conveyed.
        """
        self.report(report_id, report)


class DoJsonReport(DoReport):
    """
    Implementation of DoReport for JSON-based reporting.

    Attributes:
        dest: The destination path for storing JSON reports.
    """

    def __init__(self, dest: Path):
        """
        Initialize the DoJsonReport instance.

        Args:
            dest: The destination path for storing JSON reports.
        """
        self.dest = dest

    @override
    def report(self, report_id: str, report: Report) -> None:
        """
        Write the report to a JSON file.

        Args:
            report_id: The identifier of the report.
            report: The Report instance to be written.
        """
        with open((self.dest / report_id).with_suffix(".jsonl"), "a") as f:
            f.write(report.dumps() + "\n")

    @override
    def write_summary(self, report_id: str, report: Report) -> None:
        """
        Write the top-level summary report to ``<report_id>-summary.json``.

        Args:
            report_id: The identifier of the report.
            report: The Report instance to be written.
        """
        (self.dest / f"{report_id}-summary.json").write_text(report.dumps())


class DoNullReport(DoReport):
    """
    No-Op implementation of DoReport (e.g., for use in combination with `dry_run`)
    """

    @override
    def report(self, report_id: str, report: Report) -> None:
        return

    @override
    def write_summary(self, report_id: str, report: Report) -> None:
        return
