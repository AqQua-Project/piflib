from enum import StrEnum, auto


class Status(StrEnum):
    """
    Enum representing the status of a report.

    Semantics are hierarchical: statuses are first assigned to bundle-level
    reports, then aggregated into work-unit reports, and finally aggregated into
    image-set reports.

    Attributes:
        SUCCESS: Full success at the current level.

            - Bundle: all images in the bundle were written.
            - WorkUnit/ImageSet: all direct children are SUCCESS.

        FAILED: Premature termination at the current level due to a hard error.
            Typically accompanied by an `error` field.
        SKIPPED: Processing intentionally not attempted.
            Used when the unit is deliberately bypassed (e.g. already converted).
        INCOMPLETE: Processing finished, but at least one child did not succeed,
            while no hard failure was raised at this level.

            - Bundle: Some images were dropped.
            - WorkUnit/ImageSet: At least one direct child is not SUCCESS.

        EMPTY: No convertible items were found at this level.

            - Bundle: No valid images in the bundle.
            - WorkUnit/ImageSet: All direct children are EMPTY.
    """

    SUCCESS = auto()
    FAILED = auto()
    SKIPPED = auto()
    INCOMPLETE = auto()
    EMPTY = auto()
