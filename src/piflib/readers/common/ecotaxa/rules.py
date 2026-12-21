"""
Rules, which derive one metadata column from the object table, the building blocks
they are made of, and :py:class:`InstrumentRules`, the rules of one sensor family.
See :py:mod:`piflib.readers.common.ecotaxa` for an introduction.
"""

import contextlib
import dataclasses
import logging
import textwrap
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final

import pandas as pd

_SOURCE: ContextVar[str | None] = ContextVar("ecotaxa_rules_source", default=None)


class _SourcePrefix(logging.Filter):
    """Puts the source of the table that rules are applied to (see `deriving_from`)
    in front of each message, so that a warning can be traced to its bundle when
    many are converted at once."""

    def filter(self, record: logging.LogRecord) -> bool:
        source = _SOURCE.get()
        if source is not None and isinstance(record.args, tuple):
            message = str(record.msg)
            if not record.args:
                # The message is now formatted with arguments, and has none of its own.
                message = message.replace("%", "%%")
            record.msg = "%s: " + message
            record.args = (source, *record.args)
        return True


_SOURCE_PREFIX: Final = _SourcePrefix()


def prefix_source_in(logger: logging.Logger) -> None:
    """Let `logger` name the source of the table in the messages it logs while rules
    are applied to it (see `deriving_from`), as the loggers of this package do.
    Modules with rules of their own call it for their logger."""
    logger.addFilter(_SOURCE_PREFIX)


@contextlib.contextmanager
def deriving_from(source: str) -> Iterator[None]:
    """Name `source` (e.g. the path of a bundle) in the messages that the loggers of
    rules log meanwhile (see `prefix_source_in`), such as::

        /data/EcoTaxa/16198/raw/objects.003.json.gz: 3 values of acq_pixel are not
        positive; taken as unknown
    """
    token = _SOURCE.set(source)
    try:
        yield
    finally:
        _SOURCE.reset(token)


logger = logging.getLogger(__name__)
prefix_source_in(logger)

#: Derives one metadata column from the object table.
Rule = Callable[[pd.DataFrame], pd.Series]

_Pair = tuple[pd.Series, pd.Series]

#: Takes a pair of values that one source gives each object -- latitude and
#: longitude, or minimum and maximum depth in m -- and returns it with the values
#: that stand for "unknown" as NaN. The text names the source, for warnings.
PlaceholderFilter = Callable[[pd.Series, pd.Series, str], _Pair]


def numeric(values: pd.Series) -> pd.Series:
    """Parse numbers; EcoTaxa exports and free columns hold them as strings.
    Unparseable values become NaN."""
    return pd.to_numeric(values, errors="coerce")


def column(table: pd.DataFrame, name: str) -> pd.Series:
    """Return a column of the object table, or an all-missing one if the project
    (or export) does not have it."""
    if name in table.columns:
        return table[name]
    # Debug only: rules look up many optional columns for every bundle, and a field
    # that ends up without any value is warned about by the caller.
    logger.debug("The EcoTaxa project has no column %r", name)
    return pd.Series(None, index=table.index, dtype=object)


def first_of(*rules: Rule | None) -> Rule:
    """Rule that gives each object the value of the first of `rules` that has one
    for it. A chain among `rules` is taken apart, so that `first_of(first_of(a, b),
    c)` is `first_of(a, b, c)`, which gives the same values, and a single rule is
    returned as it is.

    A rule is only applied while objects still lack a value, so that the columns
    of a fallback are looked up (and logged if missing) only when it is needed.
    None stands for no rule and is skipped, so that a sensor family's rule for a
    field (see `InstrumentRules`) can be extended whether the family has one or
    not.

    Raises:
        ValueError: If all of `rules` are None.
    """
    applicable = tuple(
        each
        for rule in rules
        if rule is not None
        for each in (rule.rules if isinstance(rule, _FirstOf) else (rule,))
    )
    if not applicable:
        raise ValueError("first_of needs at least one rule")
    if len(applicable) == 1:
        return applicable[0]
    return _FirstOf(applicable)


@dataclass(frozen=True, repr=False)
class _FirstOf:
    rules: tuple[Rule, ...]

    def __call__(self, table: pd.DataFrame) -> pd.Series:
        values = self.rules[0](table)
        for rule in self.rules[1:]:
            if values.notna().all():
                break
            values = values.fillna(rule(table))
        return values

    def __repr__(self) -> str:
        return describe(self)


@dataclass(frozen=True, repr=False)
class _Described:
    description: str
    function: Callable[..., Any]

    def __call__(self, *args: Any) -> Any:
        return self.function(*args)

    def __repr__(self) -> str:
        return self.description


def described(description: str, function: Callable[..., Any]) -> Callable[..., Any]:
    """`function` (a rule or placeholder filter), which `describe` and its ``repr``
    show as `description`. For functions built by other functions, whose own name
    is that of an inner function, e.g. ``number_in.<locals>.number``."""
    return _Described(description, function)


def describe(rule: Callable[..., Any]) -> str:
    """What `rule` (or a placeholder filter) does, as far as its parts tell: a
    `first_of` chain lists its rules, one per line, in the order they are tried; a
    rule made by `number_in` names its column; a plain function its name. E.g.::

        first_of(
            number_in('object_cal_const', positive=True),
            particle_pixel_size_* (mm) of processes by_zooprocess_software,
            process_pixel (um) of processes by_zooprocess_software,
            visualspreadsheet_pixel_size_um,
        )
    """
    if isinstance(rule, _FirstOf):
        listed = "".join(
            textwrap.indent(describe(each), "    ") + ",\n" for each in rule.rules
        )
        return f"first_of(\n{listed})"
    if isinstance(rule, _Described):
        return rule.description
    return getattr(rule, "__name__", repr(rule))


def wrap_each_rule(rule: Rule, wrap: Callable[[Rule], Rule]) -> Rule:
    """Return `rule` with `wrap` applied to each of the rules that it tries in turn
    (those chained by `first_of`, also within each other), or to `rule` itself if it
    is no such chain.

    A `wrap` that drops implausible values thus lets the next rule of the chain
    apply, where wrapping the whole chain would leave those objects without a
    value.
    """
    if isinstance(rule, _FirstOf):
        return _FirstOf(tuple(wrap_each_rule(each, wrap) for each in rule.rules))
    return wrap(rule)


def discard(values: pd.Series, discarded: pd.Series, reason: str) -> pd.Series:
    """Return `values` with NaN where `discarded` is true, and log a warning with how
    many values were discarded and why (`reason`, e.g. ``"values of acq_sub_part are
    not positive"``)."""
    if count := int(discarded.sum()):
        logger.warning("%d %s; taken as unknown", count, reason)
    return values.mask(discarded)


def number_in(
    name: str,
    *,
    scale: float = 1.0,
    positive: bool = False,
) -> Rule:
    """Rule that reads the number in column `name`, times `scale` (to convert its
    unit). Values that are not above 0 are discarded if `positive` is set, for
    quantities such as a pixel size, where 0 or -1 can only be a placeholder."""

    def number(table: pd.DataFrame) -> pd.Series:
        values = numeric(column(table, name)) * scale
        if positive:
            values = discard(values, values <= 0, f"values of {name} are not positive")
        return values

    options = (f", scale={scale:g}" if scale != 1 else "") + (
        ", positive=True" if positive else ""
    )
    return described(f"number_in({name!r}{options})", number)


def _text(values: pd.Series) -> pd.Series:
    """`values` as strings; a column without any value is read as float."""
    return values.astype("string")


def _contains(values: pd.Series, text: str) -> pd.Series:
    return _text(values).str.contains(text, regex=False, na=False)


def _with_fallback(rule: Rule | None, fallback: Rule | None) -> Rule | None:
    if rule is None or fallback is None:
        return rule or fallback
    return first_of(rule, fallback)


def _in_turn(
    first: PlaceholderFilter | None, second: PlaceholderFilter | None
) -> PlaceholderFilter | None:
    if first is None or second is None:
        return first or second

    def both(
        values: pd.Series, others: pd.Series, source: str
    ) -> tuple[pd.Series, pd.Series]:
        return second(*first(values, others, source), source)

    return described(f"{describe(first)}, then {describe(second)}", both)


@dataclass(frozen=True, kw_only=True)
class InstrumentRules:
    """Where the projects of one sensor family keep the metadata that EcoTaxa has
    no fixed object field for.

    No rule requires the sample, acquisition or process columns: many projects
    lack them altogether, and get the fields from `[image-defaults]` instead.

    Position and depth have several sources, which each object tries in turn: its
    fixed fields, then `depth_m` (depth only), then the columns listed in
    `position_columns` and `depth_range_columns`. The placeholder filters drop the
    values that stand for "unknown" from what each source gives, so that the next
    source applies. With these rules, for example::

        InstrumentRules(
            position_columns=(("sample_latitude", "sample_longitude"),),
            drop_unknown_positions=drop_zero_zero,
        )

    an object at (0, 0) whose sample has a free ``latitude`` of 79.1 and
    ``longitude`` of 6.2 gets the sample's position, if ``drop_zero_zero`` drops
    (0, 0); without the filter, it keeps (0, 0).
    """

    #: Derives ``image-pixel-size-um``.
    pixel_size_um: Rule | None = None
    #: Derives the object's area in pixels, which, together with the pixel size,
    #: yields ``image-source-area-um``.
    area_pixels: Rule | None = None
    #: Derives ``image-bin-volume-liters`` per acquisition. Instruments with a known
    #: sampled volume also get the other ``image-bin-*`` columns, with an
    #: acquisition as the bin.
    bin_volume_liters: Rule | None = None
    #: Derives the depth (m) of objects whose fixed ``depth_min`` and ``depth_max``
    #: are empty.
    depth_m: Rule | None = None
    #: Further columns with a position, as (latitude, longitude) pairs, for objects
    #: whose fixed ``object_lat`` and ``object_lon`` give none.
    position_columns: tuple[tuple[str, str], ...] = ()
    #: Further columns with a depth range in m, as (minimum, maximum) pairs, for
    #: objects that neither their fixed fields nor `depth_m` give a depth.
    depth_range_columns: tuple[tuple[str, str], ...] = ()
    #: Drops the positions that stand for "unknown" (latitude, longitude).
    drop_unknown_positions: PlaceholderFilter | None = None
    #: Drops the depth ranges, or bounds, that stand for "unknown" (minimum and
    #: maximum depth); `depth_m` is given as both bounds. A bound left alone is then
    #: taken for both.
    drop_unknown_depths: PlaceholderFilter | None = None

    def then(self, more: "InstrumentRules") -> "InstrumentRules":
        """These rules, extended by `more`: where a rule of these gives an object no
        value, `more`'s rule of the same field is tried; `more`'s position and depth
        columns are tried after these; and values that the placeholder filters of
        either take as unknown are dropped.

        This adds rules that only some projects need to those of a sensor family,
        without restating them::

            rules_for_sensor_family("UVP5").then(
                InstrumentRules(pixel_size_um=number_in("acq_pixel", scale=1000))
            )
        """
        return InstrumentRules(
            pixel_size_um=_with_fallback(self.pixel_size_um, more.pixel_size_um),
            area_pixels=_with_fallback(self.area_pixels, more.area_pixels),
            bin_volume_liters=_with_fallback(
                self.bin_volume_liters, more.bin_volume_liters
            ),
            depth_m=_with_fallback(self.depth_m, more.depth_m),
            position_columns=self.position_columns + more.position_columns,
            depth_range_columns=self.depth_range_columns + more.depth_range_columns,
            drop_unknown_positions=_in_turn(
                self.drop_unknown_positions, more.drop_unknown_positions
            ),
            drop_unknown_depths=_in_turn(
                self.drop_unknown_depths, more.drop_unknown_depths
            ),
        )

    def __str__(self) -> str:
        """The rules that are set, one field after the other, as `describe` shows
        them."""
        lines = []
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value is None or value == ():
                continue
            text = describe(value) if callable(value) else repr(value)
            lines.append(f"{field.name}: {text}")
        return "\n".join(lines)
