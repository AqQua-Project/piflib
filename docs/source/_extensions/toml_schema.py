"""Sphinx directive to render Pydantic model fields as a TOML field reference table."""

from __future__ import annotations

import datetime
import enum
import fnmatch
import importlib
import inspect
import types
import typing
import uuid

from docutils import nodes
from docutils.parsers.rst import Directive, directives
from docutils.statemachine import StringList
from pydantic import BaseModel

_NoneType = type(None)


def _get_toml_alias(model_cls: type[BaseModel], field_name: str, field_info) -> str:
    """Return the TOML key for a field (explicit alias > alias_generator > field_name)."""
    if field_info.alias:
        return field_info.alias
    alias_gen = model_cls.model_config.get("alias_generator")
    if alias_gen:
        return alias_gen(field_name)
    return field_name


def _is_union(annotation) -> bool:
    origin = typing.get_origin(annotation)
    return origin is typing.Union or isinstance(annotation, types.UnionType)


def _unwrap_optional(annotation):
    """Strip a ``None`` arm from a ``X | None`` / ``Optional[X]`` annotation."""
    if not _is_union(annotation):
        return annotation
    args = [a for a in typing.get_args(annotation) if a is not _NoneType]
    if len(args) == 1:
        return args[0]
    return typing.Union[tuple(args)]  # type: ignore[valid-type]


def _get_submodel(annotation) -> type[BaseModel] | None:
    """If *annotation* is (or wraps) a Pydantic BaseModel subclass, return it."""
    annotation = _unwrap_optional(annotation)
    candidates = [annotation, *typing.get_args(annotation)]
    for t in candidates:
        if inspect.isclass(t) and issubclass(t, BaseModel) and t is not BaseModel:
            return t
    return None


def _describe_type(annotation) -> str:
    """Return a short human-readable type name for a field annotation."""
    annotation = _unwrap_optional(annotation)
    origin = typing.get_origin(annotation)

    if origin is typing.Literal:
        args = typing.get_args(annotation)
        if all(isinstance(a, str) for a in args):
            return "string"
        return " or ".join(sorted({type(a).__name__ for a in args}))

    if origin in (list, typing.List):  # noqa: UP006
        (inner,) = typing.get_args(annotation) or (typing.Any,)
        return f"array of {_describe_type(inner)}"

    if origin in (dict, typing.Dict):  # noqa: UP006
        return "table"

    if _is_union(annotation):
        parts = {_describe_type(a) for a in typing.get_args(annotation)}
        if parts <= {"integer", "number"}:
            return "number"
        return " or ".join(sorted(parts))

    if inspect.isclass(annotation):
        if issubclass(annotation, BaseModel):
            return "table"
        if issubclass(annotation, enum.Enum):
            return "string"
        if annotation is bool:
            return "boolean"
        if annotation is int:
            return "integer"
        if annotation is float:
            return "number"
        if annotation is str:
            return "string"
        if annotation is uuid.UUID:
            return "UUID"
        if annotation is datetime.datetime:
            return "datetime"
        if annotation is datetime.time:
            return "time"
        if annotation is datetime.date:
            return "date"

    return "string"


def _quote(value) -> str:
    if isinstance(value, str):
        return f'``"{value}"``'
    return f"``{value}``"


def _get_allowed_values(annotation) -> str | None:
    """Return a formatted list of allowed literal/enum values, if any."""
    annotation = _unwrap_optional(annotation)
    origin = typing.get_origin(annotation)

    if origin in (list, typing.List):  # noqa: UP006
        (inner,) = typing.get_args(annotation) or (typing.Any,)
        return _get_allowed_values(inner)

    if origin in (dict, typing.Dict):  # noqa: UP006
        args = typing.get_args(annotation)
        if len(args) == 2:
            return _get_allowed_values(args[1])
        return None

    if origin is typing.Literal:
        return ", ".join(_quote(a) for a in typing.get_args(annotation))

    if inspect.isclass(annotation) and issubclass(annotation, enum.Enum):
        return ", ".join(_quote(e.value) for e in annotation)

    return None


_CONSTRAINT_LABELS = {
    "Ge": ("ge", "≥ {}"),
    "Gt": ("gt", "> {}"),
    "Le": ("le", "≤ {}"),
    "Lt": ("lt", "< {}"),
    "MinLen": ("min_length", "min length {}"),
    "MaxLen": ("max_length", "max length {}"),
}


def _get_constraints_str(field_info) -> str | None:
    """Return a formatted list of numeric/length constraints, if any."""
    parts = []
    for m in field_info.metadata:
        spec = _CONSTRAINT_LABELS.get(type(m).__name__)
        if spec is None:
            continue
        attr, template = spec
        value = getattr(m, attr, None)
        if value is not None:
            parts.append(template.format(value))
    return ", ".join(parts) if parts else None


def _parse_field_patterns(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated directive option into field-name patterns."""
    if value is None:
        return ()
    return tuple(pattern.strip() for pattern in value.split(",") if pattern.strip())


def _matches_field_patterns(
    field_name: str, alias: str, patterns: tuple[str, ...]
) -> bool:
    """Return whether a field name or alias matches any supplied glob pattern."""
    return any(
        fnmatch.fnmatchcase(candidate, pattern)
        for pattern in patterns
        for candidate in (field_name, alias)
    )


def _render_row(
    model_cls: type[BaseModel],
    field_name: str,
    field_info,
    include_ifdo_compatibility: bool,
) -> list[str]:
    """Render a Pydantic field as an RST list-table row.

    Args:
        model_cls: Model whose alias configuration determines the displayed key.
        field_name: Python attribute name of the field.
        field_info: Pydantic metadata providing its type, description, constraints,
            and optional iFDO compatibility value.
        include_ifdo_compatibility: Whether to include the compatibility cell; a
            missing ``ifdo_compatible`` value defaults to ``True``.

    Returns:
        Indented RST lines for the field's table row.
    """
    description = field_info.description or ""
    alias = _get_toml_alias(model_cls, field_name, field_info)
    key_cell = f"``{alias}``"

    type_str = _describe_type(field_info.annotation)
    extra = field_info.json_schema_extra or {}
    if extra.get("aqqua_internal"):
        required_str = "only with ``aqqua-internal``"
    else:
        required_str = "yes" if field_info.is_required() else "no"
    allowed_values = _get_allowed_values(field_info.annotation)
    constraints = _get_constraints_str(field_info)
    type_cell = f"``{type_str}``"
    if allowed_values:
        type_cell += f" (allowed: {allowed_values})"
    elif constraints:
        type_cell += f" ({constraints})"

    row = [
        f"   * - {key_cell}",
        f"     - {type_cell}",
        f"     - {required_str}",
        f"     - {description}",
    ]
    if include_ifdo_compatibility:
        compatibility = (field_info.json_schema_extra or {}).get(
            "ifdo_compatible", True
        )
        cell = (
            "✓"
            if compatibility is True
            else ""
            if compatibility is False
            else compatibility
        )
        row.insert(-1, f"     - {cell}")
    return row


def _render_table(
    model_cls: type[BaseModel],
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    aqqua_internal: bool = False,
) -> list[str]:
    """Render a Pydantic model as an RST list-table.

    Fields marked ``aqqua_internal`` in their ``json_schema_extra`` exist only for
    AqQua-internal image sets; they are left out unless *aqqua_internal* is set.

    If any field defines ``ifdo_compatible`` metadata, include an iFDO
    compatibility column; fields without an explicit value default to compatible.
    The optional include/exclude patterns match field names or aliases; exclusions
    are applied after inclusions.

    Fields whose type is (or wraps) another Pydantic model get a nested
    ``.. list-table::`` of their own directly below the main table, unless
    ``no_inline`` is set in their ``json_schema_extra``, so the output reads
    top-to-bottom in declaration order.
    """
    rows: list[str] = []
    nested: list[tuple[str, type[BaseModel]]] = []
    selected_fields = []
    for field_name, field_info in model_cls.model_fields.items():
        if not field_info.description:
            continue
        extra = field_info.json_schema_extra
        if (
            not aqqua_internal
            and isinstance(extra, dict)
            and extra.get("aqqua_internal")
        ):
            continue
        alias = _get_toml_alias(model_cls, field_name, field_info)
        if include and not _matches_field_patterns(field_name, alias, include):
            continue
        if exclude and _matches_field_patterns(field_name, alias, exclude):
            continue
        selected_fields.append((field_name, field_info))

    include_ifdo_compatibility = any(
        "ifdo_compatible" in (field_info.json_schema_extra or {})
        for _, field_info in selected_fields
    )

    for field_name, field_info in selected_fields:
        rows.extend(
            _render_row(
                model_cls,
                field_name,
                field_info,
                include_ifdo_compatibility,
            )
        )

        no_inline = (field_info.json_schema_extra or {}).get("no_inline", False)
        submodel = _get_submodel(field_info.annotation)
        if submodel is not None and not no_inline:
            sub_fields = [fi for fi in submodel.model_fields.values() if fi.description]
            if sub_fields:
                alias = _get_toml_alias(model_cls, field_name, field_info)
                nested.append((alias, submodel))

    if not rows:
        return []

    headers = [
        "   * - Key",
        "     - Type",
        "     - Required",
        "     - Description",
    ]
    if include_ifdo_compatibility:
        headers.insert(-1, "     - iFDO compatibility")

    rst_lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: auto",
        "",
        *headers,
        *rows,
    ]

    for alias, submodel in nested:
        rst_lines.append("")
        rst_lines.append(f"``{alias}`` fields:")
        rst_lines.append("")
        rst_lines.extend(_render_table(submodel, aqqua_internal=aqqua_internal))

    return rst_lines


class TomlSectionDirective(Directive):
    """Render a Pydantic model as a field table.

    ``include`` and ``exclude`` are comma-separated field names or aliases and
    support shell-style glob patterns. ``aqqua-internal`` also shows the fields that
    exist only for AqQua-internal image sets.
    """

    required_arguments = 1
    optional_arguments = 0
    has_content = False
    option_spec = {
        "include": directives.unchanged,
        "exclude": directives.unchanged,
        "aqqua-internal": directives.flag,
    }

    def run(self):
        """Import the requested model and parse its generated table."""
        class_path = self.arguments[0]
        module_name, class_name = class_path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        model_cls = getattr(module, class_name)

        rst_lines = _render_table(
            model_cls,
            include=_parse_field_patterns(self.options.get("include")),
            exclude=_parse_field_patterns(self.options.get("exclude")),
            aqqua_internal="aqqua-internal" in self.options,
        )

        node = nodes.section()
        self.state.nested_parse(
            StringList(rst_lines, source=class_path),
            self.content_offset,
            node,
        )
        return node.children


def setup(app):
    app.add_directive("toml-section", TomlSectionDirective)
    return {"version": "1.0", "parallel_read_safe": True}
