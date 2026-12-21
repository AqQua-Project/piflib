"""Named extensions of piflib, such as readers and preprocessing functions.

Each kind of extension has its own :class:`PluginRegistry`, which finds an extension by
name in three places: piflib itself, installed packages that list it in the
registry's entry point group (for a registry that has one), and registrations made at
runtime.

A faulty installed package only affects the names it provides: a name that several
packages provide cannot be looked up, a package that cannot be imported fails the
lookup of its own name, and the names of built-in extensions always refer to piflib's
own.
"""

import logging
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint, entry_points
from typing import cast

logger = logging.getLogger(__name__)


class PluginError(Exception):
    """An installed extension cannot be used, e.g. because its package cannot be
    imported or because several packages provide the same name."""


def _provider(entry_point: EntryPoint) -> str:
    """The entry point's value and the distribution that declares it, for messages."""
    distribution = entry_point.dist.name if entry_point.dist else "unknown package"
    return f"{entry_point.value} from {distribution}"


@dataclass
class _Installed:
    """The extensions that installed packages provide for one registry."""

    #: The names that exactly one installed package provides.
    usable: dict[str, EntryPoint] = field(default_factory=dict)
    #: Why a name cannot be used, for the names that several packages provide.
    unusable: dict[str, str] = field(default_factory=dict)


class PluginRegistry[T]:
    """The extensions of one kind, by name.

    Args:
        kind: What an extension is, for messages, e.g. ``"reader"``.
        group: The entry point group installed packages list their extensions in, or
            None if installed packages cannot provide extensions of this kind.
        builtins: piflib's own extensions, as ``"module:attribute"`` references, so
            that a module and its dependencies are only imported when it is used.
        is_valid: Whether a loaded or registered object is an extension of this kind.
        expected: What ``is_valid`` checks, for messages, e.g. ``"a function"``.
        unknown_error: The exception raised for a name no extension has.
    """

    def __init__(
        self,
        kind: str,
        group: str | None,
        builtins: Mapping[str, str],
        is_valid: Callable[[object], bool],
        expected: str,
        unknown_error: type[Exception] = ValueError,
    ):
        self.kind = kind
        self.group = group
        # A built-in's entry point is only loaded, so its group does not matter.
        self._builtins = {
            name: EntryPoint(name, value, group or "")
            for name, value in builtins.items()
        }
        self._is_valid = is_valid
        self._expected = expected
        self._unknown_error = unknown_error
        self._registered: dict[str, T] = {}
        self._installed_cache: _Installed | None = None

    def _installed(self) -> _Installed:
        """Find the extensions of installed packages, once per process, and warn
        about those that cannot be used."""
        if self._installed_cache is not None:
            return self._installed_cache
        if self.group is None:
            self._installed_cache = _Installed()
            return self._installed_cache

        by_name: defaultdict[str, list[EntryPoint]] = defaultdict(list)
        for entry_point in entry_points(group=self.group):
            by_name[entry_point.name].append(entry_point)

        installed = _Installed()
        for name, candidates in sorted(by_name.items()):
            providers = "; ".join(sorted(_provider(ep) for ep in candidates))
            if name in self._builtins:
                # Repositories and settings that name a built-in extension were
                # written for piflib's own, and a package that happens to be
                # installed must not be able to replace or disable it.
                logger.warning(
                    "Ignoring the installed %s %r (%s): piflib has a built-in %s of "
                    "that name",
                    self.kind,
                    name,
                    providers,
                    self.kind,
                )
            elif len(candidates) > 1:
                # Either one could be the one the data was meant for, so neither is
                # chosen.
                installed.unusable[name] = (
                    f"{self.kind.capitalize()} {name!r} is provided by several "
                    f"installed packages ({providers}); uninstall all but one"
                )
                logger.warning("%s", installed.unusable[name])
            else:
                installed.usable[name] = candidates[0]

        self._installed_cache = installed
        return installed

    def register(self, name: str, obj: T) -> None:
        """Make ``obj`` available as ``name`` in this Python process.

        Registering a name again replaces the earlier object, so that a redefined one
        can be registered anew; the name of a built-in or installed one is an error.
        """
        if not self._is_valid(obj):
            raise TypeError(
                f"{self.kind.capitalize()} {name!r}: {obj!r} is not {self._expected}"
            )
        installed = self._installed()
        if (
            name in self._builtins
            or name in installed.usable
            or name in installed.unusable
        ):
            raise ValueError(f"{self.kind.capitalize()} {name!r} already exists")
        self._registered[name] = obj

    def get(self, name: str) -> T:
        """Return the extension called ``name``, importing it if needed.

        Raises:
            PluginError: If an installed package provides ``name`` but its extension
                cannot be used.
        """
        installed = self._installed()
        if name in self._registered:
            return self._registered[name]
        if name in self._builtins:
            return self._load(name, self._builtins[name], is_builtin=True)
        if name in installed.unusable:
            raise PluginError(installed.unusable[name])
        if name in installed.usable:
            return self._load(name, installed.usable[name], is_builtin=False)
        raise self._unknown_error(
            f"Unknown {self.kind} {name!r}, expected one of {list(self.names())}"
        )

    def _load(self, name: str, entry_point: EntryPoint, is_builtin: bool) -> T:
        try:
            obj = entry_point.load()
        except Exception as exc:
            # A broken built-in is a bug in piflib or its installation, whose own
            # traceback says more than a wrapper would.
            if is_builtin:
                raise
            raise PluginError(
                f"Cannot load the installed {self.kind} {name!r} "
                f"({_provider(entry_point)}): {type(exc).__name__}: {exc}"
            ) from exc
        if not self._is_valid(obj):
            raise PluginError(
                f"{self.kind.capitalize()} {name!r} ({_provider(entry_point)}) is not "
                f"{self._expected}"
            )
        return cast(T, obj)

    def names(self) -> tuple[str, ...]:
        """All names that can be looked up, including those of installed extensions
        that turn out to be unusable, so that looking one up explains why."""
        installed = self._installed()
        return tuple(
            sorted(
                self._builtins.keys()
                | installed.usable.keys()
                | installed.unusable.keys()
                | self._registered.keys()
            )
        )
