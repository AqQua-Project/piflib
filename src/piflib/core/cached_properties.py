"""Support for classes that hold expensive cached properties."""

import functools
from typing import final


class CachedPropContextManager:
    """
    Base class for managing cached properties.

    It implements the context manager protocol to clear cached properties
    on exit.
    Moreover, cached properties are excluded from serialization (e.g. to minimize data transfer when using multiprocessing).

    .. important::

        Subclasses are expected to call `super().close()` when overriding `close()`.
    """

    def clear_cached_properties(self):
        """Clears all cached properties of the instance by removing them from the instance's __dict__."""
        for attr in dir(self):
            if self.is_cached_property(attr):
                self.__dict__.pop(attr, None)

    def is_cached_property(self, attr) -> bool:
        """
        Check if the given attribute is a cached property.
        """

        return isinstance(
            getattr(self.__class__, attr, None), functools.cached_property
        )

    def __getstate__(self) -> object:
        # Exclude cached properties from serialization
        return {
            k: v for k, v in self.__dict__.items() if not self.is_cached_property(k)
        }

    def close(self):
        self.clear_cached_properties()

    @final
    def __enter__(self):
        return self

    @final
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
