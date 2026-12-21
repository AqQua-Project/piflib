"""
Utility functions for working with dictionaries.
"""

from collections.abc import Mapping, MutableMapping
from typing import Any

FilterSpec = list[tuple[str, "bool | FilterSpec"]]


def filter_dict_recursively(
    d: Mapping[str, Any], filter_spec: FilterSpec
) -> dict[str, Any]:
    """
    Recursively filter a nested dictionary based on a filter specification.

    The filter specification is a list of (pattern, rule) tuples that determine
    which keys to include in the result:
    - If rule is True: include the key-value pair as-is
    - If rule is a list: treat the list as a nested filter spec and apply it recursively
    - If rule is False or not found: exclude the key-value pair

    Pattern matching supports "*" as a wildcard that matches any key. The first
    matching pattern in the filter spec is used.

    Args:
        d: The input mapping (dictionary) to filter.
        filter_spec: A list of (pattern, rule) tuples where:
            - pattern is a string (key name or "*" for wildcard)
            - rule is either True (include), False (exclude), or a list (nested filter spec)

    Returns:
        A new dictionary containing only the filtered keys and values.

    Examples:
        >>> spec = [
        ...     ("data-sharing", [("id", True), ("*", False)]),
        ...     ("*", True),
        ... ]
        >>> d = {"meta": {"name": "test"}, "data-sharing": {"id": "123", "secret": "hidden"}}
        >>> filter_dict_recursively(d, spec)
        {'meta': {'name': 'test'}, 'data-sharing': {'id': '123'}}
    """
    result = {}
    for k, v in d.items():
        # Find first matching filter spec for this key.
        rule = next(
            (rule for pattern, rule in filter_spec if (pattern == k or pattern == "*")),
            False,
        )
        if rule is True:
            result[k] = v
        elif isinstance(rule, list):
            # Apply recursively
            result[k] = filter_dict_recursively(v, rule)

    return result


def merge_dicts_recursively[T: MutableMapping[str, Any]](
    base: T, *others: Mapping[str, Any]
) -> T:
    """
    Recursively merge multiple dictionaries into a base dictionary.

    This function merges all provided dictionaries into the base dictionary in-place.
    For nested dictionaries, it performs a deep merge rather than replacing the entire
    nested structure. Non-dictionary values are overwritten with values from later
    dictionaries.

    The design allows flexible control: pass your target container as base to modify
    it in-place, or pass an empty dict to create a merged copy without modifying inputs.
    The base parameter accepts any mutable mapping type.

    Args:
        base: The base mutable mapping to merge into. This will be modified in-place.
        *others: Any number of mappings to merge into base. These are processed in order,
            with later dictionaries taking precedence over earlier ones.

    Returns:
        The modified base dictionary (same object that was passed in).

    Examples:
        >>> base = {"a": 1, "nested": {"x": 10, "y": 20}}
        >>> other = {"b": 2, "nested": {"y": 99, "z": 30}}
        >>> result = merge_dicts_recursively(base, other)
        >>> result
        {'a': 1, 'nested': {'x': 10, 'y': 99, 'z': 30}, 'b': 2}
        >>> result is base  # Modifies in-place
        True

        Merging multiple dictionaries:
        >>> base = {"a": 1}
        >>> merge_dicts_recursively(base, {"b": 2}, {"c": 3})
        {'a': 1, 'b': 2, 'c': 3}

        Merging with an empty base to create a new dictionary:
        >>> merge_dicts_recursively({}, {"a": 1}, {"b": 2})
        {'a': 1, 'b': 2}
    """

    for other in others:
        for key, value in other.items():
            if (
                key in base
                and isinstance(base[key], Mapping)
                and isinstance(value, Mapping)
            ):
                merge_dicts_recursively(base[key], value)
                continue

            if isinstance(value, Mapping):
                # Recursively deep-copy the value so that this `other` does not get modified by subsequent `other`s.
                base[key] = merge_dicts_recursively({}, value)
                continue

            base[key] = value

    return base
