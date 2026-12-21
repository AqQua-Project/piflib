import doctest

import piflib.core.dicts


def test_doctest():
    """
    Test the exported functions using their doctest examples.
    This ensures that the examples in the docstrings are correct and up-to-date.
    """
    doctest.testmod(piflib.core.dicts, raise_on_error=True)


def test_merge_dicts_recursively():
    # Only base is modified, others remain unchanged, even with multiple parameters
    base = {"a": 1, "nested": {"x": 10}}
    a = {"a": 2, "nested": {"x": 20, "y": {"y1": 1}}}
    b = {"a": 3, "nested": {"x": 30, "y": {"y1": 2}, "z": 30}, "b": 3}
    result = piflib.core.dicts.merge_dicts_recursively(base, a, b)
    assert result == {"a": 3, "nested": {"x": 30, "y": {"y1": 2}, "z": 30}, "b": 3}
    assert result is base
    assert a == {"a": 2, "nested": {"x": 20, "y": {"y1": 1}}}
    assert b == {"a": 3, "nested": {"x": 30, "y": {"y1": 2}, "z": 30}, "b": 3}
