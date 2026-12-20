from __future__ import annotations

import tooltrip


def test_version_is_set() -> None:
    assert isinstance(tooltrip.__version__, str)
    assert tooltrip.__version__


def test_public_all_is_sorted_and_unique() -> None:
    assert list(tooltrip.__all__) == sorted(set(tooltrip.__all__))


def test_public_names_all_exist() -> None:
    for name in tooltrip.__all__:
        assert hasattr(tooltrip, name), f"__all__ advertises {name!r} but it is not exported"
