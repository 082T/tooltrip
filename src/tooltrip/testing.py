"""Deprecated alias — import from :mod:`tooltrip.conformance` instead.

This module is kept as a backwards-compatibility shim so existing
``from tooltrip.testing import check_invariant`` imports keep working.
New code should import from the canonical location:

    from tooltrip.conformance import check_invariant

The ``testing`` name collides with pytest/unittest mental models; the
helper is a *contract* checker for third-party invariant authors, not a
suite of fixtures. Will be removed in a future minor release.
"""

from __future__ import annotations

from tooltrip.conformance import check_invariant

__all__ = ["check_invariant"]
