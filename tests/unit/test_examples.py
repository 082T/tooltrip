"""Run every examples/*.py script as a smoke test.

Catches drift: if any example stops working (import error, API drift,
runtime error) the suite fails. Scripts should finish in <5s.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _example_scripts() -> list[Path]:
    return sorted(p for p in EXAMPLES_DIR.glob("*.py") if p.name != "__init__.py")


@pytest.mark.parametrize("script", _example_scripts(), ids=lambda p: p.name)
def test_example_runs(script: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(script), run_name="__main__")
    captured = capsys.readouterr()
    assert captured.out, f"{script.name} produced no output"
