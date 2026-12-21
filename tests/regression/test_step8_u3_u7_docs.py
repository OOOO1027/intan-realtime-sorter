"""Keep the two operator guides consistent with ranking and the filter button."""

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("file", ["README.md", "docs/user-guide.md"])
def test_u3_partial_event_coverage_instructions(file: str) -> None:
    """Both entry points explain the table-wide source and the two SPK choices."""
    lines = (_ROOT / file).read_text(encoding="utf-8").splitlines()
    assert any(
        all(term in line for term in ("全表", "事件率", "本地检峰率", "未知", "SPK", "都不开"))
        for line in lines
    )


@pytest.mark.parametrize("file", ["README.md", "docs/lab-bench-checklist.md"])
def test_u7_sorted_button_name(file: str) -> None:
    """The quoted operator action must match the visible label."""
    text = (_ROOT / file).read_text(encoding="utf-8")
    assert "只看已分选" not in text and "“已分选”" in text
