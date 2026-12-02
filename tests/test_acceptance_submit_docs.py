"""Acceptance J10: docs/CONTRACT.md gets the next numbered amendment (8), dated 2026-12-02, quoting Zach's note, and
saying the C++ twin is NOT extended in this lane; the README mentions submit.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUOTES = (
    "JTC just blends between Trajectories",
    "send trajectories that will kick in at future points",
    "turn on a checker so it will reject if too far away",
)


def amendment_8() -> str:
    text = (ROOT / "docs" / "CONTRACT.md").read_text()
    match = re.search(r"^## Amendment 8\b.*?(?=^## |\Z)", text, flags=re.M | re.S)
    assert match, "docs/CONTRACT.md has no '## Amendment 8' section"
    return match.group(0)


def test_amendment_8_is_dated_2026_12_02():
    """J10: the next numbered amendment (8, after amendment 7) is dated 2026-12-02 in its heading."""
    heading = amendment_8().splitlines()[0]
    assert "2026-12-02" in heading


def test_amendment_8_quotes_zachs_note():
    """J10: the amendment quotes the three phrases of Zach's note verbatim."""
    section = amendment_8()
    for quote in QUOTES:
        assert quote in section, f"missing quote: {quote!r}"


def test_amendment_8_names_submit_and_says_the_cpp_twin_is_not_extended():
    """J10: the amendment documents submit and says the C++ twin is not extended in this lane."""
    section = amendment_8()
    assert "submit(" in section
    # "not" within 300 characters of "C++" (the sentence may wrap or name a .hpp)
    assert re.search(r"C\+\+.{0,300}?\bnot\b|\bnot\b.{0,300}?C\+\+", section, flags=re.S), (
        "say the C++ twin is not extended in this lane"
    )


def test_readme_mentions_submit():
    """J10: README mentions submit."""
    assert "submit(" in (ROOT / "README.md").read_text()
