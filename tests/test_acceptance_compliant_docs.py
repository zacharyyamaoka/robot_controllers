"""Acceptance 9 (docs): the amendment states Zach's words and its open questions, and the README names the new
controller and the touch ladder. Ruler, written 2026-12-02 before the build; read-only to the builder."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def amendment() -> str:
    text = (ROOT / "docs" / "CONTRACT.md").read_text()
    start = text.index("## Amendment 9")
    end = text.find("\n## Amendment 10", start)
    return text[start:] if end < 0 else text[start:end]


def test_amendment_9_carries_its_date_quotes_and_open_questions():
    body = amendment()
    assert "2026-12-02" in body.splitlines()[0]
    flat = " ".join(body.split())
    assert "That bigger type of message we can always reduce to the normal joint trajectory one." in flat
    assert "we want to protect our gear boxes" in flat
    for name in ("compliant_trajectory_controller", "CompliantJointTrajectory", "first_hit_peak_n",
                 "gear_load_ratio_max", "safe_touch_speeds", "touch-1", "Open questions for the dispatcher"):
        assert name in body, name
    assert "test_acceptance_compliant_" in body and "read-only to the builder" in body


def test_the_readme_names_the_controller_and_the_touch_ladder():
    readme = (ROOT / "README.md").read_text()
    assert "compliant_trajectory_controller" in readme
    assert "robot-controllers touch" in readme
