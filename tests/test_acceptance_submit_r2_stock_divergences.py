"""Acceptance B4 (JTC round 2): CONTRACT amendment 8 names the two divergences from the stock ros2_control JTC that
round 1's checker found, and the behaviour it names is pinned beside it.

The two divergences (checker, round 1, item 6, against the stock trajectory-replacement doc
https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html):

- (b) a submit stamped in the past is refused whole, where stock drops the points already in the past and runs the
  rest (stock rejects only a trajectory whose points are all in the past);
- (c) there is no bridge interpolation and no partial-joint goal: stock samples the old trajectory at the handoff and
  interpolates to the new first point, and accepts a goal for a subset of joints. Here a trajectory whose first sample
  is at t > 0 holds that first sample from the switch on, and a submit whose joints differ in set or order is refused.

How the docs tests read the amendment (decided here): the `## Amendment 8` section is cut into paragraphs and list
items, and each divergence must be stated inside ONE of them, which also says "stock" (so it reads as a divergence,
not as plain behaviour). The words looked for are deliberately loose; each test's docstring lists them.
The behaviour guards pass today (they pin what the amendment must describe, so a fix cannot change it silently).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from robot_msgs.trajectory import JointTrajectory

from test_acceptance_submit_common import JOINTS, cruise, jtc, run, tick, trajectory_from

ROOT = Path(__file__).resolve().parents[1]


def amendment_8() -> str:
    text = (ROOT / "docs" / "CONTRACT.md").read_text()
    match = re.search(r"^## Amendment 8\b.*?(?=^## |\Z)", text, flags=re.M | re.S)
    assert match, "docs/CONTRACT.md has no '## Amendment 8' section"
    return match.group(0)


def paragraphs(section: str) -> list[str]:
    """Paragraphs and list items (a line starting with "- " or "N. " starts a new one), each joined to one line."""
    pieces = re.split(r"\n\s*\n|\n(?=\s*(?:[-*] |\d+\. ))", section)
    return [" ".join(piece.split()) for piece in pieces if piece.strip()]


def stated(*patterns: str) -> list[str]:
    """The amendment's paragraphs that mention "stock" and match every regex in `patterns` (case-insensitive)."""
    found = []
    for paragraph in paragraphs(amendment_8()):
        if re.search(r"\bstock\b", paragraph, flags=re.I) and all(
            re.search(pattern, paragraph, flags=re.I) for pattern in patterns
        ):
            found.append(paragraph)
    return found


# ---- the amendment ----------------------------------------------------------------------------------------------


def test_amendment_8_says_a_past_submit_is_refused_whole_where_stock_trims_it():
    """B4 (b): one paragraph says "stock", "past", that stock drops / trims / skips the past points, and that here the
    trajectory is refused whole (or `in_the_past`)."""
    assert stated(r"\bpast\b", r"\b(drop|drops|trim|trims|trimmed|skip|skips)\b", r"(\bwhole\b|in_the_past)"), (
        "amendment 8 must name the divergence: a submit stamped in the past is refused whole, stock trims it"
    )


def test_amendment_8_says_there_is_no_bridge_and_a_late_first_sample_is_held():
    """B4 (c): one paragraph says "stock", bridge / interpolate, and that a trajectory whose first sample is at t > 0
    holds that first sample from the switch (words: "first sample|point|waypoint", "hold|holds|held", "t > 0")."""
    assert stated(
        r"\b(bridge|bridges|bridging|interpolat\w*)\b",
        r"\bfirst (sample|point|waypoint)\b",
        r"\b(hold|holds|held)\b",
        r"t\s*>\s*0\b",
    ), "amendment 8 must say: no bridge interpolation; a first sample at t > 0 is held from the switch on"


def test_amendment_8_says_a_partial_or_reordered_joint_goal_is_refused():
    """B4 (c): one paragraph says "stock", subset / partial, joints, order, and refused (or `bad_trajectory`)."""
    assert stated(
        r"\b(subset|partial)\b",
        r"\bjoints?\b",
        r"\border\b",
        r"(\brefuse[sd]?\b|bad_trajectory)",
    ), "amendment 8 must say: stock accepts a subset of joints; here a different joint set or order is refused"


# ---- the behaviour the amendment describes (guards: they pass today) ----------------------------------------------


def test_a_first_sample_at_t_greater_than_0_is_held_from_the_switch():
    """B4 (c) behaviour: with blend_s 0 a submitted trajectory whose first sample is at t = 0.2 s commands that first
    position from the switch until t reaches 0.2 s (no bridge from the old command), then follows it."""
    late = trajectory_from(lambda t: ((0.8 + 0.5 * t, 0.3), (0.5, 0.0)), 1.0)
    late = JointTrajectory(
        t=late.t + 0.2, joint_names=late.joint_names, positions=late.positions, velocities=late.velocities
    )
    controller = jtc(cruise())
    run(controller, 10)
    assert controller.submit(late, name="late").accepted
    commands = run(controller, 20)  # local t = 0.00 .. 0.19 s
    for command in commands:
        np.testing.assert_array_equal(command.position, late.positions[0])
    after = tick(controller)  # local t = 0.20 s: the first sample's own time
    np.testing.assert_allclose(after.position, late.positions[0], atol=1e-12)
    np.testing.assert_allclose(tick(controller).position, late.positions[1], atol=1e-12)


def test_a_submit_with_the_joints_in_another_order_is_refused_bad_trajectory():
    """B4 (c) behaviour: the same joints in another order are refused `bad_trajectory` (round 1 pinned other and
    fewer joints; this pins order), timed or for the next tick."""
    reordered = trajectory_from(lambda t: ((0.2, 0.25 + 0.5 * t), (0.0, 0.5)), 1.0, joints=tuple(reversed(JOINTS)))
    controller = jtc()
    run(controller, 10)
    for at_s in (0.5, None):
        result = controller.submit(reordered, at_s=at_s, name="reordered")
        assert result.accepted is False
        assert result.reason == "bad_trajectory"
    assert controller.pending is None
