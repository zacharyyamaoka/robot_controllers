"""A timed submit AT the active clock is not "in the past" when the two differ only by float round-off (the plan-ready leg,
pick_loop_agent 2026-12-06).

The tie, as the pick tree met it 484 times in 4 five-bar runs: the place segment takes over at the lift's top carrying the switch's
overshoot (`time - at_s`, ~1e-17 s) and two 10 ms ticks later its clock reads 0.020000000000000035; the next pick, timed for the
release's end on that clock as `release_end_s - top_s` = 0.020000000000000018 and submitted on that very tick, was refused
`in_the_past` - although the switch itself (`overshoot_s`) counts any time within CROSSING_TOLERANCE_S of the clock as crossed. The
submit now uses the same tolerance, so a time the switch would take on this tick is not refused; a time a whole microsecond back still
is. Both implementations (Python and the compiled twin)."""

from __future__ import annotations

import math

import pytest
from test_acceptance_submit_common import cruise, measured, run, tick

from robot_controllers.controllers.joint_trajectory import JointTrajectoryController
from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp

IMPLEMENTATIONS = [JointTrajectoryController, JointTrajectoryControllerCpp]


def _controller(cls):
    return cls(cruise())


@pytest.mark.parametrize("cls", IMPLEMENTATIONS, ids=["python", "cpp"])
def test_a_submit_one_ulp_behind_the_clock_is_taken_on_this_tick(cls):
    controller = _controller(cls)
    run(controller, 31)
    clock = controller.clock_s
    at_s = math.nextafter(clock, -math.inf)
    result = controller.submit(cruise(start=0.5 * at_s), at_s=at_s, name="next")
    assert result.accepted, result.detail
    tick(controller)
    assert controller.active_name == "next"


@pytest.mark.parametrize("cls", IMPLEMENTATIONS, ids=["python", "cpp"])
def test_the_five_bar_tie_after_a_switch_is_accepted(cls):
    """The exact path: a switch at a top whose time is a float sum, two ticks on, the next submit timed by subtraction."""
    controller = _controller(cls)
    run(controller, 5)
    top_s = 0.1 + 0.2 + 0.26  # 0.56000000000000005: a time built the way the plan's stages are
    assert controller.submit(cruise(start=0.5 * top_s), at_s=top_s, name="place").accepted
    while controller.active_name != "place":
        tick(controller)
    run(controller, 2)
    at_s = (top_s + 0.02) - top_s  # release_end_s - top_s
    result = controller.submit(cruise(start=0.5 * top_s + 0.5 * controller.clock_s), at_s=at_s, name="next pick")
    assert result.reason != "in_the_past", result.detail


@pytest.mark.parametrize("cls", IMPLEMENTATIONS, ids=["python", "cpp"])
def test_a_submit_a_microsecond_behind_the_clock_is_still_in_the_past(cls):
    controller = _controller(cls)
    run(controller, 31)
    result = controller.submit(cruise(start=0.15), at_s=controller.clock_s - 1e-6, name="late")
    assert result.accepted is False and result.reason == "in_the_past"
