"""Acceptance J1: `submit(trajectory, *, at_s=None, name="", measured=None) -> Submission`, refusals as data, the
one pending slot and `cancel_pending()`.

Stock semantics checked: ros2_control joint_trajectory_controller trajectory replacement,
https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
(a trajectory whose points are all in the past "is rejected and the current one continues unchanged").
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from test_acceptance_submit_common import (
    REASONS,
    cruise,
    jtc,
    run,
    tick,
    trajectory_from,
)


def test_submission_is_a_frozen_dataclass_with_the_contract_fields():
    """J1: Submission is a frozen dataclass (accepted, reason, detail, at_s, replaced), importable from the
    joint_trajectory module."""
    from robot_controllers.controllers.joint_trajectory import Submission

    controller = jtc()
    result = controller.submit(cruise(start=0.25), at_s=0.5, name="next")
    assert isinstance(result, Submission)
    assert dataclasses.is_dataclass(result)
    assert {f.name for f in dataclasses.fields(result)} >= {"accepted", "reason", "detail", "at_s", "replaced"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.accepted = False  # type: ignore[misc]
    assert result.accepted is True
    assert result.reason == ""
    assert isinstance(result.detail, str)
    assert result.at_s == pytest.approx(0.5)
    assert result.replaced == ""


def test_a_past_at_s_is_refused_in_the_past_and_changes_nothing():
    """J1: at_s before the active clock -> accepted False, reason in_the_past, nothing changes (stock: a
    trajectory entirely in the past is rejected and the current one continues; URL in the module docstring)."""
    controller, twin = jtc(), jtc()
    run(controller, 51)
    run(twin, 51)
    result = controller.submit(cruise(start=0.15), at_s=0.3, name="late")
    assert result.accepted is False
    assert result.reason == "in_the_past"
    assert result.detail  # says why, in words
    assert controller.pending is None
    for _ in range(200):
        ours, theirs = tick(controller), tick(twin)
        np.testing.assert_array_equal(ours.position, theirs.position)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "not a trajectory",
        trajectory_from(lambda t: ((0.0, 0.2), (0.0, 0.0)), 0.5, joints=("wrist", "claw")),
        trajectory_from(lambda t: ((0.0,), (0.0,)), 0.5, joints=("shoulder",)),
    ],
    ids=["none", "string", "other_joints", "fewer_joints"],
)
def test_a_bad_trajectory_is_refused_as_data_never_raised(bad):
    """J1: a refused submit never raises; a trajectory the controller cannot run is reason bad_trajectory."""
    controller = jtc()
    tick(controller)
    result = controller.submit(bad, at_s=0.5, name="bad")
    assert result.accepted is False
    assert result.reason == "bad_trajectory"
    assert controller.pending is None


def test_every_refusal_reason_is_from_the_closed_set():
    """J1: reasons are a small closed set of strings (at least the six named in the contract)."""
    controller = jtc(continuity_tol_rad=1e-3, continuity_tol_rad_s=1e-2, start_tolerance_rad=1e-2)
    run(controller, 10)
    reasons = {
        controller.submit(cruise(start=0.0), at_s=0.0).reason,  # in the past
        controller.submit(cruise(start=0.5), at_s=0.5).reason,  # position jump
        controller.submit(None, at_s=0.5).reason,
    }
    assert reasons <= REASONS
    assert "" not in reasons


def test_at_s_none_means_the_next_tick():
    """J1: at_s=None activates on the next tick; the new trajectory is sampled at its t = 0 there."""
    controller = jtc()
    run(controller, 30)
    nxt = cruise(speed=-0.2, start=0.15)
    result = controller.submit(nxt, name="now")
    assert result.accepted is True
    command = tick(controller, 0.02)
    np.testing.assert_allclose(command.position, [0.15, 0.2], atol=1e-12)
    np.testing.assert_allclose(command.velocity, [-0.2, 0.0], atol=1e-12)
    assert controller.clock_s == pytest.approx(0.0, abs=1e-12)


def test_one_pending_slot_a_later_accepted_submit_replaces_it():
    """J1: one pending slot; a later accepted submit replaces the pending one and names it in `replaced`."""
    controller = jtc()
    run(controller, 10)
    first = controller.submit(cruise(start=0.4), at_s=0.8, name="first")
    assert first.accepted and first.replaced == ""
    assert controller.pending == ("first", pytest.approx(0.8))
    second = controller.submit(cruise(start=0.3), at_s=0.6, name="second")
    assert second.accepted
    assert second.replaced == "first"
    assert controller.pending == ("second", pytest.approx(0.6))
    # Only "second" ever runs: at clock 0.7 the command is second's sample at 0.1, never first's.
    run(controller, 60)  # active clock 0.09 -> 0.69
    command = tick(controller)  # 0.70 on the old axis: second has run 0.10 s
    assert controller.active_name == "second"
    assert controller.clock_s == pytest.approx(0.10, abs=1e-9)
    np.testing.assert_allclose(command.position, [0.3 + 0.5 * 0.10, 0.2], atol=1e-9)


def test_a_refused_submit_leaves_the_pending_one_in_place():
    """J1: a refused submit changes nothing, the pending slot included."""
    controller = jtc()
    run(controller, 10)
    assert controller.submit(cruise(start=0.4), at_s=0.8, name="keep").accepted
    refused = controller.submit(cruise(), at_s=0.01, name="late")
    assert refused.accepted is False
    assert controller.pending == ("keep", pytest.approx(0.8))


def test_cancel_pending_drops_it_and_the_active_one_runs_on():
    """J1: cancel_pending() drops the pending trajectory; the active one continues as if none was submitted."""
    controller, twin = jtc(), jtc()
    run(controller, 10)
    run(twin, 10)
    assert controller.submit(cruise(speed=-1.0, start=0.4), at_s=0.4, name="gone").accepted
    controller.cancel_pending()
    assert controller.pending is None
    for _ in range(100):
        np.testing.assert_array_equal(tick(controller).position, tick(twin).position)


def test_at_s_may_lie_past_the_active_end():
    """J1: at_s may lie past the active trajectory's end; that is accepted, not refused."""
    controller = jtc(cruise(duration_s=1.0))
    tick(controller)
    result = controller.submit(cruise(start=0.5, speed=0.0, duration_s=0.5), at_s=1.5, name="later")
    assert result.accepted is True
    assert controller.pending == ("later", pytest.approx(1.5))


def test_submit_takes_keyword_only_options():
    """J1: at_s, name and measured are keyword-only."""
    controller = jtc()
    tick(controller)
    with pytest.raises(TypeError):
        controller.submit(cruise(start=0.25), 0.5)  # type: ignore[misc]
