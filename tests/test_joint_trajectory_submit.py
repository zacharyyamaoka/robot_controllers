"""`JointTrajectoryController.submit` (CONTRACT amendment 8): what the builder decided beyond the acceptance ruler
(tests/test_acceptance_submit_*.py, which this file never edits): blends that overlap and what happens past
`MAX_FADES` of them, the prediction during a blend, `done` and the path guard during a blend, what an abort
or a `replace_input` does to the pending slot, and the helpers both JTCs share.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory
from test_acceptance_submit_common import JOINTS, cruise, jtc, kinds, measured, oracle, run, tick, trajectory_from

from robot_controllers.controllers._sampling import TrajectorySampler
from robot_controllers.controllers._switching import (
    MAX_FADES,
    Fade,
    commanded_at,
    fade_from,
    overshoot_s,
    smoothstep,
    start_mismatch,
)
from robot_controllers.controllers.joint_trajectory import (
    EVENT_BACKLOG,
    JointTrajectoryConfig,
    JointTrajectoryController,
)

BLEND_S = 0.2


def curved(start: float = 0.1, duration_s: float = 2.0) -> JointTrajectory:
    """Shoulder q = start + 0.4 t^2, elbow drifting: every derivative the fade uses is non-zero."""
    return trajectory_from(lambda t: ((start + 0.4 * t * t, 0.2 - 0.1 * t), (0.8 * t, -0.1)), duration_s)


# --- the helpers both JTCs share ----------------------------------------------------------------------


def test_overshoot_is_none_ahead_and_the_time_past_after():
    assert overshoot_s(0.50, 0.51) is None
    assert overshoot_s(0.51, 0.51) == 0.0
    assert overshoot_s(0.51 - 1e-12, 0.51) == 0.0  # summed dts a hair short still cross
    assert overshoot_s(0.547, 0.51) == pytest.approx(0.037)


def test_smoothstep_is_flat_at_both_ends_and_its_derivatives_are_its_slopes():
    assert smoothstep(0.0) == (0.0, 0.0, 0.0)
    assert smoothstep(1.0) == (1.0, 0.0, 0.0)
    step = 1e-6
    for s in (0.1, 0.37, 0.5, 0.9):
        weight, slope, curvature = smoothstep(s)
        assert weight == pytest.approx(10 * s**3 - 15 * s**4 + 6 * s**5, abs=1e-12)
        assert slope == pytest.approx((smoothstep(s + step)[0] - smoothstep(s - step)[0]) / (2 * step), abs=1e-8)
        assert curvature == pytest.approx((smoothstep(s + step)[1] - smoothstep(s - step)[1]) / (2 * step), abs=1e-8)


def test_start_mismatch_names_the_joint_that_is_over_its_own_tolerance():
    """Per-joint tolerances: the joint reported is the one off, not the one with the largest error."""
    position, expected = np.array([0.105, 0.5]), np.array([0.1, 0.45])
    mismatch = start_mismatch(
        JOINTS, position, None, expected, None, tol_rad=np.array([1e-3, 0.1]), tol_rad_s=None
    )
    assert (mismatch.quantity, mismatch.joint) == ("position", "shoulder")
    assert mismatch.error == pytest.approx(5e-3) and mismatch.tolerance == pytest.approx(1e-3)
    assert "shoulder" in mismatch.off("predicted") and "rad" in mismatch.off("predicted")
    assert start_mismatch(JOINTS, position, None, expected, None, tol_rad=None, tol_rad_s=None) is None
    nan = np.array([np.nan, 0.45])
    assert start_mismatch(JOINTS, nan, None, expected, None, tol_rad=1.0, tol_rad_s=None).joint == "shoulder"


def test_a_finished_fade_is_dropped_from_the_chain():
    """Fades under a fade are let go once they are over, so blended switches do not hold every old trajectory."""
    first = Fade(TrajectorySampler(cruise()), None, switch_s=0.5, duration_s=BLEND_S)
    second = Fade(TrajectorySampler(cruise(start=0.3)), first, switch_s=0.1, duration_s=BLEND_S)
    assert second.still_running_at(0.05) is second  # first is 0.15 s in: both still run
    trimmed = second.still_running_at(0.12)  # first is 0.22 s in: over
    assert trimmed is not None and trimmed.under is None and trimmed.sampler is second.sampler
    assert second.still_running_at(BLEND_S) is None


# --- blends -------------------------------------------------------------------------------------------


def test_a_switch_during_a_fade_starts_from_what_was_being_commanded():
    """A second blended switch 0.1 s into the first fade: no position step, though all three trajectories are
    far apart (the old side of the second fade is the first fade, not the middle trajectory alone)."""
    first, second, third = cruise(), cruise(speed=-0.3, start=0.6), cruise(speed=0.0, start=-0.4)
    controller, twin = jtc(first, blend_s=BLEND_S), jtc(first, blend_s=BLEND_S)
    for each in (controller, twin):
        run(each, 30)
        assert each.submit(second, at_s=0.5, name="second").accepted
        run(each, 31)  # clock 0.30 .. 0.60 on the first axis: 0.10 s into the first fade
    assert controller.submit(third, at_s=0.105, name="third").accepted  # on the second trajectory's clock
    for _ in range(40):
        ours, theirs = tick(controller), tick(twin)
        if controller.active_name == "third":
            break
        np.testing.assert_array_equal(ours.position, theirs.position)
    assert controller.active_name == "third" and controller.clock_s == pytest.approx(0.005, abs=1e-9)
    # 5 ms in, the old side of the fade is exactly what the twin, which never switched, commands on that tick
    # (itself half way through the first fade), and the third trajectory's weight is still ~1.5e-4.
    weight, slope, _ = smoothstep(0.005 / BLEND_S)
    q_third, v_third = oracle(third, 0.005)
    np.testing.assert_allclose(ours.position, (1 - weight) * theirs.position + weight * q_third, atol=1e-9)
    np.testing.assert_allclose(
        ours.velocity,
        (1 - weight) * theirs.velocity + weight * v_third + slope / BLEND_S * (q_third - theirs.position),
        atol=1e-9,
    )
    np.testing.assert_allclose(ours.position, theirs.position, atol=3e-4)
    commands = run(controller, 40)
    np.testing.assert_allclose(commands[-1].position, oracle(third, controller.clock_s)[0], atol=1e-12)


def test_blended_steps_stay_small_through_overlapping_switches():
    """Rapid blended replanning between far-apart trajectories never steps the position: each tick moves at
    most (the fastest speed in play) x dt."""
    targets = [cruise(speed=0.2, start=0.5), cruise(speed=-0.4, start=-0.3), cruise(speed=0.1, start=0.8)]
    controller = jtc(cruise(), blend_s=BLEND_S)
    previous = tick(controller).position
    largest = 0.0
    for index in range(60):
        if index % 15 == 5:
            target = targets[(index // 15) % len(targets)]
            assert controller.submit(target, at_s=controller.clock_s + 0.013, name=f"t{index}").accepted
        position = tick(controller).position
        largest = max(largest, float(np.max(np.abs(position - previous))))
        previous = position
    # The fades themselves move at up to |q_new - q_old| x max(dw/dtau) = 1.3 rad x 1.875 / 0.2 s.
    assert largest <= (0.5 + 1.3 * 1.875 / BLEND_S) * 0.01


# --- more overlapping fades than MAX_FADES (round 2) --------------------------------------------------


def fades_in_a_row(count: int = MAX_FADES, gap_s: float = 0.01) -> tuple[TrajectorySampler, Fade]:
    """`count` blended switches `gap_s` apart between far-apart curved trajectories, each with its own
    feed-forward: the last one switched to and the fade it came in through, every fade still running."""

    def far_apart(index: int) -> TrajectorySampler:
        motion = curved(start=0.5 * index * (-1) ** index)
        return TrajectorySampler(
            JointTrajectory(
                t=motion.t,
                joint_names=JOINTS,
                positions=motion.positions,
                velocities=motion.velocities,
                effort=(index + 1.0) * np.ones_like(motion.positions),
            )
        )

    sampler, fade = far_apart(0), None
    for index in range(count):
        fade = fade_from(sampler, fade, gap_s, BLEND_S)
        sampler = far_apart(index + 1)
    return sampler, fade


def test_up_to_max_fades_overlapping_fades_are_kept_whole():
    sampler, fade = fades_in_a_row()
    assert fade.depth == MAX_FADES
    link = fade
    while link is not None:
        assert link.shift is None
        link = link.under
    assert fade_from(sampler, None, 0.01, BLEND_S).depth == 1


def test_a_switch_past_the_cap_lets_go_of_a_trajectory_that_had_hardly_come_in():
    """The fifth switch 0.01 s after the fourth: the fourth trajectory (weight w(0.05) ~ 1e-3) is dropped,
    what it was fading from runs on with the fades under it, and the command does not step."""
    sampler, fade = fades_in_a_row()
    command = commanded_at(sampler, fade, 0.01)
    folded = fade_from(sampler, fade, 0.01, BLEND_S)
    assert folded.depth == MAX_FADES
    assert folded.sampler is fade.sampler and folded.under is fade.under
    np.testing.assert_allclose(folded.old(0.0)[0], command[0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(folded.old(0.0)[2], command[2], rtol=0, atol=1e-15)
    # The shift is the part of the gap the dropped trajectory had closed, and it stays that while the old side
    # runs on underneath.
    weight = smoothstep(0.01 / BLEND_S)[0]
    assert weight < 2e-3
    gap = sampler.sample(0.01)[0] - fade.old(0.01)[0]
    np.testing.assert_allclose(folded.shift[0], weight * gap, rtol=0, atol=1e-15)
    running_on = commanded_at(fade.sampler, fade.under, fade.switch_s + 0.01 + 0.05)
    np.testing.assert_allclose(folded.old(0.05)[0], running_on[0] + folded.shift[0], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(folded.old(0.05)[1], running_on[1])  # a constant shift adds no velocity


def test_a_switch_past_the_cap_keeps_a_trajectory_that_had_mostly_come_in():
    """The fifth switch 0.15 s after the fourth (weight w(0.75) ~ 0.9, the three fades under it still
    running): that trajectory is kept alone, shifted by what was left of the gap, and the command does not
    step."""
    sampler, fade = fades_in_a_row()
    assert fade.still_running_at(0.15).depth == MAX_FADES
    command = commanded_at(sampler, fade, 0.15)
    folded = fade_from(sampler, fade, 0.15, BLEND_S)
    assert folded.depth == 1 and folded.sampler is sampler and folded.switch_s == 0.15
    np.testing.assert_allclose(folded.old(0.0)[0], command[0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(folded.old(0.0)[2], command[2], rtol=0, atol=1e-15)
    weight = smoothstep(0.15 / BLEND_S)[0]
    assert weight > 0.85
    gap = fade.old(0.15)[0] - sampler.sample(0.15)[0]
    np.testing.assert_allclose(folded.shift[0], (1.0 - weight) * gap, rtol=0, atol=1e-15)


def test_under_submits_that_never_pause_the_command_still_moves_on_to_newer_trajectories():
    """A submit every tick with a blend 200 ticks long, each trajectory resting 1 mrad above the last: the
    level commanded is never more than 1.5 blend_s old (keeping the oldest fades and freezing them would leave
    it at the first level for as long as submits keep coming), no more than MAX_FADES fades ever run, and
    blend_s after the last submit the command is exactly the last trajectory."""
    blend_s, rise = 2.0, 0.1  # s; rad of level per second of submits
    controller = jtc(cruise(speed=0.0, duration_s=30.0), blend_s=blend_s)
    tick(controller)
    level = 0.0
    for index in range(1, 801):
        level = rise * index * 0.01
        assert controller.submit(cruise(speed=0.0, start=level, duration_s=30.0)).accepted
        position = tick(controller).position
        assert controller._fade.depth <= MAX_FADES
        if index * 0.01 > 2 * blend_s:
            assert index * 0.01 - position[0] / rise <= 1.5 * blend_s
    np.testing.assert_allclose(run(controller, 201)[-1].position, [level, 0.2], rtol=0, atol=1e-12)


def test_the_prediction_of_a_switch_past_the_cap_is_what_is_then_commanded():
    """J4 when the pending switch will let a fade go: predicted_state mixes the same folded fade the switch
    then runs, and its acceleration is the slope of that velocity."""
    controller = jtc(curved(), blend_s=BLEND_S)
    run(controller, 10)
    for index in range(MAX_FADES):  # blended switches on ticks in a row; the last one's clock reads 0
        assert controller.submit(curved(start=0.3 * (index + 1))).accepted
        tick(controller)
    assert controller._fade.depth == MAX_FADES
    assert controller.submit(cruise(speed=-0.3, start=0.9, elbow=-0.2), at_s=0.02, name="fifth").accepted
    ahead = controller.predicted_state(0.02 + 0.07)
    step = 1e-5
    for tau in (0.02, 0.1, 0.16):
        _, before, _ = controller.predicted_state(0.02 + tau - step)
        _, after, _ = controller.predicted_state(0.02 + tau + step)
        np.testing.assert_allclose(
            controller.predicted_state(0.02 + tau).acceleration, (after - before) / (2 * step), atol=1e-4
        )
    run(controller, 9)  # clock 0.01, 0.02 (the switch: 0 on the new axis), then 0.01 .. 0.07
    command = tick(controller, 0.0)
    assert controller.active_name == "fifth" and controller.clock_s == pytest.approx(0.07, abs=1e-9)
    assert controller._fade.depth == MAX_FADES and controller._fade.shift is not None
    np.testing.assert_allclose(ahead.position, command.position, atol=1e-9)
    np.testing.assert_allclose(ahead.velocity, command.velocity, atol=1e-9)


def test_the_prediction_during_a_fade_is_what_is_then_commanded():
    """J4 with J5 on: predicted_state covers the cross-fade, for the fade in progress and for a pending one."""
    old, new = curved(), cruise(speed=-0.3, start=0.9, elbow=-0.2)
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 30)
    assert controller.submit(new, at_s=0.5, name="new").accepted
    ahead = controller.predicted_state(0.5 + 0.07)  # 0.07 s into a fade that has not started
    run(controller, 28)  # clock 0.30 .. 0.57 on the old axis = 0.07 on the new one
    command = tick(controller, 0.0)
    assert controller.active_name == "new" and controller.clock_s == pytest.approx(0.07, abs=1e-9)
    np.testing.assert_allclose(ahead.position, command.position, atol=1e-9)
    np.testing.assert_allclose(ahead.velocity, command.velocity, atol=1e-9)
    inside = controller.predicted_state(0.13)  # later in the same fade, now in progress
    run(controller, 6)
    np.testing.assert_allclose(inside.position, tick(controller, 0.0).position, atol=1e-9)


def test_the_predicted_acceleration_in_a_fade_is_the_slope_of_the_commanded_velocity():
    old, new = curved(), cruise(speed=-0.3, start=0.9, elbow=-0.2)
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 30)
    assert controller.submit(new, at_s=0.5, name="new").accepted
    step = 1e-5
    for tau in (0.02, 0.1, 0.17):
        _, before, _ = controller.predicted_state(0.5 + tau - step)
        _, after, _ = controller.predicted_state(0.5 + tau + step)
        np.testing.assert_allclose(
            controller.predicted_state(0.5 + tau).acceleration, (after - before) / (2 * step), atol=1e-4
        )
    np.testing.assert_array_equal(controller.predicted_state(0.5 + BLEND_S + 0.1).acceleration, [0.0, 0.0])


def test_done_waits_for_the_fade_and_time_remaining_counts_it():
    """A trajectory shorter than the blend is not done while the command still moves under the fade."""
    short = cruise(speed=0.0, start=0.9, duration_s=0.05)
    controller = jtc(cruise(), blend_s=BLEND_S)
    run(controller, 30)
    assert controller.submit(short, at_s=0.5, name="short").accepted
    run(controller, 31)  # 0.10 s into the fade, 0.05 s past the short trajectory's end
    assert controller.active_name == "short" and controller.status == "running"
    assert controller.time_remaining_s == pytest.approx(0.10, abs=1e-9)
    assert "done" not in [kind for kind, _ in kinds(controller.drain_events())]
    commands = run(controller, 12)
    assert controller.status == "done" and controller.time_remaining_s == 0.0
    np.testing.assert_array_equal(commands[-1].position, [0.9, 0.2])
    np.testing.assert_array_equal(commands[-1].velocity, [0.0, 0.0])
    assert kinds(controller.drain_events()) == [("done", "short")]


@pytest.mark.parametrize("blend_s", [BLEND_S, 0.0], ids=["blended", "exact"])
def test_the_path_tolerance_guards_the_blended_reference(blend_s):
    """An arm that follows the blended command stays on the path though the new trajectory starts 0.65 rad away
    (the fade moves the reference at most 0.06 rad a tick); the same switch unblended aborts on its first tick."""
    controller = jtc(cruise(), blend_s=blend_s, path_tolerance_rad=0.1)
    command = tick(controller)
    for index in range(80):
        if index == 20:
            assert controller.submit(cruise(speed=0.0, start=0.9), at_s=0.5, name="far").accepted
        command = tick(controller, state=measured(command.position))  # the arm is where it was last sent
    if blend_s == 0.0:
        assert controller.status == "aborted"
        return
    assert controller.status == "running" and controller.active_name == "far"
    tick(controller, state=measured((0.0, 0.2)))
    assert controller.status == "aborted"


def test_effort_is_faded_with_the_position():
    old = JointTrajectory(
        t=[0.0, 2.0], joint_names=JOINTS, positions=[[0.0, 0.2], [1.0, 0.2]], effort=[[2.0, 1.0], [2.0, 1.0]]
    )
    new = JointTrajectory(
        t=[0.0, 2.0], joint_names=JOINTS, positions=[[0.5, 0.2], [0.5, 0.2]], effort=[[4.0, -1.0], [4.0, -1.0]]
    )
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 51)  # clock 0.50
    assert controller.submit(new, at_s=0.6, name="new").accepted
    commands = run(controller, 20)  # clock 0.51 .. 0.70: tau -0.09 .. 0.10
    np.testing.assert_allclose(commands[9].feedforward_effort, [2.0, 1.0], atol=1e-9)  # weight 0 at the switch
    np.testing.assert_allclose(commands[-1].feedforward_effort, [3.0, 0.0], atol=1e-9)  # weight 0.5 half way
    np.testing.assert_allclose(run(controller, 12)[-1].feedforward_effort, [4.0, -1.0], atol=1e-12)


def test_a_submit_for_the_next_tick_is_blended_from_the_old_trajectory_at_that_tick():
    """at_s=None with blend_s on: the fade starts on the tick that adopts it, from the old trajectory running on."""
    old, new = cruise(), cruise(speed=0.0, start=0.9)
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 30)  # clock 0.29
    assert controller.submit(new, name="now").accepted
    first = tick(controller, 0.02)  # the old clock would read 0.31
    np.testing.assert_allclose(first.position, oracle(old, 0.31)[0], atol=1e-12)
    half = run(controller, 10)[-1]  # tau 0.10: weight 0.5
    np.testing.assert_allclose(half.position, 0.5 * oracle(old, 0.41)[0] + 0.5 * oracle(new, 0.10)[0], atol=1e-9)


def test_replace_input_is_never_blended_and_drops_the_pending_one():
    controller = jtc(cruise(), blend_s=BLEND_S)
    run(controller, 10)
    assert controller.submit(cruise(start=0.9), at_s=0.5, name="later").accepted
    replacement = cruise(speed=-0.2, start=0.7)
    controller.replace_input(replacement)
    assert controller.pending is None and controller.active_name == ""
    assert ("replaced", "later") in kinds(controller.drain_events())
    for index, command in enumerate(run(controller, 80)):
        np.testing.assert_allclose(command.position, oracle(replacement, 0.01 * index)[0], atol=1e-12)
    assert controller.active_name == ""


# --- the pending slot, aborts and reasons -------------------------------------------------------------


def test_an_abort_drops_the_pending_one_and_the_hold_is_kept():
    """The arm is held where it was measured after an abort; a trajectory timed before it must not pull it away."""
    controller = jtc(path_tolerance_rad=0.05)
    run(controller, 10)
    assert controller.submit(cruise(start=0.25), at_s=0.5, name="later").accepted
    hold = tick(controller, state=measured((0.4, 0.2)))
    assert controller.status == "aborted" and controller.pending is None
    events = controller.drain_events()
    assert kinds(events) == [("aborted", ""), ("refused", "later")]
    assert events[1].reason == "aborted"
    for command in run(controller, 80, state=measured((0.4, 0.2))):  # well past 0.5 s
        np.testing.assert_array_equal(command.position, hold.position)
    predicted = controller.predicted_state(controller.clock_s + 1.0)
    np.testing.assert_array_equal(predicted.position, hold.position)
    np.testing.assert_array_equal(predicted.velocity, [0.0, 0.0])


def test_a_later_replacing_submit_is_checked_against_the_active_trajectory():
    """One slot: accepting a submit drops the pending one, so at its at_s the arm is on the ACTIVE trajectory.
    A start that would only be continuous with the dropped pending one is refused."""
    controller = jtc(continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2)
    run(controller, 10)
    # Leaves the active trajectory at 0.4 s with its state (0.2 rad, 0.5 rad/s), then brakes at 1 rad/s^2.
    detour = trajectory_from(lambda t: ((0.2 + 0.5 * t - 0.5 * t * t, 0.2), (0.5 - t, 0.0)), 0.5)
    assert controller.submit(detour, at_s=0.4, name="detour").accepted
    on_detour = controller.predicted_state(0.8)  # follows the pending detour: 0.32 rad at 0.1 rad/s
    np.testing.assert_allclose(on_detour.position, [0.32, 0.2], atol=1e-12)
    from_detour = controller.submit(cruise(speed=0.1, start=0.32), at_s=0.8, name="from_detour")
    assert from_detour.reason == "discontinuous_position"
    assert controller.pending == ("detour", pytest.approx(0.4))
    from_active = controller.submit(cruise(start=0.4), at_s=0.8, name="from_active")  # the active one at 0.8
    assert from_active.accepted and from_active.replaced == "detour"


def test_status_is_the_active_trajectorys_while_another_waits_past_its_end():
    controller = jtc(cruise(duration_s=0.3))
    tick(controller)
    assert controller.submit(cruise(start=0.15, duration_s=0.3), at_s=0.6, name="next").accepted
    run(controller, 45)  # clock 0.45: the first has ended, "next" still waits
    assert controller.status == "done" and controller.pending == ("next", pytest.approx(0.6))
    assert controller.time_remaining_s == 0.0
    run(controller, 60)
    assert controller.status == "done" and controller.active_name == "next"
    assert kinds(controller.drain_events()) == [("done", ""), ("activated", "next"), ("done", "next")]


@pytest.mark.parametrize("at_s", [math.nan, math.inf, -math.inf, "soon"])
def test_a_switch_time_that_is_not_a_finite_time_ahead_is_refused(at_s):
    controller = jtc()
    run(controller, 5)
    result = controller.submit(cruise(start=0.25), at_s=at_s, name="x")
    assert (result.accepted, result.reason) == (False, "in_the_past")
    assert controller.pending is None


def test_a_measured_state_without_the_joints_is_refused_not_raised():
    controller = jtc(cruise(speed=0.0, duration_s=0.2), start_tolerance_rad=0.01)
    run(controller, 30)
    other = JointState(name=("wrist",), position=np.array([0.0]))
    result = controller.submit(cruise(start=0.0), name="go", measured=other)
    assert (result.accepted, result.reason) == (False, "start_far_from_measured")
    assert "shoulder" in result.detail


def test_a_per_joint_tolerance_of_the_wrong_length_fails_at_build():
    with pytest.raises(ValueError, match="continuity_tol_rad"):
        JointTrajectoryController(cruise(), JointTrajectoryConfig(continuity_tol_rad=(1e-3, 1e-3, 1e-3)))


def test_an_undrained_backlog_keeps_the_newest_events():
    controller = jtc()
    tick(controller)
    for index in range(EVENT_BACKLOG + 10):
        controller.submit(None, name=f"bad{index}")
    events = controller.drain_events()
    assert len(events) == EVENT_BACKLOG
    assert events[-1].name == f"bad{EVENT_BACKLOG + 9}" and events[0].name == "bad10"


def test_events_say_when_and_why():
    controller = jtc(continuity_tol_rad=1e-3)
    run(controller, 10)
    refused = controller.submit(cruise(start=0.5), at_s=0.5, name="jump")
    assert controller.submit(cruise(start=0.2525), at_s=0.505, name="next").accepted
    run(controller, 42)  # clock 0.51
    refusal, activation = controller.drain_events()
    assert (refusal.kind, refusal.reason, refusal.detail) == ("refused", "discontinuous_position", refused.detail)
    assert refusal.clock_s == pytest.approx(0.09)
    assert (activation.kind, activation.name) == ("activated", "next")
    assert activation.clock_s == pytest.approx(0.005, abs=1e-9)  # the new clock: how late the tick was


def test_the_old_command_in_a_fade_is_the_old_trajectory_held_past_its_end():
    old = TrajectorySampler(cruise(duration_s=1.0))
    position, velocity, _ = commanded_at(old, None, 1.7)
    np.testing.assert_array_equal(position, [0.5, 0.2])
    np.testing.assert_array_equal(velocity, [0.0, 0.0])
