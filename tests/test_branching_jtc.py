"""The branching joint trajectory controller (pick loop v1 contract C1): splices, decision-point branches,
path-time triggers, all on top of the JTC's sampling law."""

from __future__ import annotations

import math

import numpy as np
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

from robot_controllers import BranchingJointTrajectoryController as RootExport
from robot_controllers.controllers import (
    Branch,
    BranchingJointTrajectoryController,
    ControllerEvent,
    SpliceError,
    Trigger,
)
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController
from robot_controllers.core import Controller, Replannable, SelfReport

JOINTS = ("shoulder", "elbow")
PERIOD_S = 0.01


def trajectory_from(motion, duration_s: float, step_s: float = PERIOD_S) -> JointTrajectory:
    """Sample `motion(t) -> (positions, velocities)` on [0, duration_s]."""
    times = np.round(np.arange(0.0, duration_s + step_s / 2, step_s), 12)
    positions, velocities = zip(*(motion(float(t)) for t in times), strict=True)
    return JointTrajectory(
        t=times, joint_names=JOINTS, positions=np.array(positions), velocities=np.array(velocities)
    )


def cruise(speed: float = 0.5, start: float = 0.0, duration_s: float = 2.0) -> JointTrajectory:
    """Shoulder at constant speed, elbow still."""
    return trajectory_from(
        lambda t: ((start + speed * t, 0.2), (speed, 0.0)), duration_s
    )


def brake_from(position: float, speed: float, duration_s: float = 1.0) -> JointTrajectory:
    """Starts at (position, speed) and brakes to rest with constant deceleration."""
    decel = speed / duration_s
    return trajectory_from(
        lambda t: ((position + speed * t - 0.5 * decel * t * t, 0.2), (speed - decel * t, 0.0)), duration_s
    )


def measured(position=(0.0, 0.2)) -> JointState:
    return JointState(name=JOINTS, position=np.array(position, dtype=float), velocity=np.zeros(2))


def run(controller, ticks: int, dt: float = PERIOD_S, signals=None):
    commands = []
    for _ in range(ticks):
        command, _ = controller.tick(measured(), dt, signals)
        commands.append(command)
    return commands


def kinds(events):
    return [(event.kind, event.name) for event in events]


def never(state, signals):
    return False


def always(state, signals):
    return True


# --- the plain JTC law -------------------------------------------------------------------------------


def test_it_is_a_replannable_self_reporting_controller_exported_at_the_root():
    controller = BranchingJointTrajectoryController(cruise())
    assert RootExport is BranchingJointTrajectoryController
    assert isinstance(controller, Controller)
    assert isinstance(controller, Replannable)
    assert isinstance(controller, SelfReport)
    assert issubclass(SpliceError, ValueError)


def test_without_events_it_commands_exactly_what_the_jtc_commands():
    trajectory = cruise()
    branching = BranchingJointTrajectoryController(trajectory)
    plain = JointTrajectoryController(trajectory)
    dts = [0.01, 0.013, 0.004, 0.03, 0.0, 0.01] * 60  # jittered, a stall and a zero dt
    for dt in dts:
        ours, _ = branching.tick(measured(), dt)
        theirs, _ = plain.tick(measured(), dt)
        np.testing.assert_array_equal(ours.position, theirs.position)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)
        assert branching.status == plain.status
    assert branching.clock_s == pytest.approx(plain.clock_s)
    assert branching.time_s == pytest.approx(sum(dts))


def test_path_tolerance_aborts_and_holds_as_the_jtc():
    controller = BranchingJointTrajectoryController(
        cruise(), JointTrajectoryConfig(path_tolerance_rad=0.05)
    )
    controller.tick(measured(), PERIOD_S)
    command, _ = controller.tick(measured((0.3, 0.2)), PERIOD_S)
    assert controller.status == "aborted"
    np.testing.assert_array_equal(command.position, [0.3, 0.2])


def test_idle_until_loaded_then_t0_is_the_next_tick():
    controller = BranchingJointTrajectoryController()
    assert controller.status == "idle"
    command, _ = controller.tick(measured((0.1, 0.2)), PERIOD_S)
    np.testing.assert_array_equal(command.position, [0.1, 0.2])  # holds where it is
    controller.load(cruise(start=1.0), name="primary")
    command, _ = controller.tick(measured(), PERIOD_S)
    assert controller.status == "running" and controller.active == "primary"
    assert controller.clock_s == 0.0
    assert command.position[0] == pytest.approx(1.0)
    assert kinds(controller.drain_events()) == [("load", "primary")]


def test_done_is_reported_once_and_the_last_sample_is_held_at_rest():
    controller = BranchingJointTrajectoryController(cruise(duration_s=0.1))
    commands = run(controller, 30)
    assert controller.status == "done"
    events = controller.drain_events()
    assert kinds(events) == [("load", "primary"), ("done", "primary")]
    np.testing.assert_array_equal(commands[-1].velocity, [0.0, 0.0])
    assert commands[-1].position[0] == pytest.approx(0.05)
    run(controller, 5)
    assert controller.drain_events() == []


def test_predicted_state_matches_the_trajectory_sample():
    trajectory = cruise()
    controller = BranchingJointTrajectoryController(trajectory)
    run(controller, 20)
    for at_s in (0.0, 0.333, 1.25, 1.999):
        expected = trajectory.joint_state_at(at_s, extrapolate="clamp")
        predicted = controller.predicted_state(at_s)
        assert predicted.name == JOINTS
        np.testing.assert_allclose(predicted.position, expected.position, atol=1e-12)
        np.testing.assert_allclose(predicted.velocity, expected.velocity, atol=1e-12)
    np.testing.assert_allclose(controller.predicted_accel(1.0), [0.0, 0.0], atol=1e-9)
    braking = BranchingJointTrajectoryController(brake_from(0.0, 1.0))
    np.testing.assert_allclose(braking.predicted_accel(0.5), [-1.0, 0.0], atol=1e-6)


# --- splices -----------------------------------------------------------------------------------------


def test_splice_is_continuous_and_carries_the_overshoot():
    controller = BranchingJointTrajectoryController(cruise())
    run(controller, 51)  # clock 0.50
    at_s = 0.735  # between ticks: the crossing tick lands at 0.74
    start = controller.predicted_state(at_s)
    new = brake_from(float(start.position[0]), float(start.velocity[0]))
    controller.splice(new, at_s=at_s, name="next_pick")
    commands = run(controller, 60)
    events = controller.drain_events()
    splice = [event for event in events if event.kind == "splice"]
    assert len(splice) == 1
    assert splice[0].name == "next_pick" and splice[0].segment == "next_pick"
    assert splice[0].clock_s == pytest.approx(at_s)
    assert splice[0].time_s == pytest.approx(0.75)  # the tick that crossed it (first tick's dt is t = 0)
    assert controller.active == "next_pick"
    # Overshoot carried: the crossing tick commands the new trajectory 5 ms in, not its t = 0.
    crossing = commands[23]  # ticks 52..: clock 0.51 + 0.01 * 23 = 0.74
    expected = new.joint_state_at(0.005, extrapolate="clamp")
    np.testing.assert_allclose(crossing.position, expected.position, atol=1e-9)
    # Continuous: no step larger than one period of motion, in position or velocity.
    positions = np.array([command.position[0] for command in commands])
    velocities = np.array([command.velocity[0] for command in commands])
    assert np.max(np.abs(np.diff(positions))) <= 0.5 * PERIOD_S + 1e-9
    assert np.max(np.abs(np.diff(velocities))) <= 0.5 * PERIOD_S * 1.01 + 1e-9
    # And it really follows the new path (braking), not the old cruise.
    assert controller.clock_s == pytest.approx(1.10 - at_s)
    assert commands[-1].velocity[0] < 0.5 - 0.05


def test_splice_refuses_a_past_switch_time():
    controller = BranchingJointTrajectoryController(cruise())
    run(controller, 51)  # clock 0.50
    start = controller.predicted_state(0.4)
    with pytest.raises(SpliceError, match="past"):
        controller.splice(brake_from(float(start.position[0]), 0.5), at_s=0.4, name="late")


def test_splice_refuses_a_discontinuous_start():
    controller = BranchingJointTrajectoryController(cruise())
    run(controller, 11)
    start = controller.predicted_state(1.0)
    with pytest.raises(SpliceError, match="position"):
        controller.splice(brake_from(float(start.position[0]) + 0.1, 0.5), at_s=1.0, name="jump")
    with pytest.raises(SpliceError, match="velocity"):
        controller.splice(brake_from(float(start.position[0]), 0.0), at_s=1.0, name="stop_dead")
    other_joints = JointTrajectory(
        t=[0.0, 1.0], joint_names=("a", "b"), positions=[[0.5, 0.2], [0.5, 0.2]]
    )
    with pytest.raises(SpliceError, match="joint"):
        controller.splice(other_joints, at_s=1.0, name="wrong_arm")
    # A refused splice changes nothing.
    run(controller, 150)
    assert controller.active == "primary"


def test_a_later_splice_replaces_a_pending_one():
    controller = BranchingJointTrajectoryController(cruise())
    run(controller, 11)  # clock 0.10
    first = controller.predicted_state(1.0)
    controller.splice(brake_from(float(first.position[0]), 0.5), at_s=1.0, name="first")
    second = controller.predicted_state(1.2)
    controller.splice(brake_from(float(second.position[0]), 0.5), at_s=1.2, name="second")
    run(controller, 120)
    events = [event for event in controller.drain_events() if event.kind == "splice"]
    assert [event.name for event in events] == ["second"]
    assert events[0].payload["replaced"] == ("first",)
    assert events[0].clock_s == pytest.approx(1.2)


def test_splice_drops_and_reports_the_old_segments_later_triggers_and_branches():
    early = Trigger(at_s=0.3, name="early")
    late = Trigger(at_s=1.5, name="late_trigger")
    branch_late = Branch(name="late_branch", at_s=1.4, guard=always, trajectory=brake_from(0.7, 0.5))
    controller = BranchingJointTrajectoryController()
    controller.load(cruise(), triggers=(early, late), branches=(branch_late,))
    run(controller, 11)
    start = controller.predicted_state(1.0)
    controller.splice(brake_from(float(start.position[0]), 0.5), at_s=1.0, name="next")
    run(controller, 200)
    events = controller.drain_events()
    assert kinds(events) == [("load", "primary"), ("trigger", "early"), ("splice", "next"), ("done", "next")]
    splice = events[2]
    assert splice.payload["dropped_triggers"] == ("late_trigger",)
    assert splice.payload["dropped_branches"] == ("late_branch",)


# --- branches ----------------------------------------------------------------------------------------


def regrasp_branch(controller_trajectory: JointTrajectory, at_s: float, guard, **extra) -> Branch:
    start = controller_trajectory.joint_state_at(at_s, extrapolate="clamp")
    return Branch(
        name=extra.pop("name", "regrasp@bottom"),
        at_s=at_s,
        guard=guard,
        trajectory=brake_from(float(start.position[0]), float(start.velocity[0])),
        **extra,
    )


def empty_hand(state, signals):
    return signals.get("gripper_width_m", 1.0) < 0.004


def test_branch_is_taken_when_its_guard_is_true_at_the_decision_point():
    trajectory = cruise()
    controller = BranchingJointTrajectoryController(trajectory)
    controller.arm_branch(regrasp_branch(trajectory, 1.0, empty_hand))
    commands = run(controller, 103, signals={"gripper_width_m": 0.001})  # clocks 0.00 .. 1.02
    events = controller.drain_events()
    assert kinds(events) == [("load", "primary"), ("branch_taken", "regrasp@bottom")]
    taken = events[1]
    assert taken.clock_s == pytest.approx(1.0) and taken.segment == "regrasp@bottom"
    assert controller.active == "regrasp@bottom"
    assert controller.clock_s == pytest.approx(0.02)
    # Continuous through the switch.
    positions = np.array([command.position[0] for command in commands])
    assert np.max(np.abs(np.diff(positions))) <= 0.5 * PERIOD_S + 1e-9


def test_branch_is_declined_when_its_guard_is_false():
    trajectory = cruise()
    controller = BranchingJointTrajectoryController(trajectory)
    controller.arm_branch(regrasp_branch(trajectory, 1.0, empty_hand))
    run(controller, 150, signals={"gripper_width_m": 0.03})
    events = controller.drain_events()
    assert kinds(events) == [("load", "primary"), ("branch_declined", "regrasp@bottom")]
    assert events[1].segment == "primary"
    assert controller.active == "primary"


def test_the_guard_gets_the_measured_state_and_the_signals():
    seen = []

    def spy(state, signals):
        seen.append((state, dict(signals)))
        return False

    trajectory = cruise()
    controller = BranchingJointTrajectoryController(trajectory)
    controller.arm_branch(regrasp_branch(trajectory, 0.05, spy))
    state = measured((0.02, 0.2))
    for _ in range(10):
        controller.tick(state, PERIOD_S, {"gripper_width_m": 0.012, "vacuum": 1.0})
    assert len(seen) == 1
    assert seen[0][0] is state
    assert seen[0][1] == {"gripper_width_m": 0.012, "vacuum": 1.0}
    # No signals given = an empty mapping, never None.
    controller2 = BranchingJointTrajectoryController(trajectory)
    controller2.arm_branch(regrasp_branch(trajectory, 0.05, spy))
    run(controller2, 10)
    assert seen[1][1] == {}


def test_nested_branch_on_a_branch():
    trajectory = cruise()
    first = regrasp_branch(trajectory, 1.0, always)
    inner_start = first.trajectory.joint_state_at(0.3, extrapolate="clamp")
    inner = Branch(
        name="ready@top",
        at_s=0.3,  # on the outer branch's own clock
        guard=always,
        trajectory=brake_from(float(inner_start.position[0]), float(inner_start.velocity[0]), 0.5),
        triggers=(Trigger(at_s=0.1, name="clear_view", payload={"tag": "snapshot"}),),
    )
    outer = Branch(
        name=first.name, at_s=1.0, guard=always, trajectory=first.trajectory, branches=(inner,)
    )
    controller = BranchingJointTrajectoryController(trajectory)
    controller.arm_branch(outer)
    run(controller, 150)  # clocks to 1.49: outer at 1.0, inner at 1.3, its trigger at 1.4
    events = controller.drain_events()
    assert kinds(events) == [
        ("load", "primary"),
        ("branch_taken", "regrasp@bottom"),
        ("branch_taken", "ready@top"),
        ("trigger", "clear_view"),
    ]
    assert events[2].clock_s == pytest.approx(0.3)
    assert events[3].clock_s == pytest.approx(0.1) and events[3].segment == "ready@top"
    assert events[3].payload["tag"] == "snapshot"
    # time_s sums every dt, the first tick's included, so it runs one period ahead of the clock here.
    assert events[1].time_s == pytest.approx(1.01) and events[2].time_s == pytest.approx(1.31)


def test_a_taken_branch_drops_the_old_segments_later_events():
    trajectory = cruise()
    branch = regrasp_branch(trajectory, 1.0, always)
    controller = BranchingJointTrajectoryController()
    controller.load(
        trajectory,
        triggers=(Trigger(at_s=1.0, name="same_instant"), Trigger(at_s=1.5, name="release")),
        branches=(branch, regrasp_branch(trajectory, 1.4, always, name="ready@top")),
    )
    run(controller, 200)
    events = controller.drain_events()
    taken = [event for event in events if event.kind == "branch_taken"]
    assert [event.name for event in taken] == ["regrasp@bottom"]
    assert taken[0].payload["dropped_triggers"] == ("release",)
    assert taken[0].payload["dropped_branches"] == ("ready@top",)
    # A trigger at the very switch instant is on the path the arm did travel: it fires, before the switch.
    assert kinds(events)[1:3] == [("trigger", "same_instant"), ("branch_taken", "regrasp@bottom")]


def test_first_true_guard_wins_and_the_others_at_that_instant_are_declined():
    trajectory = cruise()
    first = regrasp_branch(trajectory, 1.0, never, name="regrasp@bottom")
    second = regrasp_branch(trajectory, 1.0, always, name="ready@bottom")
    third = regrasp_branch(trajectory, 1.0, always, name="also_true")
    controller = BranchingJointTrajectoryController(trajectory)
    for branch in (first, second, third):
        controller.arm_branch(branch)
    run(controller, 220)
    assert kinds(controller.drain_events())[1:] == [
        ("branch_declined", "regrasp@bottom"),
        ("branch_taken", "ready@bottom"),
        ("branch_declined", "also_true"),
        ("done", "ready@bottom"),
    ]


def test_arm_branch_refuses_a_discontinuous_or_past_branch_and_disarm_removes_it():
    trajectory = cruise()
    controller = BranchingJointTrajectoryController(trajectory)
    run(controller, 51)  # clock 0.50
    with pytest.raises(SpliceError):
        controller.arm_branch(Branch(name="far", at_s=1.0, guard=always, trajectory=brake_from(3.0, 0.5)))
    with pytest.raises(SpliceError):
        controller.arm_branch(regrasp_branch(trajectory, 0.4, always, name="past"))
    controller.arm_branch(regrasp_branch(trajectory, 1.0, always))
    assert controller.disarm("regrasp@bottom") is True
    assert controller.disarm("regrasp@bottom") is False
    run(controller, 100)
    assert controller.active == "primary"
    assert all(event.kind != "branch_taken" for event in controller.drain_events())


# --- triggers ----------------------------------------------------------------------------------------


def test_each_trigger_fires_exactly_once_and_one_late_tick_fires_all_it_skipped_in_time_order():
    trajectory = cruise()
    controller = BranchingJointTrajectoryController()
    controller.load(
        trajectory,
        triggers=(Trigger(0.4, "c"), Trigger(0.2, "a", {"n": 1}), Trigger(0.3, "b")),
        branches=(regrasp_branch(trajectory, 0.35, never, name="check"),),
    )
    controller.tick(measured(), PERIOD_S)  # t = 0
    controller.tick(measured(), 0.1)
    controller.tick(measured(), 0.5)  # stall: crosses 0.2, 0.3, 0.35 and 0.4 at once
    run(controller, 50)
    events = controller.drain_events()
    assert kinds(events) == [
        ("load", "primary"),
        ("trigger", "a"),
        ("trigger", "b"),
        ("branch_declined", "check"),
        ("trigger", "c"),
    ]
    assert [event.clock_s for event in events[1:]] == pytest.approx([0.2, 0.3, 0.35, 0.4])
    assert all(event.time_s == pytest.approx(0.61) for event in events[1:])
    assert events[1].payload["n"] == 1
    assert events[1].payload["late_s"] == pytest.approx(0.4)


def test_a_trigger_at_zero_fires_on_the_first_tick_and_overshoot_crosses_into_a_branchs_triggers():
    trajectory = cruise()
    branch = regrasp_branch(trajectory, 0.1, always)
    branch = Branch(
        name=branch.name,
        at_s=0.1,
        guard=always,
        trajectory=branch.trajectory,
        triggers=(Trigger(0.0, "on_switch"), Trigger(0.05, "inside"), Trigger(0.5, "later")),
    )
    controller = BranchingJointTrajectoryController()
    controller.load(trajectory, triggers=(Trigger(0.0, "start"),), branches=(branch,))
    controller.tick(measured(), PERIOD_S)
    assert kinds(controller.drain_events()) == [("load", "primary"), ("trigger", "start")]
    controller.tick(measured(), 0.2)  # crosses the branch at 0.1 and its 0.0 and 0.05 triggers
    assert kinds(controller.drain_events()) == [
        ("branch_taken", "regrasp@bottom"),
        ("trigger", "on_switch"),
        ("trigger", "inside"),
    ]
    assert controller.clock_s == pytest.approx(0.1)


def test_events_are_frozen_dataclasses_with_the_contract_fields():
    controller = BranchingJointTrajectoryController(cruise(duration_s=0.05))
    run(controller, 10)
    event = controller.drain_events()[-1]
    assert isinstance(event, ControllerEvent)
    with pytest.raises(AttributeError):
        event.name = "x"  # type: ignore[misc]
    assert {"kind", "name", "time_s", "clock_s", "segment", "payload"} <= set(event.__dataclass_fields__)
    assert controller.drain_events() == []


def test_bad_event_times_are_refused():
    with pytest.raises(ValueError):
        Trigger(at_s=-0.1, name="before")
    with pytest.raises(ValueError):
        Trigger(at_s=math.nan, name="nan")
    with pytest.raises(ValueError):
        Branch(name="b", at_s=-1.0, guard=always, trajectory=cruise())


def test_diagnostics_report_the_segment_and_the_pending_work():
    trajectory = cruise()
    controller = BranchingJointTrajectoryController(trajectory)
    controller.arm_branch(regrasp_branch(trajectory, 1.0, never))
    run(controller, 3)
    report = controller.diagnostics()
    assert report["active"] == "primary"
    assert report["status"] == "running"
    assert report["pending_branches"] == 1
    assert report["clock_s"] == pytest.approx(0.02)


# --- the robot_msgs message: ConditionalJointTrajectory (contract C6) ------------------------------------
#
# The backward-compatibility proof: the branching JTC running a ConditionalJointTrajectory commands, tick
# for tick, what the PLAIN JointTrajectoryController commands running the plain trajectory that message
# flattens to for the same branch outcome (`nominal()` when no condition holds).

EMPTY_HAND = SignalCondition("gripper_width_m", "<", 0.004)
JITTERED_DTS = [0.01, 0.013, 0.004, 0.03, 0.0, 0.01] * 60  # a stall, a zero dt, late ticks across decisions


def regrasp_plan() -> ConditionalJointTrajectory:
    """cruise, with an empty-hand regrasp decision at 1.0 s and a release trigger at 1.5 s."""
    nominal = cruise()
    start = nominal.joint_state_at(1.0)
    regrasp = brake_from(float(start.position[0]), float(start.velocity[0]))
    return ConditionalJointTrajectory(
        trajectory=nominal,
        triggers=(TrajectoryTrigger(1.5, "release"),),
        branches=(
            TrajectoryBranch("regrasp@bottom", 1.0, EMPTY_HAND, ConditionalJointTrajectory.plain(regrasp)),
        ),
    )


def nested_plan() -> ConditionalJointTrajectory:
    """regrasp_plan's regrasp carries its own clear_view trigger and a nested ready@top decision; a second
    top-level decision regrasp@top (on another signal) sits at 1.5 s."""
    plan = regrasp_plan()
    regrasp = plan.branches[0].then.trajectory
    inner_start = regrasp.joint_state_at(0.3)
    ready = brake_from(float(inner_start.position[0]), float(inner_start.velocity[0]), 0.5)
    regrasp_with_ready = ConditionalJointTrajectory(
        trajectory=regrasp,
        triggers=(TrajectoryTrigger(0.1, "clear_view", {"tag": "snapshot"}),),
        branches=(TrajectoryBranch("ready@top", 0.3, EMPTY_HAND, ConditionalJointTrajectory.plain(ready)),),
    )
    top_start = plan.trajectory.joint_state_at(1.5)
    top = brake_from(float(top_start.position[0]), float(top_start.velocity[0]), 0.4)
    return plan.replace(
        branches=(
            plan.branches[0].replace(then=regrasp_with_ready),
            TrajectoryBranch(
                "regrasp@top",
                1.5,
                SignalCondition("vacuum_kpa", ">", 50.0),
                ConditionalJointTrajectory.plain(top),
            ),
        )
    )


def assert_matches_the_plain_jtc(message, reference: JointTrajectory, signals_at, dts=JITTERED_DTS):
    """Run `message` on the branching JTC and `reference` on the plain JTC; every command within 1e-9."""
    branching = BranchingJointTrajectoryController()
    branching.load(message)
    plain = JointTrajectoryController(reference)
    for tick, dt in enumerate(dts):
        signals = signals_at(branching.time_s + dt)
        ours, _ = branching.tick(measured(), dt, signals)
        theirs, _ = plain.tick(measured(), dt)
        np.testing.assert_allclose(ours.position, theirs.position, rtol=0, atol=1e-9, err_msg=f"tick {tick}")
        np.testing.assert_allclose(ours.velocity, theirs.velocity, rtol=0, atol=1e-9, err_msg=f"tick {tick}")
        assert branching.status == plain.status, f"tick {tick}"
    assert branching.status == "done"
    return branching


def test_a_message_whose_condition_is_false_commands_what_the_plain_jtc_commands_for_the_nominal():
    message = regrasp_plan()
    controller = assert_matches_the_plain_jtc(
        message, message.nominal(), lambda time_s: {"gripper_width_m": 0.02}
    )
    events = kinds(controller.drain_events())
    assert ("branch_declined", "regrasp@bottom") in events and ("trigger", "release") in events


def test_a_message_whose_condition_is_true_commands_what_the_plain_jtc_commands_for_its_flatten():
    message = regrasp_plan()
    controller = assert_matches_the_plain_jtc(
        message, message.flatten(["regrasp@bottom"]), lambda time_s: {"gripper_width_m": 0.001}
    )
    events = kinds(controller.drain_events())
    assert ("branch_taken", "regrasp@bottom") in events
    assert ("trigger", "release") not in events  # the nominal's later trigger is dropped, as flatten drops it


@pytest.mark.parametrize(
    ("taken", "signals_at"),
    [
        ((), lambda time_s: {"gripper_width_m": 0.02, "vacuum_kpa": 10.0}),
        (("regrasp@bottom", "ready@top"), lambda time_s: {"gripper_width_m": 0.001}),
        # the hand closes on nothing at the bottom, then holds something by the nested decision
        (("regrasp@bottom",), lambda time_s: {"gripper_width_m": 0.001 if time_s < 1.15 else 0.02}),
        (("regrasp@top",), lambda time_s: {"gripper_width_m": 0.02, "vacuum_kpa": 80.0}),
    ],
    ids=["nothing", "regrasp-then-ready", "regrasp-only", "top-only"],
)
def test_every_branch_outcome_of_a_nested_message_matches_the_plain_jtc_on_its_flatten(taken, signals_at):
    message = nested_plan()
    controller = assert_matches_the_plain_jtc(message, message.flatten(taken), signals_at)
    events = controller.drain_events()
    assert [event.name for event in events if event.kind == "branch_taken"] == list(taken)
    if "regrasp@bottom" in taken:
        clear_view = [event for event in events if event.name == "clear_view"]
        assert len(clear_view) == 1 and clear_view[0].payload["tag"] == "snapshot"


def test_a_plain_message_runs_exactly_as_its_trajectory():
    trajectory = cruise()
    assert_matches_the_plain_jtc(ConditionalJointTrajectory.plain(trajectory), trajectory, lambda time_s: {})


def test_replace_input_splice_and_arm_branch_take_the_message_types():
    controller = BranchingJointTrajectoryController(cruise(start=1.0))
    message = regrasp_plan()
    controller.replace_input(message)
    run(controller, 1)
    assert controller.diagnostics()["pending_branches"] == 1
    assert controller.diagnostics()["pending_triggers"] == 1

    start = message.trajectory.joint_state_at(0.5)
    stop = ConditionalJointTrajectory(
        trajectory=brake_from(float(start.position[0]), float(start.velocity[0])),
        triggers=(TrajectoryTrigger(0.0, "stopping"),),
    )
    controller.splice(stop, at_s=0.5, name="stop")
    run(controller, 60, signals={"gripper_width_m": 0.02})
    assert controller.active == "stop"
    assert ("trigger", "stopping") in kinds(controller.drain_events())

    controller = BranchingJointTrajectoryController(message.trajectory)
    controller.arm_branch(message.branches[0])  # a TrajectoryBranch: its condition is the guard
    run(controller, 110, signals={"gripper_width_m": 0.001})
    assert controller.active == "regrasp@bottom"


def test_a_message_branch_off_the_owner_state_is_refused_as_a_callable_one_is():
    message = regrasp_plan()
    off = message.branches[0].then.trajectory
    shifted = ConditionalJointTrajectory.plain(off.replace(positions=off.positions + 0.1))
    broken = message.replace(branches=(message.branches[0].replace(then=shifted),))
    controller = BranchingJointTrajectoryController()
    with pytest.raises(SpliceError, match="regrasp@bottom"):
        controller.load(broken)
