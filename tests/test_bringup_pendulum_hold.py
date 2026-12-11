"""The ruler for the pendulum hold rung `B1.PendulumHold` (CONTRACT amendment 15, §15.1-15.3).

Written and committed before `controllers/joint_hold.py` and `bench/bringup.py`, and read-only to them: the
build makes these pass, it does not edit them.

Zach's rules it holds the build to: PD + feed-forward only, no integrator (2026-11-13); the torque cap is the
datasheet's (2026-11-13). The gate: hold 0, 45 and 90 degrees (up from the gravity bottom) within 0.1 degree in
steady state, within 0.5 degree when the gravity term is 10 % wrong, and red when the feed-forward is zeroed.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState

mujoco = pytest.importorskip("mujoco")

from robot_controllers import controller  # noqa: E402
from robot_controllers.bench import pendulum as pd  # noqa: E402
from robot_controllers.models import PD, ModelError  # noqa: E402

ANGLES_DEG = (0.0, 45.0, 90.0)
NOMINAL_LIMIT_DEG = 0.1
WRONG_MODEL_LIMIT_DEG = 0.5
LEDGER = Path(__file__).resolve().parents[1] / "results" / "bringup_pendulum" / "results.json"

# datasheet numbers (robotparts parts/jmc-60asm200-5-1024c, parts/stepperonline-ad60-g10-d14), typed here on
# purpose: the ruler does not read the cap from the code it is checking
MOTOR_PEAK_NM, MOTOR_RATED_NM, GEAR_RATIO, GEAR_EFFICIENCY, GEARBOX_PEAK_NM = 1.3, 0.64, 10.0, 0.97, 18.0


def _seed_for(factor: float) -> int:
    """The ModelError seed whose one link factor is `factor` (1.1 or 0.9)."""
    for seed in range(16):
        if float(ModelError(0.10, seed=seed).link_factors(1)[0]) == pytest.approx(factor):
            return seed
    raise AssertionError(f"no seed gives a link factor of {factor}")


@functools.lru_cache(maxsize=None)
def _row(variant: str) -> dict:
    from robot_controllers.bench.bringup import run_pendulum_hold

    if variant == "nominal":
        return run_pendulum_hold()
    if variant == "gravity+10%":
        return run_pendulum_hold(model_error=ModelError(0.10, seed=_seed_for(1.1)))
    if variant == "gravity-10%":
        return run_pendulum_hold(model_error=ModelError(0.10, seed=_seed_for(0.9)))
    if variant == "ff_zeroed":
        return run_pendulum_hold(hold_feedforward=None)
    raise KeyError(variant)


def _errors(row: dict) -> dict[float, float]:
    assert tuple(hold["angle_deg"] for hold in row["holds"]) == ANGLES_DEG
    return {hold["angle_deg"]: hold["hold_error_deg"] for hold in row["holds"]}


# ── the torque cap and the gains ────────────────────────────────────────────────────────────────────────────


def test_the_torque_cap_is_the_datasheets_peak_through_the_gearbox():
    cap = MOTOR_PEAK_NM * GEAR_RATIO * GEAR_EFFICIENCY
    assert pd.pendulum_torque_cap_nm() == pytest.approx(cap, abs=1e-9)
    assert cap < GEARBOX_PEAK_NM  # the motor binds, not the gearbox
    # the twin's board cap is that number (12.6), never a hand-set lower one
    assert pd.PENDULUM_TRUTH.torque_cap_nm == pytest.approx(cap, abs=0.05)
    assert pd.pendulum_board_config().torque_cap_nm == (pd.PENDULUM_TRUTH.torque_cap_nm,)
    assert pd.pendulum_rated_torque_nm() == pytest.approx(MOTOR_RATED_NM * GEAR_RATIO * GEAR_EFFICIENCY, abs=1e-9)


def test_the_hold_feedback_is_a_plain_pd_sized_from_friction_over_the_gate():
    feedback = pd.pendulum_hold_feedback()
    assert isinstance(feedback, PD)
    assert feedback.kp_nm_rad == 700.0
    # WHY the board-torque identification: these are board gains (board N·m per rad), sized in the board's units
    board = pd.IDENTIFIED_IN_BOARD_TORQUE
    assert feedback.kd_nm_s_rad == pytest.approx(2.0 * math.sqrt(700.0 * board.inertia_kg_m2), abs=0.05)
    # 2 x the identified Coulomb torque over the 0.1 degree gate, rounded to the nearest 100
    assert 2.0 * board.coulomb_nm / math.radians(NOMINAL_LIMIT_DEG) == pytest.approx(700.0, abs=5.0)


# ── the controller: PD + feed-forward, nothing else ─────────────────────────────────────────────────────────


def _hold(pose_rad: float = 1.0, **config):
    from robot_controllers.controllers.joint_hold import JointHoldConfig, JointHoldController

    setpoint = JointState(name=pd.PENDULUM_JOINTS, position=[pose_rad])
    return JointHoldController(setpoint, JointHoldConfig(**config))


def test_the_hold_sends_the_pose_zero_velocity_the_gravity_torque_and_the_configured_gains():
    gravity = pd.pendulum_feedforward("gravity")
    hold = _hold(1.0, feedforward=gravity, stiffness_nm_rad=700.0, damping_nm_s_rad=17.2, max_effort_nm=12.6)
    command, defines = hold.tick(JointState(name=pd.PENDULUM_JOINTS, position=[0.9], velocity=[0.3]), 0.01)
    assert isinstance(command, ServoCommand) and command.name == pd.PENDULUM_JOINTS and not defines
    np.testing.assert_array_equal(command.position, [1.0])
    np.testing.assert_array_equal(command.velocity, [0.0])
    np.testing.assert_allclose(command.feedforward_effort, gravity(np.array([1.0]), np.zeros(1), np.zeros(1)))
    np.testing.assert_array_equal(command.stiffness, [700.0])
    np.testing.assert_array_equal(command.damping, [17.2])
    np.testing.assert_array_equal(command.max_effort, [12.6])
    assert hold.status == "running"


def test_without_a_model_or_gains_it_is_the_boards_own_pd_on_the_pose():
    command, _ = _hold(0.5).tick(JointState(name=pd.PENDULUM_JOINTS, position=[0.5], velocity=[0.0]), 0.01)
    np.testing.assert_array_equal(command.position, [0.5])
    assert command.feedforward_effort is None or not np.any(command.feedforward_effort)
    assert command.stiffness is None and command.damping is None and command.max_effort is None


def test_the_hold_has_no_integrator_a_standing_error_never_changes_the_command():
    # Zach, 2026-11-13: PD + feed-forward only. A controller that integrates would raise its torque here.
    hold = _hold(1.0, feedforward=pd.pendulum_feedforward("gravity"), stiffness_nm_rad=700.0, damping_nm_s_rad=17.2)
    off_by_two_degrees = JointState(name=pd.PENDULUM_JOINTS, position=[1.0 - math.radians(2.0)], velocity=[0.0])
    first, _ = hold.tick(off_by_two_degrees, 0.0)
    for _ in range(2000):  # 20 s of a standing 2 degree error at 100 Hz
        command, _ = hold.tick(off_by_two_degrees, 0.01)
    for name in ("position", "velocity", "feedforward_effort", "stiffness", "damping"):
        np.testing.assert_array_equal(getattr(command, name), getattr(first, name))


def test_hold_command_is_the_pure_function_the_controller_runs():
    from robot_controllers.controllers.joint_hold import JointHoldConfig, hold_command

    config = JointHoldConfig(feedforward=pd.pendulum_feedforward("gravity"), stiffness_nm_rad=700.0)
    pose = np.array([1.2])
    pose.setflags(write=False)  # a pure function never writes its inputs
    a = hold_command(pd.PENDULUM_JOINTS, pose, config)
    b = hold_command(pd.PENDULUM_JOINTS, pose, config)
    live, _ = _hold(1.2, feedforward=config.feedforward, stiffness_nm_rad=700.0).tick(
        JointState(name=pd.PENDULUM_JOINTS, position=[0.0], velocity=[0.0]), 0.01
    )
    for name in ("position", "velocity", "feedforward_effort", "stiffness"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        np.testing.assert_array_equal(getattr(a, name), getattr(live, name))


def test_the_registry_builds_it_from_a_joint_state():
    spec = controller("joint_hold_controller")
    assert spec.maturity == "built" and spec.runs_on == "board" and spec.box.input_name == "JointState"
    hold = spec.build(JointState(name=pd.PENDULUM_JOINTS, position=[0.7]), stiffness_nm_rad=700.0)
    command, _ = hold.tick(JointState(name=pd.PENDULUM_JOINTS, position=[0.7], velocity=[0.0]), 0.01)
    np.testing.assert_array_equal(command.position, [0.7])
    np.testing.assert_array_equal(command.stiffness, [700.0])


def test_a_state_with_more_joints_is_selected_by_name_and_a_missing_joint_is_refused():
    hold = _hold(0.4)
    command, _ = hold.tick(JointState(name=("other", "can11"), position=[9.0, 0.4], velocity=[0.0, 0.0]), 0.01)
    assert command.name == pd.PENDULUM_JOINTS
    with pytest.raises((KeyError, ValueError)):
        hold.tick(JointState(name=("other",), position=[0.0], velocity=[0.0]), 0.01)


# ── the rung ────────────────────────────────────────────────────────────────────────────────────────────────


def test_nominal_holds_0_45_and_90_degrees_within_a_tenth_of_a_degree():
    row = _row("nominal")
    errors = _errors(row)
    for angle in ANGLES_DEG:
        assert errors[angle] <= NOMINAL_LIMIT_DEG, f"{angle:g} deg held {errors[angle]:.3f} deg off"
    assert row["variant"] == "nominal" and row["mutant"] is False and row["passed"] is True
    assert all(gate["passed"] for gate in row["gates"])


@pytest.mark.parametrize("variant", ["gravity+10%", "gravity-10%"])
def test_a_gravity_term_10_percent_wrong_still_holds_within_half_a_degree(variant):
    row = _row(variant)
    errors = _errors(row)
    for angle in ANGLES_DEG:
        assert errors[angle] <= WRONG_MODEL_LIMIT_DEG, f"{variant} at {angle:g} deg: {errors[angle]:.3f} deg off"
    assert row["variant"] == variant and row["passed"] is True
    # the wrong model really was wrong, and a different run from the nominal one
    assert _errors(row) != _errors(_row("nominal"))


def test_the_steady_window_is_steady_and_the_error_is_measured_on_the_true_joint():
    for hold in _row("nominal")["holds"]:
        assert hold["hold_speed_deg_s"] <= 0.5  # the last 0.5 s of a 2 s hold: the joint has stopped
        assert hold["hold_error_deg"] >= 0.0


@pytest.mark.parametrize("variant", ["nominal", "gravity+10%", "gravity-10%"])
def test_the_hold_stays_inside_the_motors_continuous_rating_and_never_clips(variant):
    row = _row(variant)
    rated = MOTOR_RATED_NM * GEAR_RATIO * GEAR_EFFICIENCY
    for hold in row["holds"]:
        assert hold["hold_torque_nm"] <= rated
    assert row["metrics"]["saturation_share"] == 0.0
    assert row["metrics"]["peak_torque_nm"] < MOTOR_PEAK_NM * GEAR_RATIO * GEAR_EFFICIENCY
    # holding 90 degrees takes real torque (about 4.3 N.m of gravity): the rung is not resting on friction
    assert row["holds"][-1]["hold_torque_nm"] > 3.0


def test_the_gate_goes_red_with_the_feed_forward_zeroed():
    # the mutation: the same PD, the same moves, no gravity term in the holds
    row = _row("ff_zeroed")
    errors = _errors(row)
    assert errors[45.0] > NOMINAL_LIMIT_DEG and errors[90.0] > NOMINAL_LIMIT_DEG
    assert row["mutant"] is True and row["passed"] is False
    failed = [gate for gate in row["gates"] if not gate["passed"]]
    assert failed and all(gate["metric"].startswith("hold_error_deg") for gate in failed)
    # and the feed-forward is what closes it: the nominal run is at least twice as close at 90 degrees
    assert errors[90.0] > 2.0 * _errors(_row("nominal"))[90.0]


def test_the_run_is_deterministic():
    from robot_controllers.bench.bringup import run_pendulum_hold

    again = run_pendulum_hold()
    assert _errors(again) == _errors(_row("nominal"))


# ── the ledger ──────────────────────────────────────────────────────────────────────────────────────────────


def test_the_committed_ledger_is_this_rungs_result():
    document = json.loads(LEDGER.read_text())
    assert document["schema"] == "robot-controllers/bringup-1"
    assert document["plant"]["name"] == "pendulum"
    assert document["plant"]["torque_cap_nm"] == pytest.approx(MOTOR_PEAK_NM * GEAR_RATIO * GEAR_EFFICIENCY, abs=0.05)
    assert document["plant"]["hold_feedback"]["kp_nm_rad"] == 700.0
    hold = document["hold"]
    assert hold["rung"] == "B1.PendulumHold" and tuple(hold["angles_deg"]) == ANGLES_DEG
    rows = {row["variant"]: row for row in hold["rows"]}
    assert set(rows) == {"nominal", "gravity+10%", "gravity-10%", "ff_zeroed"}
    for variant, row in rows.items():
        fresh = _row(variant)
        assert row["passed"] is fresh["passed"] and row["mutant"] is fresh["mutant"]
        for recorded, now in zip(row["holds"], fresh["holds"], strict=True):
            assert recorded["hold_error_deg"] == pytest.approx(now["hold_error_deg"], abs=1e-3)
    assert document["summary"]["hold_passed"] is True and document["summary"]["hold_mutant_caught"] is True
    assert document["summary"]["hold_error_deg_max"] <= NOMINAL_LIMIT_DEG
