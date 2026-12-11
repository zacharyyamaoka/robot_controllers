"""The release gate: one test per promise in README `## API`, named after it.

Public imports only, the way a user of the package writes them. No network, no device: everything runs on the
package's own pendulum twin (MuJoCo, the `bench` extra) or on plain numbers. A promise that fails here is a bug in
the package, not in the test.

Run: env -u VIRTUAL_ENV uv run --isolated --frozen --directory /home/bam/robot_controllers --extra test pytest -q tests/test_api.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

import robot_controllers
from robot_controllers import Controller, controller
from robot_controllers.controllers.gravity_compensation import (
    GravityCompensationConfig,
    GravityCompensationController,
    GravityCompensationMemory,
    gravity_compensation_tick,
)
from robot_controllers.controllers.joint_hold import JointHoldConfig, JointHoldController, hold_command
from robot_controllers.controllers.layout import LayoutConfig, LayoutController
from robot_controllers.models import (
    PD,
    ZERO_FEEDFORWARD,
    BoardFeedback,
    FeedbackModel,
    InertiaScaledPD,
    Layout,
    ModelError,
    has_gains,
)

REPO = Path(__file__).resolve().parents[1]
JOINT = ("can11",)


def _state(q: float, qd: float = 0.0) -> JointState:
    return JointState(name=JOINT, position=[q], velocity=[qd])


def _weight(q, qd, qdd):
    """A feed-forward model a user would write: a 4 N.m pendulum's weight."""
    return 4.0 * np.sin(np.asarray(q, dtype=float))


# ── feed-forward and feedback as pure functions (robot_controllers.models) ──────────────────────────────────


def test_pd_is_kp_times_error_plus_kd_times_rate_and_says_its_gains():
    pd = PD((300.0, 200.0), (7.5, 4.0))
    tau = pd(np.array([1.0, 0.5]), np.array([0.0, 0.2]), np.array([0.9, 0.7]), np.array([0.1, 0.0]))
    np.testing.assert_allclose(tau, [300.0 * 0.1 + 7.5 * -0.1, 200.0 * -0.2 + 4.0 * 0.2])
    kp, kd = pd.gains(np.zeros(2))
    np.testing.assert_array_equal(kp, [300.0, 200.0])
    np.testing.assert_array_equal(kd, [7.5, 4.0])
    assert PD(50.0, 1.0) == PD(50.0, 1.0) and hash(PD(50.0, 1.0)) == hash(PD(50.0, 1.0))  # it goes in a ledger
    with pytest.raises(ValueError):
        PD(-1.0, 0.0)  # a board only takes gains >= 0


def test_inertia_scaled_pd_is_the_mass_matrix_times_a_bandwidth_and_damping_demand():
    mass = lambda q: np.array([[2.0, 0.5], [0.5, 1.0]])  # noqa: E731 - a pure function q -> (n, n)
    fb = InertiaScaledPD(bandwidth_hz=2.0, damping_ratio=1.0, mass_matrix=mass)
    wn = 2.0 * math.pi * 2.0
    error = np.array([0.1, -0.2])
    tau = fb(error, np.zeros(2), np.zeros(2), np.zeros(2))
    np.testing.assert_allclose(tau, mass(None) @ (wn**2 * error))
    kp, kd = fb.gains(np.zeros(2))  # the diagonal part a board can close
    np.testing.assert_allclose(kp, [2.0 * wn**2, 1.0 * wn**2])
    np.testing.assert_allclose(kd, [2.0 * 2.0 * wn, 1.0 * 2.0 * wn])


def test_a_feedforward_is_any_pure_function_of_q_qd_qdd_and_zero_feedforward_is_one():
    q = np.array([0.3, -0.1])
    np.testing.assert_array_equal(ZERO_FEEDFORWARD(q, q, q), [0.0, 0.0])
    assert ZERO_FEEDFORWARD(np.zeros((5, 2)), None, None).shape == (5, 2)
    assert repr(ZERO_FEEDFORWARD) == "ZERO_FEEDFORWARD"
    # any callable of that shape is a model: the bring-up controllers take a plain function
    command = hold_command(JOINT, [0.5], JointHoldConfig(feedforward=_weight))
    np.testing.assert_allclose(command.feedforward_effort, [4.0 * math.sin(0.5)])


def test_has_gains_says_whether_a_feedback_can_run_on_the_board():
    host_only = lambda q_ref, qd_ref, q, qd: 10.0 * (q_ref - q)  # noqa: E731
    assert has_gains(PD(10.0, 1.0)) and not has_gains(host_only) and not has_gains(None)
    assert isinstance(PD(10.0, 1.0), BoardFeedback) and isinstance(PD(10.0, 1.0), FeedbackModel)
    assert isinstance(host_only, FeedbackModel) and not isinstance(host_only, BoardFeedback)


def test_layout_names_where_each_model_runs_and_refuses_a_placement_the_models_cannot_take():
    layout = Layout("plan", "board")
    assert (layout.feedforward_at, layout.feedback_at, layout.lookahead_s, layout.interpolation) == (
        "plan",
        "board",
        0.0,
        "tangent",
    )
    assert layout.name == "plan+board" and Layout("host_reference", "host", lookahead_s=0.008).name.endswith("0.008s")
    assert Layout() == Layout("trajectory", "board")
    layout.check(_weight, PD(10.0, 1.0))  # fine
    with pytest.raises(ValueError):
        layout.check(None, None)  # a plan placement needs a feed-forward model
    with pytest.raises(ValueError):
        Layout("none", "host").check(None, None)  # host feedback needs a feedback model
    with pytest.raises(ValueError):
        Layout("none", "board").check(None, lambda q_ref, qd_ref, q, qd: q)  # no gains(): host only
    with pytest.raises(ValueError):
        Layout("nowhere", "board")


def test_model_error_makes_a_model_wrong_by_a_known_amount():
    assert ModelError().is_nominal and ModelError().label == "ff exact"
    error = ModelError(0.10, seed=3)
    factors = error.link_factors(6)
    assert set(np.round(factors, 9)) <= {0.9, 1.1} and factors.shape == (6,)
    np.testing.assert_array_equal(factors, ModelError(0.10, seed=3).link_factors(6))  # a scenario replays
    assert error.friction_factor == pytest.approx(1.1) and not error.is_nominal
    assert ModelError(0.10, friction_scale=0.2).friction_factor == pytest.approx(1.2)
    with pytest.raises(ValueError):
        ModelError(1.5)


def test_layout_controller_follows_a_trajectory_with_the_models_where_the_layout_puts_them():
    times = np.linspace(0.0, 1.0, 101)
    positions = (0.5 * (1.0 - np.cos(math.pi * times)))[:, None]
    trajectory = JointTrajectory(joint_names=JOINT, t=times, positions=positions).with_derivatives()
    stiff = PD(700.0, 17.2)

    def run(layout: Layout) -> list[ServoCommand]:
        follower = LayoutController(trajectory, LayoutConfig(feedforward=_weight, feedback=stiff, layout=layout))
        assert isinstance(follower, Controller)
        commands = []
        for index in range(60):
            command, defines = follower.tick(_state(float(positions[index, 0])), 0.0 if index == 0 else 0.01)
            assert not defines
            commands.append(command)
        return commands

    plan = run(Layout("plan", "board"))
    at_half_a_second = plan[50]
    assert at_half_a_second.position[0] == pytest.approx(positions[50, 0], abs=1e-9)
    assert at_half_a_second.feedforward_effort[0] == pytest.approx(4.0 * math.sin(positions[50, 0]), abs=1e-6)
    np.testing.assert_array_equal(at_half_a_second.stiffness, [700.0])  # the feedback's gains go to the board
    np.testing.assert_array_equal(at_half_a_second.damping, [17.2])
    # the same model evaluated on the host every tick gives the same torque
    host = run(Layout("host_reference", "board"))
    np.testing.assert_allclose(host[50].feedforward_effort, at_half_a_second.feedforward_effort, atol=1e-6)
    # with the feedback on the host the board's own gains are zero and the PD rides in the torque
    on_host = LayoutController(trajectory, LayoutConfig(feedforward=_weight, feedback=stiff, layout=Layout("plan", "host")))
    measured = _state(float(positions[0, 0]) - 0.01, 0.0)
    command, _ = on_host.tick(measured, 0.0)
    np.testing.assert_array_equal(command.stiffness, [0.0])
    pd_torque = stiff(positions[0], trajectory.velocities[0], measured.position, measured.velocity)
    assert pd_torque[0] == pytest.approx(700.0 * 0.01, abs=0.01)  # the spring on the 0.01 rad error
    assert command.feedforward_effort[0] == pytest.approx(_weight(positions[0], 0, 0)[0] + pd_torque[0], abs=1e-9)


# ── the registry and the controller contract (robot_controllers) ────────────────────────────────────────────


def test_controller_by_name_builds_the_bring_up_controllers_from_a_joint_state():
    hold_spec = controller("joint_hold_controller")
    comp_spec = controller("gravity_compensation_controller")
    assert hold_spec.box == comp_spec.box and hold_spec.box.name == "JointState → ServoCommand"
    assert hold_spec.box.slug == "jointstate-to-servocommand"
    hold = hold_spec.build(_state(0.4), feedforward=_weight)
    comp = comp_spec.build(_state(0.4), feedforward=_weight)
    assert isinstance(hold, JointHoldController) and isinstance(comp, GravityCompensationController)
    for built in (hold, comp):
        assert isinstance(built, Controller)  # tick(state, dt) -> (ServoCommand, defines), a status
        command, defines = built.tick(_state(0.4), 0.0)
        assert isinstance(command, ServoCommand) and command.name == JOINT and not defines
        assert built.status == "running"
    with pytest.raises(KeyError):
        controller("no_such_controller")


# ── the hold (robot_controllers.controllers.joint_hold) ─────────────────────────────────────────────────────


def test_hold_command_is_the_pose_zero_velocity_the_models_weight_and_the_configured_gains():
    config = JointHoldConfig(feedforward=_weight, stiffness_nm_rad=700.0, damping_nm_s_rad=17.2, max_effort_nm=12.6)
    pose = np.array([1.2])
    pose.setflags(write=False)
    command = hold_command(JOINT, pose, config)
    np.testing.assert_array_equal(command.position, [1.2])
    np.testing.assert_array_equal(command.velocity, [0.0])
    np.testing.assert_allclose(command.feedforward_effort, [4.0 * math.sin(1.2)])
    np.testing.assert_array_equal(command.stiffness, [700.0])
    np.testing.assert_array_equal(command.damping, [17.2])
    np.testing.assert_array_equal(command.max_effort, [12.6])
    bare = hold_command(JOINT, pose)  # no model, no gains: the board's own PD on the pose
    assert bare.feedforward_effort is None and bare.stiffness is None and bare.damping is None
    with pytest.raises(ValueError):
        hold_command(JOINT, [float("nan")])


def test_joint_hold_controller_sends_the_same_pd_plus_feedforward_command_every_tick_no_integrator():
    hold = JointHoldController(_state(1.0), JointHoldConfig(feedforward=_weight, stiffness_nm_rad=700.0))
    first, _ = hold.tick(_state(1.0 - math.radians(2.0)), 0.0)
    for _ in range(1000):  # 10 s held 2 degrees off: nothing winds up
        command, _ = hold.tick(_state(1.0 - math.radians(2.0)), 0.01)
    for name in ("position", "velocity", "feedforward_effort", "stiffness"):
        np.testing.assert_array_equal(getattr(command, name), getattr(first, name))
    np.testing.assert_array_equal(command.position, [1.0])
    assert hold.status == "running" and hold.joint_names == JOINT
    with pytest.raises(KeyError):
        hold.tick(JointState(name=("other",), position=[0.0], velocity=[0.0]), 0.01)


# ── gravity compensation (robot_controllers.controllers.gravity_compensation) ───────────────────────────────


def test_gravity_compensation_tick_is_a_pure_function_from_memory_and_state_to_memory_and_command():
    config = GravityCompensationConfig(feedforward=_weight)
    memory, command = gravity_compensation_tick(None, [1.0], [0.0], 0.0, JOINT, config)
    assert memory == GravityCompensationMemory(setpoint=(1.0,), dragging=(False,), still_s=(0.0,))
    np.testing.assert_array_equal(command.position, [1.0])  # the first tick latches the measured pose
    np.testing.assert_allclose(command.feedforward_effort, [4.0 * math.sin(1.0)])  # the weight where the joint IS
    np.testing.assert_array_equal(command.stiffness, [200.0])
    np.testing.assert_array_equal(command.damping, [0.3])
    moved_a, command_a = gravity_compensation_tick(memory, [1.1], [0.3], 0.01, JOINT, config)
    moved_b, command_b = gravity_compensation_tick(memory, [1.1], [0.3], 0.01, JOINT, config)
    assert moved_a == moved_b and memory.setpoint == (1.0,)  # same inputs, same answer; the memory is not written
    np.testing.assert_array_equal(command_a.position, command_b.position)
    assert moved_a.dragging == (True,) and moved_a.setpoint[0] == pytest.approx(1.1 - config.band_rad)


def test_gravity_compensation_controller_stays_where_it_is_left_and_reports_what_the_model_misses():
    comp = GravityCompensationController(_state(0.0), GravityCompensationConfig(feedforward=_weight))
    comp.tick(_state(1.0), 0.0)
    q = 1.0
    for _ in range(100):  # a hand moves the joint at 0.3 rad/s for a second: the setpoint comes along
        q += 0.3 * 0.01
        command, _ = comp.tick(_state(q, 0.3), 0.01)
    band = math.radians(0.3)
    assert q - command.position[0] == pytest.approx(band)  # the hand feels at most stiffness x band, about 1 N.m
    for _ in range(20):  # the hand lets go; 0.2 s of stillness ends the drag
        command, _ = comp.tick(_state(q, 0.0), 0.01)
    left_at = float(command.position[0])
    for _ in range(200):  # a wrong model makes it creep slowly: the setpoint does not follow, the spring holds
        q -= 0.02 * 0.01
        command, _ = comp.tick(_state(q, -0.02), 0.01)
    assert command.position[0] == left_at
    assert comp.diagnostics()["gravity_residual_nm.can11"] == pytest.approx(200.0 * (left_at - q))
    np.testing.assert_allclose(command.feedforward_effort, [4.0 * math.sin(q)])


# ── the pendulum twin and the hold rung (robot_controllers.bench, the `bench` extra) ────────────────────────


def test_pendulum_feedforward_is_the_identified_model_and_model_error_scales_it():
    from robot_controllers.bench.pendulum import FF_MODEL, pendulum_feedforward

    q, zero = np.array([1.0]), np.zeros(1)
    gravity = pendulum_feedforward("gravity")
    expected = FF_MODEL.gravity_nm * math.sin(1.0 - FF_MODEL.gravity_bottom_rad)
    np.testing.assert_allclose(gravity(q, zero, zero), [expected])
    np.testing.assert_allclose(pendulum_feedforward("rigid_body_coulomb")(q, zero, zero), [expected])  # at rest
    high = next(ModelError(0.10, seed=s) for s in range(16) if ModelError(0.10, seed=s).link_factors(1)[0] > 1.0)
    np.testing.assert_allclose(pendulum_feedforward("gravity", high)(q, zero, zero), [1.1 * expected])
    with pytest.raises(ValueError):
        pendulum_feedforward("made_up")


def test_pendulum_torque_cap_is_the_datasheets_and_the_hold_gains_are_a_plain_pd():
    from robot_controllers.bench.pendulum import (
        PENDULUM_TRUTH,
        pendulum_hold_feedback,
        pendulum_rated_torque_nm,
        pendulum_torque_cap_nm,
    )

    assert pendulum_torque_cap_nm() == pytest.approx(1.3 * 10.0 * 0.97)  # motor peak x ratio x efficiency
    assert pendulum_rated_torque_nm() == pytest.approx(0.64 * 10.0 * 0.97)
    assert PENDULUM_TRUTH.torque_cap_nm == pytest.approx(pendulum_torque_cap_nm(), abs=0.05)
    assert pendulum_hold_feedback() == PD(700.0, 17.2)


def test_run_pendulum_hold_holds_0_45_and_90_degrees_within_a_tenth_of_a_degree():
    from robot_controllers.bench.bringup import HOLD_ANGLES_DEG, run_pendulum_hold

    row = run_pendulum_hold()
    assert HOLD_ANGLES_DEG == (0.0, 45.0, 90.0)
    assert [hold["angle_deg"] for hold in row["holds"]] == [0.0, 45.0, 90.0]
    assert all(hold["hold_error_deg"] <= 0.1 for hold in row["holds"])
    assert row["variant"] == "nominal" and row["passed"] is True and row["mutant"] is False
    assert row["metrics"]["saturation_share"] == 0.0


def test_run_pendulum_hold_with_gravity_10_percent_wrong_stays_within_half_a_degree():
    from robot_controllers.bench.bringup import run_pendulum_hold

    seen = set()
    for seed in range(16):
        error = ModelError(0.10, seed=seed)
        factor = round(float(error.link_factors(1)[0]), 9)
        if factor in seen:
            continue
        seen.add(factor)
        row = run_pendulum_hold(model_error=error)
        assert row["gravity_factor"] == pytest.approx(factor) and row["passed"] is True
        assert all(hold["hold_error_deg"] <= 0.5 for hold in row["holds"])
    assert seen == {0.9, 1.1}  # both signs were run


def test_run_pendulum_hold_goes_red_with_the_feed_forward_zeroed():
    from robot_controllers.bench.bringup import run_pendulum_hold

    row = run_pendulum_hold(hold_feedforward=None)
    errors = {hold["angle_deg"]: hold["hold_error_deg"] for hold in row["holds"]}
    assert errors[45.0] > 0.1 and errors[90.0] > 0.1
    assert row["mutant"] is True and row["passed"] is False


def test_run_pendulum_guide_replays_the_source_boxs_cases_and_the_joint_stays_where_it_is_left():
    from robot_controllers.bench.bringup import BOX_RECORD, GUIDE_CASES, run_pendulum_guide

    assert [case.id for case in GUIDE_CASES] == list(BOX_RECORD) and len(GUIDE_CASES) == 6
    for case in (GUIDE_CASES[0], GUIDE_CASES[4]):  # an exact-model case and the unknown-payload case
        row = run_pendulum_guide(case)
        assert row["case"] == case.id and row["passed"] is True
        assert row["metrics"]["hold_drift_deg"] <= 0.5 and row["metrics"]["peak_speed_rad_s"] <= 0.5
        assert row["metrics"]["hold_drift_deg"] == pytest.approx(BOX_RECORD[case.id]["hold_drift_deg"], abs=0.002)
        assert row["metrics"]["hand_effort_nm"] == pytest.approx(BOX_RECORD[case.id]["hand_effort_nm"], rel=0.02)


# ── point-to-point on calibrated vs nominal parameters (v0.2, bench.a_to_b, bench.calibration_record) ──────────


def _a_to_b_calibrated():
    from robot_controllers.bench.calibration_record import calibrated_params, twin_calibration_record

    return calibrated_params(twin_calibration_record())


def test_nominal_params_are_the_parts_derived_description_and_twin_truth_values_the_hidden_plant():
    from robot_controllers.bench.a_to_b import nominal_params, twin_truth_values

    nominal, truth = nominal_params(), twin_truth_values()
    assert nominal["can11_hinge.gravity_moment"] * 9.81 == pytest.approx(4.66, rel=0.005)
    assert nominal["can11_hinge.coulomb_friction"] == 0.0 and nominal["can11_hinge.kt_scale"] == 1.0
    assert set(truth) < set(nominal)  # a calibration only overlays names the nominal has
    assert truth["can11_hinge.coulomb_friction"] == 1.12 and truth["can11_hinge.kt_scale"] == 1.04
    assert nominal_params() == nominal  # a new dict every call, never shared


def test_params_feedforward_is_the_physical_torque_of_one_parameter_set():
    from robot_controllers.bench.a_to_b import ParamsFeedforward, nominal_params

    ff = ParamsFeedforward.from_params(nominal_params())
    q = np.array([nominal_params()["can11_hinge.gravity_zero_angle"] + math.pi / 2])
    assert ff(q, np.zeros(1), np.zeros(1)) == pytest.approx([ff.gravity_nm])  # the weight at horizontal
    assert ff(np.zeros((3, 1)), np.zeros((3, 1)), np.zeros((3, 1))).shape == (3, 1)
    double = ParamsFeedforward.from_params({**nominal_params(), "can11_hinge.kt_scale": 2.0})
    # kt_scale is the driver edge's belief, never a model term: the physical torque does not move
    assert double(q, np.zeros(1), np.zeros(1)) == pytest.approx(ff(q, np.zeros(1), np.zeros(1)))


def test_move_limits_and_the_planned_moves_stay_inside_the_joints_limits_at_every_speed():
    from robot_controllers.bench.a_to_b import SPEED_FRACTIONS, a_to_b_move, move_jerk, move_limits, plan_tour
    from robot_controllers.bench.pendulum import BOTTOM_RAD, pendulum_max_speed_rad_s

    limits = move_limits(_a_to_b_calibrated())
    assert limits.velocity_rad_s == pytest.approx(pendulum_max_speed_rad_s()) == pytest.approx(3200 * 2 * math.pi / 600)
    assert limits.jerk_rad_s3 == pytest.approx(10.0 * limits.acceleration_rad_s2)
    for fraction in SPEED_FRACTIONS:
        scaled = limits.at(fraction)
        for move in plan_tour(limits, fraction):
            trajectory = a_to_b_move(BOTTOM_RAD + math.radians(move.start_deg), BOTTOM_RAD + math.radians(move.end_deg),
                                     move.duration_s)
            assert isinstance(trajectory, JointTrajectory)
            assert np.max(np.abs(trajectory.velocities)) <= scaled.velocity_rad_s * (1 + 1e-9)
            assert np.max(np.abs(trajectory.accelerations)) <= scaled.acceleration_rad_s2 * (1 + 1e-9)
            assert np.max(move_jerk(trajectory)) <= scaled.jerk_rad_s3 * (1 + 1e-9)


def test_calibrated_params_read_a_real_sim2real_record_back_and_refuse_a_stale_one():
    from robot_controllers.bench.a_to_b import nominal_params
    from robot_controllers.bench.calibration_record import calibrated_params, load_unit_record, twin_calibration_record

    unit_record = load_unit_record()
    record = twin_calibration_record()
    assert isinstance(record, unit_record.CalibrationRecord)
    calibrated = calibrated_params(record)
    assert calibrated == unit_record.apply(nominal_params(), record)
    stale = unit_record.CalibrationRecord(unit=record.unit, description_hash="sha256:" + "f" * 64,
                                          created_utc=record.created_utc, values=dict(record.values))
    with pytest.raises(ValueError):
        calibrated_params(stale)


def test_run_a_to_b_calibrated_is_accurate_at_every_speed_and_nominal_fails_at_the_top_speed():
    from robot_controllers.bench.a_to_b import (
        SETTLE_LIMIT_DEG,
        SPEED_FRACTIONS,
        TRACKING_P95_LIMIT_DEG,
        judge_row,
        move_limits,
        nominal_params,
        run_a_to_b,
    )

    calibrated = _a_to_b_calibrated()
    limits = move_limits(calibrated)
    assert (TRACKING_P95_LIMIT_DEG, SETTLE_LIMIT_DEG) == (0.075, 0.03)
    for fraction in SPEED_FRACTIONS:
        row = judge_row(run_a_to_b(fraction, feedforward_params=calibrated, limits=limits, variant="calibrated"))
        assert row["passed"] is True, (fraction, row["metrics"])
        assert row["metrics"]["settle_error_deg"] < 0.33  # the real board parked 0.33 deg short with nominal PD
        assert row["metrics"]["saturation_share"] == 0.0 and row["metrics"]["peak_torque_nm"] < 4.0
    top = judge_row(run_a_to_b(1.0, feedforward_params=nominal_params(), limits=limits, variant="nominal"))
    assert top["passed"] is False
    assert top["metrics"]["tracking_p95_deg"] > TRACKING_P95_LIMIT_DEG


def test_run_a_to_b_goes_red_with_the_feed_forward_zeroed():
    from robot_controllers.bench.a_to_b import judge_row, move_limits, run_a_to_b

    row = judge_row(run_a_to_b(1.0, feedforward_params=None, limits=move_limits(_a_to_b_calibrated()), variant="ff_zeroed"))
    assert row["mutant"] is True and row["passed"] is False


def test_write_a_to_b_ledger_writes_an_a_to_b_1_document_with_every_check_green(tmp_path):
    from robot_controllers.bench.a_to_b import SCHEMA, write_a_to_b_ledger
    from robot_controllers.bench.calibration_record import calibrated_params, twin_calibration_record

    record = twin_calibration_record()
    path = write_a_to_b_ledger(calibrated_params(record), record.to_dict(), tmp_path / "a_to_b" / "results.json")
    document = json.loads(path.read_text())
    assert document["schema"] == SCHEMA == "robot-controllers/a-to-b-1"
    assert len(document["a_to_b"]["rows"]) == 9  # calibrated, nominal, ff_zeroed x 25 / 50 / 100 %
    flags = {key: value for key, value in document["summary"].items() if isinstance(value, bool)}
    assert flags == {"calibrated_passed": True, "nominal_failed_at_top_speed": True, "mutant_caught": True}


def test_robot_controllers_a_to_b_command_rewrites_the_ledger_and_exits_zero(tmp_path):
    out = tmp_path / "results.json"
    command = [str(Path(sys.executable).parent / "robot-controllers"), "a-to-b", "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    assert "calibrated" in done.stdout and "caught" in done.stdout and f"wrote {out}" in done.stdout
    assert json.loads(out.read_text())["summary"]["calibrated_passed"] is True


# ── the ledger and the command ──────────────────────────────────────────────────────────────────────────────


def test_write_bringup_ledger_writes_a_bringup_1_document_with_every_check_green(tmp_path):
    from robot_controllers.bench.bringup import SCHEMA, write_bringup_ledger

    path = write_bringup_ledger(tmp_path / "ledger" / "results.json")
    document = json.loads(path.read_text())
    assert document["schema"] == SCHEMA == "robot-controllers/bringup-1"
    assert {"generated", "plant", "hold", "gravity_compensation", "summary"} <= set(document)
    assert {"commit", "dirty", "robot_msgs", "mujoco", "date"} <= set(document["generated"])
    assert [row["variant"] for row in document["hold"]["rows"]] == ["nominal", "gravity+10%", "gravity-10%", "ff_zeroed"]
    assert len(document["gravity_compensation"]["rows"]) == 7  # the six cases and the no-spring mutant
    flags = {key: value for key, value in document["summary"].items() if isinstance(value, bool)}
    assert flags == {
        "hold_passed": True,
        "hold_mutant_caught": True,
        "gravity_compensation_passed": True,
        "gravity_compensation_mutant_caught": True,
    }


def test_robot_controllers_bringup_command_rewrites_the_ledger_and_exits_zero(tmp_path):
    out = tmp_path / "results.json"
    command = [str(Path(sys.executable).parent / "robot-controllers"), "bringup", "--out", str(out)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    assert "hold  nominal" in done.stdout and "caught" in done.stdout and f"wrote {out}" in done.stdout
    assert json.loads(out.read_text())["summary"]["hold_passed"] is True


def test_the_committed_ledgers_carry_their_schema_and_their_provenance():
    bringup = json.loads((REPO / "results" / "bringup_pendulum" / "results.json").read_text())
    assert bringup["schema"] == "robot-controllers/bringup-1"
    assert bringup["generated"]["dirty"] is False  # written from committed code
    assert all(value for value in bringup["summary"].values() if isinstance(value, bool))
    assert bringup["summary"]["hold_error_deg_max"] <= 0.1 and bringup["summary"]["hold_drift_deg_max"] <= 0.5
    for slug in ("jointtrajectory-to-servocommand", "jointcommandsequence-to-servocommand"):
        ladder = json.loads((REPO / "results" / slug / "results.json").read_text())
        assert ladder["schema"] == "robot-controllers/results-1" and ladder["box"]["slug"] == slug
        assert {"generated", "rungs", "controllers", "results", "summary"} <= set(ladder)
        assert {"commit", "robot_msgs", "date"} <= set(ladder["generated"])
        for result in ladder["results"][:50]:
            assert {"controller", "rung", "seed", "metrics", "gates", "passed"} <= set(result)
    a_to_b = json.loads((REPO / "results" / "a_to_b_pendulum" / "results.json").read_text())
    assert a_to_b["schema"] == "robot-controllers/a-to-b-1"
    assert a_to_b["generated"]["dirty"] is False  # written from committed code
    assert all(value for value in a_to_b["summary"].values() if isinstance(value, bool))
    assert a_to_b["a_to_b"]["calibration_record"]["schema"] == "sim2real.unit-calibration/1"


# ── the package ─────────────────────────────────────────────────────────────────────────────────────────────


def test_the_version_is_the_pyprojects():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert robot_controllers.__version__ == project["version"] == "0.2.0"


def test_the_core_imports_numpy_and_robot_msgs_only():
    # a controller must run in a deployment that never installed MuJoCo, wandb or matplotlib
    script = (
        "import sys, robot_controllers, robot_controllers.models\n"
        "import robot_controllers.controllers.joint_hold, robot_controllers.controllers.gravity_compensation\n"
        "import robot_controllers.controllers.layout\n"
        "heavy = sorted(m for m in ('mujoco', 'wandb', 'matplotlib', 'PIL', 'weave') if m in sys.modules)\n"
        "print(heavy)\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_sim2real_is_test_only_the_a_to_b_modules_import_without_it():
    # sim2real is loaded only when a record is built or read (calibration_record.load_unit_record), never on import
    script = (
        "import sys, robot_controllers.bench.a_to_b, robot_controllers.bench.calibration_record\n"
        "print(sorted(m for m in ('sim2real', 'mujoco', 'matplotlib') if m in sys.modules))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
