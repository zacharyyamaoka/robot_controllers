"""The ruler for the pendulum point-to-point rung `B2.PendulumAToB` (CONTRACT amendment 16).

Written and committed before `bench/a_to_b.py` and `bench/calibration_record.py`, and read-only to them: the build
makes these pass, it does not edit them.

Zach, Milestone 2: "machines that can just move around smoothly, accurately, fast; not doing any particular task".
The gate: on the CAN 11 twin under the board's configured 4.0 N.m cap, a tour of A-to-B moves at 25 / 50 / 100 % of
the joint's limits, PD + feed-forward (no integrator), is accurate with the CALIBRATED model (a real sim2real
CalibrationRecord of the twin's truth, applied by sim2real's reader) and measurably worse with the NOMINAL
parts-derived description, failing the same bounds at the top speed; red with the feed-forward zeroed; never over the
cap; every move inside the generator's own velocity / acceleration / jerk limits.

The numbers the ruler checks against are typed here on purpose (the twin's truth, the datasheets, the cap): the ruler
does not read them from the code it is checking.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "results" / "a_to_b_pendulum" / "results.json"
PLOT_SCRIPT = REPO / "docs" / "plot_a_to_b_pendulum.py"

SPEEDS = (0.25, 0.5, 1.0)
TRACKING_P95_LIMIT_DEG = 0.075
SETTLE_LIMIT_DEG = 0.03
REAL_BOARD_PARKED_SHORT_DEG = 0.33  # Milestone 1, CAN 11, nominal PD without an integrator
CAP_NM = 4.0  # CAN 11's configured board cap (Milestone 1)
TOUR_LIMIT_DEG = 20.0
# the twin's hidden truth (bench/pendulum.py PENDULUM_TRUTH, can11-r18a): plant-side torques, board x 1.04
TRUE_GRAVITY_NM, TRUE_BOTTOM_RAD, TRUE_INERTIA, TRUE_COULOMB_NM, TRUE_VISCOUS, TRUE_SCALE = (
    4.42266, 0.257822, 0.12011, 1.12, 0.0873596, 1.04,
)
HOME_RAD = 0.263
G = 9.81
# the nominal description (bam_robot_descriptions PendulumCan11, bam_ws 9a1e6694c): the identified link
LINK_MASS_KG, LINK_COM_M = 3.7033253600034106, (0.04683677313081719, -0.1194485671420032)
COMPOSED_ARMATURE = 4.5e-3
MOTOR_MAX_RPM, RATIO = 3200.0, 10.0  # robotparts jmc-60asm200-5-1024c, stepperonline-ad60-g10-d14


def _ab():
    from robot_controllers.bench import a_to_b

    return a_to_b


def _record_module():
    from robot_controllers.bench import calibration_record

    return calibration_record


@functools.lru_cache(maxsize=1)
def _calibrated() -> dict:
    record_module = _record_module()
    return record_module.calibrated_params(record_module.twin_calibration_record())


@functools.lru_cache(maxsize=1)
def _rows() -> dict:
    return {(row["variant"], row["speed_fraction"]): row for row in _ab().a_to_b_rows(_calibrated())}


@functools.lru_cache(maxsize=None)
def _traced(variant: str, fraction: float) -> dict:
    ab = _ab()
    params = {"calibrated": _calibrated(), "nominal": ab.nominal_params()}[variant]
    return ab.run_a_to_b(
        fraction, feedforward_params=params, limits=ab.move_limits(_calibrated()), variant=variant, keep_trace=True
    )


# ── the calibration record: a real sim2real record, read the way a unit reads it ────────────────────────────────


def test_the_calibrated_model_is_a_sim2real_calibration_record_of_the_twins_truth():
    record_module = _record_module()
    unit_record = record_module.load_unit_record()
    record = record_module.twin_calibration_record()
    assert isinstance(record, unit_record.CalibrationRecord)
    assert record.to_dict()["schema"] == "sim2real.unit-calibration/1"
    link = LINK_MASS_KG * math.hypot(*LINK_COM_M) ** 2
    expected = {
        "can11_hinge.gravity_moment": TRUE_GRAVITY_NM / G,
        "can11_hinge.armature": TRUE_INERTIA - link,
        "can11_hinge.coulomb_friction": TRUE_COULOMB_NM,
        "can11_hinge.viscous_friction": TRUE_VISCOUS,
        "can11_hinge.kt_scale": TRUE_SCALE,
        "can11_hinge.gravity_zero_angle": TRUE_BOTTOM_RAD,
    }
    assert set(record.overlay()) == set(expected)
    for key, value in expected.items():
        assert record.overlay()[key] == pytest.approx(value, rel=1e-12), key
    # made against the nominal description, by sim2real's own hash
    assert record.description_hash == unit_record.params_hash(_ab().nominal_params())


def test_the_calibrated_params_are_what_sim2real_reads_back_and_applies():
    unit_record = _record_module().load_unit_record()
    record = _record_module().twin_calibration_record()
    nominal = _ab().nominal_params()
    calibrated = _calibrated()
    assert calibrated == unit_record.apply(nominal, record, description_hash=unit_record.params_hash(nominal))
    assert calibrated != nominal
    assert _ab().nominal_params() == nominal  # applying never wrote the nominal


def test_a_record_for_another_description_is_refused_not_silently_nominal():
    record_module = _record_module()
    unit_record = record_module.load_unit_record()
    good = record_module.twin_calibration_record()
    stale = unit_record.CalibrationRecord(
        unit=good.unit, description_hash="sha256:" + "0" * 64, created_utc=good.created_utc, values=dict(good.values)
    )
    with pytest.raises(ValueError):
        record_module.calibrated_params(stale)


def test_the_nominal_params_are_the_parts_derived_description():
    nominal = _ab().nominal_params()
    radius = math.hypot(*LINK_COM_M)
    assert nominal["can11_hinge.gravity_moment"] * G == pytest.approx(4.66, rel=0.005)  # the rig's 4.66 N.m sweep
    assert nominal["can11_hinge.link_inertia"] == pytest.approx(LINK_MASS_KG * radius**2, rel=1e-12)
    assert nominal["can11_hinge.armature"] == pytest.approx(COMPOSED_ARMATURE)
    assert nominal["can11_hinge.coulomb_friction"] == 0.0 and nominal["can11_hinge.viscous_friction"] == 0.0
    assert nominal["can11_hinge.kt_scale"] == 1.0
    assert nominal["can11_hinge.gravity_zero_angle"] == HOME_RAD


# ── the limits and the moves ────────────────────────────────────────────────────────────────────────────────────


def _ruler_limits() -> tuple[float, float, float]:
    """robot_joint_limits' rules on the twin's truth, recomputed here: velocity = motor max / ratio; acceleration =
    (cap x 0.75 - Coulomb - worst gravity on the tour) / inertia, board torque; jerk = acceleration x 10 Hz."""
    worst = max(abs(math.sin(math.radians(a) + HOME_RAD - TRUE_BOTTOM_RAD)) for a in (-TOUR_LIMIT_DEG, TOUR_LIMIT_DEG))
    budget = CAP_NM * 0.75 - TRUE_COULOMB_NM / TRUE_SCALE - TRUE_GRAVITY_NM * worst / TRUE_SCALE
    acceleration = budget / (TRUE_INERTIA / TRUE_SCALE)
    return MOTOR_MAX_RPM * 2 * math.pi / 60 / RATIO, acceleration, acceleration * 10.0


def test_the_limits_follow_the_joint_limit_rules_on_the_calibrated_model():
    limits = _ab().move_limits(_calibrated())
    velocity, acceleration, jerk = _ruler_limits()
    assert limits.velocity_rad_s == pytest.approx(velocity, rel=1e-9)
    assert limits.acceleration_rad_s2 == pytest.approx(acceleration, rel=1e-9)
    assert limits.jerk_rad_s3 == pytest.approx(jerk, rel=1e-9)


def test_the_tour_stays_inside_the_cap_and_never_reaches_horizontal():
    tour = _ab().TOUR_DEG
    assert max(abs(angle) for angle in tour) <= TOUR_LIMIT_DEG
    amplitudes = {abs(b - a) for a, b in zip(tour[:-1], tour[1:], strict=True)}
    assert len(amplitudes) >= 3  # several amplitudes
    assert max(amplitudes) >= 2 * TOUR_LIMIT_DEG - 1e-9  # one move swings the whole range, through the bottom
    # holding horizontal needs more than the cap: the twin's gravity alone, in board torque
    assert TRUE_GRAVITY_NM / TRUE_SCALE > CAP_NM


@pytest.mark.parametrize("fraction", SPEEDS)
def test_every_planned_move_is_inside_the_scaled_limits_and_the_true_joint_inside_the_cap(fraction):
    ab = _ab()
    limits = ab.move_limits(_calibrated())
    velocity, acceleration, jerk = _ruler_limits()
    moves = ab.plan_tour(limits, fraction)
    fastest = ab.plan_tour(limits, 1.0)
    for move, top in zip(moves, fastest, strict=True):
        assert move.duration_s == pytest.approx(top.duration_s / fraction, rel=1e-12)  # f = played 1/f as slow
        trajectory = ab.a_to_b_move(
            HOME_RAD + math.radians(move.start_deg), HOME_RAD + math.radians(move.end_deg), move.duration_s
        )
        q, qd, qdd = trajectory.positions[:, 0], trajectory.velocities[:, 0], trajectory.accelerations[:, 0]
        assert q[0] == pytest.approx(HOME_RAD + math.radians(move.start_deg), abs=1e-12)
        assert q[-1] == pytest.approx(HOME_RAD + math.radians(move.end_deg), abs=1e-12)
        assert qd[0] == pytest.approx(0.0, abs=1e-12) and qd[-1] == pytest.approx(0.0, abs=1e-12)
        assert np.max(np.abs(qd)) <= velocity * fraction * (1 + 1e-9)
        assert np.max(np.abs(qdd)) <= acceleration * fraction**2 * (1 + 1e-9)
        assert np.max(ab.move_jerk(trajectory)) <= jerk * fraction**3 * (1 + 1e-9)
        # the derivatives are the positions' own: a finite difference agrees
        np.testing.assert_allclose(np.gradient(q, trajectory.t), qd, atol=0.02 * np.max(np.abs(qd)))
        # the twin's truth needs at most the 75 % of the cap the limits plan for, moving either way
        need = (
            TRUE_GRAVITY_NM * np.sin(q - TRUE_BOTTOM_RAD) + TRUE_INERTIA * qdd + TRUE_VISCOUS * qd
            + TRUE_COULOMB_NM * np.sign(qd)
        ) / TRUE_SCALE
        assert np.max(np.abs(need)) <= 0.75 * CAP_NM + 1e-9


def test_planning_on_the_nominal_description_alone_would_ask_more_than_the_cap():
    # the finding the rung records: the nominal limits are faster, and the true joint could not follow them
    ab = _ab()
    assert ab.move_limits(ab.nominal_params()).acceleration_rad_s2 > 2 * ab.move_limits(_calibrated()).acceleration_rad_s2
    finding = ab._nominal_plan_finding()
    assert finding["true_torque_needed_nm"] > CAP_NM


# ── the rung ────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fraction", SPEEDS)
def test_calibrated_is_accurate_at_every_speed(fraction):
    row = _rows()[("calibrated", fraction)]
    metrics = row["metrics"]
    assert metrics["tracking_p95_deg"] <= TRACKING_P95_LIMIT_DEG, f"{fraction:.0%}: {metrics['tracking_p95_deg']:.4f}"
    assert metrics["settle_error_deg"] <= SETTLE_LIMIT_DEG, f"{fraction:.0%}: {metrics['settle_error_deg']:.4f}"
    assert metrics["settle_error_deg"] < REAL_BOARD_PARKED_SHORT_DEG
    for move in row["moves"]:
        assert move["settle_speed_deg_s"] <= 0.5  # read while the joint has stopped
    assert row["passed"] is True and row["mutant"] is False
    assert all(gate["passed"] for gate in row["gates"])
    gated = {gate["metric"]: gate["value"] for gate in row["gates"]}
    assert gated["tracking_p95_deg"] == TRACKING_P95_LIMIT_DEG and gated["settle_error_deg"] == SETTLE_LIMIT_DEG


def test_nominal_fails_the_same_bounds_at_the_top_speed():
    row = _rows()[("nominal", max(SPEEDS))]
    metrics = row["metrics"]
    assert metrics["tracking_p95_deg"] > TRACKING_P95_LIMIT_DEG or metrics["settle_error_deg"] > SETTLE_LIMIT_DEG
    assert row["passed"] is False
    failed = {gate["metric"] for gate in row["gates"] if not gate["passed"]}
    assert failed and failed <= {"tracking_p95_deg", "settle_error_deg"}  # it fails on accuracy, not on the cap


@pytest.mark.parametrize("fraction", SPEEDS)
def test_nominal_is_measurably_worse_than_calibrated_at_every_speed(fraction):
    nominal, calibrated = _rows()[("nominal", fraction)]["metrics"], _rows()[("calibrated", fraction)]["metrics"]
    assert nominal["tracking_p95_deg"] >= 1.5 * calibrated["tracking_p95_deg"]
    assert nominal["settle_error_deg"] >= 2.0 * calibrated["settle_error_deg"]


@pytest.mark.parametrize("fraction", SPEEDS)
def test_the_gate_goes_red_with_the_feed_forward_zeroed(fraction):
    row = _rows()[("ff_zeroed", fraction)]
    assert row["mutant"] is True and row["passed"] is False
    assert row["feedforward"] is None and row["metrics"]["feedforward_peak_nm"] == 0.0
    metrics = row["metrics"]
    assert metrics["tracking_p95_deg"] > TRACKING_P95_LIMIT_DEG or metrics["settle_error_deg"] > SETTLE_LIMIT_DEG


@pytest.mark.parametrize("variant", ["calibrated", "nominal", "ff_zeroed"])
def test_no_torque_command_exceeds_the_cap(variant):
    for fraction in SPEEDS:
        metrics = _rows()[(variant, fraction)]["metrics"]
        assert metrics["torque_cap_nm"] == CAP_NM
        assert metrics["saturation_share"] == 0.0  # the board never clipped a command
        assert metrics["peak_torque_nm"] < CAP_NM
        assert metrics["feedforward_peak_nm"] <= CAP_NM


@pytest.mark.parametrize("fraction", SPEEDS)
def test_the_commanded_motion_is_inside_the_generators_limits(fraction):
    velocity, acceleration, jerk = _ruler_limits()
    for variant in ("calibrated", "nominal"):
        metrics = _rows()[(variant, fraction)]["metrics"]
        assert metrics["commanded_velocity_rad_s"] <= velocity * fraction * (1 + 1e-9)
        assert metrics["commanded_acceleration_rad_s2"] <= acceleration * fraction**2 * (1 + 1e-9)
        assert metrics["commanded_jerk_rad_s3"] <= jerk * fraction**3 * (1 + 1e-9)
        assert metrics["acceleration_limit_rad_s2"] == pytest.approx(acceleration * fraction**2, rel=1e-9)


def test_the_smoothness_gates_can_fail():
    ab = _ab()
    row = _rows()[("calibrated", 1.0)]
    for name, limit in (
        ("commanded_acceleration_rad_s2", "acceleration_limit_rad_s2"),
        ("commanded_jerk_rad_s3", "jerk_limit_rad_s3"),
        ("commanded_velocity_rad_s", "velocity_limit_rad_s"),
    ):
        doctored = {**row, "metrics": {**row["metrics"], name: 1.05 * row["metrics"][limit]}}
        assert ab.judge_row(doctored)["passed"] is False, name
    over_cap = {**row, "metrics": {**row["metrics"], "saturation_share": 0.1}}
    assert ab.judge_row(over_cap)["passed"] is False


def test_the_run_is_pd_plus_feedforward_with_the_hold_gains_and_no_integrator():
    from robot_controllers.bench import pendulum as pd

    row = _rows()[("calibrated", 1.0)]
    assert row["feedforward"]["coulomb_nm"] == pytest.approx(TRUE_COULOMB_NM)
    document = json.loads(LEDGER.read_text())
    assert document["plant"]["feedback"] == {"kp_nm_rad": pd.HOLD_STIFFNESS_NM_RAD, "kd_nm_s_rad": pd.HOLD_DAMPING_NM_S_RAD}
    assert "ki" not in json.dumps(document["plant"])


def test_the_run_is_deterministic():
    ab = _ab()
    again = ab.run_a_to_b(1.0, feedforward_params=_calibrated(), limits=ab.move_limits(_calibrated()), variant="calibrated")
    assert again["metrics"] == _rows()[("calibrated", 1.0)]["metrics"]


# ── the ledger and the plots ────────────────────────────────────────────────────────────────────────────────────


def test_the_committed_ledger_is_this_rungs_result():
    document = json.loads(LEDGER.read_text())
    assert document["schema"] == "robot-controllers/a-to-b-1"
    assert document["plant"]["name"] == "pendulum" and document["plant"]["torque_cap_nm"] == CAP_NM
    rung = document["a_to_b"]
    assert rung["rung"] == "B2.PendulumAToB" and tuple(rung["speed_fractions"]) == SPEEDS
    assert rung["bounds"] == {"tracking_p95_deg": TRACKING_P95_LIMIT_DEG, "settle_error_deg": SETTLE_LIMIT_DEG}
    assert rung["calibration_record"]["schema"] == "sim2real.unit-calibration/1"
    recorded = {(row["variant"], row["speed_fraction"]): row for row in rung["rows"]}
    assert set(recorded) == set(_rows())
    for key, row in recorded.items():
        fresh = _rows()[key]
        assert row["passed"] is fresh["passed"] and row["mutant"] is fresh["mutant"], key
        for metric in ("tracking_p95_deg", "settle_error_deg"):
            assert row["metrics"][metric] == pytest.approx(fresh["metrics"][metric], abs=1e-4), (key, metric)
    summary = document["summary"]
    assert summary["calibrated_passed"] is True
    assert summary["nominal_failed_at_top_speed"] is True
    assert summary["mutant_caught"] is True


def test_the_plot_script_writes_one_png_per_speed(tmp_path):
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("plot_a_to_b_pendulum", PLOT_SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    paths = script.write_plots(tmp_path, traces={(v, f): _traced(v, f) for v in ("calibrated", "nominal") for f in SPEEDS})
    assert len(paths) == len(SPEEDS)
    for path in paths:
        assert path.suffix == ".png" and path.stat().st_size > 10_000
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
