"""Joint accuracy on the pilot arm's J1 (pan) and W1 (first wrist): the diagnosis recovers a HIDDEN truth in the twin, the
twin reproduces the real failure from the real logs, and the fix removes it in the twin (docs/joint-accuracy-recipe.md).

Real data (tests/fixtures/joint_accuracy_1209/, built 2026-12-09 from /archive/datasets/bam_rig/minipc runs):
* J1: the park error at every wide pan's hover (|travel| >= 10 deg) - 80 parks in the 12-08 16-20Z bug window, 1093 after.
* W1: the 31 log rows before each of the 3 PlantTrips of run 20261208T163016Z (2 A cap, dynamic FF on).

    env -u VIRTUAL_ENV uv run --frozen --extra test pytest -q tests/test_joint_accuracy_sim_truth.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robot_controllers.joint_accuracy import (
    BoardLoop,
    JointTruth,
    fit_coulomb_from_parks,
    fit_grid,
    park_sequence,
    park_signature,
    per_rev_to_per_rad,
    replay_commands,
    simulate_move,
)

FIXTURES = Path(__file__).parent / "fixtures" / "joint_accuracy_1209"
LINE = math.radians(0.25)  # the done line: J1 within 0.25 deg of target at the hover (~2.0 mm at 0.45 m)

# J1 (CAN 11 on the pilot arm, rotor_to_output 0.1): the board's kp 200 N.m/rev, kd 4, times the per-command scales
J1_INERTIA = 0.13  # kg.m^2, bam_rack_twin j1_gains (the twin's)
J1_GRAVITY_A = 5.32  # N.m, j1_gains.J1_GRAVITY_A_NM
J1_HANG = math.radians(21.31)  # the law's hang point in J1's JOINT frame (bam_ws cdb093fbf: J1_GRAVITY_HANG_JOINT_RAD)
ROTOR_TURN = math.tau / 10.0  # one rotor turn at the output: the latch the 12-08 re-home moved J1's zero by
J1_CAP = 7.0  # N.m, the session's J1 torque cap
PARK = math.radians(-2.0)


def j1_board(kp_scale: float, kd_scale: float) -> BoardLoop:
    return BoardLoop(per_rev_to_per_rad(200.0 * kp_scale), per_rev_to_per_rad(4.0 * kd_scale), cap_nm=J1_CAP)


def j1_gravity(q: float) -> float:
    return J1_GRAVITY_A * math.sin(q - J1_HANG)


def j1_feedforward(turns: int):
    """The gravity FF as the session computed it: right at 0 turns, read ``turns`` rotor turns off (the 12-08 bug)."""

    return lambda q: j1_gravity(q + turns * ROTOR_TURN)


def wide_pans(seed: int, legs: int = 12) -> list[float]:
    """READY park -> a wide pan (15-40 deg one way, 5-18 the other, as the pick loop flies) -> back to the park."""

    rng = np.random.default_rng(seed)
    targets = []
    for i in range(legs):
        targets += [math.radians(rng.uniform(-40.0, -15.0) if i % 2 else rng.uniform(5.0, 18.0)), PARK]
    return targets


def j1_parks(truth: JointTruth, board: BoardLoop, turns: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    errors, signs = park_sequence(truth, board, wide_pans(seed), move_s=1.2, settle_s=0.15, feedforward=j1_feedforward(turns), start=PARK)
    hover = np.arange(len(errors)) % 2 == 0  # the real gate reads the hover end, not the return to the park
    return errors[hover], signs[hover]


def real_j1(window: str) -> tuple[np.ndarray, np.ndarray, dict]:
    data = json.loads((FIXTURES / "j1_wide_pan_parks.json").read_text())[window]
    return np.radians(data["errors_deg"]), np.array(data["travel_signs"], dtype=float), data


# ---------------------------------------------------------------------------------------------------- J1


def test_j1_real_parks_are_a_bias_not_friction_and_the_frame_fix_meets_the_line():
    """The measurement alone: on 12-08 16-20Z every wide pan parked the SAME way (+) whichever side it came from - a
    bias - and 92 % were over 0.25 deg; after the FF frame fix the two directions split around zero (a friction band)
    and 0.5 % are over the line."""

    errors, signs, data = real_j1("bug_1208")
    kp = per_rev_to_per_rad(200.0 * data["kp_scale"])
    bug = park_signature(errors, signs, kp_nm_rad=kp)
    assert bug.kind == "bias", bug.why
    assert math.degrees(bug.bias_rad) == pytest.approx(0.37, abs=0.03)
    assert abs(bug.band_rad) < 0.2 * abs(bug.bias_rad)
    assert np.mean(np.abs(errors) > LINE) > 0.9

    errors, signs, data = real_j1("fixed")
    fixed = park_signature(errors, signs, kp_nm_rad=per_rev_to_per_rad(200.0 * data["kp_scale"]))
    assert fixed.kind == "on_target", fixed.why
    assert fixed.band_rad > 0  # short along the travel: friction is what is left
    assert np.mean(np.abs(errors) > LINE) <= 0.01


def test_j1_sim_truth_recovers_a_hidden_coulomb_and_a_hidden_frame_error():
    """Hidden: J1's Coulomb friction and how many rotor turns the FF frame is off. The diagnosis sees only park errors
    (encoder-quantised) and must name both."""

    board = j1_board(10.86, 8.93)
    rng = np.random.default_rng(1209)
    count = 2 ** 14 * 10  # encoder counts per output rev (14 bit at the rotor, 10:1)
    for hidden_coulomb, hidden_turns in ((float(rng.uniform(0.25, 0.8)), 1), (float(rng.uniform(0.25, 0.8)), 0)):
        truth = JointTruth(J1_INERTIA, coulomb_nm=hidden_coulomb, gravity=j1_gravity)
        errors, signs = j1_parks(truth, board, hidden_turns, seed=7)
        errors = np.round(errors / (math.tau / count)) * (math.tau / count)
        seen = park_signature(errors, signs, kp_nm_rad=board.kp_nm_rad)

        # the frame: the bias torque the FF error at the hovers would make, for each whole number of turns
        def bias_for(turns: int) -> float:
            return float(np.median([j1_feedforward(turns)(q) - j1_gravity(q) for q in wide_pans(7)[0::2]]))

        turns = min((-1, 0, 1), key=lambda k: abs(bias_for(k) - seen.bias_nm))
        assert turns == hidden_turns, (seen.why, [bias_for(k) for k in (-1, 0, 1)])

        # the friction: the Coulomb whose twin band (other pans, the frame error just found) matches the seen band -
        # a bias squeezes the band on one side, so the twin must carry the same bias to read the band right
        def twin_band(coulomb: float) -> float:
            e, s = j1_parks(JointTruth(J1_INERTIA, coulomb_nm=coulomb, gravity=j1_gravity), board, turns, seed=11)
            return park_signature(e, s, kp_nm_rad=board.kp_nm_rad).band_rad

        fitted = fit_coulomb_from_parks(seen.band_rad, twin_band, iterations=10)
        assert fitted == pytest.approx(hidden_coulomb, rel=0.25), (hidden_coulomb, fitted, seen.why)


def test_j1_twin_reproduces_the_real_park_offset_and_the_fix_removes_it():
    """The twin with the friction fitted from the real (fixed) parks and the bug's gains (x14 / x16.8) parks the way
    the real arm did on 12-08 16-20Z; reading the FF in the joint frame (the fix) brings it under the line."""

    errors, signs, data = real_j1("fixed")
    real_fixed = park_signature(errors, signs, kp_nm_rad=per_rev_to_per_rad(200.0 * data["kp_scale"]))
    board_now = j1_board(10.86, 8.93)

    def twin_band(coulomb: float) -> float:
        e, s = j1_parks(JointTruth(J1_INERTIA, coulomb_nm=coulomb, gravity=j1_gravity), board_now, 0, seed=11)
        return park_signature(e, s, kp_nm_rad=board_now.kp_nm_rad).band_rad

    coulomb = fit_coulomb_from_parks(real_fixed.band_rad, twin_band, iterations=10)
    assert 0.2 < coulomb < 1.2  # j1_gains' own estimate is 0.3-0.7 N.m

    truth = JointTruth(J1_INERTIA, coulomb_nm=coulomb, gravity=j1_gravity)
    real_errors, real_signs, _ = real_j1("bug_1208")
    real_bug = park_signature(real_errors, real_signs, kp_nm_rad=per_rev_to_per_rad(200.0 * 14.0))
    board_then = j1_board(14.0, 16.8)
    before_e, before_s = j1_parks(truth, board_then, 1, seed=3)
    before = park_signature(before_e, before_s, kp_nm_rad=board_then.kp_nm_rad)
    assert before.kind == "bias"
    assert math.degrees(before.bias_rad) == pytest.approx(math.degrees(real_bug.bias_rad), abs=0.1), (before.why, real_bug.why)
    assert np.mean(np.abs(before_e) > LINE) >= 0.9

    for board in (board_then, board_now):
        after_e, after_s = j1_parks(truth, board, 0, seed=3)
        assert np.sum(np.abs(after_e) > LINE) <= len(after_e) // 10, np.degrees(after_e)
        assert park_signature(after_e, after_s, kp_nm_rad=board.kp_nm_rad).kind == "on_target"


def test_the_pendulum_mechanism_an_integrator_pinned_at_its_limit_leaves_the_rest_of_the_bias():
    """CAN 11 pendulum, 2026-11-30: the integrator sat at ilimit and the stop missed by (bias - ilimit) / kp; raising
    ilimit over the bias (0.5 -> 1.0) removed it. Same twin, same signature: a one-sided park with the integral pinned."""

    bias = 0.8  # N.m nobody commands
    kp = per_rev_to_per_rad(400.0)
    truth = JointTruth(0.12, coulomb_nm=0.3, disturbance_nm=-bias)
    low = simulate_move(truth, BoardLoop(kp, per_rev_to_per_rad(8.0), per_rev_to_per_rad(16000.0), 0.5), 0.0, 0.5, move_s=0.8, settle_s=1.0)
    assert low.integral_pinned
    assert low.park_error_rad == pytest.approx(-(bias - 0.5) / kp, abs=0.3 / kp)
    high = simulate_move(truth, BoardLoop(kp, per_rev_to_per_rad(8.0), per_rev_to_per_rad(16000.0), 1.0), 0.0, 0.5, move_s=0.8, settle_s=1.0)
    assert not high.integral_pinned
    assert abs(high.park_error_rad) < 0.25 * abs(low.park_error_rad)


# ---------------------------------------------------------------------------------------------------- W1

W1_DATA = json.loads((FIXTURES / "w1_trips_1208.json").read_text())
W1_BOARD = BoardLoop(per_rev_to_per_rad(75.0 * 2.0), per_rev_to_per_rad(0.75 * 4.5067), cap_nm=W1_DATA["board"]["cap_nm_at_2A"])
W1_GRID = {"inertia": (0.0005, 0.001, 0.002), "coulomb": (0.0, 0.05, 0.1), "static": (None, 0.3, 0.6, 0.84), "load": (0.32, 0.35, 0.38)}


def w1_truth(inertia: float, coulomb: float, static: float | None, load: float) -> JointTruth:
    return JointTruth(inertia, coulomb_nm=coulomb, static_nm=static, disturbance_nm=-load)


def w1_replay(truth: JointTruth, window: dict, *, feedforward: str = "logged") -> np.ndarray:
    ff = np.asarray(window["ff_nm"]) if feedforward == "logged" else np.full(len(window["ff_nm"]), window["ff_nm"][0])
    return replay_commands(truth, W1_BOARD, np.asarray(window["t_s"]), np.asarray(window["sent_pos_rad"]),
                           np.asarray(window["sent_vel_rad_s"]), ff, q_start=window["measured_rad"][0])


def w1_fit(measured: list[np.ndarray]) -> tuple[dict, float]:
    def cost(inertia, coulomb, static, load):
        if static is not None and static <= coulomb:
            return math.inf
        truth = w1_truth(inertia, coulomb, static, load)
        return math.sqrt(np.mean(np.concatenate([(w1_replay(truth, w) - m) ** 2 for w, m in zip(W1_DATA["windows"], measured)])))

    return fit_grid(cost, W1_GRID)


def test_w1_sim_truth_recovers_a_hidden_breakaway_from_the_real_commands():
    """Hidden W1 truth (a stiction joint) driven by the real logged commands; the fit sees only the positions."""

    hidden = {"inertia": 0.001, "coulomb": 0.05, "static": 0.6, "load": 0.35}
    measured = [w1_replay(w1_truth(**hidden), w) for w in W1_DATA["windows"]]
    point, _ = w1_fit(measured)
    assert point == hidden


def test_w1_real_trips_are_the_feedforward_lurch_not_stiction():
    """The 12-08 trips, fitted: the best W1 has little or no breakaway; the STATUS's 0.84 N.m stiction fits several
    times worse. Replayed with the logged (dynamic) FF the twin lags then overshoots like the real wrist - PARTLY: its
    peak error is 0.6-1.0 of the real 0.69-0.99 deg (50 Hz rows), and its one-tick step about half the real 0.86-1.1 deg, so the twin does not
    trip the 0.7 deg step line by itself. With the FF held at its pre-move value (BAM_PICK_W1_FF_DYNAMIC=off, the
    box's change) the twin stays under 0.3 deg, a third of the lurch."""

    measured = [np.asarray(w["measured_rad"]) for w in W1_DATA["windows"]]
    point, best = w1_fit(measured)
    assert point["static"] is None or point["static"] <= 0.3, point

    def best_with(static):
        grid = dict(W1_GRID, static=(static,))
        return fit_grid(lambda **p: math.inf if p["static"] is not None and p["static"] <= p["coulomb"] else
                        math.sqrt(np.mean(np.concatenate([(w1_replay(w1_truth(**p), w) - m) ** 2
                                                          for w, m in zip(W1_DATA["windows"], measured)]))), grid)[1]

    assert best_with(0.84) > 4.0 * best

    truth = w1_truth(**point)
    for window in W1_DATA["windows"]:
        sent = np.asarray(window["sent_pos_rad"])
        lurch = np.degrees(np.abs(sent - w1_replay(truth, window)).max())
        held = np.degrees(np.abs(sent - w1_replay(truth, window, feedforward="held")).max())
        real = np.degrees(np.abs(sent - np.asarray(window["measured_rad"])).max())
        assert lurch >= 0.6 * real, (lurch, real)
        assert held < 0.3 and lurch > 2.0 * held, (lurch, held)
