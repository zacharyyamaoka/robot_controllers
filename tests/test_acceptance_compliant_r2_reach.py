"""Acceptance 9.11.2 (round 2): `reach_error_mm` and `belt_gap_mm` on hand-made samples, gates G1b and G2b with their
numbers, the round-2 gate sets per scene, and a deliberately too-soft controller failing G1b on the twin. Ruler round 2,
written 2026-12-02 before the round-2 build; read-only to the builder.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")


def reach_error_mm(*args, **kwargs):
    from robot_controllers.metrics.touch import reach_error_mm as function

    return function(*args, **kwargs)


def belt_gap_mm(*args, **kwargs):
    from robot_controllers.metrics.touch import belt_gap_mm as function

    return function(*args, **kwargs)


def gates(row, **kwargs):
    from robot_controllers.bench.touch import touch_gates

    return touch_gates(row, **kwargs)


def row(scene, *, controller="soft_z_05", speed=100.0, stiffness=20.0, pose="R1", reaction="watch_lift", **metrics):
    return {"controller": controller, "scene": scene, "speed_mm_s": speed,
            "stiffness_n_mm": None if scene == "free" else (100.0 if scene == "post" else stiffness), "pose": pose,
            "reaction": "none" if scene == "free" else reaction, "metrics": dict(metrics)}


# ── the pure functions ────────────────────────────────────────────────────────────────────────────────────────


def test_reach_error_is_the_mean_rest_height_over_the_last_100_ms_less_the_plan():
    t = np.arange(0.0, 2.0 + 1e-9, 0.001)
    z = np.where(t < 1.9, -0.50, -0.5600 + 0.0040)  # rests 4.0 mm above a plan of -0.560 over the last 100 ms
    z = z + np.where(t >= 1.95, 0.0002, -0.0002)  # half the window +0.2 mm, half -0.2 mm: the MEAN, not the last
    assert reach_error_mm(t, z, planned_z_m=-0.560, end_s=2.0) == pytest.approx(4.0, abs=0.02)
    below = np.full_like(t, -0.5625)
    assert reach_error_mm(t, below, planned_z_m=-0.560, end_s=2.0) == pytest.approx(-2.5, abs=1e-9)  # signed
    assert reach_error_mm(t, z, planned_z_m=-0.560, end_s=5.0) is None  # no sample in [4.9, 5.0]
    assert reach_error_mm(np.array([]), np.array([]), planned_z_m=-0.56, end_s=1.0) is None


def test_belt_gap_is_the_closest_the_tip_came_after_the_band_top():
    t = np.arange(0.0, 3.0 + 1e-9, 0.001)
    tip = -0.600 + 0.02 * np.cos(t)  # lowest near t = π
    assert belt_gap_mm(t, tip, surface_z_m=-0.6203, start_s=0.5, end_s=3.0) == pytest.approx(
        1000 * (tip[(t >= 0.5) & (t <= 3.0)].min() + 0.6203), abs=1e-9)
    touched = belt_gap_mm(t, tip, surface_z_m=-0.6195, start_s=0.5, end_s=3.0)
    assert touched < 0  # the tip went 0.5 mm into the belt
    # before start_s does not count: a dip at t < 0.5 is not the descent's
    dip = np.where(t < 0.4, -0.700, -0.600)
    assert belt_gap_mm(t, dip, surface_z_m=-0.610, start_s=0.5, end_s=3.0) == pytest.approx(10.0, abs=1e-9)
    assert belt_gap_mm(t, tip, surface_z_m=-0.62, start_s=3.5, end_s=4.0) is None


def test_the_reach_metrics_are_in_the_catalogue():
    from robot_controllers.metrics.names import BY_NAME

    for name in ("reach_error_mm", "belt_gap_mm"):
        info = BY_NAME[name]
        assert (info.unit, info.family, info.better) == ("mm", "contact", "lower"), name


# ── gates ─────────────────────────────────────────────────────────────────────────────────────────────────────

PASSING = {
    "free": {"tool_p95_mm": 1.0, "reach_error_mm": 3.6},
    "belt": {"first_hit_peak_n": 12.0, "gear_load_ratio_max": 0.3, "belt_gap_mm": -1.5},
    "item_early": {"press_peak_n": 10.0, "gear_load_ratio_max": 0.5, "cap_hold_max_s": 0.0},
    "post": {"gear_momentary_ratio_max": 0.4, "force_release_s": 0.05},
}
JTC_FREE = {"tool_p95_mm": 1.0, "reach_error_mm": 3.5}


def test_each_scene_has_its_round_2_gates():
    found = {}
    for scene, metrics in PASSING.items():
        kwargs = {"jtc_free_row": row("free", controller="jtc_deployed", **JTC_FREE)} if scene == "free" else {}
        results = gates(row(scene, **metrics), **kwargs)
        assert results and all(r.passed for r in results), (scene, [(r.gate.metric, r.measured) for r in results])
        found[scene] = {(r.gate.metric, r.gate.op, round(float(r.gate.value), 9)) for r in results}
        for r in results:
            assert r.gate.why.split(":")[0] in {"G1", "G1b", "G2", "G2b", "G3", "G4"}, r.gate.why
    assert found["free"] == {("tool_p95_mm", "<=", 1.1), ("reach_error_mm", "<=", 5.5)}
    assert found["belt"] == {("first_hit_peak_n", "<=", 30.0), ("gear_load_ratio_max", "<=", 0.6),
                             ("belt_gap_mm", "<=", 0.0)}
    assert found["item_early"] == {("press_peak_n", "<=", 30.0), ("gear_load_ratio_max", "<=", 1.0),
                                   ("cap_hold_max_s", "<=", 0.1)}
    assert found["post"] == {("gear_momentary_ratio_max", "<=", 1.0), ("force_release_s", "<=", 0.2)}
    assert gates(row("post", reaction="none", **PASSING["post"])) == ()  # reported, not gated
    # G2 and G2b judge a belt row under either reaction
    assert len(gates(row("belt", reaction="none", **PASSING["belt"]))) == 3


def labelled(results, label):
    return [r for r in results if r.gate.why.split(":")[0] == label]


def test_g1b_is_the_jtcs_rest_height_plus_2_mm():
    jtc = row("free", controller="jtc_deployed", **JTC_FREE)
    (inside,) = labelled(gates(row("free", tool_p95_mm=1.0, reach_error_mm=5.5), jtc_free_row=jtc), "G1b")
    assert inside.passed  # inclusive at the boundary
    (too_soft,) = labelled(gates(row("free", tool_p95_mm=1.0, reach_error_mm=9.7), jtc_free_row=jtc), "G1b")
    assert not too_soft.passed and too_soft.measured == pytest.approx(9.7)
    (no_jtc,) = labelled(gates(row("free", tool_p95_mm=1.0, reach_error_mm=3.0)), "G1b")
    assert not no_jtc.passed and "not measured" in no_jtc.note
    blind = row("free", controller="jtc_deployed", tool_p95_mm=1.0, reach_error_mm=None)
    (no_value,) = labelled(gates(row("free", tool_p95_mm=1.0, reach_error_mm=3.0), jtc_free_row=blind), "G1b")
    assert not no_value.passed
    (missing,) = labelled(gates(row("free", tool_p95_mm=1.0, reach_error_mm=None), jtc_free_row=jtc), "G1b")
    assert not missing.passed and missing.note == "not measured"


def test_g2b_fails_a_belt_row_that_never_reached_the_belt_with_its_gap():
    (reached,) = labelled(gates(row("belt", **PASSING["belt"])), "G2b")
    assert reached.passed
    short = {**PASSING["belt"], "first_hit_peak_n": None, "belt_gap_mm": 1.4}
    results = gates(row("belt", **short))
    (gap,) = labelled(results, "G2b")
    assert not gap.passed and gap.measured == pytest.approx(1.4) and gap.note != "not measured"
    assert not all(r.passed for r in results)
    (exactly,) = labelled(gates(row("belt", **{**PASSING["belt"], "belt_gap_mm": 0.0})), "G2b")
    assert exactly.passed


# ── on the twin: a controller too soft to reach the grasp height fails G1b ───────────────────────────────────


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_deliberately_too_soft_controller_fails_g1b_and_the_jtc_passes():
    pytest.importorskip("mujoco")
    from robot_msgs.trajectory import CompliantJointTrajectory

    from robot_controllers.bench import touch
    from robot_controllers.bench.fivebar import FIVEBAR_JOINTS, fivebar_board_config

    jtc_episode = touch.TouchEpisode("jtc_deployed", "free", 100.0, None, "R1", "none", lookahead="calibrated")
    nominal = touch.touch_trajectory(jtc_episode)
    jtc_row = touch.touch_row(jtc_episode, touch.run_touch_episode(jtc_episode))
    jtc_reach = jtc_row["metrics"]["reach_error_mm"]
    assert jtc_reach is not None and math.isfinite(jtc_reach)
    # the mutation: z joints at 15 % stiffness after the band (the round-1 ramp), every other joint at its default
    board = fivebar_board_config()
    band = 0.2 + 2 * 0.025 / 0.1
    times = np.asarray(nominal.t, dtype=float)
    f = 1.0 - 0.85 * np.clip((times - (band - 0.06)) / 0.06, 0.0, 1.0)
    stiffness = np.full((len(times), 6), np.nan)
    damping = np.full((len(times), 6), np.nan)
    for j, joint in enumerate(FIVEBAR_JOINTS):
        if joint in touch.z_joints("R1"):
            stiffness[:, j] = board.kp_nm_rad[j] * f
            damping[:, j] = board.kd_nm_s_rad[j] * np.sqrt(f)
    soft = CompliantJointTrajectory(trajectory=nominal, stiffness=stiffness, damping=damping)
    soft_episode = touch.TouchEpisode("soft_z_05", "free", 100.0, None, "R1", "none", lookahead="calibrated")
    soft_row = touch.touch_row(soft_episode, touch.run_touch_episode(soft_episode, soft))
    (g1b,) = labelled(touch.touch_gates(soft_row, jtc_free_row=jtc_row), "G1b")
    assert not g1b.passed, f"15 % stiffness rests {soft_row['metrics']['reach_error_mm']} mm high, the JTC {jtc_reach}"
    assert soft_row["metrics"]["reach_error_mm"] > jtc_reach + 2.0
    (own,) = labelled(touch.touch_gates(jtc_row, jtc_free_row=jtc_row), "G1b")
    assert own.passed
