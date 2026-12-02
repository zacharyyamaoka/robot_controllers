"""Acceptance 9.5 and 9.7: the touch metrics on hand-made logs (each number known in advance), "not measured" never
0, every gate failing on a missing input, and the safe-touch-speed rule. Pure: no MuJoCo. Ruler, written 2026-12-02
before the build; read-only to the builder."""

from __future__ import annotations

import numpy as np
import pytest

from robot_controllers.bench.types import EpisodeLog

from test_acceptance_compliant_common import round_1_only

DT = 0.00025  # 4 kHz plant samples
JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")
NEW_METRICS = {
    "first_hit_peak_n": ("N", "contact", "lower"),
    "press_peak_n": ("N", "contact", "lower"),
    "touch_speed_mm_s": ("mm/s", "contact", "none"),
    "overtravel_mm": ("mm", "contact", "lower"),
    "gear_load_ratio_max": ("", "gear", "lower"),
    "gear_momentary_ratio_max": ("", "gear", "lower"),
    "cap_hold_max_s": ("s", "health", "lower"),
    "force_release_s": ("s", "contact", "lower"),
}


def ratings():
    from robot_controllers.metrics.gear import GearRating

    big = GearRating(rated_nm=18.0, momentary_nm=80.0, part="stepperonline-ad60-g10-d14", source="test")
    wrist = GearRating(rated_nm=1.05, momentary_nm=3.82, part="aifitlab-8541438771336", source="test")
    return {"j1": big, "j2": big, "c1": big, "w1": wrist, "w2": wrist, "w3": wrist}


def touch_metrics(log, **kwargs):
    from robot_controllers.metrics.touch import touch_metrics as function

    return function(log, ratings=ratings(), **kwargs)


def make_log(
    duration_s: float = 1.0,
    *,
    touch_s: float | None = 0.2,
    force=None,
    tool_velocity=(0.0, 0.0, -0.1),
    ref_extra_m: float = 0.012,
    gear=None,
    at_cap=None,
    with_ref: bool = True,
) -> EpisodeLog:
    """A 6-joint log. The tool moves at `tool_velocity` until the touch, then stops; the reference keeps going
    `ref_extra_m` further along the same direction over the next 50 ms, then holds. `force(t) -> (N, 3)`."""
    t = np.arange(int(round(duration_s / DT))) * DT
    n = len(t)
    velocity = np.asarray(tool_velocity, dtype=float)
    touch = n if touch_s is None else int(round(touch_s / DT))
    tool = np.zeros((n, 3))
    tool[:touch] = np.outer(t[:touch], velocity)
    if touch < n:
        tool[touch:] = tool[touch - 1] + velocity * DT  # the touch sample: one more step, then stopped
    in_contact = np.zeros(n, dtype=bool)
    in_contact[touch:] = True
    contact = np.zeros((n, 3)) if force is None else np.asarray(force(t), dtype=float)
    if touch_s is None:
        contact[:] = 0.0
    period = 0.02
    sent = np.arange(0.0, duration_s, period)
    k = len(sent)
    direction = velocity / np.linalg.norm(velocity)
    ref = np.outer(sent, velocity)
    if touch_s is not None:
        after = sent >= touch_s
        progress = np.clip((sent - touch_s) / 0.05, 0.0, 1.0)
        touch_point = tool[min(touch, n - 1)]
        ref[after] = touch_point + np.outer(progress[after] * ref_extra_m, direction)
    zeros_kj = np.zeros((k, 6))
    return EpisodeLog(
        controller="test", rung="test", seed=0, joint_names=JOINTS, nominal_period_s=period,
        tick_t=sent, sent_t=sent, state_stamp=sent, state_seq=np.arange(k), compute_s=np.zeros(k),
        cmd_position=zeros_kj, cmd_velocity=zeros_kj, cmd_feedforward=zeros_kj, cmd_stiffness=zeros_kj * np.nan,
        cmd_damping=zeros_kj * np.nan, cmd_max_effort=zeros_kj * np.nan,
        ref_position=zeros_kj if with_ref else None, ref_velocity=zeros_kj if with_ref else None,
        ref_tool_pos=ref if with_ref else None, status=np.array(["running"] * k), input_index=np.zeros(k, dtype=int),
        t=t, q=np.zeros((n, 6)), qd=np.zeros((n, 6)), tau=np.zeros((n, 6)),
        at_cap=np.zeros((n, 6), dtype=bool) if at_cap is None else at_cap,
        board_mode=np.zeros((n, 6), dtype=int), tool_pos=tool, contact_force=contact, in_contact=in_contact,
        external_force=np.zeros((n, 3)), gear_torque=gear,
    )


def impact(direction=(0.0, 0.0, 1.0), touch_s=0.2, first=40.0, press=20.0, late_spike=50.0):
    """|F|: a 40 N first hit at touch + 10 ms, a 20 N press from touch + 30 ms, a 50 N spike at touch + 0.55 s (outside
    the press window), along `direction` (the force on the arm, out of the obstacle)."""
    unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)

    def force(t):
        local = t - touch_s
        magnitude = np.where(local < 0, 0.0, np.where(local <= 0.010, first * local / 0.010,
                             np.where(local <= 0.030, first - (first - press) * (local - 0.010) / 0.020, press)))
        magnitude = np.where(np.abs(local - 0.55) < 0.0005, late_spike, magnitude)
        return np.outer(magnitude, unit)

    return force


# ── the catalogue ─────────────────────────────────────────────────────────────────────────────────────────────


def test_the_new_names_are_in_the_catalogue_with_unit_family_and_direction():
    from robot_controllers.metrics.names import BY_NAME, FAMILIES, PER_JOINT_METRICS

    for name, (unit, family, better) in NEW_METRICS.items():
        info = BY_NAME[name]
        assert (info.unit, info.family, info.better) == (unit, family, better), name
    assert "gear" in FAMILIES
    per_joint = {m.name: m for m in PER_JOINT_METRICS}
    assert per_joint["gear_peak_nm"].unit == "N·m" and per_joint["gear_peak_nm"].family == "gear"
    assert per_joint["gear_load_ratio"].family == "gear" and per_joint["gear_load_ratio"].better == "lower"


# ── each definition, on a log whose answer is known ───────────────────────────────────────────────────────────


def test_first_hit_press_touch_speed_and_overtravel_on_a_belt_touch():
    metrics = touch_metrics(make_log(force=impact()))
    assert metrics["first_hit_peak_n"] == pytest.approx(40.0, abs=1e-9)
    assert metrics["press_peak_n"] == pytest.approx(20.0, abs=1e-9)  # the 50 N spike at +0.55 s is outside
    assert metrics["touch_speed_mm_s"] == pytest.approx(100.0, rel=1e-9)
    assert metrics["overtravel_mm"] == pytest.approx(12.0, abs=1e-6)


def test_a_sideways_strike_reads_the_force_magnitude_not_z():
    log = make_log(force=impact(direction=(-1.0, 0.0, 0.0)), tool_velocity=(0.34, 0.0, 0.0))
    metrics = touch_metrics(log)
    assert metrics["first_hit_peak_n"] == pytest.approx(40.0, abs=1e-9)
    assert metrics["touch_speed_mm_s"] == pytest.approx(340.0, rel=1e-9)
    assert metrics["overtravel_mm"] == pytest.approx(12.0, abs=1e-6)


def test_gear_peaks_and_ratios_per_joint():
    log = make_log(force=impact())
    gear = np.zeros((len(log.t), 6))
    gear[1000, 1] = -9.0  # j2: 9 / 18 = 0.5 of its rating (sign ignored)
    gear[2000, 3] = 0.84  # w1: 0.84 / 1.05 = 0.8; 0.84 / 3.82 = 0.22 of its stall
    gear[3000, 2] = 40.0  # c1: 40 / 18 = 2.22, the worst load ratio; 40 / 80 = 0.5, the worst momentary one
    log.gear_torque = gear
    metrics = touch_metrics(log)
    assert metrics["gear_peak_nm.j2"] == pytest.approx(9.0)
    assert metrics["gear_load_ratio.j2"] == pytest.approx(0.5)
    assert metrics["gear_load_ratio.w1"] == pytest.approx(0.8)
    assert metrics["gear_peak_nm.c1"] == pytest.approx(40.0)
    assert metrics["gear_load_ratio_max"] == pytest.approx(40.0 / 18.0)
    assert metrics["gear_momentary_ratio_max"] == pytest.approx(40.0 / 80.0)
    assert metrics["gear_peak_nm.j1"] == 0.0 and metrics["gear_load_ratio.j1"] == 0.0  # measured zero is 0


def test_cap_hold_is_the_longest_unbroken_run_on_one_joint():
    log = make_log(force=impact())
    at_cap = np.zeros((len(log.t), 6), dtype=bool)
    at_cap[100:300, 1] = True  # 50 ms
    at_cap[400:880, 3] = True  # 120 ms: the longest
    at_cap[1000:1300, 2] = True
    at_cap[1301:1500, 2] = True  # 75 + 50 ms with a one-sample break: not 125 ms
    log.at_cap = at_cap
    assert touch_metrics(log)["cap_hold_max_s"] == pytest.approx(0.120, abs=DT * 1.01)
    log.at_cap = np.zeros((len(log.t), 6), dtype=bool)
    assert touch_metrics(log)["cap_hold_max_s"] == 0.0  # never at its cap: a measured 0


def test_force_release_after_the_watch_stop():
    def force(t):
        magnitude = np.where(t < 0.2, 0.0, np.where(t < 0.55, 25.0, np.where((t > 0.60) & (t < 0.62), 6.0, 2.0)))
        return np.outer(magnitude, [0.0, 0.0, 1.0])

    log = make_log(force=force)
    metrics = touch_metrics(log, stop_t=0.45)
    assert metrics["force_release_s"] == pytest.approx(0.62 - 0.45, abs=2 * DT)  # after the last excursion over 5 N
    assert touch_metrics(log)["force_release_s"] is None  # no stop: not measured


def test_force_that_never_comes_back_under_5_n_is_not_a_release():
    log = make_log(force=lambda t: np.outer(np.where(t < 0.2, 0.0, 12.0), [0.0, 0.0, 1.0]))
    assert touch_metrics(log, stop_t=0.3)["force_release_s"] is None


# ── not measured is None, never 0 ─────────────────────────────────────────────────────────────────────────────


def test_missing_inputs_read_not_measured():
    untouched = touch_metrics(make_log(touch_s=None))
    for name in ("first_hit_peak_n", "press_peak_n", "touch_speed_mm_s", "overtravel_mm"):
        assert untouched[name] is None, name
    no_gear = touch_metrics(make_log(force=impact(), gear=None))
    for name in ("gear_load_ratio_max", "gear_momentary_ratio_max", *(f"gear_peak_nm.{j}" for j in JOINTS)):
        assert no_gear[name] is None, name
    no_reference = touch_metrics(make_log(force=impact(), with_ref=False))
    assert no_reference["overtravel_mm"] is None
    assert no_reference["first_hit_peak_n"] == pytest.approx(40.0)
    short = touch_metrics(make_log(duration_s=0.215, force=impact()))  # ends before the press window opens
    assert short["press_peak_n"] is None
    for name in NEW_METRICS:
        assert name in untouched, f"{name} must always be a key (None when not measured)"


# ── gates: a missing metric never passes ──────────────────────────────────────────────────────────────────────

ALL_METRIC_NAMES = (*NEW_METRICS, "tool_p95_mm", "tracking_p95_deg")


def row(scene, *, controller="soft_z", speed=100.0, stiffness=20.0, pose="P1", reaction="watch", **metrics):
    return {"controller": controller, "scene": scene, "speed_mm_s": speed,
            "stiffness_n_mm": None if scene == "free" else stiffness, "pose": pose,
            "reaction": "none" if scene == "free" else reaction, "metrics": dict(metrics)}


PASSING = {
    "belt": {"first_hit_peak_n": 12.0, "gear_load_ratio_max": 0.3},
    "item_early": {"press_peak_n": 10.0, "gear_load_ratio_max": 0.5, "cap_hold_max_s": 0.0},
    "post": {"gear_momentary_ratio_max": 0.4, "force_release_s": 0.05},
    "free": {"tool_p95_mm": 1.0},
}


def gates(row_, **kwargs):
    from robot_controllers.bench.touch import touch_gates

    return touch_gates(row_, **kwargs)


@round_1_only("test_acceptance_compliant_r2_reach.py::test_each_scene_has_its_round_2_gates")
def test_each_scene_has_its_gates_with_the_contracts_numbers():
    found = {}
    for scene, metrics in PASSING.items():
        kwargs = {"jtc_free_row": row("free", controller="jtc_deployed", tool_p95_mm=1.0)} if scene == "free" else {}
        results = gates(row(scene, **metrics), **kwargs)
        assert results and all(r.passed for r in results), scene
        found[scene] = {(r.gate.metric, r.gate.op, r.gate.value) for r in results}
    assert found["belt"] == {("first_hit_peak_n", "<=", 30.0), ("gear_load_ratio_max", "<=", 0.6)}
    assert found["item_early"] == {("press_peak_n", "<=", 30.0), ("gear_load_ratio_max", "<=", 1.0),
                                   ("cap_hold_max_s", "<=", 0.1)}
    assert found["post"] == {("gear_momentary_ratio_max", "<=", 1.0), ("force_release_s", "<=", 0.2)}
    ((metric, op, value),) = found["free"]
    assert (metric, op) == ("tool_p95_mm", "<=") and value == pytest.approx(1.1)  # 1.10 x the JTC's 1.0
    assert gates(row("post", reaction="none", **PASSING["post"])) == ()  # reported, not gated


@round_1_only("test_acceptance_compliant_r2_ledger.py::test_every_round_2_gate_fails_when_its_metric_is_missing")
@pytest.mark.parametrize("scene", ["belt", "item_early", "post", "free"])
def test_every_gate_fails_when_its_metric_is_missing(scene):
    kwargs = {"jtc_free_row": row("free", controller="jtc_deployed", tool_p95_mm=1.0)} if scene == "free" else {}
    nothing = gates(row(scene), **kwargs)
    assert nothing and not any(r.passed for r in nothing)
    assert all(r.note == "not measured" for r in nothing)
    for missing in PASSING[scene]:
        metrics = {**PASSING[scene], missing: None}
        results = gates(row(scene, **metrics), **kwargs)
        failed = [r for r in results if not r.passed]
        assert [r.gate.metric for r in failed] == [missing], missing


def test_g1_fails_without_the_jtcs_number():
    assert not any(r.passed for r in gates(row("free", tool_p95_mm=1.0)))
    assert not any(r.passed for r in gates(row("free", tool_p95_mm=1.0),
                                           jtc_free_row=row("free", controller="jtc_deployed", tool_p95_mm=None)))
    assert not any(r.passed for r in gates(row("free", tool_p95_mm=1.2),
                                           jtc_free_row=row("free", controller="jtc_deployed", tool_p95_mm=1.0)))


# ── the headline: the safe touch speed ────────────────────────────────────────────────────────────────────────

SPEEDS = (10.0, 20.0, 50.0, 100.0, 200.0, 340.0)


def ladder_rows(fail_at: dict[tuple[str, float, str], str], *, controller="soft_z", stiffness=20.0,
                reaction="none", poses=("P1", "P2", "P3")):
    """Belt and item rows for every speed and pose; `fail_at[(scene, speed, pose)] = metric` breaks one gate with 99,
    `"missing:<metric>"` sets that gated metric to None (not measured)."""
    rows = []
    for speed in SPEEDS:
        for pose in poses:
            for scene in ("belt", "item_early"):
                metrics = dict(PASSING[scene])
                broken = fail_at.get((scene, speed, pose))
                # ruler round 2 (2026-12-02): round 1's "missing" sentinel set a key named "missing" to None, which no
                # gate reads, so the row still passed (safe speed 340, not 50). "missing:<metric>" now nulls a gated
                # metric, which is the property the test names.
                if broken and broken.startswith("missing:"):
                    metrics[broken.split(":", 1)[1]] = None
                elif broken:
                    metrics[broken] = 99.0
                rows.append(row(scene, controller=controller, speed=speed, stiffness=stiffness, pose=pose,
                                reaction=reaction, **metrics))
    return rows


def safe(rows):
    from robot_controllers.bench.touch import safe_touch_speeds

    return safe_touch_speeds(rows)


@round_1_only("test_acceptance_compliant_r2_ledger.py::test_the_headline_is_the_highest_speed_passing_g1b_g2_g2b_g3")
def test_safe_touch_speed_is_the_highest_speed_with_every_lower_one_passing():
    rows = ladder_rows({("belt", 200.0, "P2"): "first_hit_peak_n"})
    assert safe(rows)["soft_z|20|none"] == 100.0
    # a failure at 50 mm/s caps it at 20 even though 100 passes again
    rows = ladder_rows({("item_early", 50.0, "P3"): "press_peak_n"})
    assert safe(rows)["soft_z|20|none"] == 20.0
    rows = ladder_rows({})
    assert safe(rows)["soft_z|20|none"] == 340.0
    rows = ladder_rows({("belt", 10.0, "P1"): "gear_load_ratio_max"})
    assert safe(rows)["soft_z|20|none"] is None


@round_1_only("test_acceptance_compliant_r2_ledger.py::test_a_missing_row_or_metric_is_not_safe_in_round_2")
def test_a_missing_row_or_metric_is_not_safe():
    rows = ladder_rows({("item_early", 100.0, "P1"): "missing:press_peak_n"})
    assert safe(rows)["soft_z|20|none"] == 50.0
    rows = ladder_rows({("belt", 20.0, "P3"): "missing:gear_load_ratio_max"})
    assert safe(rows)["soft_z|20|none"] == 10.0
    rows = [r for r in ladder_rows({}) if not (r["scene"] == "belt" and r["speed_mm_s"] == 20.0 and r["pose"] == "P2")]
    assert safe(rows)["soft_z|20|none"] == 10.0


@round_1_only("test_acceptance_compliant_r2_ledger.py::test_the_headline_keys_and_limiting_gate")
def test_the_headline_has_every_controller_stiffness_and_reaction():
    result = safe(ladder_rows({}))
    expected = {f"{c}|{k:g}|{r}" for c in ("jtc_deployed", "soft_z", "soft_z_capped") for k in (2.7, 20.0, 100.0)
                for r in ("none", "watch")}
    assert set(result) == expected
    assert sum(v is not None for v in result.values()) == 1  # only the one combination with rows


def test_the_watch_trips_after_60_ms_on_a_watched_joint_and_only_once():
    from robot_controllers.bench.touch import ContactWatch

    def watch():
        return ContactWatch(thresholds_nm={"j2": 2.5, "c1": 2.5, "w1": 0.3, "w2": 0.3, "w3": 0.3}, hold_s=0.060,
                            arm_after_s=0.2)

    quiet = {j: 0.0 for j in JOINTS}
    w = watch()
    trips = [w.update(0.02 * k, {**quiet, "c1": 3.0} if 15 <= k <= 17 else quiet) for k in range(40)]
    assert all(t is None for t in trips), "three ticks over (40 ms) is not 60 ms"
    w = watch()
    trips = [w.update(0.02 * k, {**quiet, "w2": 0.31} if k >= 15 else quiet) for k in range(40)]
    fired = [t for t in trips if t is not None]
    assert fired == [pytest.approx(0.36)], "over from 0.30 s: trips at the tick 60 ms later, once"
    w = watch()
    trips = [w.update(0.02 * k, {**quiet, "j1": 50.0, "w1": 0.29} if k >= 15 else quiet) for k in range(40)]
    assert all(t is None for t in trips), "j1 is not watched; w1 under its threshold"
    w = watch()
    trips = [w.update(0.02 * k, {**quiet, "j2": 9.0}) for k in range(20)]
    assert [t for t in trips if t is not None] == [pytest.approx(0.26)], "armed from 0.2 s: 0.20 -> 0.26"
