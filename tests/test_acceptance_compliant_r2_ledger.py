"""Acceptance 9.11.7 and 9.11.8 (round 2): "not measured" never passes a round-2 gate or the headline; the headline is
the highest speed passing G1b, G2, G2b and G3 under `watch_lift`, with its limiting gate and drive; and the committed
ledger is under 2 MB with every per-row trace in its sidecar outside git. Ruler round 2, written 2026-12-02 before the
round-2 build; read-only to the builder.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

LEDGER = Path(__file__).resolve().parents[1] / "results" / "touch" / "results.json"
MAIN = ("jtc_deployed", "soft_z_05", "soft_z_07", "cap_only")
SPEEDS = (10.0, 20.0, 50.0, 100.0, 200.0, 340.0)
STIFFNESSES = (2.7, 20.0)
POSES = ("R1", "R2", "R3")
JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")
SIDECAR_ROOT = Path("/archive/datasets/robot_controllers/touch")


def touch():
    from robot_controllers.bench import touch as module

    return module


# ── "not measured" never passes ───────────────────────────────────────────────────────────────────────────────

PASSING = {
    "free": {"tool_p95_mm": 1.0, "reach_error_mm": 3.6},
    "belt": {"first_hit_peak_n": 12.0, "gear_load_ratio_max": 0.3, "belt_gap_mm": -1.5},
    "item_early": {"press_peak_n": 10.0, "gear_load_ratio_max": 0.5, "cap_hold_max_s": 0.0},
    "post": {"gear_momentary_ratio_max": 0.4, "force_release_s": 0.05},
}
PER_JOINT = {**{f"gear_load_ratio.{j}": 0.1 for j in JOINTS}, **{f"cap_hold_s.{j}": 0.0 for j in JOINTS}}


def row(scene, *, controller="soft_z_05", speed=100.0, stiffness=20.0, pose="R1", reaction="watch_lift", **metrics):
    return {"controller": controller, "scene": scene, "speed_mm_s": speed,
            "stiffness_n_mm": None if scene == "free" else (100.0 if scene == "post" else stiffness), "pose": pose,
            "reaction": "none" if scene == "free" else reaction, "metrics": {**PER_JOINT, **metrics}}


@pytest.mark.parametrize("scene", list(PASSING))
def test_every_round_2_gate_fails_when_its_metric_is_missing(scene):
    jtc = row("free", controller="jtc_deployed", tool_p95_mm=1.0, reach_error_mm=3.5)
    kwargs = {"jtc_free_row": jtc} if scene == "free" else {}
    nothing = touch().touch_gates(row(scene), **kwargs)
    assert nothing and not any(r.passed for r in nothing)
    assert all(r.note == "not measured" for r in nothing)
    for missing in PASSING[scene]:
        results = touch().touch_gates(row(scene, **{**PASSING[scene], missing: None}), **kwargs)
        failed = [r for r in results if not r.passed]
        assert [r.gate.metric for r in failed] == [missing], missing
        assert failed[0].note == "not measured"


# ── the headline ──────────────────────────────────────────────────────────────────────────────────────────────


def ladder(controller="soft_z_05", *, change=None, drop=None):
    """Every row the headline reads for one controller (and the JTC's free rows G1b needs): all passing, then
    `change[(scene, speed, stiffness or None, pose)] = {metric: value}` and `drop` = a key to leave out."""
    change = change or {}
    rows = []
    for speed in SPEEDS:
        for pose in POSES:
            rows.append(row("free", controller="jtc_deployed", speed=speed, pose=pose, tool_p95_mm=1.0,
                            reach_error_mm=3.5))
            keys = [("free", None)] + [(scene, k) for scene in ("belt", "item_early") for k in STIFFNESSES]
            for scene, stiffness in keys:
                key = (scene, speed, stiffness, pose)
                if key == drop:
                    continue
                metrics = {**PASSING[scene], **change.get(key, {})}
                rows.append(row(scene, controller=controller, speed=speed, stiffness=stiffness or 20.0, pose=pose,
                                **metrics))
    return rows


def test_the_headline_is_the_highest_speed_passing_g1b_g2_g2b_g3():
    t = touch()
    assert t.safe_touch_speeds(ladder())["soft_z_05|20|watch_lift"] == 340.0
    rows = ladder(change={("item_early", 100.0, 2.7, "R2"): {"gear_load_ratio_max": 1.2, "gear_load_ratio.w1": 1.2}})
    safe = t.safe_touch_speeds(rows)
    assert safe["soft_z_05|2.7|watch_lift"] == 50.0 and safe["soft_z_05|20|watch_lift"] == 340.0
    # a free row resting too high caps every stiffness: G1b is part of the headline
    rows = ladder(change={("free", 50.0, None, "R3"): {"reach_error_mm": 6.0}})
    safe = t.safe_touch_speeds(rows)
    assert safe["soft_z_05|2.7|watch_lift"] == safe["soft_z_05|20|watch_lift"] == 20.0
    # a belt row that never reached the belt fails G2b, even with its other numbers fine
    rows = ladder(change={("belt", 10.0, 20.0, "R1"): {"belt_gap_mm": 0.8}})
    assert t.safe_touch_speeds(rows)["soft_z_05|20|watch_lift"] is None
    # rows under reaction none do not count toward the headline
    none_rows = [{**r, "reaction": "none"} if r["scene"] != "free" else r for r in ladder()]
    assert t.safe_touch_speeds(none_rows)["soft_z_05|20|watch_lift"] is None


def test_a_missing_row_or_metric_is_not_safe_in_round_2():
    t = touch()
    rows = ladder(change={("belt", 20.0, 20.0, "R3"): {"belt_gap_mm": None}})
    assert t.safe_touch_speeds(rows)["soft_z_05|20|watch_lift"] == 10.0
    rows = ladder(drop=("item_early", 50.0, 2.7, "R2"))
    assert t.safe_touch_speeds(rows)["soft_z_05|2.7|watch_lift"] == 20.0
    no_jtc = [r for r in ladder() if not (r["controller"] == "jtc_deployed" and r["speed_mm_s"] == 10.0)]
    assert t.safe_touch_speeds(no_jtc)["soft_z_05|20|watch_lift"] is None


def test_the_headline_keys_and_limiting_gate():
    t = touch()
    rows = ladder(change={("item_early", 100.0, 2.7, "R2"): {"gear_load_ratio_max": 1.2, "gear_load_ratio.w1": 1.2},
                          ("item_early", 200.0, 20.0, "R1"): {"cap_hold_max_s": 0.3, "cap_hold_s.j2": 0.3}})
    safe = t.safe_touch_speeds(rows)
    assert set(safe) == {f"{c}|{k:g}|watch_lift" for c in MAIN for k in STIFFNESSES}
    headline = t.headline(rows)
    assert set(headline) == set(MAIN)
    entry = headline["soft_z_05"]
    assert entry["speed_mm_s"] == 50.0 and entry["stiffness_n_mm"] == 2.7
    limiting = entry["limiting"]
    assert limiting["speed_mm_s"] == 100.0 and limiting["gate"] == "G3" and limiting["metric"] == "gear_load_ratio_max"
    assert limiting["pose"] == "R2" and limiting["scene"] == "item_early" and limiting["drive"] == "w1"
    assert limiting["measured"] == pytest.approx(1.2)
    # at 20 N/mm the cap-hold failure at 200 mm/s names its drive
    alone = ladder(change={("item_early", 200.0, 20.0, "R1"): {"cap_hold_max_s": 0.3, "cap_hold_s.j2": 0.3}})
    entry = t.headline(alone)["soft_z_05"]
    assert entry["speed_mm_s"] == 100.0 and entry["stiffness_n_mm"] == 20.0
    assert (entry["limiting"]["gate"], entry["limiting"]["metric"], entry["limiting"]["drive"]) == (
        "G3", "cap_hold_max_s", "j2")
    # a reach failure has no drive; everything passing has no limit
    reach = t.headline(ladder(change={("free", 20.0, None, "R1"): {"reach_error_mm": 9.0}}))["soft_z_05"]
    assert reach["speed_mm_s"] == 10.0 and reach["limiting"]["gate"] == "G1b" and reach["limiting"]["drive"] is None
    clean = t.headline(ladder())["soft_z_05"]
    assert clean["speed_mm_s"] == 340.0 and clean["limiting"] is None
    assert t.headline(ladder())["cap_only"]["speed_mm_s"] is None  # no rows at all: not safe


# ── the committed ledger and its sidecar ──────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def ledger():
    assert LEDGER.exists(), f"run the round-2 touch ladder and commit {LEDGER}"
    return json.loads(LEDGER.read_text())


def test_the_ledger_is_round_2_and_under_2_mb(ledger):
    assert LEDGER.stat().st_size < 2_000_000, f"{LEDGER.stat().st_size} bytes"
    assert ledger["schema"] == "robot-controllers/touch-2"
    for field in ("commit", "dirty", "robot_msgs", "plant", "mujoco", "date", "run_id"):
        assert field in ledger["generated"], field


def test_the_ledger_holds_every_touch_and_sweep_episode_without_traces(ledger):
    pytest.importorskip("mujoco")
    t = touch()
    assert [r["key"] for r in ledger["rows"]] == [e.key for e in t.episodes()]
    assert [r["key"] for r in ledger["sweep_rows"]] == [e.key for e in t.sweep_episodes()]
    for r in ledger["rows"]:
        assert "trace" not in r, r["key"]
        assert {"touched", "touch_t", "metrics", "gates", "passed", "events"} <= set(r), r["key"]
        names = {"first_hit_peak_n", "press_peak_n", "gear_load_ratio_max", "cap_hold_max_s", "force_release_s",
                 "reach_error_mm", "belt_gap_mm", *(f"cap_hold_s.{j}" for j in JOINTS),
                 *(f"gear_load_ratio.{j}" for j in JOINTS)}
        assert names <= set(r["metrics"]), (r["key"], names - set(r["metrics"]))
        assert (r["touch_t"] is not None) == bool(r["touched"]), r["key"]
        if r["scene"] == "free":
            assert r["metrics"]["reach_error_mm"] is not None, r["key"]
        if r["scene"] == "belt":
            gap = r["metrics"]["belt_gap_mm"]
            assert gap is not None, r["key"]
            assert (gap <= 0.0) == bool(r["touched"]), (r["key"], gap)
        if not r["touched"]:
            for name in ("first_hit_peak_n", "press_peak_n", "touch_speed_mm_s", "overtravel_mm"):
                assert r["metrics"][name] is None, (r["key"], name)
            if r["scene"] == "belt":  # never reached: G2b fails with its measured gap, not "not measured" alone
                (g2b,) = [g for g in r["gates"] if g["metric"] == "belt_gap_mm"]
                assert not g2b["passed"] and g2b["measured"] is not None and g2b["measured"] > 0
            if any(g["metric"] in ("first_hit_peak_n", "press_peak_n") for g in r["gates"]):
                assert r["passed"] is False, r["key"]
        # the deployed controller reaches every obstacle when nothing stops it, and every controller meets the post
        if r["reaction"] == "none" and (r["scene"] == "post" or (
                r["scene"] in ("belt", "item_early") and r["controller"] == "jtc_deployed")):
            assert r["touched"], f"{r['key']}: never touched"


def test_with_no_columns_the_sweep_is_exact_on_every_leg_at_every_speed(ledger):
    plain = [r for r in ledger["sweep_rows"] if r["run"] == "plain"]
    assert len(plain) == 16
    for r in plain:
        assert r["metrics"]["command_mismatch_ticks"] == 0, r["key"]
        assert r["passed"] is True, r["key"]


def test_the_summary_carries_the_headline_and_the_sweep(ledger):
    summary = ledger["summary"]
    assert set(summary["safe_touch_speed"]) == {f"{c}|{k:g}|watch_lift" for c in MAIN for k in STIFFNESSES}
    assert set(summary["headline"]) == set(MAIN)
    for controller, entry in summary["headline"].items():
        assert entry["speed_mm_s"] is None or entry["speed_mm_s"] in SPEEDS, controller
        if entry["speed_mm_s"] != 340.0:
            assert entry["limiting"] and entry["limiting"]["gate"] in ("G1b", "G2b", "G2", "G3"), controller
    for key in ("g1", "g1b", "g4", "continuity", "sweep"):
        assert key in summary, key
    definition = ledger["definition"]
    assert set(definition["real_poses"]) == set(POSES)
    assert [float(v) for v in definition["lookahead"]["ms"]] == [5.75, 12.5, 12.75, 5.25, 5.5, 5.5]


def test_the_sidecar_holds_every_trace_and_the_report_exists(ledger):
    outputs = ledger["outputs"]
    traces = Path(outputs["traces"])
    assert traces.is_absolute() and traces.is_relative_to(SIDECAR_ROOT), traces
    assert traces == SIDECAR_ROOT / ledger["generated"]["run_id"] / "traces.json.gz"
    assert traces.is_file(), f"the sidecar {traces} is missing"
    assert hashlib.sha256(traces.read_bytes()).hexdigest() == outputs["traces_sha256"]
    document = json.loads(gzip.decompress(traces.read_bytes()))
    assert document["schema"] == "robot-controllers/touch-2-traces"
    assert document["run_id"] == ledger["generated"]["run_id"]
    assert set(document["traces"]) == {r["key"] for r in ledger["rows"]}
    for key, trace in document["traces"].items():
        assert {"t", "tool_force_n", "tool_z_err_mm", *(f"gear_ratio.{j}" for j in JOINTS)} <= set(trace), key
    for key in ("report_html", "hero_video"):
        assert Path(outputs[key]).is_file(), key


def test_the_contract_carries_round_2():
    text = (Path(__file__).resolve().parents[1] / "docs" / "CONTRACT.md").read_text()
    start = text.index("### 9.11 Amendment 9, round 2")
    body = " ".join(text[start:].split())
    assert "2026-12-02" in body[:200]
    assert "make sure that we also are able to do like our speed sweeps on it and it tracks with low error" in body
    for name in ("watch_lift", "reach_error_mm", "belt_gap_mm", "G1b", "G2b", "cap_only", "touch-2", "07e6a41",
                 "test_acceptance_compliant_r2_", "read-only to the builder", "Open questions"):
        assert name in body, name
