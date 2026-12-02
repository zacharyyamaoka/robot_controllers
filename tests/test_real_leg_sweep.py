"""The real-leg speed sweep's own checks (docs/real_leg_sweep.md): the arm -> bench conversion against the real
arm's recorded TCP, the time scaling, and exact command parity of the no-column compliant input on one real leg."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_controllers.bench import real_leg_sweep as sweep  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "real_leg_tcp_175245.json"


def _fixture_q(rows, tag):
    return np.vstack([sweep.arm_to_bench([r[tag]["J1"]], [r[tag]["J2"]], [r[tag]["C1"]], [r[tag]["W"]]) for r in rows])


def _fixture_leg(index: int = 0, kind: str = "lift") -> sweep.RealLeg:
    leg = json.loads(FIXTURE.read_text())["legs"][index]
    t = np.array([r["t"] for r in leg["rows"]])
    return sweep.RealLeg(leg["run"], leg["key"], leg["key"][6:], kind, t - t[0], _fixture_q(leg["rows"], "cmd"))


def test_conversion_lands_r1s_grasp_on_the_contracts_pose_and_site():
    # 175245's grasp_stop.hold last row (t 1074.3427 s): timeline.npz J2, C1 measured, j1.npz joint, wrist via the map
    q = sweep.arm_to_bench([-0.030226549059036323], [2.04649885], [-2.68168824],
                           [[0.6196864873318044, 1.6880517862599194, -1.2682444128280366]])[0]
    from robot_controllers.bench.touch import REAL_POSES, site_pose

    # §9.11.4's grasp_q used the homed map of 2026-12-01; the run's own map differs by ~1 mrad on w1
    np.testing.assert_allclose(q, REAL_POSES["R1"]["grasp_q"], atol=1.5e-3)
    site, _ = site_pose(q)
    np.testing.assert_allclose(site, (-0.2904, -0.0827, -0.5605), atol=5e-4)


def test_c1_is_wrapped_into_the_models_range():
    low, high = sweep.joint_ranges()[2]
    for craig in (-2.68168824, -3.33544178, 2.0):
        c1 = sweep.arm_to_bench([0.0], [math.pi / 2], [craig], [[0.0, 0.0, 0.0]])[0, 2]
        assert low <= c1 < low + 2 * math.pi
        assert math.isclose(math.remainder(c1 - (craig - sweep.C1_OFFSET_RAD), 2 * math.pi), 0.0, abs_tol=1e-12)


def test_converted_legs_reproduce_the_recorded_claw_tcp():
    """Bench site + R_site · CLAW_OFFSET_IN_SITE_M, after one rigid frame change, is the twin's claw TCP
    (full_arm_pan.fk) to well under a millimetre on two real legs, command and measured."""
    from robot_controllers.bench.touch import site_pose

    legs = json.loads(FIXTURE.read_text())["legs"]
    sites, rotations, tcp = [], [], []
    for leg in legs:
        for tag in ("cmd", "meas"):
            for q, row in zip(_fixture_q(leg["rows"], tag), leg["rows"], strict=True):
                position, rotation = site_pose(q)
                sites.append(position)
                rotations.append(rotation)
                tcp.append(row[tag]["tcp_m"])
    sites, rotations, tcp = np.array(sites), np.array(rotations), np.array(tcp)
    claw = sites + np.einsum("nij,j->ni", rotations, np.asarray(sweep.CLAW_OFFSET_IN_SITE_M))
    centred_claw, centred_tcp = claw - claw.mean(0), tcp - tcp.mean(0)
    u, _, vt = np.linalg.svd(centred_claw.T @ centred_tcp)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    frame = vt.T @ flip @ u.T
    residual = np.linalg.norm(centred_claw @ frame.T - centred_tcp, axis=1)
    assert len(residual) == 224
    assert float(np.sqrt(np.mean(residual**2))) < 0.0003
    assert float(residual.max()) < 0.0006
    # and the bench site alone is NOT the claw: the offset matters (W3 turns on park->hover)
    centred_site = sites - sites.mean(0)
    u, _, vt = np.linalg.svd(centred_site.T @ centred_tcp)
    frame = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    assert float(np.linalg.norm(centred_site @ frame.T - centred_tcp, axis=1).max()) > 0.002


def test_time_scaling_keeps_the_path_and_scales_rates():
    leg = _fixture_leg(1, "park_to_hover")
    base = sweep.leg_trajectory(leg, 1.0)
    for p in (0.1, 0.5, 2.0):
        scaled = sweep.leg_trajectory(leg, p)
        np.testing.assert_allclose(scaled.t, np.asarray(base.t) / p, rtol=1e-12)
        np.testing.assert_array_equal(scaled.positions, base.positions)
        np.testing.assert_allclose(scaled.velocities, np.asarray(base.velocities) * p, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(scaled.accelerations, np.asarray(base.accelerations) * p**2, rtol=1e-9, atol=1e-12)
        peaks, base_peaks = sweep.peak_pct_rated(leg, p), sweep.peak_pct_rated(leg, 1.0)
        for joint in peaks:
            assert peaks[joint] == pytest.approx(p * base_peaks[joint], rel=1e-12, abs=1e-15)


def test_no_column_input_commands_exactly_what_the_plain_leg_does():
    leg = _fixture_leg(0, "lift")
    rows = sweep.run_group(leg, 1.0)
    assert [r["controller"] for r in rows] == ["jtc_deployed", "plain"]
    plain = rows[1]
    assert plain["metrics"]["command_mismatch_ticks"] == 0
    assert plain["metrics"]["tool_p95_mm"] == rows[0]["metrics"]["tool_p95_mm"]
    assert plain["metrics"]["leg_ticks"] >= sweep.TOO_SHORT_TICKS
    # and a column does change the commands: the banded run on the same leg as a descent differs
    leg = _fixture_leg(0, "descent")
    jtc_log = sweep.run_episode(leg, 1.0, "jtc_deployed")
    banded_log = sweep.run_episode(leg, 1.0, "soft_z_07")
    assert sweep.command_mismatch_ticks(banded_log, jtc_log) > 0


def test_the_leg_file_holds_all_129_legs_and_their_flown_peak_speeds():
    legs, dropped, total = sweep.read_leg_file()
    assert total == 129 and len(legs) + len(dropped) == 129
    assert sweep.LEG_FILE.stat().st_size < 2_000_000
    assert {leg.kind for leg in legs} <= set(sweep.GROUPS)
    for leg in legs:
        assert leg.q.shape == (len(leg.t), 6) and leg.t[0] == 0.0 and np.all(np.diff(leg.t) > 0)
        mine = sweep.peak_pct_rated(leg, 1.0)
        for joint in ("j2", "c1"):  # the five-bar's own ticks: the dataset's samples, here in float32
            theirs = leg.real["peak_pct_rated"][joint]
            assert mine[joint] == pytest.approx(theirs, rel=2e-3, abs=2e-3), (leg.leg_id, joint)


@pytest.mark.skipif(not (sweep.DATASET / "part1_real_legs.json").exists(), reason="the three-gates dataset is absent")
def test_the_leg_file_is_the_run_folders_command_in_float32():
    legs, dropped = sweep.load_real_legs()
    stored, stored_dropped, _ = sweep.read_leg_file()
    assert [leg.leg_id for leg in legs] == [leg.leg_id for leg in stored] and dropped == stored_dropped
    for fresh, kept in zip(legs, stored, strict=True):
        np.testing.assert_allclose(kept.t, fresh.t, atol=1e-6)
        np.testing.assert_allclose(kept.q, fresh.q, atol=5e-7)
        assert kept.kind == fresh.kind and kept.real == fresh.real


def test_a_ledger_counts_the_legs_its_rows_replayed_not_the_file_inventory():
    """Codex audit, 2026-12-02: the middle rung replays 5 legs, and its ledger said 129 (the leg file's count)."""
    import json
    from pathlib import Path

    ledger = json.loads((Path(__file__).resolve().parents[1] / "results/real_leg_sweep/results.middle.json").read_text())
    replayed = {row["leg"] for row in ledger["rows"] if "error" not in row}
    assert ledger["legs"]["replayed"] == len(replayed) == 5
    assert ledger["legs"]["in_file"] == 129 >= ledger["legs"]["replayed"]
    assert sum(ledger["legs"]["by_group"].values()) == len(replayed)
