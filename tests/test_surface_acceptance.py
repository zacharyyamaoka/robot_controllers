"""Acceptance for the surface-following controller (CONTRACT amendment 6), frozen 2026-12-01 before tuning.

Zach, 2026-12-01: slide along a surface at a set normal force ("drag your hand along the surface like a spring"),
and name a surface step when the surface ends, then stop chasing it down. The gates are `SURFACE_RUNGS`; this file
runs every rung on the UR5e + 2F-85 MuJoCo scene through the board loop, on two seeds (F/T noise differs).
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from robot_controllers.bench.surface import SCENES, SURFACE_RUNGS, judge_rung, run_surface, surface_metrics  # noqa: E402


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rung", SURFACE_RUNGS, ids=lambda r: r.id)
def test_every_surface_rung_passes_its_gates(rung, seed):
    log = run_surface(SCENES[rung.scene], seed=seed)
    metrics = surface_metrics(log)
    failed = [f"{r.gate.label}: got {r.value} ({r.note or r.gate.why})" for r in judge_rung(rung, metrics) if not r.passed]
    assert not failed, f"{rung.id} seed {seed}: " + "; ".join(failed)


def test_the_edge_is_where_the_table_ends_and_the_drop_is_bounded():
    log = run_surface(SCENES["table_edge"])
    step = [e for e in log.events if e.name == "surface_step"]
    assert len(step) == 1 and step[0].payload["kind"] == "down"
    assert abs(step[0].payload["edge_xyz_m"][0] - 0.50) <= 0.005
    assert log.status == "done" and "surface step" in log.message
    # after the step the tool holds above the surface it left, never below the floor
    after = log.t > step[0].time_s + 0.5
    assert log.rows["tip_z"][after].min() > step[0].payload["surface_height_m"]
