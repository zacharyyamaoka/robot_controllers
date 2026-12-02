"""Acceptance for the force admittance controller ALONE on the UR5e + 2F-85 MuJoCo bench (CONTRACT amendment 7).

AC1 carries SF1's gates (frozen 2026-12-01); AC2 (a vertical wall) is new, frozen 2026-12-01 before tuning. Surface
following with steps is a skill now: robot_skills tests/test_follow_surface_acceptance.py.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from robot_controllers.bench.surface import CONTROLLER_RUNGS, SCENES, judge_rung, run_surface, surface_metrics  # noqa: E402


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rung", CONTROLLER_RUNGS, ids=lambda r: r.id)
def test_every_controller_rung_passes_its_gates(rung, seed):
    metrics = surface_metrics(run_surface(SCENES[rung.scene], seed=seed))
    failed = [f"{r.gate.label}: got {r.value}" for r in judge_rung(rung, metrics) if not r.passed]
    assert not failed, f"{rung.id} seed {seed}: " + "; ".join(failed)
