"""The builder's own checks for the touch ladder's round 2 (CONTRACT §9.11), beside the ruler's acceptance tests: the
back-out's lift on its own, the sidecar refusing a mismatch, and a layout abort latching the columns."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from robot_controllers.controllers.layout import LayoutConfig, LayoutController
from robot_controllers.models import Layout

from test_acceptance_compliant_common import columns_for, compliant_type, measured, wavy


def test_the_lift_holds_then_rises_30_mm_at_10_mm_s_along_world_z():
    pytest.importorskip("mujoco")
    from robot_controllers.bench import touch
    from robot_controllers.bench.fivebar import tool_position

    q_m = np.asarray(touch.touch_pose("R1").grasp_q)
    lift = touch.lift_trajectory(q_m)
    t = np.asarray(lift.t)
    hold = t <= 0.2 + 1e-12
    np.testing.assert_array_equal(np.asarray(lift.positions)[hold], np.broadcast_to(q_m, (hold.sum(), 6)))
    assert t[-1] == pytest.approx(0.2 + 5.625, abs=1e-12)
    tool = tool_position(np.asarray(lift.positions))
    rise = tool - tool[0]
    assert rise[-1, 2] == pytest.approx(0.030, abs=1e-9)
    assert np.abs(rise[:, :2]).max() < 1e-8  # straight up
    speed = np.abs(np.diff(tool[:, 2]) / np.diff(t))
    assert speed.max() == pytest.approx(0.010, rel=2e-3)


def test_the_report_refuses_a_sidecar_that_is_not_the_ledgers(tmp_path):
    from robot_controllers.bench import touch

    path, digest = touch.write_traces({"a": {"t": [0.0]}}, "20990101T000000Z", tmp_path)
    document = {"generated": {"run_id": "20990101T000000Z"}, "outputs": {"traces": str(path), "traces_sha256": digest}}
    assert touch.read_traces(document) == {"a": {"t": [0.0]}}
    with pytest.raises(ValueError, match="traces_sha256"):
        touch.read_traces({**document, "outputs": {"traces": str(path), "traces_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="run"):
        touch.read_traces({**document, "generated": {"run_id": "other"}})
    with pytest.raises(FileNotFoundError, match="missing"):
        touch.read_traces({**document, "outputs": {"traces": str(tmp_path / "gone.json.gz"), "traces_sha256": digest}})
    assert json.loads(gzip.decompress(path.read_bytes()))["schema"] == touch.TRACES_SCHEMA


def test_a_layout_abort_latches_the_columns_of_its_tick():
    trajectory = wavy()
    columns = columns_for(trajectory)
    config = LayoutConfig(layout=Layout("trajectory", "board", lookahead_s=0.004), path_tolerance_rad=0.05)
    controller = LayoutController(compliant_type()(trajectory=trajectory, **columns), config)
    command, _ = controller.tick(measured(), 0.0)
    held, _ = controller.tick(measured(position=(2.0, 2.0, 2.0)), 0.02)  # far off the path: aborts
    assert controller.status == "aborted"
    again, _ = controller.tick(measured(position=(2.0, 2.0, 2.0)), 0.02)
    assert again is held  # latched once
    expected = compliant_type()(trajectory=trajectory, **columns).gains_at(0.02 + 0.004, extrapolate="clamp")
    np.testing.assert_allclose(held.stiffness, expected[0])
    np.testing.assert_allclose(held.max_effort, expected[2])
