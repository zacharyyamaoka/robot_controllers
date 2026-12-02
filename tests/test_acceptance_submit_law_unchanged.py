"""Acceptance J7: the law is unchanged. With submit never called, every command is bit-for-bit what it is today;
replace_input is unchanged. (Every existing test, the C++ parity tests included, passing unmodified is the rest of
J7: that is the existing suite itself, which this file does not copy.)

The digests below were recorded from JointTrajectoryController at robot_controllers e078b8d (2026-12-02), BEFORE
the contract v2 build: sha256 over every tick's position, velocity, feed-forward and max_effort bytes and status.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

from test_acceptance_submit_common import cruise, measured, trajectory_from

DTS = (0.01, 0.013, 0.004, 0.03, 0.0, 0.0105, 0.009)
GOLDEN = {
    "default": "9c63e8aeccae3f3f9f6d170f7dfe85b21afaddedfad6985fcfbc52bb53c3e7d3",
    "guarded": "46fc2a67bcf208aa3246b7c097597b9d7bf8e5c0588de7dfba4758ece443ae65",
}


def wavy():
    return trajectory_from(
        lambda t: ((0.1 + 0.3 * np.sin(2 * t), -0.2 + 0.1 * t * t), (0.6 * np.cos(2 * t), 0.2 * t)), 1.2, 0.007
    )


def digest(controller: JointTrajectoryController, *, queries: bool = False) -> str:
    """Tick a fixed jittered script (a replace_input at tick 150) and hash every command."""
    out = hashlib.sha256()
    for k in range(400):
        if k == 150:
            controller.replace_input(cruise(speed=-0.25, start=0.3, duration_s=0.8))
        if queries:  # status queries only: none of them may change a command
            controller.predicted_state(0.1 + 0.002 * k)
            controller.drain_events()
            controller.cancel_pending()
            _ = (controller.pending, controller.time_remaining_s, controller.active_name)
        state = measured((0.3, 0.2)) if k >= 150 else measured((0.1, -0.2))
        command, _ = controller.tick(state, DTS[k % len(DTS)])
        for values in (command.position, command.velocity, command.feedforward_effort, command.max_effort):
            out.update(b"none" if values is None else np.ascontiguousarray(values, dtype=np.float64).tobytes())
        out.update(controller.status.encode())
    return out.hexdigest()


CONFIGS = {
    "default": lambda: None,
    # aborts on the path tolerance before tick 150, then replace_input recovers it
    "guarded": lambda: JointTrajectoryConfig(path_tolerance_rad=0.15, max_effort_nm=(2.0, 1.5)),
}


@pytest.mark.parametrize("case", sorted(CONFIGS))
def test_without_submit_commands_are_bit_for_bit_todays(case):
    """J7: no submit -> the same bytes as the pre-v2 controller (golden digest recorded before the build).
    Passes today by construction; it is the guard the build must keep green."""
    assert digest(JointTrajectoryController(wavy(), CONFIGS[case]())) == GOLDEN[case]


@pytest.mark.parametrize("case", sorted(CONFIGS))
def test_status_queries_and_new_config_defaults_change_no_command(case):
    """J7/J6/J4: querying predicted_state / pending / events / cancel_pending with nothing pending, and spelling the
    new config fields at their defaults, leave every command bit-for-bit today's."""
    base = CONFIGS[case]() or JointTrajectoryConfig()
    spelled = JointTrajectoryConfig(
        path_tolerance_rad=base.path_tolerance_rad,
        max_effort_nm=base.max_effort_nm,
        continuity_tol_rad=None,
        continuity_tol_rad_s=None,
        start_tolerance_rad=None,
        blend_s=0.0,
    )
    assert digest(JointTrajectoryController(wavy(), spelled), queries=True) == GOLDEN[case]


def test_checks_and_blend_switched_on_without_submit_change_no_command():
    """J7/J3/J5: the checks and the blend act only on submit: switched on, a controller that never gets a submit
    commands today's bytes, and its replace_input (tick 150) is still the hard switch, never blended."""
    config = JointTrajectoryConfig(
        continuity_tol_rad=1e-3, continuity_tol_rad_s=1e-2, start_tolerance_rad=1e-2, blend_s=0.3
    )
    assert digest(JointTrajectoryController(wavy(), config)) == GOLDEN["default"]
