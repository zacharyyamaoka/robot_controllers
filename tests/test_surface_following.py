"""Unit tests of the surface-following controller and its step detector (pure numpy, no MuJoCo)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import PoseTrajectory

from robot_controllers import controller
from robot_controllers.controllers.surface_following import (
    StepDetectorConfig,
    SurfaceFollowingConfig,
    SurfaceFollowingController,
    SurfaceStepDetector,
)


def _trace(heights, force=10.0, noise_n=1.0, noise_m=2e-5, seed=0, ds=1e-4):
    rng = np.random.default_rng(seed)
    detector = SurfaceStepDetector(StepDetectorConfig(force_n=10.0))
    events = []
    for k, (s, h, f) in enumerate(heights(np.arange(0.0, 0.3, ds))):
        e = detector.update(k * 0.002, s, h + noise_m * rng.standard_normal(), f + noise_n * rng.standard_normal())
        if e is not None:
            events.append(e)
    return detector, events


def test_a_smooth_slope_and_a_crown_are_never_a_step():
    for seed in range(5):
        _, slope = _trace(lambda s: [(x, 0.1 - math.tan(math.radians(6.0)) * x, 10.0) for x in s], seed=seed)
        _, crown = _trace(lambda s: [(x, 0.1 + 0.002 * math.sin(2 * math.pi * x / 0.3), 10.0) for x in s], seed=seed)
        assert slope == [] and crown == []


def test_a_drop_with_lost_force_is_a_step_down_at_the_last_contact():
    def edge(s):
        out = []
        for x in s:
            if x < 0.15:
                out.append((x, 0.1, 10.0))
            else:  # the surface ended: the tool sinks at 10 mm/s per 5 cm/s of travel, no force
                out.append((x, 0.1 - 0.2 * (x - 0.15), 0.0))
        return out

    detector, events = _trace(edge)
    assert len(events) == 1 and events[0].payload["kind"] == "down"
    assert abs(events[0].payload["edge_s_m"] - 0.15) < 0.001
    assert abs(events[0].payload["surface_height_m"] - 0.1) < 2e-4


def test_lost_force_without_a_drop_is_not_a_step():
    # a bounce (force gone, height unchanged) must not be named a step
    _, events = _trace(lambda s: [(x, 0.1, 0.0 if 0.1 < x < 0.12 else 10.0) for x in s])
    assert events == []


def _arm():
    """A Cartesian 3-DOF 'arm' (prismatic x, y, z) with a fixed downward tool: kinematics for unit tests."""
    def kinematics(q):
        jac = np.zeros((6, 3))
        jac[:3, :3] = np.eye(3)
        return np.asarray(q, float).copy(), np.diag([1.0, -1.0, -1.0]), jac

    return kinematics


def _path(start=(0.0, 0.0, 0.05), end=(0.2, 0.0, 0.05), duration=2.0):
    t = np.linspace(0.0, duration, 51)
    positions = np.array(start) + (t / duration)[:, None] * (np.array(end) - np.array(start))
    return PoseTrajectory(t=t, positions=positions, orientations=np.tile([1.0, 0.0, 0.0, 0.0], (51, 1)))


def _simulate(surface, steps=3000, k_env=40000.0, config=None):
    """An ideal position-tracking arm against a spring surface z = surface(x)."""
    names = ("x", "y", "z")
    cfg = config or SurfaceFollowingConfig(kinematics=_arm(), max_drop_m=0.006)
    ctrl = SurfaceFollowingController(_path(), cfg, joint_names=names)
    q = np.array([0.0, 0.0, 0.05])
    log = []
    for _ in range(steps):
        top = surface(q[0])
        force = k_env * max(0.0, top - q[2]) if top is not None else 0.0
        # the F/T reads the environment's push on the tool in the tool frame (tool z = world -z)
        ctrl.observe_wrench(np.array([0.0, 0.0, -force, 0.0, 0.0, 0.0]))
        command, _ = ctrl.tick(JointState(name=names, position=q), 0.002)
        q = np.asarray(command.position, float)
        log.append((q.copy(), force, ctrl.phase))
    return ctrl, log


def test_on_a_flat_spring_surface_it_settles_on_the_set_force_while_sliding():
    ctrl, log = _simulate(lambda x: 0.0)
    forces = np.array([f for _, f, phase in log if phase == "follow"][300:])
    assert forces.size > 500 and abs(forces.mean() - 10.0) < 0.5 and forces.min() > 5.0
    assert [e.name for e in ctrl.events] == ["surface_contact", "path_end"]


def test_off_an_edge_it_names_the_step_and_never_falls_past_the_floor():
    ctrl, log = _simulate(lambda x: 0.0 if x < 0.1 else None)
    names = [e.name for e in ctrl.events]
    assert names == ["surface_contact", "surface_step"]
    step = ctrl.events[1].payload
    assert abs(step["edge_s_m"] - 0.1) < 0.003
    assert min(q[2] for q, _, _ in log) > -0.006 - 1e-6  # the virtual floor: surface - max_drop
    assert ctrl.status == "done" and ctrl.phase == "step_hold"
    assert log[-1][0][2] == pytest.approx(step["surface_height_m"] + 0.01, abs=1e-4)


def test_a_force_over_the_limit_aborts_and_lifts():
    cfg = SurfaceFollowingConfig(kinematics=_arm(), force_n=10.0, max_force_n=15.0)
    ctrl, log = _simulate(lambda x: 0.0 if x < 0.05 else 0.03, config=cfg)  # a wall-like step up
    assert ctrl.status == "aborted" and any(e.name == "force_limit" for e in ctrl.events)


def test_config_is_validated_and_the_registry_builds_it():
    with pytest.raises(ValueError):
        SurfaceFollowingConfig(kinematics=_arm(), force_n=10.0, max_force_n=5.0)
    with pytest.raises(ValueError):
        SurfaceFollowingController(_path(), SurfaceFollowingConfig())  # no kinematics
    spec = controller("surface_following_controller")
    built = spec.build(_path(), config=SurfaceFollowingConfig(kinematics=_arm()))
    assert isinstance(built, SurfaceFollowingController) and built.status == "running"
