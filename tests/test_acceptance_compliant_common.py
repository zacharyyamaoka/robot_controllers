"""Shared builders for the compliant-trajectory acceptance tests (tests/test_acceptance_compliant_*.py), CONTRACT
amendment 9.

Written by the ruler author on 2026-12-02 BEFORE the build and read-only to the builder: a test the builder cannot
pass is reported FAIL, never edited. This module holds no tests; it shares the ruler's prefix only.

Zach, 2026-12-02: "Concretely I think this is just about having another controller we can use beside the JTC. And
then we can have JointTrajectory Type that aloows for these stiffness information to be added. That bigger type of
message we can always reduce to the normal joint trajectory one." / "we want to protect our gear boxes.. so like
what is the maximum force mabye the joints are feeling? the normal contact force is good to proect the obejcts in
contact."
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.std import Header
from robot_msgs.trajectory import JointTrajectory

JOINTS = ("shoulder", "elbow", "wrist")


def study_round() -> int:
    """`bench.touch.STUDY_ROUND` (CONTRACT §9.11): 1 on a round-1 build (no constant, or the module not importable),
    2 once round 2 is built. Added by the round-2 ruler (2026-12-02)."""
    try:
        from robot_controllers.bench import touch
    except Exception:  # noqa: BLE001 - before the build, or without MuJoCo: round 1's tests decide
        return 1
    return int(getattr(touch, "STUDY_ROUND", 1))


def round_1_only(replacement: str):
    """A round-1 test that pins round-1 constants: it runs on a round-1 build and skips on a round-2 one, naming the
    round-2 test that replaces it (CONTRACT §9.11.9)."""
    import pytest

    return pytest.mark.skipif(study_round() >= 2, reason=f"round 1 only (CONTRACT §9.11): superseded by {replacement}")
PERIOD_S = 0.02  # the five-bar's host rate, 50 Hz


def compliant_type():
    """robot_msgs' CompliantJointTrajectory, imported late so collection works before it is built."""
    from robot_msgs.trajectory import CompliantJointTrajectory

    return CompliantJointTrajectory


def wavy(duration_s: float = 1.2, step_s: float = 0.007, phase: float = 0.0, joints=JOINTS) -> JointTrajectory:
    """A smooth three-joint trajectory with velocities and effort, on an odd sample grid."""
    times = np.round(np.arange(0.0, duration_s + step_s / 2, step_s), 12)
    positions = np.column_stack(
        [0.1 + 0.3 * np.sin(2 * times + phase), -0.2 + 0.1 * times**2, 0.4 * np.cos(3 * times + phase)]
    )
    velocities = np.column_stack(
        [0.6 * np.cos(2 * times + phase), 0.2 * times, -1.2 * np.sin(3 * times + phase)]
    )
    effort = np.column_stack([0.5 + 0.1 * times, -0.3 + 0.0 * times, 0.05 * np.sin(times)])
    return JointTrajectory(
        t=times, joint_names=joints, positions=positions, velocities=velocities, effort=effort,
        header=Header(stamp=0.0, frame_id="base_link"),
    )


def columns_for(trajectory: JointTrajectory, *, nan_cell: bool = False) -> dict[str, np.ndarray]:
    """Stiffness, damping and max_effort that differ per joint and per sample (so a dropped column, a mis-ordered
    joint or a held value changes a number), optionally with one NaN cell."""
    n = len(trajectory)
    ramp = np.linspace(0.0, 1.0, n)[:, None]
    stiffness = np.array([40.0, 25.0, 8.0])[None, :] * (1.0 - 0.7 * ramp)
    damping = np.array([1.2, 0.8, 0.1])[None, :] * (1.0 - 0.45 * ramp)
    max_effort = np.array([6.0, 4.0, 0.9])[None, :] * (1.0 - 0.5 * ramp) + 0.01
    if nan_cell:
        stiffness = stiffness.copy()
        stiffness[n // 3 :, 2] = np.nan  # the wrist at its board default from a third of the way on
    return {"stiffness": stiffness, "damping": damping, "max_effort": max_effort}


def measured(position=(0.1, -0.2, 0.4), joints=JOINTS) -> JointState:
    return JointState(name=joints, position=np.asarray(position, dtype=float), velocity=np.zeros(len(joints)))


DTS = (0.02, 0.023, 0.017, 0.0, 0.04, 0.0105, 0.019, 0.02, 0.031)  # late, early, a repeat (0) and a skipped tick


def jittered(k: int) -> float:
    return DTS[k % len(DTS)]


def same_command(a: ServoCommand, b: ServoCommand) -> bool:
    """Field for field, NaN equal to NaN, None equal only to None (robot_msgs' array-aware ==)."""
    return a == b


# ── the five-bar's free flight, recorded BEFORE the build ─────────────────────────────────────────────────────


def fivebar_free_flight_digest() -> str:
    """sha256 over a scripted, open-loop FivebarPlant episode with an empty Scene: 0.6 s at 50 Hz, position + velocity
    + gravity feed-forward commands, a mid-run stiffness / damping / cap change on two joints. Hashes t, q, qd, tau,
    tool_pos, contact_force, in_contact and at_cap rounded to 1e-10 (the plant's own record; keys a builder may add
    are not part of it)."""
    from robot_controllers.bench.fivebar import FivebarFeedforward, FivebarPlant
    from robot_controllers.bench.types import HostTiming, Scene

    plant = FivebarPlant()
    timing = HostTiming(rate_hz=50.0, include_compute=False)
    plant.reset(Scene(), 0, timing=timing, duration_s=0.6)
    gravity = FivebarFeedforward("gravity")
    start = np.asarray(plant.start_q, dtype=float)
    names = plant.joint_names
    for k in range(30):
        wake = k * 0.02
        plant.advance(wake)
        plant.read()
        phase = 2.0 * math.pi * wake / 0.6
        offset = np.array([0.05, -0.04, 0.06, 0.08, -0.05, 0.1]) * math.sin(phase)
        rate = np.array([0.05, -0.04, 0.06, 0.08, -0.05, 0.1]) * math.cos(phase) * 2.0 * math.pi / 0.6
        target = start + offset
        stiffness = damping = max_effort = None
        if k >= 15:  # the second half: two joints' gains and one cap changed, the rest at their board default
            stiffness = np.array([np.nan, 20.0, np.nan, 3.0, np.nan, np.nan])
            damping = np.array([np.nan, 1.0, np.nan, 0.05, np.nan, np.nan])
            max_effort = np.array([np.nan, 8.0, np.nan, np.nan, np.nan, np.nan])
        plant.write(
            ServoCommand(
                name=names, position=target, velocity=rate,
                feedforward_effort=gravity(target, np.zeros(6), np.zeros(6)),
                stiffness=stiffness, damping=damping, max_effort=max_effort,
                header=Header(stamp=wake),
            )
        )
    plant.advance(0.6)
    samples = plant.samples()
    digest = hashlib.sha256()
    for key in ("t", "q", "qd", "tau", "tool_pos", "contact_force", "in_contact", "at_cap"):
        values = np.asarray(samples[key])
        if values.dtype.kind == "f":
            values = np.round(values, 10) + 0.0  # + 0.0 folds -0.0 into 0.0
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()
