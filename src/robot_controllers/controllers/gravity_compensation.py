"""Gravity compensation: the arm holds the pose it is left at while a model carries its weight, so a hand can
guide it (CONTRACT amendment 15, §15.1).

    from robot_controllers.controllers.gravity_compensation import (
        GravityCompensationConfig, GravityCompensationController, gravity_compensation_tick)

    gc = GravityCompensationController(joints, GravityCompensationConfig(feedforward=gravity))
    command, defines = gc.tick(joint_state, dt)
    gc.diagnostics()["gravity_residual_nm.can11"]      # what the model is missing at this pose, N·m

Zach, 2026-11-27: "basically it just like holds its current position with gravity off ... as the arm moves,
thena that bcomes the new setpoint ... pass in the dynamics models as a pure function ... a fun way to quickly
check like that our static weight models is good".

The law, per joint (the best admissible solution of `/home/bam/gravity_compensation_controller_agent`,
`solutions/S007-report-residual`: S006's drag setpoint with hysteresis plus the residual report):

    feedforward = feedforward(q, 0, 0)                 the model's weight at the MEASURED pose
    position    = setpoint   stiffness, damping = a weak board spring and damper

and the setpoint drags along behind a joint that is being moved: `setpoint = q − clip(q − setpoint, ±band)`.
While the hand pushes, the spring pulls back with at most stiffness × band (about 1 N·m on the pendulum: a
light, constant extra effort); once let go, the joint sits within the band of where it was left and the spring
holds whatever the model misses.

- WHY a joint only drags while it is being moved (faster than `moving_rad_s`): a still joint keeps its setpoint,
  so the slow creep of a wrong model meets the whole spring and can never walk the setpoint away.
- WHY the drag stops only after `still_for_s` below `still_rad_s`: a hand slows at the end of a push and keeps
  pressing; freezing the setpoint right there leaves the spring loaded, and a light joint snaps back on release.
- WHY no integrator (Zach, 2026-11-13: the real arm is PD + feed-forward only): the spring torque that holds the
  model's error is reported (`gravity_residual_nm.<joint>`), never fed back.
- WHY the setpoint latches the first measured pose and never the message's: a stale pose must not pull the arm.

Not for a joint the model is far wrong on: the spring holds at most stiffness × band plus the joint's own
friction; past that the joint moves, and once it moves faster than `moving_rad_s` the setpoint follows it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState

from robot_controllers.controllers._sampling import PerJoint, check_dt, normalize_per_joint, param, per_joint
from robot_controllers.core import Status
from robot_controllers.models import FeedforwardModel

RESIDUAL_PREFIX = "gravity_residual_nm."


@dataclass(frozen=True)
class GravityCompensationConfig:
    """Parameters of the gravity compensation controller. Per-joint values follow the joints' order; a single
    value applies to every joint. The defaults are the 1-DOF pendulum's from the source solution (its UR5e
    gains were 600 / 5 on the big joints and 300 / 0.5 on the wrists)."""

    feedforward: FeedforwardModel | None = param(
        None,
        "",
        "Feed-forward model ff(q, qd, qdd) -> tau, a pure function; the controller sends its static part at "
        "the measured pose, ff(q, 0, 0): the weight. None = no model (a weak spring alone).",
    )
    stiffness_nm_rad: PerJoint = param(
        200.0, "N·m/rad", "The weak spring to the dragged setpoint, sent with every command."
    )
    damping_nm_s_rad: PerJoint = param(0.3, "N·m·s/rad", "The damper sent with every command.")
    band_rad: float = param(
        math.radians(0.3),
        "rad",
        "How far a moving joint may lead its setpoint; the hand feels at most stiffness × band (0.3°).",
    )
    moving_rad_s: float = param(
        0.05, "rad/s", "A joint faster than this is being moved: its setpoint starts to drag."
    )
    still_rad_s: float = param(0.01, "rad/s", "A joint slower than this is still.")
    still_for_s: float = param(0.1, "s", "The drag stops once the joint has been still this long.")
    max_effort_nm: PerJoint | None = param(
        None, "N·m", "Torque cap sent with every command; None = the board's own cap."
    )

    def __post_init__(self) -> None:
        if self.feedforward is not None and not callable(self.feedforward):
            raise TypeError("feedforward must be a function (q, qd, qdd) -> tau, or None")
        for name in ("stiffness_nm_rad", "damping_nm_s_rad"):
            object.__setattr__(self, name, normalize_per_joint(getattr(self, name), name))
        object.__setattr__(
            self, "max_effort_nm", normalize_per_joint(self.max_effort_nm, "max_effort_nm", allow_none=True)
        )
        for name in ("band_rad", "moving_rad_s", "still_rad_s", "still_for_s"):
            value = float(getattr(self, name))
            if not (value >= 0.0 and value != math.inf):
                raise ValueError(f"{name} must be finite and >= 0, got {getattr(self, name)!r}")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class GravityCompensationMemory:
    """What the law carries from one tick to the next, per joint: plain tuples, so it compares and copies."""

    setpoint: tuple[float, ...]  # rad: where the spring pulls to
    dragging: tuple[bool, ...]  # the joint is being moved, so its setpoint follows it
    still_s: tuple[float, ...]  # how long the joint has been slower than still_rad_s


def gravity_compensation_tick(
    memory: GravityCompensationMemory | None,
    q: Any,
    qd: Any,
    dt: float,
    joint_names: Sequence[str],
    config: GravityCompensationConfig | None = None,
) -> tuple[GravityCompensationMemory, ServoCommand]:
    """One tick of the law, a pure function: the memory from the last tick (None on the first: the setpoint
    latches `q`), the measured joints `q` (rad) and `qd` (rad/s) in `joint_names` order and the measured period
    `dt` (s) give the next memory and the command. Nothing handed in is written."""
    config = config if config is not None else GravityCompensationConfig()
    names = tuple(str(name) for name in joint_names)
    q = np.array(q, dtype=np.float64)
    qd = np.array(qd, dtype=np.float64)
    if q.shape != (len(names),) or qd.shape != q.shape:
        raise ValueError(f"q and qd must be one value per joint {names}, got shapes {q.shape} and {qd.shape}")
    if memory is None:
        setpoint = q.copy()
        dragging = np.zeros(len(names), dtype=bool)
        still_s = np.zeros(len(names))
    else:
        setpoint = np.array(memory.setpoint, dtype=np.float64)
        dragging = np.array(memory.dragging, dtype=bool)
        still_s = np.array(memory.still_s, dtype=np.float64)
    dragged = q - np.clip(q - setpoint, -config.band_rad, config.band_rad)
    # drag only joints that are being moved; a still joint keeps its setpoint, so slow creep meets the full spring
    speed = np.abs(qd)
    still_s = np.where(speed < config.still_rad_s, still_s + dt, 0.0)
    dragging = (dragging | (speed > config.moving_rad_s)) & (still_s < config.still_for_s)
    setpoint = np.where(dragging, dragged, setpoint)
    zeros = np.zeros(len(names))
    if config.feedforward is None:
        feedforward = zeros
    else:
        feedforward = np.array(config.feedforward(q.copy(), zeros.copy(), zeros.copy()), dtype=np.float64)
        if feedforward.shape != q.shape:
            raise ValueError(f"feedforward(q, 0, 0) must be one torque per joint, got shape {feedforward.shape}")
    command = ServoCommand(
        name=names,
        position=setpoint,
        velocity=zeros,
        feedforward_effort=feedforward,
        stiffness=per_joint(config.stiffness_nm_rad, names, "stiffness_nm_rad"),
        damping=per_joint(config.damping_nm_s_rad, names, "damping_nm_s_rad"),
        max_effort=per_joint(config.max_effort_nm, names, "max_effort_nm"),
    )
    return (
        GravityCompensationMemory(
            setpoint=tuple(setpoint.tolist()), dragging=tuple(dragging.tolist()), still_s=tuple(still_s.tolist())
        ),
        command,
    )


def gravity_residual_nm(memory: GravityCompensationMemory, q: Any, config: GravityCompensationConfig) -> np.ndarray:
    """The spring torque per joint, stiffness × (setpoint − q) (N·m): while a joint is still, what the model is
    missing at this pose, less whatever dry friction carries (a lower bound, not an estimate)."""
    q = np.asarray(q, dtype=np.float64)
    stiffness = np.broadcast_to(np.asarray(config.stiffness_nm_rad, dtype=np.float64), q.shape)
    return stiffness * (np.asarray(memory.setpoint, dtype=np.float64) - q)


class GravityCompensationController:
    """`GravityCompensationController(joints, config)`: hold the joints named by a robot_msgs `JointState`
    where they are left, with the model carrying the weight.

    A `Controller` (`tick(state, dt) -> (ServoCommand, defines)`); it never finishes. It carries only the
    law's memory between ticks (`gravity_compensation_tick` is the law). The message names the joints; its
    positions are not used: the setpoint latches the first measured pose. The state may carry more joints
    (selected by name) and must carry velocities.
    """

    status: Status

    def __init__(self, joints: JointState, config: GravityCompensationConfig | None = None) -> None:
        if not isinstance(joints, JointState):
            raise TypeError(f"expected a robot_msgs JointState naming the joints, got {type(joints).__name__}")
        self.config = config if config is not None else GravityCompensationConfig()
        self.joint_names: tuple[str, ...] = tuple(joints.name)
        # fail at build, not on the first tick, when a per-joint gain has the wrong length
        per_joint(self.config.stiffness_nm_rad, self.joint_names, "stiffness_nm_rad")
        per_joint(self.config.damping_nm_s_rad, self.joint_names, "damping_nm_s_rad")
        self.memory: GravityCompensationMemory | None = None
        self.status = "running"
        self._keys = tuple(RESIDUAL_PREFIX + name for name in self.joint_names)
        self._residual: dict[str, float] = {}

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict[str, float]]:
        dt = check_dt(dt)
        if state.velocity is None:
            raise ValueError("gravity compensation needs measured joint velocities (JointState.velocity)")
        index = {name: i for i, name in enumerate(state.name)}
        missing = [name for name in self.joint_names if name not in index]
        if missing:
            raise KeyError(f"the joint state has no {missing}; it carries {tuple(state.name)}")
        q = np.array([state.position[index[name]] for name in self.joint_names], dtype=np.float64)
        qd = np.array([state.velocity[index[name]] for name in self.joint_names], dtype=np.float64)
        self.memory, command = gravity_compensation_tick(self.memory, q, qd, dt, self.joint_names, self.config)
        residual = gravity_residual_nm(self.memory, q, self.config)
        self._residual = {key: float(value) for key, value in zip(self._keys, residual, strict=True)}
        return command, {}

    def diagnostics(self) -> dict[str, float | str]:
        """`gravity_residual_nm.<joint>`: the spring torque, reported and never fed back."""
        return dict(self._residual)
