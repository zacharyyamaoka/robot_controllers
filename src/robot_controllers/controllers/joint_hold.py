"""Joint hold: stay at a pose with the board's PD plus the gravity torque of a feed-forward model (CONTRACT
amendment 15, §15.1).

    from robot_controllers.controllers.joint_hold import JointHoldConfig, JointHoldController, hold_command

    hold = JointHoldController(pose, JointHoldConfig(feedforward=gravity, stiffness_nm_rad=700.0))
    command, defines = hold.tick(joint_state, dt)          # the same command every tick
    command = hold_command(names, pose_rad, config)        # the pure function it runs

The law, per joint:

    position = pose    velocity = 0    feedforward = feedforward(pose, 0, 0)    stiffness, damping = the config's

WHY no integrator (Zach, 2026-11-13: the real arm is PD + feed-forward only; fix a steady error "with homing, FF
or stiffness"): the controller keeps no state at all, so a standing error can never wind anything up. What holds
the joint against gravity is the model's torque; what the model misses is held by the spring, so the steady error
is (model error + dry friction) / stiffness. `ServoCommand` has no integral field either.

WHY the feed-forward at the pose and not at the measured joint: at the pose it is a constant, so a noisy or late
measurement never moves the torque (no loop through the bus delay), and the command is the same every tick.

It is a hold, not a move: build it at the pose the joint is at (the end of the trajectory that brought it
there). Built far from the joint it is a step into the board's PD.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState

from robot_controllers.controllers._sampling import PerJoint, check_dt, normalize_per_joint, param, per_joint
from robot_controllers.core import Status
from robot_controllers.models import FeedforwardModel


@dataclass(frozen=True)
class JointHoldConfig:
    """Parameters of the joint hold controller. Per-joint values follow the pose's `name` order; a single value
    applies to every joint."""

    feedforward: FeedforwardModel | None = param(
        None,
        "",
        "Feed-forward model ff(q, qd, qdd) -> tau, a pure function; the hold sends its static part, "
        "ff(pose, 0, 0), the torque that carries the weight at the pose. None = no feed-forward.",
    )
    stiffness_nm_rad: PerJoint | None = param(
        None, "N·m/rad", "Position gain sent with every command; None = the board's configured gain."
    )
    damping_nm_s_rad: PerJoint | None = param(
        None, "N·m·s/rad", "Velocity gain sent with every command; None = the board's configured gain."
    )
    max_effort_nm: PerJoint | None = param(
        None, "N·m", "Torque cap sent with every command; None = the board's own cap."
    )

    def __post_init__(self) -> None:
        if self.feedforward is not None and not callable(self.feedforward):
            raise TypeError("feedforward must be a function (q, qd, qdd) -> tau, or None")
        for name in ("stiffness_nm_rad", "damping_nm_s_rad", "max_effort_nm"):
            object.__setattr__(self, name, normalize_per_joint(getattr(self, name), name, allow_none=True))


def hold_command(
    joint_names: Sequence[str], pose_rad: Any, config: JointHoldConfig | None = None
) -> ServoCommand:
    """The command that holds `joint_names` at `pose_rad` (rad): the whole law, a pure function. Equal inputs
    give equal commands; `pose_rad` is never written."""
    config = config if config is not None else JointHoldConfig()
    names = tuple(str(name) for name in joint_names)
    pose = np.array(pose_rad, dtype=np.float64)
    if pose.shape != (len(names),):
        raise ValueError(f"pose_rad has shape {pose.shape} for {len(names)} joints {names}")
    if not np.all(np.isfinite(pose)):
        raise ValueError(f"the pose to hold must be finite, got {pose.tolist()}")
    zeros = np.zeros(len(names))
    feedforward = None
    if config.feedforward is not None:
        feedforward = np.array(config.feedforward(pose.copy(), zeros.copy(), zeros.copy()), dtype=np.float64)
        if feedforward.shape != pose.shape or not np.all(np.isfinite(feedforward)):
            raise ValueError(f"feedforward(pose, 0, 0) must be one finite torque per joint, got {feedforward!r}")
    return ServoCommand(
        name=names,
        position=pose,
        velocity=zeros,
        feedforward_effort=feedforward,
        stiffness=per_joint(config.stiffness_nm_rad, names, "stiffness_nm_rad"),
        damping=per_joint(config.damping_nm_s_rad, names, "damping_nm_s_rad"),
        max_effort=per_joint(config.max_effort_nm, names, "max_effort_nm"),
    )


class JointHoldController:
    """`JointHoldController(pose, config)`: hold the joints of a robot_msgs `JointState` at its positions.

    A `Controller` (`tick(state, dt) -> (ServoCommand, defines)`). It never finishes (`status` stays
    `running`) and keeps no state: the command is computed once, at build, and sent on every tick. The measured
    state is only checked to carry the held joints (it may carry more; they are selected by name).
    """

    status: Status

    def __init__(self, pose: JointState, config: JointHoldConfig | None = None) -> None:
        if not isinstance(pose, JointState):
            raise TypeError(f"expected a robot_msgs JointState to hold, got {type(pose).__name__}")
        self.config = config if config is not None else JointHoldConfig()
        self.joint_names: tuple[str, ...] = tuple(pose.name)
        self.command = hold_command(self.joint_names, pose.position, self.config)
        self.status = "running"

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict[str, float]]:
        check_dt(dt)
        missing = [name for name in self.joint_names if name not in state.name]
        if missing:
            raise KeyError(f"the joint state has no {missing}; it carries {tuple(state.name)}")
        return self.command, {}

    def diagnostics(self) -> dict[str, float | str]:
        return {"law": "pd_plus_feedforward", "integrator": "none"}
