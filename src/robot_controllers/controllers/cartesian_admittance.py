"""Cartesian admittance: track a tool pose, except along one axis where a set force is held instead of a position.

Zach, 2026-12-01: *"drag your hand along the surface like a spring"*, *"not position control along the surface
normal — keep a set normal force"*; and then (same day) *"the impedance/admittance force controller is a separate,
general thing many tasks can use; follow surface is one particular skill that uses it"*. So this module is only the
law. It knows nothing about surfaces, edges, approaches or paths: a skill (robot_skills `follow_surface`) drives it
setpoint by setpoint and owns those.

The law (hybrid force/motion control in admittance form, the way a UR's own `force_mode` works on a stiff
position-controlled arm; Raibert & Craig 1981 select the axes, Hogan 1985 / Villani & De Schutter 2008 the admittance):

- **Force axis** `n` (unit, world, pointing out of what the tool presses on): the commanded coordinate along n moves at
  `v_n = (f - f_set) / D + v_ref·n`, f the measured force along n (the tared wrist F/T, low-passed), clipped to
  [-max_approach_speed, +max_retreat_speed] and to an optional floor. No position spring on that axis: the steady state
  is f = f_set wherever the contact is.
- **Every other axis = position**: the tool point tracks the reference's projection off n, and its orientation, through
  damped-least-squares differential IK on the joint reference.
- **Output**: joint position + velocity reference to the board's own PD, plus `config.feedforward` (gravity).
- **No force axis** (`axis=None`): plain Cartesian position tracking (the approach legs, the lifts).
- **Force sensing**: `observe_wrench(wrench)` (CONTRACT amendment 6) - the tool's external wrench, tool frame, raw;
  tared for `tare_s` at the start, as `zero_ftsensor()` does on a UR.

Two ways to use it:

    ctrl = CartesianAdmittanceController(pose_trajectory, config)       # the registry box: PoseTrajectory -> ServoCommand
    command, _ = ctrl.tick(state, dt)            # the trajectory in time; force along config.force_axis if set

    ctrl.command(state, dt, AdmittanceSetpoint(position, velocity, rotation, axis=n, force_n=10.0))   # a skill drives it
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.geometry import Wrench
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import PoseTrajectory

from robot_controllers.controllers._sampling import JointSelector, check_dt, param
from robot_controllers.core import Status

Kinematics = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]
"""q (n,) -> (position (3,), rotation (3, 3), jacobian (6, n)) of the tool point in the world frame; the jacobian's rows
are the linear then the angular velocity. Pure: no state, the input never written."""

Feedforward = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""ff(q, qd, qdd) -> tau, as CONTRACT §3.1 (`FeedforwardModel`)."""


@dataclass(frozen=True)
class AdmittanceSetpoint:
    """One tick's goal. `axis` None = position on every axis; else force `force_n` along the unit `axis` (world, out of
    the contact) and position on the rest. `floor_m`: the commanded coordinate along `axis` never goes below it."""

    position: np.ndarray
    velocity: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray | None = None
    force_n: float = 0.0
    floor_m: float | None = None
    max_approach_speed_m_s: float | None = None  # None = the config's


@dataclass(frozen=True)
class CartesianAdmittanceConfig:
    """Parameters of the Cartesian admittance controller (SI). `kinematics` and `feedforward` are the arm's pure models,
    injected (CONTRACT §3.1): the controller imports no robot model."""

    kinematics: Kinematics | None = param(None, "", "q -> (tool position, rotation, 6×n jacobian), world frame.")
    feedforward: Feedforward | None = param(None, "", "Gravity (or rigid-body) feed-forward ff(q, qd, qdd).")
    force_axis: tuple[float, float, float] | None = param(
        None, "", "For tick(): the world axis (out of the contact) force is held along; None = pure position.")
    force_n: float = param(10.0, "N", "For tick(): the set force along force_axis.")
    # WHY 800: on the UR5e bench a 10 N slide's force RMS error is 2.4 N at 3000, 1.0 N at 800 and 0.7 N at 400, and
    # 800 holds the same on a 3x stiffer and a 2x softer surface (sweep 2026-12-01): half the fastest tried
    damping_n_s_m: float = param(
        800.0, "N·s/m", "D: speed along the force axis = force error / D. Lower is faster and less stable.")
    max_approach_speed_m_s: float = param(0.02, "m/s", "Most the force axis may move into the contact per second.")
    max_retreat_speed_m_s: float = param(0.03, "m/s", "Most the force axis may move out of the contact per second.")
    max_force_n: float = param(40.0, "N", "Above this (filtered, along the axis) `status` becomes aborted.")
    force_filter_hz: float = param(40.0, "Hz", "First-order low-pass on the measured force.")
    tare_s: float = param(0.1, "s", "Hold still and average the F/T for this long before anything moves.")
    ik_gain: float = param(0.5, "", "Fraction of the joint reference's pose error closed per tick.")
    ik_damping: float = param(1e-3, "", "Damped least-squares λ² of the differential IK.")

    def __post_init__(self) -> None:
        if self.force_axis is not None:
            axis = np.asarray(self.force_axis, dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
                raise ValueError(f"force_axis must be a non-zero 3-vector or None, got {self.force_axis!r}")
            object.__setattr__(self, "force_axis", tuple(float(v) for v in axis / np.linalg.norm(axis)))
        for name in ("damping_n_s_m", "max_approach_speed_m_s", "max_retreat_speed_m_s", "max_force_n",
                     "force_filter_hz"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if self.force_axis is not None and self.max_force_n <= self.force_n:
            raise ValueError("max_force_n must be above force_n")


def rotvec(rotation: np.ndarray) -> np.ndarray:
    """The rotation vector of a 3×3 rotation (axis × angle), small-angle safe."""
    cos = (np.trace(rotation) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, cos)))
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if angle < 1e-6:
        return 0.5 * skew
    if math.pi - angle < 1e-6:  # a half turn: the axis from the symmetric part
        axis = np.sqrt(np.maximum(np.diag(rotation) + 1.0, 0.0) / 2.0)
        return angle * axis / max(np.linalg.norm(axis), 1e-12)
    return angle / (2.0 * math.sin(angle)) * skew


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class CartesianAdmittanceController:
    """The law in the module docstring. Built as `CartesianAdmittanceController(trajectory, config)` (the registry's
    `PoseTrajectory → ServoCommand` box; `trajectory` may be None for a driver that only calls `command`).

    Each tick: `observe_wrench(wrench)` first when an F/T is wired, then `tick(state, dt)` (the trajectory in time) or
    `command(state, dt, setpoint)` (a skill's setpoint). Read back: `force_along(axis)`, `world_force`, `tool_pose(q)`,
    `tared`, `diagnostics()`.
    """

    status: Status

    def __init__(self, trajectory: PoseTrajectory | None = None, config: CartesianAdmittanceConfig | None = None,
                 joint_names: tuple[str, ...] | None = None) -> None:
        self.config = config if config is not None else CartesianAdmittanceConfig()
        if self.config.kinematics is None:
            raise ValueError("CartesianAdmittanceConfig.kinematics is required (the arm's pure FK + jacobian)")
        self.trajectory = trajectory
        self.status = "running"
        self.message = ""
        self._names = tuple(joint_names) if joint_names is not None else None
        self._selector: JointSelector | None = None
        self._time = 0.0
        self._clock = 0.0
        self._q_ref: np.ndarray | None = None
        self._h_cmd: float | None = None  # the commanded coordinate along the force axis
        self._axis: np.ndarray | None = None
        self._tare_sum = np.zeros(6)
        self._tare_count = 0
        self._tare: np.ndarray | None = None
        self._raw: np.ndarray | None = None
        self._force_world = np.zeros(3)
        self._rotation = np.eye(3)
        self._last: dict[str, float] = {}
        if trajectory is not None:
            if len(trajectory) < 2:
                raise ValueError("the trajectory needs at least two samples")
            self._t = np.asarray(trajectory.t, float)
            self._p = np.asarray(trajectory.positions, float)
            self._r = [quat_xyzw_to_matrix(q) for q in trajectory.orientations]

    # ── sensing ──
    def observe_wrench(self, wrench: Wrench | np.ndarray) -> None:
        """The external wrench on the tool (force N, torque N·m) in the tool frame, as the F/T reads it (untared)."""
        array = wrench.as_array() if isinstance(wrench, Wrench) else np.asarray(wrench, dtype=float).reshape(6)
        self._raw = array.astype(float)

    @property
    def tared(self) -> bool:
        return self._tare is not None

    @property
    def world_force(self) -> np.ndarray:
        """The filtered external force on the tool, world frame (N); zero until tared."""
        return self._force_world.copy()

    def force_along(self, axis: np.ndarray) -> float:
        return float(np.asarray(axis, float) @ self._force_world)

    def tool_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, r, _ = self.config.kinematics(np.asarray(q, float))
        return p, r

    def _sense(self, q: np.ndarray, dt: float) -> None:
        _, rotation, _ = self.config.kinematics(q)
        self._rotation = rotation
        if self._raw is None:
            return
        if self._tare is None:
            self._tare_sum += self._raw
            self._tare_count += 1
            if self._time + 1e-12 >= self.config.tare_s:
                self._tare = self._tare_sum / self._tare_count
            return
        raw_world = rotation @ (self._raw[:3] - self._tare[:3])
        alpha = 1.0 - math.exp(-2.0 * math.pi * self.config.force_filter_hz * dt) if dt > 0 else 1.0
        self._force_world = self._force_world + alpha * (raw_world - self._force_world)

    # ── the law ──
    def _q(self, state: JointState) -> np.ndarray:
        if self._names is None:
            self._names = tuple(state.name)
        if self._selector is None:
            self._selector = JointSelector(self._names)
        return np.asarray(self._selector.positions(state), dtype=float)

    def command(self, state: JointState, dt: float, setpoint: AdmittanceSetpoint) -> tuple[ServoCommand, dict]:
        """One tick toward `setpoint`. Before the tare completes, the reference holds where the arm is."""
        c = self.config
        dt = check_dt(dt)
        self._time += dt
        q = self._q(state)
        if self._q_ref is None:
            self._q_ref = q.copy()
        self._sense(q, dt)
        position = np.asarray(setpoint.position, float)
        velocity = np.asarray(setpoint.velocity, float)
        rotation = np.asarray(setpoint.rotation, float)
        if self._tare is None and self._raw is not None:  # hold still while taring
            p_ref, r_ref, _ = c.kinematics(self._q_ref)
            position, velocity, rotation = p_ref, np.zeros(3), r_ref
            setpoint = AdmittanceSetpoint(position, velocity, rotation)
        force = 0.0
        if setpoint.axis is None:
            self._axis, self._h_cmd = None, None
            target_p, target_v = position, velocity
        else:
            n = np.asarray(setpoint.axis, float)
            n = n / np.linalg.norm(n)
            if self._axis is None or float(n @ self._axis) < 0.999:  # a new axis starts from where the reference is
                p_ref, _, _ = c.kinematics(self._q_ref)
                self._h_cmd = float(n @ p_ref)
            self._axis = n
            force = self.force_along(n)
            # WHY force, not position, along the axis (Zach): the coordinate is whatever gives the set force
            v_n = (force - setpoint.force_n) / c.damping_n_s_m + float(n @ velocity)
            down = setpoint.max_approach_speed_m_s or c.max_approach_speed_m_s
            v_n = min(max(v_n, -down), c.max_retreat_speed_m_s)
            if setpoint.floor_m is not None and self._h_cmd + v_n * dt < setpoint.floor_m:
                v_n = max(0.0, (setpoint.floor_m - self._h_cmd) / dt) if dt > 0 else 0.0
            self._h_cmd += v_n * dt
            off_axis = position - n * float(n @ position)
            target_p = off_axis + n * self._h_cmd
            target_v = velocity - n * float(n @ velocity) + n * v_n
            if force > c.max_force_n and self.status != "aborted":
                self.status = "aborted"
                self.message = f"force {force:.1f} N along the axis over the {c.max_force_n:.0f} N limit"
        out = self._render(q, target_p, target_v, rotation, dt)
        self._last = {"force_n": force, "axis_cmd_m": math.nan if self._h_cmd is None else self._h_cmd,
                      "tared": float(self.tared)}
        return out, {}

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict]:
        """The registry face: the trajectory in time (its clock starts after the tare), force along config.force_axis."""
        if self.trajectory is None:
            raise RuntimeError("built without a trajectory: drive it with command(state, dt, setpoint)")
        c = self.config
        if self.tared or self._raw is None:
            self._clock += check_dt(dt)
        t = self._t
        time = min(max(self._clock, t[0]), t[-1])
        i = min(int(np.searchsorted(t, time, side="right")) - 1, len(t) - 2)
        w = (time - t[i]) / (t[i + 1] - t[i])
        position = (1.0 - w) * self._p[i] + w * self._p[i + 1]
        velocity = (self._p[i + 1] - self._p[i]) / (t[i + 1] - t[i]) if self._clock < t[-1] else np.zeros(3)
        rotation = self._r[i] if w < 0.5 else self._r[i + 1]
        if self._clock >= t[-1] and self.status == "running":
            self.status = "done"
            self.message = "trajectory ended; holding its last pose (and force)"
        axis = None if c.force_axis is None else np.asarray(c.force_axis)
        return self.command(state, dt, AdmittanceSetpoint(position, velocity, rotation, axis, c.force_n))

    def _render(self, q: np.ndarray, target_p: np.ndarray, target_v: np.ndarray, target_r: np.ndarray,
                dt: float) -> ServoCommand:
        c = self.config
        q_ref = self._q_ref
        p, r, jac = c.kinematics(q_ref)
        error = np.concatenate([target_p - p, rotvec(target_r @ r.T)])
        twist = np.concatenate([target_v, np.zeros(3)])
        jjt = jac @ jac.T + c.ik_damping * np.eye(6)
        # WHY two solves: the velocity sent to the board is the reference's own (feed-forward); the pose-error
        # correction only moves the reference, so it never shows up as a velocity spike on the boards
        both = jac.T @ np.linalg.solve(jjt, np.column_stack([twist, c.ik_gain * error]))
        qd_ref, correction = both[:, 0], both[:, 1]
        self._q_ref = q_ref + qd_ref * dt + correction
        ff = (np.asarray(c.feedforward(q, np.zeros_like(q), np.zeros_like(q)), dtype=float)
              if c.feedforward is not None else np.zeros_like(q))
        return ServoCommand(name=self._names, position=self._q_ref.copy(), velocity=qd_ref, feedforward_effort=ff)

    def diagnostics(self) -> dict[str, float | str]:
        return {**self._last, "status_message": self.message}
