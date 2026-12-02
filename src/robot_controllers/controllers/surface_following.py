"""Force-controlled surface following: slide the tool along a surface at a set normal force, and name a surface
step when the surface ends.

Zach, 2026-12-01: *"drag your hand along the surface like a spring"* (as scrubbing robots do), *"not position
control along the surface normal — keep a set normal force"* while moving tangentially; and inside the controller
*"surface step detection"*: smooth or continuous surface is fine, a step (the surface ends or drops away: a jump in
height and a loss of force) is a named event, after which the controller stops chasing the surface downward
instead of falling.

The box is `PoseTrajectory → ServoCommand`: the input is the tool's path. Along the surface normal the path's
height is only where the approach starts; once in contact the normal axis is force-controlled and the path's
tangential part is tracked in time (its clock starts at first contact).

The law (hybrid force/motion control in admittance form, the way a UR's own `force_mode` works on a stiff
position-controlled arm; Raibert & Craig 1981 select the axes, Hogan 1985 / Villani & De Schutter 2008 the
admittance):

- **Normal axis = force.** The commanded height h moves at `v_n = (f - f_set) / D` (m/s), f the measured
  normal force (N, the tared wrist F/T, low-passed), D the admittance damping (N·s/m): a virtual damper driven by
  the force error. There is no position spring on this axis, so the steady state is f = f_set on any height.
  `v_n` gets the surface model's slope as a feed-forward (`slope · v_t`) so a sloped surface is followed without
  a force error, and is clipped to [-search speed, +lift speed].
- **Tangential axes and orientation = position.** The tool point tracks the path's tangential projection and the
  path's orientation through damped-least-squares differential IK on the joint reference.
- **Output.** Joint position + velocity reference to the board's own PD (stiff), plus the gravity feed-forward
  (`config.feedforward`). So the arm is a stiff position servo and the force loop sits on top of it, which is what
  a UR5e (servoj at 500 Hz) can run.
- **Force sensing.** The tool-flange F/T sensor (a UR5e e-Series has one built in), given each tick through
  `observe_wrench` (CONTRACT amendment 6): the external wrench on the tool, tool frame. The controller tares it
  for `tare_s` at the start, holding still, as `zero_ftsensor()` does on a UR.

The step detector (`SurfaceStepDetector`, also usable on its own) keeps a running least-squares line of the
contact height over the last `window_m` of travel (only samples with the force near its set point). A **step
down** is flagged when the force has been below `loss_fraction · f_set` for `debounce_s` AND the tool has gone
more than `step_tolerance_m` below the fitted surface. A **step up** is the mirror: force above
`rise_fraction · f_set` and the tool more than the tolerance above the fit. A smooth slope or crown moves the
fit with it and never trips. The edge is reported where good contact was last seen, plus the tool's contact
half-length along the direction of travel (`tip_extent_m`, known from the tool's geometry).

Bounded drop: in contact-following the commanded height never goes below the fitted surface minus `max_drop_m`
(a virtual floor that holds even before the detector fires); after a step the tangential motion stops and the
tool lifts to `retract_m` above the last surface height and holds (`status = "done"`).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.geometry import Wrench
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import PoseTrajectory

from robot_controllers.controllers._sampling import JointSelector, check_dt, param
from robot_controllers.core import Status

Kinematics = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]
"""q (n,) -> (position (3,), rotation (3, 3), jacobian (6, n)) of the tool point in the world frame; the
jacobian's rows are the linear then the angular velocity. Pure: no state, the input never written."""

Feedforward = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""ff(q, qd, qdd) -> tau, as CONTRACT §3.1 (`FeedforwardModel`)."""

Phase = Literal["tare", "approach", "follow", "step_hold", "end_hold", "abort_hold"]
PHASES: tuple[str, ...] = ("tare", "approach", "follow", "step_hold", "end_hold", "abort_hold")
PHASE_CODE = {name: index for index, name in enumerate(PHASES)}


@dataclass(frozen=True)
class SurfaceEvent:
    """A named event the controller raised: `surface_contact`, `surface_step` (kind `down` or `up`),
    `path_end` or `force_limit`. `time_s` is controller time (the sum of dt since construction)."""

    name: str
    time_s: float
    payload: dict[str, Any] = field(default_factory=dict)


# ── the step detector (pure numpy; also used by calibration routines on a recorded trace) ─────────────────────


@dataclass(frozen=True)
class StepDetectorConfig:
    force_n: float = param(10.0, "N", "The set normal force the trace is pressed at.")
    window_m: float = param(0.03, "m", "Travel over which the running surface line is fitted.")
    min_points: int = param(15, "", "Good-contact samples needed before the fit is trusted.")
    step_tolerance_m: float = param(
        0.003, "m", "Height off the fitted surface that counts as a step (with the force condition)."
    )
    loss_fraction: float = param(0.3, "", "Force below this fraction of the set force counts as lost contact.")
    rise_fraction: float = param(2.5, "", "Force above this fraction of the set force counts as a step up.")
    good_band: tuple[float, float] = param(
        (0.5, 2.0), "", "Force band (fractions of the set force) a sample must be in to enter the surface fit."
    )
    debounce_s: float = param(0.01, "s", "How long both conditions must hold before the step is named.")
    tip_extent_m: float = param(
        0.0, "m", "The tool's contact half-length along the travel: the edge is this far past the last good contact."
    )


class SurfaceStepDetector:
    """A running surface model along one travel coordinate s, and the step rule (module docstring).

    `update(t, s, h, f)` takes the time (s), the travel coordinate (m), the tool's height along the surface
    normal (m) and the normal force (N); it returns a `SurfaceEvent` once, when a step is named, else None.
    """

    def __init__(self, config: StepDetectorConfig | None = None) -> None:
        self.config = config or StepDetectorConfig()
        self._window: deque[tuple[float, float]] = deque()
        self._sums = np.zeros(5)  # n, Σs, Σh, Σs², Σsh
        self._since: float | None = None
        self._last_good: tuple[float, float, float] | None = None  # (t, s, h)
        self.event: SurfaceEvent | None = None
        self.last_residual_m = math.nan

    def fit(self) -> tuple[float, float] | None:
        """(intercept, slope) of h = a + b·s over the window, or None while it has too few points."""
        n, ss, sh, sss, ssh = self._sums
        if n < self.config.min_points:
            return None
        spread = self._window[-1][0] - self._window[0][0]
        # WHY a level until the window spans half its length: a slope fitted over a few mm of travel (the landing)
        # is noise, and fed forward it drove the tool into the surface at 2x the set force (measured 2026-12-01)
        if abs(spread) < 0.5 * self.config.window_m:
            return float(sh / n), 0.0
        denominator = n * sss - ss * ss
        slope = (n * ssh - ss * sh) / denominator
        return float((sh - slope * ss) / n), float(slope)

    def predict(self, s: float) -> float | None:
        line = self.fit()
        return None if line is None else line[0] + line[1] * s

    @property
    def slope(self) -> float:
        line = self.fit()
        return 0.0 if line is None else line[1]

    @property
    def last_good(self) -> tuple[float, float, float] | None:
        return self._last_good

    def _add(self, s: float, h: float) -> None:
        self._window.append((s, h))
        self._sums += (1.0, s, h, s * s, s * h)
        window = self.config.window_m
        while self._window and abs(s - self._window[0][0]) > window:
            old_s, old_h = self._window.popleft()
            self._sums -= (1.0, old_s, old_h, old_s * old_s, old_s * old_h)

    def update(self, t: float, s: float, h: float, f: float) -> SurfaceEvent | None:
        if self.event is not None:
            return None
        c = self.config
        predicted = self.predict(s)
        good = c.good_band[0] * c.force_n <= f <= c.good_band[1] * c.force_n
        self.last_residual_m = math.nan if predicted is None else h - predicted
        kind = None
        if predicted is not None:
            residual = h - predicted
            if f < c.loss_fraction * c.force_n and residual < -c.step_tolerance_m:
                kind = "down"
            elif f > c.rise_fraction * c.force_n and residual > c.step_tolerance_m:
                kind = "up"
        if kind is None:
            self._since = None
            if good:
                self._add(s, h)
                self._last_good = (t, s, h)
            return None
        if self._since is None:
            self._since = t
        if t - self._since + 1e-12 < c.debounce_s:
            return None
        last_t, last_s, last_h = self._last_good if self._last_good is not None else (t, s, h)
        direction = 1.0 if s >= last_s else -1.0
        surface_h = self.predict(last_s)
        self.event = SurfaceEvent(
            "surface_step",
            t,
            {
                "kind": kind,
                # WHY the last good contact plus the tip's half-length: with the tool held level, contact is
                # lost when the trailing edge of its pad leaves the surface (or the leading edge meets a wall)
                "edge_s_m": last_s + direction * c.tip_extent_m,
                "last_contact_s_m": last_s,
                "last_contact_t_s": last_t,
                "surface_height_m": float(surface_h if surface_h is not None else last_h),
                "height_jump_m": float(h - (surface_h if surface_h is not None else last_h)),
                "detected_s_m": s,
                "force_n": f,
            },
        )
        return self.event


# ── the controller ────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SurfaceFollowingConfig:
    """Parameters of the surface-following controller (SI units). `kinematics` and `feedforward` are the arm's
    pure models, injected (CONTRACT §3.1): the controller imports no robot model."""

    kinematics: Kinematics | None = param(None, "", "q -> (tool position, rotation, 6×n jacobian), world frame.")
    feedforward: Feedforward | None = param(None, "", "Gravity (or rigid-body) feed-forward ff(q, qd, qdd).")
    normal: tuple[float, float, float] = param((0.0, 0.0, 1.0), "", "Surface normal, out of the surface, world.")
    force_n: float = param(10.0, "N", "Set normal force while following.")
    max_force_n: float = param(40.0, "N", "Above this (filtered) the controller aborts and lifts.")
    contact_force_n: float = param(3.0, "N", "Force that counts as first contact on the approach.")
    approach_speed_m_s: float = param(0.02, "m/s", "Descent speed along -normal until first contact.")
    approach_accel_m_s2: float = param(0.2, "m/s²", "Ramp of the approach and the lifts.")
    # WHY 800: on the UR5e bench the 10 N slide's force RMS error is 2.4 N at 3000, 1.0 N at 800 and 0.7 N at 400,
    # and 800 holds the same on a 3x stiffer and a 2x softer surface (sweep 2026-12-01): half the fastest tried
    admittance_damping_n_s_m: float = param(
        800.0, "N·s/m", "D: normal speed = force error / D. Lower is faster and less stable on a stiff surface."
    )
    search_speed_m_s: float = param(0.01, "m/s", "Most the normal reference may descend per second while following.")
    lift_speed_m_s: float = param(0.03, "m/s", "Most the normal reference may rise per second.")
    max_slope: float = param(0.3, "", "Largest surface slope (rise / run) fed forward to the normal axis.")
    max_drop_m: float = param(0.006, "m", "Virtual floor: never commanded below the fitted surface minus this.")
    retract_m: float = param(0.01, "m", "Lift above the last surface height after a step, an abort or the end.")
    force_filter_hz: float = param(40.0, "Hz", "First-order low-pass on the measured normal force.")
    tare_s: float = param(0.1, "s", "Hold still and average the F/T for this long before the approach.")
    ik_gain: float = param(0.5, "", "Fraction of the joint reference's pose error closed per tick.")
    ik_damping: float = param(1e-3, "", "Damped least-squares λ² of the differential IK.")
    detector: StepDetectorConfig = param(
        StepDetectorConfig(), "", "Step-detector parameters (its force_n is set to force_n)."
    )

    def __post_init__(self) -> None:
        normal = np.asarray(self.normal, dtype=float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
            raise ValueError(f"normal must be a non-zero 3-vector, got {self.normal!r}")
        object.__setattr__(self, "normal", tuple(float(v) for v in normal / np.linalg.norm(normal)))
        for name in ("force_n", "max_force_n", "approach_speed_m_s", "admittance_damping_n_s_m",
                     "search_speed_m_s", "lift_speed_m_s", "force_filter_hz"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if self.max_force_n <= self.force_n:
            raise ValueError("max_force_n must be above force_n")
        if self.detector.force_n != self.force_n:
            object.__setattr__(self, "detector", _replace(self.detector, force_n=float(self.force_n)))


def _replace(config: Any, **changes: Any) -> Any:
    import dataclasses

    return dataclasses.replace(config, **changes)


def _rotvec(rotation: np.ndarray) -> np.ndarray:
    """The rotation vector of a 3×3 rotation (axis × angle), small-angle safe."""
    cos = (np.trace(rotation) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, cos)))
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if angle < 1e-6:
        return 0.5 * skew
    return angle / (2.0 * math.sin(angle)) * skew


def _quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class SurfaceFollowingController:
    """Slide along a surface at a set normal force (module docstring). Built as
    `SurfaceFollowingController(path, config)` with `path` a `PoseTrajectory` of the tool in the world frame;
    `config.kinematics` is required. The joint names come from `joint_names` (default: the first state's).

    Each tick: `observe_wrench(wrench)` first (the tool's external wrench, tool frame, raw), then
    `tick(state, dt)`. `events` lists what happened; `diagnostics()` the live values.
    """

    status: Status

    def __init__(self, path: PoseTrajectory, config: SurfaceFollowingConfig | None = None,
                 joint_names: tuple[str, ...] | None = None) -> None:
        self.config = config if config is not None else SurfaceFollowingConfig()
        if self.config.kinematics is None:
            raise ValueError("SurfaceFollowingConfig.kinematics is required (the arm's pure FK + jacobian)")
        if len(path) < 2:
            raise ValueError("the path needs at least two samples")
        self.path = path
        self.status = "running"
        self.message = ""
        self.phase: Phase = "tare"
        self.events: list[SurfaceEvent] = []
        self.detector = SurfaceStepDetector(self.config.detector)
        self._names = tuple(joint_names) if joint_names is not None else None
        self._selector: JointSelector | None = None
        n = np.asarray(self.config.normal, dtype=float)
        self._n = n
        self._tangent_projector = np.eye(3) - np.outer(n, n)
        positions = np.asarray(path.positions, dtype=float)
        self._path_t = np.asarray(path.t, dtype=float)
        self._path_p = positions
        self._path_rotations = [_quat_xyzw_to_matrix(np.asarray(q, float)) for q in path.orientations]
        chord = self._tangent_projector @ (positions[-1] - positions[0])
        length = float(np.linalg.norm(chord))
        self._travel_dir = chord / length if length > 1e-9 else np.zeros(3)
        self._p0 = positions[0].copy()
        self._time = 0.0
        self._path_clock = 0.0
        self._q_ref: np.ndarray | None = None
        self._h_cmd = float(n @ positions[0])
        self._v_n = 0.0
        self._hold_tangent: np.ndarray | None = None
        self._hold_h: float | None = None
        self._tare_sum = np.zeros(6)
        self._tare_count = 0
        self._tare: np.ndarray | None = None
        self._raw_wrench: np.ndarray | None = None
        self._force = 0.0
        self._force_raw = 0.0
        self._last: dict[str, float] = {}

    # ── amendment 6: the wrench a force controller reads beside the joint state ──
    def observe_wrench(self, wrench: Wrench | np.ndarray) -> None:
        """The external wrench on the tool (force N, torque N·m) in the tool frame, as the F/T reads it (untared)."""
        array = wrench.as_array() if isinstance(wrench, Wrench) else np.asarray(wrench, dtype=float).reshape(6)
        self._raw_wrench = array.astype(float)

    def _path_sample(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(position, velocity, rotation) of the path at `time`, the ends held (linear in position)."""
        t = self._path_t
        if time <= t[0]:
            return self._path_p[0], np.zeros(3), self._path_rotations[0]
        if time >= t[-1]:
            return self._path_p[-1], np.zeros(3), self._path_rotations[-1]
        i = int(np.searchsorted(t, time, side="right")) - 1
        span = t[i + 1] - t[i]
        w = (time - t[i]) / span
        position = (1.0 - w) * self._path_p[i] + w * self._path_p[i + 1]
        velocity = (self._path_p[i + 1] - self._path_p[i]) / span
        rotation = self._path_rotations[i] if w < 0.5 else self._path_rotations[i + 1]
        return position, velocity, rotation

    def _measure_force(self, rotation: np.ndarray, dt: float) -> float:
        if self._raw_wrench is None:
            return self._force
        if self._tare is None:
            return 0.0
        world_force = rotation @ (self._raw_wrench[:3] - self._tare[:3])
        # WHY the force along +normal: the surface pushes the tool out of it, so pressing reads positive
        raw = float(self._n @ world_force)
        self._force_raw = raw
        alpha = 1.0 - math.exp(-2.0 * math.pi * self.config.force_filter_hz * dt) if dt > 0 else 1.0
        self._force += alpha * (raw - self._force)
        return self._force

    def _event(self, name: str, **payload: Any) -> None:
        self.events.append(SurfaceEvent(name, self._time, dict(payload)))

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict[str, float]]:
        c = self.config
        dt = check_dt(dt)
        self._time += dt
        if self._names is None:
            self._names = tuple(state.name)
        if self._selector is None:
            self._selector = JointSelector(self._names)
        q = np.asarray(self._selector.positions(state), dtype=float)
        if self._q_ref is None:
            self._q_ref = q.copy()
        position, rotation, _ = c.kinematics(q)
        n = self._n
        h = float(n @ position)
        tangent_now = self._tangent_projector @ position

        # tare: hold still, average the raw wrench (WHY at the start: the gripper's weight in the tool frame is
        # constant while the orientation is, as UR's zero_ftsensor before a force_mode move)
        if self.phase == "tare":
            if self._raw_wrench is not None:
                self._tare_sum += self._raw_wrench
                self._tare_count += 1
            if self._time + 1e-12 >= c.tare_s and self._tare_count:
                self._tare = self._tare_sum / self._tare_count
                self.phase = "approach"
                self._h_cmd = float(n @ self._p0)
        force = self._measure_force(rotation, dt)

        s = float(self._travel_dir @ (position - self._p0))
        target_rotation = self._path_rotations[0]
        tangent_velocity = np.zeros(3)
        tangent_ref = self._tangent_projector @ self._p0
        v_n = 0.0
        if self.phase == "tare":
            v_n = 0.0
        elif self.phase == "approach":
            v_n = max(self._v_n - c.approach_accel_m_s2 * dt, -c.approach_speed_m_s)
            if force >= c.contact_force_n:
                self.phase = "follow"
                self._path_clock = 0.0
                self._h_cmd = h  # WHY from the measured height: the force loop starts where the tool is
                v_n = 0.0
                self._event("surface_contact", height_m=h, force_n=force, s_m=s)
            if force > c.max_force_n:
                self._abort(h, tangent_now, force)
        elif self.phase == "follow":
            self._path_clock += dt
            path_position, path_velocity, target_rotation = self._path_sample(self._path_clock)
            tangent_ref = self._tangent_projector @ path_position
            tangent_velocity = self._tangent_projector @ path_velocity
            event = self.detector.update(self._time, s, h, force)
            # WHY force, not position, along the normal (Zach): the height is whatever gives the set force
            v_n = (force - c.force_n) / c.admittance_damping_n_s_m
            slope = min(max(self.detector.slope, -c.max_slope), c.max_slope)
            v_n += slope * float(self._travel_dir @ tangent_velocity)
            if force < c.detector.loss_fraction * c.force_n:
                v_n = -c.search_speed_m_s  # contact lost: chase the surface down at the search speed (to the floor)
            v_n = min(max(v_n, -c.search_speed_m_s), c.lift_speed_m_s)
            surface = self.detector.predict(s)
            if surface is not None:
                # WHY a floor (Zach: "stops chasing the surface downward"): bounded even before the step is named
                floor = surface - c.max_drop_m
                if self._h_cmd + v_n * dt < floor:
                    v_n = max(0.0, (floor - self._h_cmd) / dt) if dt > 0 else 0.0
            if force > c.max_force_n:
                self._abort(h, tangent_now, force)
            elif event is not None:
                self.events.append(event)
                p = event.payload
                edge_xyz = self._p0 + self._travel_dir * p["edge_s_m"]
                p["edge_xyz_m"] = tuple(float(v) for v in (self._tangent_projector @ edge_xyz + n * p["surface_height_m"]))
                self._hold(tangent_now, p["surface_height_m"] + c.retract_m, "step_hold")
                self.status = "done"
                self.message = (f"surface step ({p['kind']}) at s = {p['edge_s_m'] * 1e3:.1f} mm; "
                                f"holding {c.retract_m * 1e3:.0f} mm above the last surface")
            elif self._path_clock >= self._path_t[-1] - self._path_t[0]:
                self._event("path_end", height_m=h, s_m=s)
                self._hold(tangent_ref, h + c.retract_m, "end_hold")
                self.status = "done"
                self.message = "path ended; lifted and holding"
        if self.phase in ("step_hold", "end_hold", "abort_hold"):
            tangent_ref = self._hold_tangent
            error = self._hold_h - self._h_cmd
            v_n = min(max(error / max(dt, 1e-3), -c.lift_speed_m_s), c.lift_speed_m_s) if dt > 0 else 0.0
            target_rotation = self._path_rotations[0] if self.phase == "abort_hold" else target_rotation
        self._v_n = v_n
        self._h_cmd += v_n * dt

        target_position = tangent_ref + n * self._h_cmd
        target_velocity = tangent_velocity + n * v_n
        command = self._command(q, target_position, target_velocity, target_rotation, dt)
        self._last = {
            "phase": float(PHASE_CODE[self.phase]),
            "force_n": force,
            "force_raw_n": self._force_raw,
            "height_m": h,
            "height_cmd_m": self._h_cmd,
            "s_m": s,
            "surface_fit_m": float(self.detector.predict(s)) if self.detector.fit() is not None else math.nan,
            "residual_m": self.detector.last_residual_m,
            "slope": self.detector.slope,
        }
        return command, {}

    def _abort(self, h: float, tangent_now: np.ndarray, force: float) -> None:
        self._event("force_limit", force_n=force, height_m=h)
        self._hold(tangent_now, h + self.config.retract_m, "abort_hold")
        self.status = "aborted"
        self.message = f"normal force {force:.1f} N over the {self.config.max_force_n:.0f} N limit; lifted"

    def _hold(self, tangent: np.ndarray, height: float, phase: Phase) -> None:
        self._hold_tangent = tangent.copy()
        self._hold_h = float(height)
        self.phase = phase

    def _command(self, q: np.ndarray, target_position: np.ndarray, target_velocity: np.ndarray,
                 target_rotation: np.ndarray, dt: float) -> ServoCommand:
        c = self.config
        q_ref = self._q_ref
        position, rotation, jacobian = c.kinematics(q_ref)
        error = np.concatenate([target_position - position, _rotvec(target_rotation @ rotation.T)])
        twist = np.concatenate([target_velocity, np.zeros(3)])
        jjt = jacobian @ jacobian.T + c.ik_damping * np.eye(6)
        # WHY two solves: the velocity sent to the board is the path's own (feed-forward); the pose-error
        # correction only moves the reference, so it never shows up as a velocity spike on the boards
        both = jacobian.T @ np.linalg.solve(jjt, np.column_stack([twist, c.ik_gain * error]))
        qd_ref, correction = both[:, 0], both[:, 1]
        q_ref = q_ref + qd_ref * dt + correction
        self._q_ref = q_ref
        names = self._names
        ff = (np.asarray(c.feedforward(q, np.zeros_like(q), np.zeros_like(q)), dtype=float)
              if c.feedforward is not None else np.zeros_like(q))
        return ServoCommand(name=names, position=q_ref.copy(), velocity=qd_ref, feedforward_effort=ff)

    def diagnostics(self) -> dict[str, float | str]:
        out: dict[str, float | str] = dict(self._last)
        out["phase_name"] = self.phase
        out["status_message"] = self.message
        return out
