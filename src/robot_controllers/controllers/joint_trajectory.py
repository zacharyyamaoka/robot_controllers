"""Joint trajectory controllers: stream a JointTrajectory to the servo boards' own PD (CONTRACT §2).

Two clocks, one law:

- `JointTrajectoryController` is time-driven (ros2_control's joint_trajectory_controller): its clock adds
  each tick's measured dt and it samples the trajectory there, so a late tick skips ahead and the arm stays
  on schedule. `replace_input` restarts the clock at 0 on the new trajectory ("now" is its t = 0).
- `TapeFeeder` is index-driven (bam_controllers v1, 2026-07-28): tick k sends the sample at
  k x control_period whatever dt says, so a late tick slips the rest of the trajectory, and it refuses a new
  trajectory while running (`NotReplannable`).

Both command the sampled position and velocity with feed-forward = the trajectory's effort (or 0), and leave
stiffness and damping None so the board's configured gains close the loop. After the trajectory ends they
keep commanding its last sample, at rest, with `status == "done"`. The only way to `aborted` is the optional
path tolerance (off by default): the controller then holds where the arm was measured.

`JointTrajectoryController.submit` (CONTRACT amendment 8) is ros2_control's trajectory replacement on top of
that law: a trajectory handed over ahead of time that starts at a time on the active clock, checked against
what the controller will be commanding there and refused as data, with an opt-in blend. With `submit` never
called the law above is commanded bit for bit.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers._sampling import (
    END_TOLERANCE_S,
    JointSelector,
    PerJoint,
    TrajectoryClock,
    TrajectorySampler,
    check_dt,
    normalize_per_joint,
    param,
    per_joint,
)
from robot_controllers.controllers._switching import (
    CROSSING_TOLERANCE_S,
    Fade,
    acceleration_commanded_at,
    commanded_at,
    fade_from,
    overshoot_s,
    sample_held,
    start_mismatch,
)
from robot_controllers.core import Status


class NotReplannable(RuntimeError):
    """A controller refused a new input while it runs (the tape feeder); the bench records `refused`."""


def _normalize_guard_and_cap(config: object) -> None:
    for name in ("path_tolerance_rad", "max_effort_nm"):
        object.__setattr__(config, name, normalize_per_joint(getattr(config, name), name, allow_none=True))


SUBMIT_TOLERANCES = ("continuity_tol_rad", "continuity_tol_rad_s", "start_tolerance_rad")
"""The per-joint config fields that switch on a `submit` check (None = off)."""


@dataclass(frozen=True)
class JointTrajectoryConfig:
    """Parameters of the time-driven joint trajectory controller. Per-joint values follow the trajectory's
    `joint_names` order; a single value applies to every joint."""

    path_tolerance_rad: PerJoint | None = param(
        None,
        "rad",
        "Largest |reference - measured position| before the controller aborts and holds where the arm "
        "is; None = no guard (ros2_control JTC path tolerance).",
    )
    max_effort_nm: PerJoint | None = param(
        None, "N·m", "Torque cap sent with every command; None = the board's own cap."
    )
    # The four below act on `submit` only (CONTRACT amendment 8); None and 0 are off. WHY off by default
    # (Zach, 2026-12-02: "turn on a checker so it will reject if too far away"): each check is the caller's to
    # switch on, and a controller that never gets a submit commands exactly what it did before them.
    continuity_tol_rad: PerJoint | None = param(
        None,
        "rad",
        "submit(at_s=...) refuses a trajectory whose first sample is further than this from the position "
        "the controller will be commanding at at_s; None = not checked.",
    )
    continuity_tol_rad_s: PerJoint | None = param(
        None,
        "rad/s",
        "submit(at_s=...) refuses a trajectory whose first sample is further than this from the velocity "
        "the controller will be commanding at at_s; None = not checked.",
    )
    start_tolerance_rad: PerJoint | None = param(
        None,
        "rad",
        "submit(measured=...) refuses a trajectory whose first sample is further than this from the "
        "measured position (a start from rest); None = not checked.",
    )
    blend_s: float = param(
        0.0,
        "s",
        "How long a submitted trajectory is cross-faded in from what was being commanded (C2 smoothstep); "
        "0 = switch exactly at at_s.",
    )

    def __post_init__(self) -> None:
        _normalize_guard_and_cap(self)
        for name in SUBMIT_TOLERANCES:
            object.__setattr__(self, name, normalize_per_joint(getattr(self, name), name, allow_none=True))
        blend = float(self.blend_s)
        if not (math.isfinite(blend) and blend >= 0.0):
            raise ValueError(f"blend_s must be finite and >= 0 s, got {self.blend_s!r}")
        object.__setattr__(self, "blend_s", blend)


@dataclass(frozen=True)
class TapeFeederConfig:
    """Parameters of the index-driven tape feeder (bam_controllers v1)."""

    control_period_s: float = param(
        0.01,
        "s",
        "The tick period the tape assumes: tick k commands the trajectory at k x control_period_s, "
        "whatever the measured dt. Default 0.01 s = the rack host's 100 Hz (HostTiming's default rate).",
    )
    path_tolerance_rad: PerJoint | None = param(
        None,
        "rad",
        "Largest |reference - measured position| before it aborts and holds where the arm is; None = no "
        "guard. WHY off (v1 defaulted to 0.05 rad): as the JTC, so the comparison isolates the clock.",
    )
    max_effort_nm: PerJoint | None = param(
        None, "N·m", "Torque cap sent with every command; None = the board's own cap."
    )

    def __post_init__(self) -> None:
        period = float(self.control_period_s)
        if not (math.isfinite(period) and period > 0.0):
            raise ValueError(f"control_period_s must be finite and > 0, got {self.control_period_s!r}")
        object.__setattr__(self, "control_period_s", period)
        _normalize_guard_and_cap(self)


@dataclass(frozen=True)
class ToleranceWindow:
    """A stretch of one submitted trajectory with its own path tolerance (ros2_control's per-goal path tolerance,
    FollowJointTrajectory, cut into phases).

    `start_s <= t < end_s` on the submitted trajectory's own clock: its `t` axis, which is the controller's
    `clock_s` from its switch on (t = 0 at its first sample). `tolerance_rad` is a `PerJoint` as the config's
    `path_tolerance_rad` (one value, one per joint in the trajectory's order, or a mapping joint name -> value
    naming every joint); None = no path check inside the window. Checked by `submit`, which refuses a malformed
    window (`bad_tolerance`), so building one never raises.
    """

    start_s: float
    end_s: float
    tolerance_rad: PerJoint | Mapping[str, float] | None


class _Window(NamedTuple):
    """A checked `ToleranceWindow`: finite times, the tolerance one value per joint (None = unchecked)."""

    start_s: float
    end_s: float
    tolerance: np.ndarray | None


@dataclass(frozen=True)
class DwellExit:
    """A rest in one submitted trajectory that may end early: while the controller's clock is in `start_s <= t < end_s`
    (the submitted trajectory's own clock, as `ToleranceWindow`) and `condition` holds on the signals the tick is given,
    the clock jumps to `end_s`. `condition` is robot_msgs' `SignalCondition` (data: signal, op, threshold), e.g. a
    gripper's "closed on something for 40 ms". The trajectory must stand still across the window (`submit` refuses one
    over motion, `bad_dwell_exit`), so the jump moves no joint.

    WHY (Zach, 2026-12-03, pick20 behaviour trees: "open and close the claw as fast as possible"): a close planned as a
    fixed wait waits out its worst case on every grasp; ended on the gripper's own object-detected signal it lasts as
    long as that grasp needs. Prior art: UR's "Move until" and KUKA's interrupt on an input (a guarded wait)."""

    start_s: float
    end_s: float
    condition: Any


class _Exit(NamedTuple):
    start_s: float
    end_s: float
    condition: Any


def _resolve_exits(exits: object, trajectory: JointTrajectory, *, still_tol: float = 1e-9) -> tuple[_Exit, ...]:
    """`DwellExit`s checked against `trajectory`: finite times inside it, end after start, a condition with `holds`, and
    the trajectory still across the window. ValueError naming the bad one. None or empty = ()."""
    if exits is None:
        return ()
    if isinstance(exits, DwellExit) or not isinstance(exits, Sequence) or isinstance(exits, str):
        raise ValueError(f"dwell_exits must be a sequence of DwellExit, got {type(exits).__name__}")
    times = np.asarray(trajectory.t, dtype=float) - float(trajectory.t[0])
    positions = np.asarray(trajectory.positions, dtype=float)
    resolved = []
    for index, exit_ in enumerate(exits):
        field = f"dwell_exits[{index}]"
        if not isinstance(exit_, DwellExit):
            raise ValueError(f"{field} is a {type(exit_).__name__}, not a DwellExit")
        start, end = float(exit_.start_s), float(exit_.end_s)
        if not (math.isfinite(start) and math.isfinite(end) and 0.0 <= start < end <= times[-1] + 1e-9):
            raise ValueError(f"{field} must lie inside the trajectory with start_s < end_s, got [{start!r}, {end!r})")
        if not callable(getattr(exit_.condition, "holds", None)):
            raise ValueError(f"{field}.condition has no holds(signals): give a robot_msgs SignalCondition")
        inside = (times >= start - 1e-9) & (times <= end + 1e-9)
        span = positions[inside]
        if span.size and float(np.max(np.abs(span - span[0]))) > still_tol:
            raise ValueError(f"{field} covers motion (a joint moves {float(np.max(np.abs(span - span[0]))):.3g} in it): "
                             "a dwell exit may only skip a rest")
        resolved.append(_Exit(start, end, exit_.condition))
    return tuple(resolved)


def _resolve_windows(windows: object, joint_names: tuple[str, ...]) -> tuple[_Window, ...]:
    """`ToleranceWindow`s as `_Window`s for these joints; ValueError naming the bad one. None or empty = ()."""
    if windows is None:
        return ()
    if isinstance(windows, ToleranceWindow) or not isinstance(windows, Sequence) or isinstance(windows, str):
        raise ValueError(f"path_tolerance must be a sequence of ToleranceWindow, got {type(windows).__name__}")
    resolved = []
    for index, window in enumerate(windows):
        field = f"path_tolerance[{index}]"
        if not isinstance(window, ToleranceWindow):
            raise ValueError(f"{field} is a {type(window).__name__}, not a ToleranceWindow")
        try:
            start, end = float(window.start_s), float(window.end_s)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{field} has a time that is not a number: {error}") from None
        if not (math.isfinite(start) and math.isfinite(end) and end >= start):
            raise ValueError(f"{field} must have finite times with end_s >= start_s, got [{start!r}, {end!r})")
        value = window.tolerance_rad
        if isinstance(value, Mapping):
            unknown = set(value) - set(joint_names)
            missing = [name for name in joint_names if name not in value]
            if unknown or missing:
                raise ValueError(
                    f"{field}.tolerance_rad must name every joint {joint_names} and no other; "
                    f"unknown {sorted(unknown)}, missing {missing}"
                )
            value = tuple(value[name] for name in joint_names)
        try:
            tolerance = per_joint(normalize_per_joint(value, f"{field}.tolerance_rad", allow_none=True),
                                  joint_names, f"{field}.tolerance_rad")
        except (TypeError, ValueError) as error:
            raise ValueError(str(error)) from None
        resolved.append(_Window(start, end, tolerance))
    return tuple(resolved)


class _TrajectoryStreamer:
    """What both clocks share: the trajectory, the hold at its end and the optional path-tolerance guard."""

    status: Status
    _mode = ""
    _fade: Fade | None = None  # a blended switch still in progress; only JointTrajectoryController starts one
    # The active trajectory's tolerance windows (`ToleranceWindow`, checked); () = the config's tolerance throughout.
    # Only JointTrajectoryController sets them; every load clears them.
    _windows: tuple[_Window, ...] = ()
    _exits: tuple[_Exit, ...] = ()

    def __init__(
        self,
        trajectory: JointTrajectory,
        *,
        max_effort_nm: PerJoint | None,
        path_tolerance_rad: PerJoint | None,
    ) -> None:
        self.status = "running"
        self.message = ""
        self.active_input = 0  # the running input: 0 = the one it was built with, +1 per accepted replace
        self._max_effort_setting = max_effort_nm
        self._path_tolerance_setting = path_tolerance_rad
        self._load(trajectory)

    def _load(self, trajectory: JointTrajectory) -> None:
        # Everything that can fail is computed before anything is assigned: a refused input changes nothing.
        sampler = TrajectorySampler(trajectory)
        names = sampler.joint_names
        max_effort = per_joint(self._max_effort_setting, names, "max_effort_nm")
        tolerance = per_joint(self._path_tolerance_setting, names, "path_tolerance_rad")
        # The constant fields of every command, frozen once by robot_msgs so a tick does not copy them.
        template = ServoCommand(
            name=names, position=np.zeros(len(names)), velocity=np.zeros(len(names)), max_effort=max_effort
        )
        self.trajectory = trajectory
        self._sampler = sampler
        self._names = template.name
        self._selector = JointSelector(names)
        self._tolerance = tolerance
        self._max_effort = template.max_effort
        self._rest = template.velocity
        self._hold: ServoCommand | None = None
        self._fade = None  # a load is a hard switch: nothing of the trajectory before it is faded out
        self._windows = ()  # windows belong to the trajectory they were submitted with
        self._exits = ()  # and so do dwell exits
        self.status = "running"
        self.message = ""

    def _command_at(self, time: float, state: JointState) -> ServoCommand:
        if self._hold is not None:
            self._selector.check(state)
            return self._hold
        position, velocity, effort = self._sampler.sample(time)
        fade = self._fade
        if fade is not None and time >= fade.duration_s:
            fade = self._fade = None  # faded in: from here on the new trajectory alone
        if time + END_TOLERANCE_S >= self._sampler.end_time:
            # WHY at rest: the hold after the end must not carry the last sample's velocity into the
            # board's PD (bam_controllers v1 and ros2's JTC both hold the last point at zero velocity).
            velocity = self._rest
            if self.status == "running" and fade is None:  # not done while the command still fades
                self.status = "done"
                self.message = f"trajectory ended at {self._sampler.end_time:.3f} s; holding its last sample"
        if fade is not None:
            # Before the path-tolerance guard, so the guard watches the reference that is commanded.
            position, velocity, effort = fade.mix(time, position, velocity, effort)
        tolerance, window = self._tolerance, None
        if self._windows and time + END_TOLERANCE_S < self._sampler.end_time:
            # WHY (Zach, 2026-12-03): "During the grasp the arm is expected to deviate: use the JTC's variable
            # tolerance checking so a grasp-phase deviation is not a fault." The first window holding t replaces
            # the config's tolerance; the hold after the end is back on the config's.
            for index, candidate in enumerate(self._windows):
                if candidate.start_s <= time < candidate.end_s:
                    tolerance, window = candidate.tolerance, index
                    break
        if tolerance is not None:
            measured = self._selector.positions(state)
            error = np.abs(position - measured)
            off_path = ~(error <= tolerance)  # a NaN measurement counts as off the path
            if off_path.any():
                return self._abort(measured, error, off_path, tolerance=tolerance, window=window)
        else:
            self._selector.check(state)
        return ServoCommand(
            name=self._names,
            position=position,
            velocity=velocity,
            feedforward_effort=effort,
            max_effort=self._max_effort,
        )

    def _abort(
        self,
        measured: np.ndarray,
        error: np.ndarray,
        off_path: np.ndarray,
        *,
        tolerance: np.ndarray | None = None,
        window: int | None = None,
    ) -> ServoCommand:
        tolerance = self._tolerance if tolerance is None else tolerance
        worst = int(np.argmax(np.where(off_path, np.nan_to_num(error, nan=np.inf), -1.0)))
        which = "" if window is None else f", window {window}"
        self.status = "aborted"
        self.message = (
            f"{self._names[worst]} was {math.degrees(error[worst]):.2f} deg off the path "
            f"(tolerance {math.degrees(tolerance[worst]):.2f} deg{which}); holding where it was measured"
        )
        # WHY latched once, not re-read each tick: re-latching at the measured (sagging) pose walks the arm
        # down one sag per tick (bam_homing H3). Feed-forward 0 as bam_controllers v1's fault hold.
        self._hold = ServoCommand(
            name=self._names,
            position=np.array(measured, dtype=np.float64),
            velocity=self._rest,
            feedforward_effort=self._rest,
            max_effort=self._max_effort,
        )
        return self._hold

    def _diagnostics(self, clock_s: float) -> dict[str, float | str]:
        return {
            "mode": self._mode,
            "status": self.status,
            "clock_s": clock_s,
            "active_trajectory": self.active_input,
            "trajectory_end_s": self._sampler.end_time,
            "message": self.message,
        }


RefusalReason = Literal[
    "in_the_past",
    "discontinuous_position",
    "discontinuous_velocity",
    "start_far_from_measured",
    "aborted",
    "bad_trajectory",
    "bad_tolerance",
    "bad_dwell_exit",
]
"""Why `submit` refused a trajectory: a closed set, so the layer above can branch on it."""

TrajectoryEventKind = Literal["activated", "replaced", "refused", "done", "aborted", "dwell_ended"]

EVENT_BACKLOG = 1024
"""`drain_events` keeps at most this many events between two calls, the newest. WHY bounded: a loop that never
drains (every caller from before amendment 8) must not grow by one `done` per trajectory for as long as it
runs."""


@dataclass(frozen=True)
class Submission:
    """The answer to `JointTrajectoryController.submit`, as data (a refusal is never an exception)."""

    accepted: bool
    reason: RefusalReason | Literal[""]  # "" when accepted
    detail: str  # the answer in words: when it will switch, or which joint is how far off
    at_s: float | None  # the switch time asked for, on the active clock; None = the next tick
    replaced: str  # name of the pending trajectory this one replaced ("" = none was pending)


@dataclass(frozen=True)
class TrajectoryEvent:
    """Something that happened to the controller's trajectories since the last `drain_events`.

    `name` is the trajectory it is about: `activated` the new active one, `replaced` the pending one that was
    dropped, `refused` the submit that was refused, `done` / `aborted` the active one.
    """

    kind: TrajectoryEventKind
    name: str
    clock_s: float  # the active clock when it happened; for activated, the new one: how late the tick was
    reason: RefusalReason | Literal[""] = ""  # refused: why
    detail: str = ""


class PredictedState(NamedTuple):
    """What the controller will command at a time on its active clock, per joint in the trajectory's order.
    A tuple, so `position, velocity, acceleration = jtc.predicted_state(at_s)` unpacks it."""

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray


@dataclass(frozen=True)
class _Pending:
    """An accepted submit waiting for its switch time."""

    trajectory: JointTrajectory
    sampler: TrajectorySampler
    at_s: float | None  # on the active clock; None = the next tick
    name: str
    windows: tuple[_Window, ...] = ()  # its path-tolerance windows, on its own clock (`ToleranceWindow`)
    exits: tuple[_Exit, ...] = ()  # its dwell exits, on its own clock (`DwellExit`)


@dataclass(frozen=True, eq=False)
class Prediction:
    """What the controller will command, frozen at one instant: `predicted_state(at_s)` answers bit for bit what the
    controller's own `predicted_state(at_s)` answered at that instant, however the controller moves on after it.

    WHY (Zach, 2026-12-02, the two-loop split: the planning loop is "higher up on the stack, and it may not be running
    at 100 hertz"; dispatcher ruling R21): `predicted_state` reads the pending trajectory, the hold, the sampler and
    the fade, which `tick` and `submit` replace. The control loop takes ONE prediction per period and hands it to
    the planning loop, which may ask it from another thread at any time. Every value it holds is immutable: the
    samplers and fades are never changed after they are built, and the hold is a read-only copy.
    """

    _clock_s: float
    _pending: _Pending | None
    _sampler: TrajectorySampler
    _fade: Fade | None
    _hold_position: np.ndarray | None
    _blend_s: float

    def predicted_state(self, at_s: float) -> PredictedState:
        """`JointTrajectoryController.predicted_state` as it stood when this was taken (same code, same values)."""
        at_s = float(at_s)
        pending = self._pending
        if pending is not None:
            switch_s = self._clock_s if pending.at_s is None else pending.at_s
            if at_s >= switch_s:
                return _predicted(pending.sampler, self._fade_from(switch_s), at_s - switch_s)
        if self._hold_position is not None:
            rest = np.zeros(len(self._hold_position))
            return PredictedState(np.array(self._hold_position), rest, rest.copy())
        return _predicted(self._sampler, self._fade, at_s)

    def _fade_from(self, switch_s: float) -> Fade | None:
        # JointTrajectoryController._fade_from, on the frozen values
        if self._blend_s <= 0.0 or self._hold_position is not None:
            return None
        return fade_from(self._sampler, self._fade, switch_s, self._blend_s)


class JointTrajectoryController(_TrajectoryStreamer):
    """Time-driven joint trajectory controller (ros2_control's JTC law, without its splines).

    Built as `JointTrajectoryController(trajectory, config)`. Its clock is the time since the active
    trajectory began: each tick adds the measured dt (the first tick after an input samples t = 0, see
    `TrajectoryClock`), and the trajectory is sampled there on its own `t` axis, so a tick that comes
    3 periods late commands the sample 3 periods on. Times before the first sample hold the first sample.

    `submit` hands over the next trajectory ahead of time (CONTRACT amendment 8; Zach, 2026-12-02: "send
    trajectories that will kick in at future points"). `status`, `clock_s`, `time_remaining_s`,
    `active_name`, `pending` and `drain_events()` are what the layer above reads. WHY the controller only
    executes, checks and reports (Zach, 2026-12-02: "JTC just blends between Trajectories"): which trajectory
    comes next, and what to do when one is refused or the arm is done, is decided above it; it holds no plan,
    guard or branch.
    """

    _mode = "time_driven"

    def __init__(
        self,
        trajectory: JointTrajectory,
        config: JointTrajectoryConfig | None = None,
        *,
        path_tolerance: Sequence[ToleranceWindow] | None = None,
    ) -> None:
        self.config = config if config is not None else JointTrajectoryConfig()
        self._clock = TrajectoryClock()
        self.active_name = ""  # the active trajectory's name: "" unless a submit named it
        self._pending: _Pending | None = None
        self._events: deque[TrajectoryEvent] = deque(maxlen=EVENT_BACKLOG)
        super().__init__(
            trajectory,
            max_effort_nm=self.config.max_effort_nm,
            path_tolerance_rad=self.config.path_tolerance_rad,
        )
        self._submit_tolerances(self._names)  # a per-joint tuple of the wrong length fails here, at build
        self._windows = _resolve_windows(path_tolerance, self._names)  # ValueError: a bad window fails the build

    def tick(self, state: JointState, dt: float, signals: Mapping[str, float] | None = None
             ) -> tuple[ServoCommand, dict[str, float]]:
        """One control period. `signals` (optional): what the active trajectory's `DwellExit`s are evaluated on;
        without them no dwell ends early and the controller is the plain JTC."""
        time = self._clock.advance(dt)
        if self._pending is not None:
            time = self._switch_if_due(time)
        if self._exits and signals is not None and self._hold is None:
            time = self._exit_dwell(time, signals)
        before = self.status
        command = self._command_at(time, state)
        if self.status != before:
            self._report_end()
        return command, {}

    def replace_input(
        self, message: JointTrajectory, *, path_tolerance: Sequence[ToleranceWindow] | None = None
    ) -> None:
        """Run `message` from now: its t = 0 is the next tick. Accepted in any status (an abort included,
        as ros2's JTC takes a new goal after aborting one). A hard switch, never blended; a pending
        submit was timed on the clock this restarts, so it is dropped (a `replaced` event).
        `path_tolerance` as `submit`'s; a bad window raises ValueError before anything changes."""
        windows = ()
        if path_tolerance is not None:  # checked before anything changes; the names as `_load` will see them
            windows = _resolve_windows(path_tolerance, TrajectorySampler(_path_of(message)).joint_names)
        self._load(message)
        self._windows = windows
        self._clock.restart()
        self.active_input += 1
        self.active_name = ""
        if self._pending is not None:
            dropped, self._pending = self._pending, None
            self._emit("replaced", dropped.name, detail="dropped by replace_input")

    # --- the next trajectory, handed over ahead of time (CONTRACT amendment 8) ---------------------

    def submit(
        self,
        trajectory: JointTrajectory,
        *,
        at_s: float | None = None,
        name: str = "",
        measured: JointState | None = None,
        path_tolerance: Sequence[ToleranceWindow] | None = None,
        dwell_exits: Sequence[DwellExit] | None = None,
    ) -> Submission:
        """Hand over the trajectory to run next; the answer is data, and a refusal changes nothing.

        `at_s` is a time on the active clock (the axis `clock_s` reports), at or after `clock_s`. The tick
        whose clock crosses it switches, sampling `trajectory` at `clock_s - at_s`, so its t = 0 is exactly
        `at_s` however the ticks fall. It may lie past the active trajectory's end: the end sample is held
        at rest until then. `at_s=None` is the next tick, at t = 0, as `replace_input` (the one form taken
        after an abort). There is one pending slot: an accepted submit replaces the one waiting.

        Checks, each off unless its config field is set: with `at_s`, the first sample against what the
        controller will be commanding at `at_s` (`continuity_tol_rad`, `continuity_tol_rad_s`); with
        `measured`, against the measured position (`start_tolerance_rad`). `name` is the caller's label,
        echoed by `active_name`, `pending` and the events.

        `path_tolerance` (ros2_control's per-goal path tolerance): `ToleranceWindow`s on this trajectory's own
        clock, from its switch on. Inside the first window holding t the guard uses that window's tolerance
        (None = unchecked there); outside every window, and in the hold after its end, the config's
        `path_tolerance_rad`. A malformed window refuses the submit (`bad_tolerance`).
        """
        name = str(name)
        if at_s is not None:
            try:
                at_s = float(at_s)
            except (TypeError, ValueError):
                at_s = math.nan
        checked = self._check_submit(trajectory, at_s, name, measured)
        if isinstance(checked, _Pending) and path_tolerance is not None:
            try:
                checked = replace(checked, windows=_resolve_windows(path_tolerance, self._names))
            except ValueError as error:
                checked = "bad_tolerance", f"trajectory {name!r}: {error}"
        if isinstance(checked, _Pending) and dwell_exits is not None:
            try:
                checked = replace(checked, exits=_resolve_exits(dwell_exits, trajectory))
            except ValueError as error:
                checked = "bad_dwell_exit", f"trajectory {name!r}: {error}"
        if not isinstance(checked, _Pending):
            reason, detail = checked
            self._emit("refused", name, reason=reason, detail=detail)
            return Submission(False, reason, detail, at_s, "")
        replaced = ""
        if self._pending is not None:
            replaced = self._pending.name
            self._emit("replaced", replaced, detail=f"replaced by {name!r}")
        self._pending = checked
        if at_s is None:
            detail = "starts on the next tick"
        else:
            detail = f"starts at {at_s:.4f} s on the active clock, {at_s - self._clock.time:.4f} s from now"
        return Submission(True, "", detail, at_s, replaced)

    def cancel_pending(self) -> bool:
        """Drop the pending trajectory: the active one runs on as if it was never submitted. True when
        there was one."""
        dropped, self._pending = self._pending, None
        return dropped is not None

    def predicted_state(self, at_s: float) -> PredictedState:
        """What the controller will command at `at_s` on the active clock, as things stand: the active
        trajectory there, its end held at rest after it ends, the pending trajectory from its switch time
        on, any blend mixed in, and the hold after an abort. A query: it changes nothing.

        A trajectory submitted for "the next tick" has no switch time yet; it is predicted from the present
        clock, which is early by that tick's dt.
        """
        at_s = float(at_s)
        pending = self._pending
        if pending is not None:
            switch_s = self._clock.time if pending.at_s is None else pending.at_s
            if at_s >= switch_s:
                return _predicted(pending.sampler, self._fade_from(switch_s), at_s - switch_s)
        if self._hold is not None:
            rest = np.zeros(len(self._names))
            return PredictedState(np.array(self._hold.position), rest, rest.copy())
        return _predicted(self._sampler, self._fade, at_s)

    def prediction(self) -> Prediction:
        """`predicted_state` frozen at this instant: a value another thread may ask at any time, which later ticks
        and submits never change (`Prediction`). Additive (dispatcher ruling R21, 2026-12-02); the controller is
        unchanged by it."""
        hold = None
        if self._hold is not None:
            hold = np.array(self._hold.position, dtype=np.float64)
            hold.setflags(write=False)
        return Prediction(self._clock.time, self._pending, self._sampler, self._fade, hold, self.config.blend_s)

    # --- status for the layer above ----------------------------------------------------------------

    @property
    def clock_s(self) -> float:
        return self._clock.time

    @property
    def time_remaining_s(self) -> float:
        """Seconds until the active trajectory is done (a blend still fading in included); 0 once it is done
        or aborted. A pending trajectory is not counted."""
        if self.status != "running":
            return 0.0
        end = self._sampler.end_time
        if self._fade is not None:
            end = max(end, self._fade.duration_s)
        return max(end - self._clock.time, 0.0)

    @property
    def pending(self) -> tuple[str, float | None] | None:
        """(name, at_s) of the trajectory waiting for its switch time (at_s None = the next tick), or None."""
        return None if self._pending is None else (self._pending.name, self._pending.at_s)

    def drain_events(self) -> list[TrajectoryEvent]:
        """The events since the last call, oldest first."""
        events = list(self._events)
        self._events.clear()
        return events

    def diagnostics(self) -> dict[str, float | str]:
        return self._diagnostics(self._clock.time)

    # --- internals ---------------------------------------------------------------------------------

    def _submit_tolerances(self, joint_names: tuple[str, ...]) -> tuple[np.ndarray | None, ...]:
        """The submit checks' tolerances, one value per joint (None = that check is off)."""
        return tuple(per_joint(getattr(self.config, name), joint_names, name) for name in SUBMIT_TOLERANCES)

    def _check_submit(
        self, trajectory: JointTrajectory, at_s: float | None, name: str, measured: JointState | None
    ) -> _Pending | tuple[RefusalReason, str]:
        """The pending record of a submit that passes every check, else (reason, detail). Changes nothing."""
        what = f"trajectory {name!r}"
        clock = self._clock.time
        if at_s is not None and self.status == "aborted":
            return "aborted", (
                f"the controller aborted and holds where the arm was measured, so there is no running clock "
                f"to time {what} on; submit it with at_s=None to start it on the next tick"
            )
        try:
            sampler = TrajectorySampler(trajectory)
        except (TypeError, ValueError) as error:
            return "bad_trajectory", f"{what} cannot be run: {error}"
        if sampler.joint_names != self._names:
            return "bad_trajectory", (
                f"{what} has joints {sampler.joint_names}, the active trajectory {self._names}"
            )
        try:
            position_tol, velocity_tol, start_tol = self._submit_tolerances(self._names)
        except ValueError as error:  # a per-joint tuple sized for the joints of an earlier replace_input
            return "bad_trajectory", f"{what} cannot be checked: {error}"
        # What it commands at its own t = 0, the instant it takes over.
        position, velocity, _ = sample_held(sampler, 0.0)
        if at_s is not None:
            # WHY the crossing tolerance (pick_loop_agent's plan-ready leg, 2026-12-06): the switch (`overshoot_s`) counts a time within
            # CROSSING_TOLERANCE_S of the clock as crossed, so a submit for such a time is due on this tick, not in the past. Without it a
            # next pick timed for a release's end on the place's clock (0.020000000000000018) and submitted on that tick (clock
            # 0.020000000000000035 after the switch's overshoot and two summed dts) was refused 484 times in 4 five-bar runs, a tie on
            # float round-off (tests/test_submit_at_the_clock_tie.py).
            if not at_s >= clock - CROSSING_TOLERANCE_S or at_s == math.inf:
                return "in_the_past", (
                    f"{what} is to start at {at_s!r} s, which is not a finite time at or after the active "
                    f"clock ({clock:.4f} s)"
                )
            # WHY against the active trajectory alone, not `predicted_state`, which follows the pending one
            # past its switch time: accepting this submit drops the pending one (one slot), so the active
            # trajectory, or its hold, is what the arm will be on at at_s.
            expected_position, expected_velocity, _ = commanded_at(self._sampler, self._fade, at_s)
            mismatch = start_mismatch(
                self._names,
                position,
                velocity,
                expected_position,
                expected_velocity,
                tol_rad=position_tol,
                tol_rad_s=velocity_tol,
            )
            if mismatch is not None:
                return f"discontinuous_{mismatch.quantity}", (
                    f"{what} {mismatch.off('predicted')} at {at_s:.4f} s on the active clock"
                )
        if measured is not None and start_tol is not None:
            try:
                measured_position = JointSelector(self._names).positions(measured)
            except (KeyError, AttributeError, TypeError) as error:
                return "start_far_from_measured", f"{what}: the measured state cannot be read ({error})"
            mismatch = start_mismatch(
                self._names, position, None, measured_position, None, tol_rad=start_tol, tol_rad_s=None
            )
            if mismatch is not None:
                return "start_far_from_measured", f"{what} {mismatch.off('measured')}"
        return _Pending(trajectory, sampler, at_s, name)

    def _exit_dwell(self, time: float, signals: Mapping[str, float]) -> float:
        """Jump the clock to the end of the dwell it is in when that dwell's condition holds; capped at a pending
        switch time inside the span (that trajectory must start at its own t = 0, not mid-way)."""
        for exit_ in self._exits:
            if not (exit_.start_s - 1e-9 <= time < exit_.end_s - 1e-9) or not exit_.condition.holds(signals):
                continue
            target = exit_.end_s
            if self._pending is not None and self._pending.at_s is not None and time < self._pending.at_s < target:
                target = self._pending.at_s
            self._emit("dwell_ended", self.active_name,
                       detail=f"at {time:.4f} s, {target - time:.4f} s early ({exit_.condition!r})")
            self._clock.time = target
            if self._pending is not None:
                target = self._switch_if_due(target)
            return target
        return time

    def _switch_if_due(self, time: float) -> float:
        """Switch to the pending trajectory on the tick whose clock crosses its `at_s`. Returns the time to
        sample at: the new clock after a switch, `time` unchanged before it."""
        pending = self._pending
        if pending.at_s is None:
            switch_s, late_s = time, 0.0  # "the next tick" is this one: the new trajectory's t = 0
        else:
            late_s = overshoot_s(time, pending.at_s)
            if late_s is None:
                return time
            switch_s = pending.at_s
        fade = self._fade_from(switch_s)
        self._pending = None
        self._load(pending.trajectory)
        self._fade = fade
        self._windows = pending.windows  # on the new trajectory's clock, which starts here
        self._exits = pending.exits
        # WHY the overshoot and not 0 (ARCHITECTURE D3; Zach, 2026-12-02): the trajectory's t = 0 is at_s,
        # not the tick that noticed, so the layer above can decide at any tick before at_s and the switch
        # costs no timing error. From here the clock is the new trajectory's.
        self._clock.time = late_s
        self.active_input += 1
        self.active_name = pending.name
        self._emit("activated", pending.name, detail=f"{late_s:.4f} s in on the tick that switched")
        return late_s

    def _fade_from(self, switch_s: float) -> Fade | None:
        """The cross-fade a switch at `switch_s` on the active clock begins. None for the exact switch
        (`blend_s` 0) and after an abort: the arm is then held off every trajectory, and the next one starts
        as `replace_input` starts it."""
        if self.config.blend_s <= 0.0 or self._hold is not None:
            return None
        return fade_from(self._sampler, self._fade, switch_s, self.config.blend_s)

    def _report_end(self) -> None:
        """This tick the active trajectory went done or aborted: say so, once."""
        self._emit(self.status, self.active_name, detail=self.message)
        if self.status == "aborted" and self._pending is not None:
            # WHY dropped: it was timed on a trajectory the arm has left; the controller now holds where the
            # arm was measured, and switching later would pull it off that hold with nobody deciding to.
            dropped, self._pending = self._pending, None
            detail = "the controller aborted before its switch time"
            self._emit("refused", dropped.name, reason="aborted", detail=detail)

    def _emit(self, kind: TrajectoryEventKind, name: str, *, reason: str = "", detail: str = "") -> None:
        self._events.append(TrajectoryEvent(kind, name, self._clock.time, reason, detail))


def _path_of(message: object) -> JointTrajectory:
    """The plain trajectory a message runs: a robot_msgs CompliantJointTrajectory's `nominal()`, else itself."""
    nominal = getattr(message, "nominal", None)
    return nominal() if callable(nominal) else message


def _predicted(sampler: TrajectorySampler, fade: Fade | None, time: float) -> PredictedState:
    position, velocity, _ = commanded_at(sampler, fade, time)
    return PredictedState(
        np.array(position), np.array(velocity), acceleration_commanded_at(sampler, fade, time)
    )


class TapeFeeder(_TrajectoryStreamer):
    """Index-driven trajectory streaming, as bam_controllers v1: one sample per tick, regardless of dt.

    Tick k (0-based) commands the trajectory at k x `control_period_s`; on a trajectory sampled at that
    period that is exactly v1's "emit sample k" (a trajectory on another grid is interpolated there instead
    of rejected). Its own clock never looks at dt, so a late tick slips the rest of the trajectory:
    `diagnostics()["schedule_slip_s"]` = the sum of the measured dts (from the first tick on) - its clock.
    """

    _mode = "index_driven"

    def __init__(self, trajectory: JointTrajectory, config: TapeFeederConfig | None = None) -> None:
        self.config = config if config is not None else TapeFeederConfig()
        self._period = self.config.control_period_s
        self._next_index = 0
        self._elapsed_s = 0.0
        super().__init__(
            trajectory,
            max_effort_nm=self.config.max_effort_nm,
            path_tolerance_rad=self.config.path_tolerance_rad,
        )

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict[str, float]]:
        dt = check_dt(dt)
        if self._next_index > 0:  # the first tick's dt elapsed before the tape started (TrajectoryClock)
            self._elapsed_s += dt
        time = self._next_index * self._period
        self._next_index += 1
        return self._command_at(time, state), {}

    def replace_input(self, message: JointTrajectory) -> None:
        """Refuses while running or aborted (raises NotReplannable); once done it loads `message` from its
        start, as v1's `set_trajectory` accepts a new trajectory only while holding."""
        if self.status != "done":
            raise NotReplannable(
                f"tape_feeder refuses a new trajectory while {self.status}: it replays one trajectory "
                "sample by sample and takes the next only once holding (bam_controllers v1)"
            )
        self._load(message)
        self._next_index = 0
        self._elapsed_s = 0.0
        self.active_input += 1

    @property
    def clock_s(self) -> float:
        """The trajectory time of the sample it last commanded."""
        return max(self._next_index - 1, 0) * self._period

    @property
    def schedule_slip_s(self) -> float:
        return self._elapsed_s - self.clock_s

    def diagnostics(self) -> dict[str, float | str]:
        report = self._diagnostics(self.clock_s)
        report["elapsed_s"] = self._elapsed_s
        report["schedule_slip_s"] = self.schedule_slip_s
        report["ticks"] = self._next_index
        return report
