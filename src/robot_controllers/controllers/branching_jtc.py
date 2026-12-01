"""Branching joint trajectory controller: the JTC law plus splices, decision-point branches and path-time
triggers (pick loop v1, contract C1 in pick_loop_agent/specs/contract.md).

Three things on top of `JointTrajectoryController`, all on the trajectory's own clock:

- **splice** `(trajectory, at_s)`: the running trajectory up to `at_s`, the new one after (its t = 0 at
  `at_s`). The caller plans it from `predicted_state(at_s)` (Ruckig takes a moving start), so the switch is
  continuous by construction and the controller only *checks* continuity (`SpliceError` beyond tolerance).
  ros2's JTC replaces a goal from its first future point; this adds the real start state it lacks.
- **branch** `(at_s, guard, trajectory)`: a pre-planned alternative starting at the owner's state at `at_s`.
  When the clock crosses `at_s` the guard sees the measured state and the signals; true switches to it.
- **trigger** `(at_s, name)`: an event the controller emits when its clock crosses `at_s`.

WHY in the controller and not the behaviour tree (Zach, Dec 1 2026): the camera trigger and the regrasp
switch must happen at a place on the path, and only the controller's clock knows where on the path the arm
is right now, through a stall, a splice or a branch. KUKA `TRIGGER WHEN PATH` and ABB `TriggIO` are the
same idea on industrial arms.

Every switch carries the tick's overshoot: a tick that crosses `at_s` by 4 ms runs the new segment 4 ms in,
so the schedule never slips. A late tick that skips several events fires all of them in time order; at one
instant the order is triggers, then branches, then the splice (WHY: what lies on the path the arm did travel
happens before the path changes, and a splice at `at_s` keeps the owner's events at `at_s`, as C1 says).

The plan as a message (contract C6): `load` / `splice` / `replace_input` also take a robot_msgs
`ConditionalJointTrajectory`, and `arm_branch` a `TrajectoryBranch`; their `SignalCondition` becomes the
guard (``condition.holds(signals)``). WHY the message is the main input and the callable `Branch` / `Trigger`
the in-process escape hatch (Zach, Dec 1 2026): guards are data so the plan can cross a process boundary and
run on a C++ JTC later, and the message always flattens to the plain trajectory the plain JTC runs, which is
what the tests hold this controller to, tick for tick.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

from robot_controllers.controllers._sampling import END_TOLERANCE_S, TrajectorySampler, check_dt
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, _TrajectoryStreamer

Guard = Callable[[JointState, Mapping[str, float]], bool]
"""(measured state, signals) -> switch to the branch?"""

EventKind = Literal["trigger", "branch_taken", "branch_declined", "splice", "load", "done"]

CROSSING_TOLERANCE_S = END_TOLERANCE_S
"""An event this close ahead of the clock counts as crossed (summed dts carry float round-off)."""

_EMPTY: Mapping[str, float] = {}


def _check_at_s(at_s: float, what: str) -> float:
    at_s = float(at_s)
    if not (math.isfinite(at_s) and at_s >= 0.0):
        raise ValueError(f"{what}.at_s must be finite and >= 0 s, got {at_s!r}")
    return at_s


@dataclass(frozen=True)
class Trigger:
    """An event fired when the owning segment's clock crosses `at_s` (its t = 0 is the trajectory's first
    sample)."""

    at_s: float
    name: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "at_s", _check_at_s(self.at_s, "Trigger"))


@dataclass(frozen=True)
class Branch:
    """A decision point: at `at_s` on the owner's clock, `guard(state, signals)` true switches to
    `trajectory`, whose t = 0 is that instant and which must start at the owner's state there."""

    name: str
    at_s: float
    guard: Guard
    trajectory: JointTrajectory
    triggers: tuple[Trigger, ...] = ()
    branches: tuple[Branch, ...] = ()  # nested decision points on the branch's own clock

    def __post_init__(self) -> None:
        object.__setattr__(self, "at_s", _check_at_s(self.at_s, "Branch"))
        object.__setattr__(self, "triggers", tuple(self.triggers))
        object.__setattr__(self, "branches", tuple(self.branches))


@dataclass(frozen=True)
class ControllerEvent:
    kind: EventKind
    name: str  # trigger / branch / segment name
    time_s: float  # controller time (sum of dt since construction) of the tick it fired on
    clock_s: float  # the owning segment's clock at the event: its at_s (the end, for done; 0, for load)
    segment: str  # active segment name after the event
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class SignalGuard:
    """A `Guard` read from a message's `SignalCondition`: true when the condition holds on the signals (the
    measured state is not consulted)."""

    condition: SignalCondition

    def __call__(self, state: JointState, signals: Mapping[str, float]) -> bool:
        return self.condition.holds(signals)


def trigger_from_message(trigger: TrajectoryTrigger) -> Trigger:
    """The controller's `Trigger` for a robot_msgs `TrajectoryTrigger` (same at_s, name, payload)."""
    return Trigger(at_s=trigger.at_s, name=trigger.name, payload=dict(trigger.payload))


def branch_from_message(branch: TrajectoryBranch) -> Branch:
    """The controller's `Branch` for a robot_msgs `TrajectoryBranch`, nested branches and triggers too."""
    then = branch.then
    return Branch(
        name=branch.name,
        at_s=branch.at_s,
        guard=SignalGuard(branch.condition),
        trajectory=then.trajectory,
        triggers=tuple(trigger_from_message(trigger) for trigger in then.triggers),
        branches=tuple(branch_from_message(inner) for inner in then.branches),
    )


def _unpack(
    trajectory: JointTrajectory | ConditionalJointTrajectory, triggers, branches
) -> tuple[JointTrajectory, tuple[Trigger, ...], tuple[Branch, ...]]:
    """A plain trajectory passes through; a message gives its nominal path, then its own triggers and branches
    followed by any passed alongside it."""
    if not isinstance(trajectory, ConditionalJointTrajectory):
        return trajectory, tuple(triggers), tuple(branches)
    return (
        trajectory.trajectory,
        (*(trigger_from_message(trigger) for trigger in trajectory.triggers), *triggers),
        (*(branch_from_message(branch) for branch in trajectory.branches), *branches),
    )


class SpliceError(ValueError):
    """A splice or branch that cannot join the running motion: in the past, another arm's joints, or a
    start state off the predicted one beyond the continuity tolerance."""


@dataclass(frozen=True)
class _PendingSplice:
    trajectory: JointTrajectory
    at_s: float
    name: str
    triggers: tuple[Trigger, ...]
    branches: tuple[Branch, ...]
    replaced: tuple[str, ...]


class _Segment:
    """The active trajectory and the events still pending on its clock."""

    __slots__ = ("name", "start_time", "clock", "fresh", "processed_to", "triggers", "branches", "done")

    def __init__(self, name: str, start_time: float, triggers, branches, *, clock: float, fresh: bool):
        self.name = name
        self.start_time = start_time  # trajectory time of its first sample: segment clock 0
        self.clock = clock
        self.fresh = fresh  # True until the first tick after a load (that tick samples t = 0)
        # Events with at_s <= processed_to are done; on a fresh segment at_s == processed_to is still pending.
        self.processed_to = clock
        self.triggers: list[Trigger] = sorted(triggers, key=lambda trigger: trigger.at_s)
        self.branches: list[Branch] = sorted(branches, key=lambda branch: branch.at_s)
        self.done = False

    def is_pending(self, at_s: float) -> bool:
        return at_s >= self.processed_to if self.fresh else at_s > self.processed_to


class BranchingJointTrajectoryController(_TrajectoryStreamer):
    """Time-driven JTC with splices, branches and triggers (Controller + Replannable + SelfReport).

    Sampling, the hold at the end and the path-tolerance abort are the JTC's own code (`_TrajectoryStreamer`),
    so a trajectory without events is commanded bit-for-bit as `JointTrajectoryController` commands it.
    """

    _mode = "branching_time_driven"

    def __init__(
        self,
        trajectory: JointTrajectory | None = None,
        config: JointTrajectoryConfig | None = None,
        *,
        continuity_tol_rad: float = 2e-3,
        continuity_tol_rad_s: float = 2e-2,
    ) -> None:
        self.config = config if config is not None else JointTrajectoryConfig()
        self._max_effort_setting = self.config.max_effort_nm
        self._path_tolerance_setting = self.config.path_tolerance_rad
        self.continuity_tol_rad = float(continuity_tol_rad)
        self.continuity_tol_rad_s = float(continuity_tol_rad_s)
        self.status = "idle"
        self.message = "no trajectory loaded"
        self.active_input = -1  # becomes 0 at the first load, as the JTC's "the one it was built with"
        self.time_s = 0.0
        self.trajectory: JointTrajectory | None = None
        self._segment: _Segment | None = None
        self._pending_splice: _PendingSplice | None = None
        self._events: list[ControllerEvent] = []
        if trajectory is not None:
            self.load(trajectory)

    # --- public state -----------------------------------------------------------------------------

    @property
    def clock_s(self) -> float:
        return 0.0 if self._segment is None else self._segment.clock

    @property
    def active(self) -> str:
        return "" if self._segment is None else self._segment.name

    # --- inputs -----------------------------------------------------------------------------------

    def load(
        self,
        trajectory: JointTrajectory | ConditionalJointTrajectory,
        *,
        name: str = "primary",
        triggers: tuple[Trigger, ...] = (),
        branches: tuple[Branch, ...] = (),
    ) -> None:
        """Hard replace: `trajectory` runs from the next tick (its t = 0), dropping any pending splice and
        the old segment's events. Accepted in any status, an abort included (as the JTC). A
        `ConditionalJointTrajectory` brings its own triggers and branches."""
        trajectory, triggers, branches = _unpack(trajectory, triggers, branches)
        sampler = TrajectorySampler(trajectory)
        self._check_branches(sampler, tuple(branches))
        self._start_segment(trajectory, name, triggers, branches, clock=0.0, fresh=True)
        self._pending_splice = None
        self._emit("load", name, 0.0, {})

    def replace_input(self, message: JointTrajectory | ConditionalJointTrajectory) -> None:
        self.load(message)

    def splice(
        self,
        trajectory: JointTrajectory | ConditionalJointTrajectory,
        *,
        at_s: float,
        name: str,
        triggers: tuple[Trigger, ...] = (),
        branches: tuple[Branch, ...] = (),
    ) -> None:
        """Switch to `trajectory` when the active clock crosses `at_s` (its t = 0 maps there). A later
        splice before this one takes effect replaces it. Raises SpliceError, changing nothing, for a past
        `at_s` or a start off `predicted_state(at_s)`. A `ConditionalJointTrajectory` brings its own
        triggers and branches."""
        trajectory, triggers, branches = _unpack(trajectory, triggers, branches)
        segment = self._require_segment("splice")
        if self.status == "aborted":
            raise SpliceError("the controller aborted and holds where the arm was; load() a new trajectory")
        at_s = float(at_s)
        if not math.isfinite(at_s) or at_s < segment.clock:
            raise SpliceError(
                f"splice {name!r} at {at_s!r} s is in the past: the active clock is at {segment.clock:.4f} s"
            )
        sampler = TrajectorySampler(trajectory)
        self._check_starts_at(sampler, self.predicted_state(at_s), f"splice {name!r}")
        self._check_branches(sampler, tuple(branches))
        replaced: tuple[str, ...] = ()
        if self._pending_splice is not None:
            replaced = (*self._pending_splice.replaced, self._pending_splice.name)
        self._pending_splice = _PendingSplice(
            trajectory, at_s, name, tuple(triggers), tuple(branches), replaced
        )

    def arm_branch(self, branch: Branch | TrajectoryBranch) -> None:
        """Attach `branch` (a callable `Branch` or a message `TrajectoryBranch`) to the active segment. Raises
        SpliceError for a decision point already passed or a branch that does not start at the predicted
        state there."""
        if isinstance(branch, TrajectoryBranch):
            branch = branch_from_message(branch)
        segment = self._require_segment("arm a branch")
        if not segment.is_pending(branch.at_s):
            raise SpliceError(
                f"branch {branch.name!r} at {branch.at_s} s is in the past: the clock is at "
                f"{segment.clock:.4f} s"
            )
        self._check_branches(self._sampler, (branch,))
        segment.branches.append(branch)
        segment.branches.sort(key=lambda pending: pending.at_s)

    def disarm(self, name: str) -> bool:
        """Remove the active segment's pending branches named `name`; False when there was none."""
        if self._segment is None:
            return False
        before = len(self._segment.branches)
        self._segment.branches = [branch for branch in self._segment.branches if branch.name != name]
        return len(self._segment.branches) < before

    # --- prediction -------------------------------------------------------------------------------

    def predicted_state(self, at_s: float) -> JointState:
        """What the active segment commands at `at_s` on its clock: position and velocity (at rest from its
        end on, as the hold)."""
        self._require_segment("predict")
        position, velocity = self._sample_active(float(at_s))
        return JointState(name=self._names, position=np.array(position), velocity=np.array(velocity))

    def predicted_accel(self, at_s: float) -> np.ndarray:
        """The active segment's acceleration at `at_s`: its accelerations if it has them, else the slope of
        its velocities (zero for positions alone, which are piecewise linear), zero from its end on."""
        self._require_segment("predict")
        trajectory = self.trajectory
        time = self._segment.start_time + float(at_s)
        count = len(trajectory)
        if count < 2 or time + END_TOLERANCE_S >= self._sampler.end_time or time < self._sampler.start_time:
            return np.zeros(trajectory.n_joints)
        times = trajectory.t
        lower = int(np.searchsorted(times, time, side="right")) - 1
        lower = min(max(lower, 0), count - 2)
        if trajectory.accelerations is not None:
            weight = (time - times[lower]) / (times[lower + 1] - times[lower])
            accelerations = trajectory.accelerations
            return (1.0 - weight) * accelerations[lower] + weight * accelerations[lower + 1]
        if trajectory.velocities is not None:
            span = times[lower + 1] - times[lower]
            return (trajectory.velocities[lower + 1] - trajectory.velocities[lower]) / span
        return np.zeros(trajectory.n_joints)

    # --- the tick ---------------------------------------------------------------------------------

    def tick(
        self, state: JointState, dt: float, signals: Mapping[str, float] | None = None
    ) -> tuple[ServoCommand, dict[str, float]]:
        dt = check_dt(dt)
        self.time_s += dt
        segment = self._segment
        if segment is None:
            # Idle: hold where the arm is measured, at rest, feed-forward 0.
            rest = np.zeros(len(state.name))
            return ServoCommand(name=state.name, position=np.array(state.position), velocity=rest), {}
        if segment.fresh:
            segment.fresh = False  # the first tick after a load samples t = 0 (TrajectoryClock)
            inclusive = True
        else:
            segment.clock += dt
            inclusive = False
        if self.status != "aborted":
            self._process_events(state, _EMPTY if signals is None else signals, inclusive)
        segment = self._segment
        command = self._command_at(segment.start_time + segment.clock, state)
        if self.status == "done" and not segment.done:
            segment.done = True
            self._emit("done", segment.name, segment.clock, {})
        return command, {}

    def drain_events(self) -> list[ControllerEvent]:
        events, self._events = self._events, []
        return events

    def diagnostics(self) -> dict:
        if self._segment is None:
            report: dict = {
                "mode": self._mode, "status": self.status, "clock_s": 0.0, "message": self.message
            }
        else:
            report = self._diagnostics(self._segment.clock)
        report["time_s"] = self.time_s
        report["active"] = self.active
        report["pending_triggers"] = 0 if self._segment is None else len(self._segment.triggers)
        report["pending_branches"] = 0 if self._segment is None else len(self._segment.branches)
        report["pending_splice"] = "" if self._pending_splice is None else self._pending_splice.name
        return report

    # --- internals --------------------------------------------------------------------------------

    def _process_events(self, state: JointState, signals: Mapping[str, float], inclusive: bool) -> None:
        """Fire every event the clock crossed this tick, in time order, following switches into the new
        segment with the overshoot."""
        while True:
            segment = self._segment
            reach = segment.clock + CROSSING_TOLERANCE_S
            lowest = segment.processed_to

            def crossed(at_s: float, lowest=lowest, reach=reach, inclusive=inclusive) -> bool:
                return (at_s >= lowest if inclusive else at_s > lowest) and at_s <= reach

            # Candidates: (at_s, order at one instant, ...): triggers 0, branches 1, the splice 2.
            candidates = []
            if segment.triggers and crossed(segment.triggers[0].at_s):
                candidates.append((segment.triggers[0].at_s, 0))
            if segment.branches and crossed(segment.branches[0].at_s):
                candidates.append((segment.branches[0].at_s, 1))
            splice = self._pending_splice
            if splice is not None and splice.at_s <= reach:
                candidates.append((splice.at_s, 2))
            if not candidates:
                segment.processed_to = max(segment.processed_to, segment.clock)
                return
            at_s, order = min(candidates)
            late_s = max(segment.clock - at_s, 0.0)
            if order == 0:
                trigger = segment.triggers.pop(0)
                self._emit("trigger", trigger.name, at_s, {**trigger.payload, "late_s": late_s})
                continue
            if order == 1:
                if self._decide_branches(at_s, late_s, state, signals):
                    inclusive = True  # the new segment's events at its t = 0 are pending
                continue
            self._pending_splice = None
            dropped = self._drop_after(segment)
            self._start_segment(
                splice.trajectory, splice.name, splice.triggers, splice.branches, clock=late_s, fresh=False
            )
            # WHY the new segment's at_s == 0 events still fire: the switch instant is its t = 0.
            self._segment.processed_to = 0.0
            inclusive = True
            self._emit(
                "splice",
                splice.name,
                at_s,
                {**dropped, "replaced": splice.replaced, "late_s": late_s},
            )

    def _decide_branches(
        self, at_s: float, late_s: float, state: JointState, signals: Mapping[str, float]
    ) -> bool:
        """Evaluate every branch at this instant in arm order; the first true guard switches, the others
        are declined. Returns True when a switch happened."""
        segment = self._segment
        due = [branch for branch in segment.branches if branch.at_s == at_s]
        segment.branches = [branch for branch in segment.branches if branch.at_s != at_s]
        segment.processed_to = max(segment.processed_to, at_s)
        taken: Branch | None = None
        for branch in due:
            if taken is not None:
                self._emit("branch_declined", branch.name, at_s, {"reason": f"{taken.name} taken"})
                continue
            if branch.guard(state, signals):
                taken = branch
                # Triggers at this very instant were already fired (they sort first); later ones go.
                dropped = self._drop_after(segment)
                dropped_splice = self._pending_splice
                self._pending_splice = None
                self._start_segment(
                    branch.trajectory,
                    branch.name,
                    branch.triggers,
                    branch.branches,
                    clock=late_s,
                    fresh=False,
                )
                self._segment.processed_to = 0.0
                payload = {**dropped, "late_s": late_s}
                if dropped_splice is not None:
                    # WHY dropped: the splice was planned without knowing the guard's outcome, on a clock
                    # that is no longer running.
                    payload["dropped_splice"] = dropped_splice.name
                self._emit("branch_taken", branch.name, at_s, payload)
            else:
                self._emit("branch_declined", branch.name, at_s, {"reason": "guard false"})
        return taken is not None

    @staticmethod
    def _drop_after(segment: _Segment) -> dict[str, tuple[str, ...]]:
        dropped = {
            "dropped_triggers": tuple(trigger.name for trigger in segment.triggers),
            "dropped_branches": tuple(branch.name for branch in segment.branches),
        }
        segment.triggers, segment.branches = [], []
        return dropped

    def _start_segment(self, trajectory, name, triggers, branches, *, clock: float, fresh: bool) -> None:
        self._load(trajectory)  # the JTC's own load: sampler, command template, guard, status = running
        self.active_input += 1
        self._segment = _Segment(
            name, self._sampler.start_time, tuple(triggers), tuple(branches), clock=clock, fresh=fresh
        )

    def _sample_active(self, at_s: float) -> tuple[np.ndarray, np.ndarray]:
        return self._sample(self._sampler, at_s)

    @staticmethod
    def _sample(sampler: TrajectorySampler, at_s: float) -> tuple[np.ndarray, np.ndarray]:
        time = sampler.start_time + at_s
        position, velocity, _ = sampler.sample(time)
        if time + END_TOLERANCE_S >= sampler.end_time:
            velocity = np.zeros_like(position)  # the hold after the end is at rest, as the JTC commands it
        return position, velocity

    def _check_starts_at(self, sampler: TrajectorySampler, expected: JointState, what: str) -> None:
        if sampler.joint_names != expected.name:
            raise SpliceError(
                f"{what} has joints {sampler.joint_names}, the running trajectory {expected.name}"
            )
        position, velocity, _ = sampler.sample(sampler.start_time)
        position_error = np.abs(position - expected.position)
        if not np.all(position_error <= self.continuity_tol_rad):
            worst = int(np.argmax(position_error))
            raise SpliceError(
                f"{what} starts {position_error[worst]:.4g} rad off the predicted position of "
                f"{sampler.joint_names[worst]} (tolerance {self.continuity_tol_rad:g} rad)"
            )
        velocity_error = np.abs(velocity - expected.velocity)
        if not np.all(velocity_error <= self.continuity_tol_rad_s):
            worst = int(np.argmax(velocity_error))
            raise SpliceError(
                f"{what} starts {velocity_error[worst]:.4g} rad/s off the predicted velocity of "
                f"{sampler.joint_names[worst]} (tolerance {self.continuity_tol_rad_s:g} rad/s)"
            )

    def _check_branches(self, owner: TrajectorySampler, branches: tuple[Branch, ...]) -> None:
        """Each branch, and each nested one on its own clock, starts at its owner's state at its at_s."""
        for branch in branches:
            position, velocity = self._sample(owner, branch.at_s)
            expected = JointState(name=owner.joint_names, position=position, velocity=velocity)
            sampler = TrajectorySampler(branch.trajectory)
            self._check_starts_at(sampler, expected, f"branch {branch.name!r}")
            self._check_branches(sampler, branch.branches)

    def _require_segment(self, action: str) -> _Segment:
        if self._segment is None:
            raise SpliceError(f"cannot {action}: no trajectory loaded (load() one first)")
        return self._segment

    def _emit(self, kind: EventKind, name: str, clock_s: float, payload: Mapping[str, Any]) -> None:
        self._events.append(
            ControllerEvent(
                kind=kind,
                name=name,
                time_s=self.time_s,
                clock_s=clock_s,
                segment=self.active,
                payload=payload,
            )
        )
