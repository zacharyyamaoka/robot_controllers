"""A C++ branching joint trajectory controller against the Python one (pick loop v1 contract C1): the JTC
law plus splices, decision-point branches and path-time triggers. The same black box, two implementations.

The ruler, written 2026-12-02 BEFORE any C++ exists for it, and read-only to whoever writes that C++: a
twin that cannot pass a scenario is reported FAIL; this file and tests/parity_kit.py are never edited to
make it pass.

The twin is `robot_controllers.controllers.branching_jtc_cpp.BranchingJointTrajectoryControllerCpp`, with
the whole public surface of `BranchingJointTrajectoryController`: the constructor, `load`, `replace_input`,
`splice`, `arm_branch`, `disarm`, `predicted_state`, `predicted_accel`, `tick(state, dt, signals)`,
`drain_events`, `diagnostics`, `clock_s`, `active`, `status`, and the attributes `message`, `time_s`,
`active_input`, `trajectory`, `config`, `continuity_tol_rad`, `continuity_tol_rad_s`. It takes the Python
module's own `Trigger` and `Branch` (callable guards included) and the robot_msgs messages, returns its
`ControllerEvent`s and raises its `SpliceError`: the classes themselves, not look-alikes.

Each case records one seeded, randomized scenario on the Python controller and replays the very same calls
on the twin. After EVERY call the two must agree bit for bit (tests/parity_kit.py says exactly how): the
ServoCommand, the predicted JointState or acceleration, the drained events with their payloads, an
exception's type and message, the guards the call ran and what each was given, and status, message,
clock_s, active, time_s, active_input, which trajectory is active, and diagnostics().

    PARITY_PROOF_DIR=/some/dir  pytest tests/test_cpp_parity_branching.py

also writes `branching-<family>-<seed>.python.txt` and `.cpp.txt` there and compares the two files byte
for byte.

What the families reach, between them (tests/test_parity_kit.py measures it against the law's source):
idle until loaded; triggers at 0, on a tick, between ticks, at one instant, past the end, with payloads;
branches decided by signals (taken, not taken, the signal missing or NaN), by the measured state, the
first true guard of several at one instant; nested branches and a late tick that follows several switches
at once; `arm_branch` and `disarm`; splices accepted (on a tick, between ticks, past the end, replacing a
pending one, dropped by a taken branch) and refused (in the past, off the predicted position or velocity,
other joints, after an abort, while idle, not a trajectory, a branch inside it off its owner); a start
exactly ON the continuity tolerance and one float past it; `load` and `replace_input` mid-run, as plain
trajectories and as `ConditionalJointTrajectory` messages; `predicted_state` and `predicted_accel` anywhere
on the clock; the path-tolerance abort and the recovery; several segments in a row; 1, 2, 6, 7 and 64
joints.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import parity_kit as kit
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

from robot_controllers.controllers.branching_jtc import (
    Branch,
    BranchingJointTrajectoryController,
    SpliceError,
    Trigger,
)
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig
from robot_controllers.core import Controller, Replannable, SelfReport

PERIOD_S = kit.PERIOD_S

SURFACE = kit.Surface(
    name="branching_joint_trajectory_controller",
    attributes=("status", "message", "clock_s", "active", "time_s", "active_input", "trajectory"),
    guards=True,
)


def cpp_class() -> type:
    """The class under test, imported when a test runs so this file always collects."""
    from robot_controllers.controllers.branching_jtc_cpp import BranchingJointTrajectoryControllerCpp

    return BranchingJointTrajectoryControllerCpp


# --- how a family of scenarios is drawn ---------------------------------------------------------------

CONTINUITY = {
    "default": None,  # the constructor's own 2e-3 rad and 2e-2 rad/s
    "wide": (5e-3, 5e-2),
    "tight": (1e-9, 1e-9),  # only a start planned from the prediction joins
    "loose": (math.inf, math.inf),  # every finite start joins: switches between trajectories far apart
}


@dataclass(frozen=True)
class Profile:
    """One family: how often each kind of call is made, and what the controller is built with."""

    ops: Mapping[str, float]  # relative weight of each `Walk.op_<name>`
    steps: int = 70
    joints: tuple[int, ...] = (1, 2, 6, 7)
    samples: tuple[int, int] = (2, 24)  # fewest and most samples of a trajectory
    idle: float = 0.15  # chance it is built without a trajectory
    path_tolerance: float = 0.0  # chance the path guard is on
    continuity: tuple[str, ...] = ("default", "default", "wide", "tight", "loose")
    events: float = 0.5  # chance a loaded or spliced trajectory carries triggers and branches
    messages: float = 0.4  # chance those are robot_msgs messages (conditions), not callables
    off: float = 0.15  # chance a splice or an armed branch is planned off the state it has to join
    on_grid: float = 0.25  # chance every dt is exactly one period
    gentle: float = 0.5  # chance a trajectory moves at about 1 rad/s (else every sample is random)


EVERYTHING = {
    "tick": 10.0,
    "stall": 0.6,
    "bad_dt": 0.3,
    "load": 0.6,
    "splice": 1.2,
    "splice_bad": 0.5,
    "arm": 1.0,
    "disarm": 0.4,
    "predict": 1.0,
    "jump": 0.25,
    "drain": 0.3,
}

FAMILIES: dict[str, Profile] = {
    # No events at all: the plain JTC law through the branching controller.
    "plain": Profile(
        {"tick": 10, "stall": 0.8, "bad_dt": 0.5, "load": 0.8, "jump": 0.3, "predict": 0.6},
        events=0.0,
        path_tolerance=0.4,
    ),
    "idle": Profile(
        {
            "tick": 6,
            "stall": 0.3,
            "bad_dt": 0.3,
            "load": 0.3,
            "splice": 0.8,
            "splice_bad": 0.5,
            "arm": 0.8,
            "disarm": 0.4,
            "predict": 1.0,
        },
        idle=1.0,
    ),
    "triggers": Profile({"tick": 10, "stall": 1.2, "load": 1.4, "predict": 0.3}, events=1.0, idle=0.3),
    "branches": Profile(
        {"tick": 10, "stall": 0.6, "load": 1.0, "arm": 1.6, "disarm": 0.5, "predict": 0.4},
        events=1.0,
        messages=0.0,
    ),
    "messages": Profile(
        {"tick": 10, "stall": 0.6, "load": 1.2, "arm": 1.0, "splice": 0.8, "disarm": 0.3},
        events=1.0,
        messages=1.0,
    ),
    "splices": Profile(
        {"tick": 10, "stall": 0.5, "splice": 2.4, "splice_bad": 0.3, "predict": 1.0, "load": 0.2},
        events=0.3,
        off=0.1,
    ),
    "refused": Profile(
        {"tick": 8, "splice": 1.5, "splice_bad": 2.6, "arm": 1.6, "load": 0.8, "jump": 0.3, "bad_dt": 0.4},
        continuity=("default", "wide", "tight"),
        off=0.5,
        path_tolerance=0.3,
        gentle=0.8,
    ),
    "arm": Profile({"tick": 10, "stall": 0.5, "arm": 2.6, "disarm": 1.2, "predict": 0.5, "load": 0.2}),
    "predict": Profile(
        {"tick": 8, "predict": 4.0, "splice": 1.0, "load": 0.5, "stall": 0.4}, samples=(1, 12)
    ),
    "abort": Profile(
        {"tick": 8, "jump": 0.9, "splice": 1.2, "load": 0.6, "arm": 0.8, "predict": 0.8, "splice_bad": 0.3},
        path_tolerance=1.0,
        gentle=1.0,
        idle=0.0,
    ),
    # Stalls over dense events: one tick fires several, and follows a switch into the next segment's events.
    "cascade": Profile(
        {"tick": 5, "stall": 2.6, "load": 1.0, "splice": 1.0, "arm": 1.0},
        events=1.0,
        samples=(2, 8),
        on_grid=0.0,
    ),
    # Segment after segment: splices and always-true branches, nothing loaded in between.
    "chain": Profile(
        {"tick": 10, "stall": 0.4, "splice": 2.6, "arm": 1.6, "predict": 0.5},
        events=0.6,
        samples=(2, 8),
        idle=0.0,
        off=0.05,
    ),
    "mixed": Profile(EVERYTHING, steps=90, path_tolerance=0.5),
    "wide": Profile(EVERYTHING, steps=28, joints=(64,), samples=(1, 8), path_tolerance=0.4),
}
SEEDS_PER_FAMILY = 16

SIGNALS = {
    # Around each threshold a condition or a guard compares against, a NaN, and an int.
    "gripper_width_m": (0.001, 0.0039999, 0.004, 0.0040001, 0.03, math.nan),
    "vacuum_kpa": (10.0, 50.0, 50.0001, 80),
}
THRESHOLDS = {"gripper_width_m": 0.004, "vacuum_kpa": 50.0}
PAYLOADS = (
    {},
    {"n": 3},
    {"tag": "snapshot", "gain": 0.25},
    {"ids": (1, 2), "camera": "wrist"},
    {"late_s": "the caller's own"},  # the law writes its own late_s over it
)
BAD_SPLICES = (
    "past",
    "just_past",
    "nan",
    "inf",
    "minus_inf",
    "words",
    "other_joints",
    "fewer_joints",
    "none",
    "string",
    "empty",
    "far",
    "branch_off",
    "branch_other_joints",
)


@dataclass(frozen=True)
class Case:
    family: str
    seed: int

    def __str__(self) -> str:
        return f"branching-{self.family}-{self.seed:02d}"


def other_joints(count: int) -> tuple[str, ...]:
    return tuple(f"other_{index}" for index in range(count))


class Walk:
    """One seeded scenario: build a controller, then make `profile.steps` calls drawn by `profile.ops`."""

    def __init__(self, case: Case, profile: Profile) -> None:
        self.profile = profile
        # WHY the family in the seed: seed 3 of two families must not be the same random numbers.
        self.rng = np.random.default_rng([zlib.crc32(case.family.encode()), case.seed])
        self.recorder = kit.Recorder(str(case), BranchingJointTrajectoryController, SURFACE)
        self.names: tuple[str, ...] = ()
        self.on_grid = False
        self.tol_rad, self.tol_rad_s = 2e-3, 2e-2
        self.fresh = True  # the next tick is the first after a load: it samples t = 0 and adds no dt
        self.planned_dts: list[float] = []
        self.last_command = None
        self.last_state: JointState | None = None
        self.made = 0  # names handed out: t1, b2, seg3, ...
        self.branch_names: list[str] = []
        self.branch_times: list[float] = []  # decision points armed on the active segment

    # --- the run ---

    def run(self) -> kit.Script:
        rng, recorder = self.rng, self.recorder
        if self.build():
            eager = rng.random() < 0.7  # drain after every call, or now and then (events pile up between)
            names = list(self.profile.ops)
            weights = np.array([self.profile.ops[name] for name in names], dtype=float)
            weights /= weights.sum()
            for _ in range(self.profile.steps):
                getattr(self, f"op_{names[int(rng.choice(len(names), p=weights))]}")()
                if eager or rng.random() < 0.06:
                    recorder.drain()
            recorder.drain()
            if rng.random() < 0.2:
                self.finish_on_a_state_missing_a_joint()
        return recorder.script()

    def build(self) -> bool:
        rng, profile = self.rng, self.profile
        self.names = kit.joint_names(int(rng.choice(profile.joints)))
        self.on_grid = rng.random() < profile.on_grid
        self.new_state_layout()
        config = None
        if rng.random() < 0.7:
            config = JointTrajectoryConfig(
                path_tolerance_rad=self.per_joint(profile.path_tolerance, 0.3, 0.9),
                max_effort_nm=self.per_joint(0.6, 0.5, 5.0),
            )
        options = {}
        continuity = CONTINUITY[profile.continuity[int(rng.integers(len(profile.continuity)))]]
        if continuity is not None:
            self.tol_rad, self.tol_rad_s = continuity
            options = {"continuity_tol_rad": self.tol_rad, "continuity_tol_rad_s": self.tol_rad_s}
        if rng.random() < profile.idle:
            arguments = [(), (None,), (None, config)][int(rng.integers(3))]
        else:
            arguments = (self.draw_trajectory(),) if config is None else (self.draw_trajectory(), config)
        return self.recorder.init(*arguments, **options).ok

    def per_joint(self, chance: float, low: float, high: float) -> float | tuple[float, ...] | None:
        """A per-joint setting: off, one value for every joint, or one per joint."""
        rng = self.rng
        if rng.random() >= chance:
            return None
        if rng.random() < 0.5:
            return float(rng.uniform(low, high))
        return tuple(float(value) for value in rng.uniform(low, high, size=len(self.names)))

    # --- inputs ---

    def name(self, prefix: str) -> str:
        self.made += 1
        return f"{prefix}{self.made}"

    def draw_trajectory(self, start=None, *, names=None, joins: bool = False) -> JointTrajectory:
        """A trajectory for `names`: from (position, velocity) `start` when given, else from anywhere.
        `joins`: built so that its first sample is `start` (velocity, or the slope of its first segment)."""
        rng, profile = self.rng, self.profile
        names = self.names if names is None else names
        samples = int(rng.integers(profile.samples[0], profile.samples[1] + 1))
        options = dict(
            samples=samples,
            # WHY any start time: this controller's clock starts at the first sample, whatever its `t`.
            start=float(rng.choice([0.0, 0.0, rng.uniform(0.0, 0.2), -rng.uniform(0.0, 0.05)])),
            on_grid=self.on_grid and rng.random() < 0.8,
            velocities=bool(rng.random() < 0.7),
            accelerations=bool(rng.random() < 0.35),
            effort=bool(rng.random() < 0.6),
        )
        if joins:
            options.update(samples=max(samples, 2), velocities=bool(rng.random() < 0.8))
        if start is None and rng.random() < profile.gentle:
            count = len(names)
            start = (rng.normal(0.0, 1.0, size=count), rng.normal(0.0, 1.0, size=count))
        if start is None:
            return kit.random_trajectory(rng, names, **options)
        return kit.continuing_trajectory(rng, names, start[0], start[1], **options)

    def knock_off(self, position: np.ndarray, velocity: np.ndarray) -> None:
        """Move a start a set fraction of the continuity tolerance off, on one joint: just inside it, on it,
        just outside, far."""
        rng = self.rng
        joint = int(rng.integers(len(position)))
        factor = float(rng.choice([0.5, 0.999, 1.0, 1.001, 3.0, 50.0])) * float(rng.choice([-1.0, 1.0]))
        if rng.random() < 0.5:
            position[joint] += factor * (self.tol_rad if math.isfinite(self.tol_rad) else 2e-3)
        else:
            velocity[joint] += factor * (self.tol_rad_s if math.isfinite(self.tol_rad_s) else 2e-2)

    def event_time(self, owner: JointTrajectory, used: list[float]) -> float:
        """When, on `owner`'s clock, a trigger or a decision point lies."""
        rng = self.rng
        duration = float(owner.t[-1] - owner.t[0])
        roll = rng.random()
        if used and roll < 0.15:
            at_s = used[int(rng.integers(len(used)))]  # two events at one instant
        elif roll < 0.25:
            at_s = 0.0
        elif roll < 0.80:
            at_s = float(rng.uniform(0.0, duration))
        elif roll < 0.86:
            at_s = duration
        else:
            at_s = duration + float(rng.uniform(0.0, 0.1))  # past the end: fires while it holds
        if self.on_grid and rng.random() < 0.5:
            at_s = round(round(at_s / PERIOD_S) * PERIOD_S, 12)  # on a tick, as a planner writes it down
        used.append(at_s)
        return at_s

    def draw_trigger(self, at_s: float, as_message: bool):
        payload = dict(PAYLOADS[int(self.rng.integers(len(PAYLOADS)))])
        name = self.name("t")
        return TrajectoryTrigger(at_s, name, payload) if as_message else Trigger(at_s, name, payload)

    def draw_guard(self, label: str, names: tuple[str, ...]) -> kit.Guard:
        """A callable guard for a branch off a trajectory of `names` (one kind reads a measured joint)."""
        rng = self.rng
        roll = rng.random()
        if roll < 0.25:
            return kit.always(label)
        if roll < 0.45:
            return kit.never(label)
        if roll < 0.80:
            return kit.signal_below(label, "gripper_width_m", THRESHOLDS["gripper_width_m"], missing=1.0)
        return kit.joint_above(label, names[int(rng.integers(len(names)))], float(rng.normal()))

    def draw_condition(self) -> SignalCondition:
        rng = self.rng
        signal = ("gripper_width_m", "vacuum_kpa")[int(rng.integers(2))]
        return SignalCondition(signal, ("<", "<=", ">", ">=")[int(rng.integers(4))], THRESHOLDS[signal])

    def draw_branch(self, owner: JointTrajectory, at_s: float, depth: int, as_message: bool, spoil: str = ""):
        """A branch off `owner` at `at_s`, starting at the owner's state there (`spoil`: "off" it, or on
        "other_joints"), with its own triggers and, while `depth` allows, its own branches."""
        rng = self.rng
        position, velocity = kit.state_at(owner, at_s)
        names = owner.joint_names
        if spoil == "off":
            self.knock_off(position, velocity)
        elif spoil == "other_joints":
            names = other_joints(len(names))
        then = self.draw_trajectory((position, velocity), names=names, joins=True)
        triggers, branches = self.plan_events(then, depth, as_message) if rng.random() < 0.6 else ((), ())
        name = self.name("b")
        if self.branch_names and rng.random() < 0.1:
            name = self.branch_names[int(rng.integers(len(self.branch_names)))]  # two branches, one name
        self.branch_names.append(name)
        if as_message:
            then_message = ConditionalJointTrajectory(trajectory=then, triggers=triggers, branches=branches)
            return TrajectoryBranch(name, at_s, self.draw_condition(), then_message)
        guard = self.draw_guard(name, owner.joint_names)
        return Branch(
            name=name, at_s=at_s, guard=guard, trajectory=then, triggers=triggers, branches=branches
        )

    def plan_events(self, owner: JointTrajectory, depth: int, as_message: bool, spoil: str = ""):
        """(triggers, branches) on `owner`'s clock; branches only while `depth` > 0, nested ones one less."""
        rng = self.rng
        used: list[float] = []
        triggers = tuple(
            self.draw_trigger(self.event_time(owner, used), as_message)
            for _ in range(int(rng.integers(0, 4)))
        )
        count = int(rng.integers(0, 4)) if depth > 0 else 0
        if spoil:
            count = max(count, 1)
        branches = tuple(
            self.draw_branch(
                owner, self.event_time(owner, used), depth - 1, as_message, spoil if index == 0 else ""
            )
            for index in range(count)
        )
        return triggers, branches

    def new_state_layout(self) -> None:
        """How the measured states of this stretch list their joints."""
        rng = self.rng
        self.layout = str(rng.choice(["shuffled", "shuffled", "same", "reshuffled"]))
        self.order = [int(index) for index in rng.permutation(len(self.names))]
        self.extras = {name: float(rng.normal()) for name in ("gripper", "rail")[: int(rng.integers(0, 3))]}
        self.last_state = None

    def state(self, positions: np.ndarray | None = None) -> JointState:
        rng = self.rng
        if positions is None:
            positions = self.following()
        if self.layout == "same":  # the controller's own joints in its own order: no index map
            return kit.measured_state(self.names, positions)
        order = self.order
        if self.layout == "reshuffled":
            order = [int(index) for index in rng.permutation(len(self.names))]
        return kit.measured_state(
            self.names, positions, order=order, extras=self.extras, velocity=bool(rng.random() < 0.3)
        )

    def following(self) -> np.ndarray:
        """Where the arm is measured: where it was last told to be, a little off (well inside any path
        tolerance)."""
        count = len(self.names)
        active = self.recorder.controller.trajectory
        if self.last_command is not None and self.last_command.name == self.names:
            told = self.last_command.position
        elif active is not None:
            told = active.positions[0]
        else:
            told = np.zeros(count)
        return told + self.rng.normal(0.0, 0.01, size=count)

    def draw_signals(self):
        rng = self.rng
        roll = rng.random()
        if roll < 0.12:
            return None
        signals = {}
        for signal, values in SIGNALS.items():
            if rng.random() < 0.8:  # else this signal is missing: a condition on it never holds
                signals[signal] = values[int(rng.integers(len(values)))]
        return signals

    def draw_dt(self) -> float:
        rng = self.rng
        if self.on_grid:
            return PERIOD_S
        roll = rng.random()
        if roll < 0.55:
            return float(PERIOD_S * rng.uniform(0.2, 2.0))  # ordinary jitter
        if roll < 0.70:
            return PERIOD_S
        if roll < 0.78:
            return 0.0
        if roll < 0.80:
            return -0.0
        if roll < 0.92:
            return float(PERIOD_S * rng.integers(3, 11))  # a late tick: 3 to 10 periods
        if roll < 0.95:
            return 1e-10
        return float(PERIOD_S * rng.uniform(0.5, 1.5))

    def next_dt(self) -> float:
        return self.planned_dts.pop(0) if self.planned_dts else self.draw_dt()

    def clock_after(self, dts: list[float]) -> float:
        """The clock after ticks with these dts, summed the way the clock sums them: the very float."""
        clock = self.recorder.controller.clock_s
        for index, dt in enumerate(dts):
            if index == 0 and self.fresh:
                continue
            clock += dt
        return clock

    def switch_time(self) -> float:
        """A switch time or a decision point ahead, on the active segment's clock."""
        rng = self.rng
        controller = self.recorder.controller
        clock = controller.clock_s
        roll = rng.random()
        if roll < 0.30 or roll >= 0.92:
            # Exactly on a tick: plan the next ticks' dts and aim at the clock they add up to.
            self.planned_dts = [self.draw_dt() for _ in range(int(rng.integers(1, 6)))]
            on_a_tick = self.clock_after(self.planned_dts)
            # ... or 5e-10 s past it: the tick is then a round-off short of at_s and still crosses.
            return on_a_tick if roll < 0.30 else on_a_tick + 5e-10
        if roll < 0.55:
            return clock + float(rng.uniform(0.0, 0.08))  # between two ticks
        if roll < 0.63:
            return clock  # at the clock itself: the earliest time that is not in the past
        if roll < 0.80 and controller.trajectory is not None:
            duration = float(controller.trajectory.t[-1] - controller.trajectory.t[0])
            return max(duration, clock) + float(rng.uniform(0.0, 0.15))  # past the active trajectory's end
        # A time a planner writes down: a multiple of the period, a few ulps off the summed clock.
        return round(clock + PERIOD_S * int(rng.integers(1, 8)), 12)

    # --- the calls ---

    def loaded(self, outcome: kit.Outcome, names: tuple[str, ...]) -> None:
        """A `load` or `replace_input` returned: when it was accepted, a new segment starts fresh."""
        if not outcome.ok:
            return
        self.fresh = True
        self.planned_dts.clear()
        self.branch_times.clear()
        self.last_command = None
        if names != self.names:
            self.names = names
            self.new_state_layout()

    def tick(self, dt: float, state: JointState | None = None) -> None:
        rng = self.rng
        if state is None:
            # Now and then the very same state object twice (the selector's identity shortcut).
            reuse = self.last_state is not None and rng.random() < 0.08
            state = self.last_state if reuse else self.state()
        if type(dt) is float and rng.random() < 0.04:
            dt = np.float64(dt)  # a loop that measures its period with numpy
        signals = self.draw_signals()
        how = rng.random()
        if signals is None and how < 0.5:
            outcome = self.recorder.call("tick", state, dt, may_raise=(ValueError,))
        elif how < 0.8:
            outcome = self.recorder.call("tick", state, dt, signals, may_raise=(ValueError,))
        else:
            outcome = self.recorder.call("tick", state, dt, signals=signals, may_raise=(ValueError,))
        if outcome.ok:
            self.last_command = outcome.value[0]
            self.fresh = False
        self.last_state = state

    def op_tick(self) -> None:
        self.tick(self.next_dt())

    def op_stall(self) -> None:
        self.tick(
            1 if self.rng.random() < 0.1 else float(self.rng.uniform(0.05, 0.4))
        )  # 1: an int, a whole second

    def op_bad_dt(self) -> None:
        self.tick([math.nan, -0.001, math.inf, -math.inf, -5e-324][int(self.rng.integers(5))])

    def op_load(self) -> None:
        """`load` or `replace_input`: a plain trajectory or a message, with or without events, sometimes onto
        other joints, sometimes one the controller has to refuse."""
        rng, recorder, profile = self.rng, self.recorder, self.profile
        roll = rng.random()
        if roll < 0.04:
            recorder.call("load", None, may_raise=(TypeError,))
            return
        if roll < 0.07:
            recorder.call("replace_input", "not a trajectory", may_raise=(TypeError,))
            return
        if roll < 0.10:
            empty = JointTrajectory(t=[], joint_names=self.names, positions=np.zeros((0, len(self.names))))
            recorder.call("load", empty, name=self.name("seg"), may_raise=(ValueError,))
            return
        names = self.names
        if roll < 0.25:
            names = kit.joint_names(int(rng.choice(profile.joints)))
        trajectory = self.draw_trajectory(names=names)
        as_message = rng.random() < profile.messages
        triggers, branches = (), ()
        if rng.random() < profile.events:
            spoil = ""
            if rng.random() < 0.6 * profile.off:
                spoil = ("off", "other_joints")[int(rng.integers(2))]
            triggers, branches = self.plan_events(trajectory, 2, as_message, spoil)
        # SpliceError: a branch that does not start at its owner's state. ValueError: a per-joint
        # max_effort_nm or path_tolerance_rad sized for the joints before.
        refusals = (SpliceError, ValueError)
        options = {"name": self.name("seg")} if rng.random() < 0.6 else {}
        if as_message:
            message = ConditionalJointTrajectory(trajectory=trajectory, triggers=triggers, branches=branches)
            if rng.random() < 0.4:
                outcome = recorder.call("replace_input", message, may_raise=refusals)
            else:
                if rng.random() < 0.3:  # the caller's own events alongside the message's
                    options["triggers"] = (self.draw_trigger(self.event_time(trajectory, []), False),)
                outcome = recorder.call("load", message, may_raise=refusals, **options)
        elif not triggers and not branches and rng.random() < 0.4:
            outcome = recorder.call("replace_input", trajectory, may_raise=refusals)
        else:
            if triggers or rng.random() < 0.3:
                options["triggers"] = triggers
            if branches or rng.random() < 0.3:
                options["branches"] = branches
            outcome = recorder.call("load", trajectory, may_raise=refusals, **options)
        self.loaded(outcome, names)

    def op_splice(self) -> None:
        """A splice ahead, planned from the predicted state there (now and then knocked off it)."""
        rng, recorder, profile = self.rng, self.recorder, self.profile
        at_s = self.switch_time()
        predicted = recorder.call("predicted_state", at_s, may_raise=(SpliceError,))  # SpliceError: idle
        count = len(self.names)
        position, velocity = rng.normal(0.0, 1.0, size=count), rng.normal(0.0, 1.0, size=count)
        if predicted.ok:
            position, velocity = np.array(predicted.value.position), np.array(predicted.value.velocity)
        if rng.random() < profile.off:
            self.knock_off(position, velocity)
        trajectory = self.draw_trajectory((position, velocity), joins=True)
        as_message = rng.random() < profile.messages
        triggers, branches = (), ()
        if rng.random() < 0.6 * profile.events:
            triggers, branches = self.plan_events(trajectory, 1, as_message)
        options = {"at_s": at_s, "name": self.name("seg")}
        if rng.random() < 0.06:
            options["at_s"] = np.float64(at_s)
        if rng.random() < 0.06:
            options["name"] = ("it's", 'say "go"', "")[int(rng.integers(3))]
        if as_message:
            trajectory = ConditionalJointTrajectory(
                trajectory=trajectory, triggers=triggers, branches=branches
            )
        else:
            if triggers or rng.random() < 0.2:
                options["triggers"] = triggers
            if branches or rng.random() < 0.2:
                options["branches"] = branches
        recorder.call("splice", trajectory, may_raise=(SpliceError,), **options)

    def op_splice_bad(self) -> None:
        """A splice the controller has to refuse (SpliceError, or the TypeError / ValueError of an input
        that is not a trajectory or a time)."""
        rng, recorder = self.rng, self.recorder
        controller = recorder.controller
        clock = controller.clock_s
        count = len(self.names)
        kind = BAD_SPLICES[int(rng.integers(len(BAD_SPLICES)))]
        at_s: object = clock + float(rng.uniform(0.0, 0.1))
        ahead = controller.trajectory is not None and controller.status != "aborted"
        position, velocity = rng.normal(0.0, 1.0, size=count), rng.normal(0.0, 1.0, size=count)
        if ahead and kind != "far":
            position, velocity = kit.state_at(controller.trajectory, at_s)
        trajectory: object = self.draw_trajectory((position, velocity), joins=True)
        options: dict = {}
        if kind == "none":
            trajectory = None
        elif kind == "string":
            trajectory = "not a trajectory"
        elif kind == "empty":
            trajectory = JointTrajectory(t=[], joint_names=self.names, positions=np.zeros((0, count)))
        elif kind == "other_joints":
            trajectory = self.draw_trajectory((position, velocity), names=other_joints(count), joins=True)
        elif kind == "fewer_joints":
            names = self.names[:-1] if count > 1 else (*self.names, "one_more")
            trajectory = self.draw_trajectory(names=names)
        elif kind in ("branch_off", "branch_other_joints"):
            spoil = "off" if kind == "branch_off" else "other_joints"
            _, options["branches"] = self.plan_events(trajectory, 1, False, spoil)
        elif kind != "far":
            at_s = {
                "past": clock - float(rng.uniform(1e-6, 0.3)),
                "just_past": math.nextafter(clock, -math.inf),
                "nan": math.nan,
                "inf": math.inf,
                "minus_inf": -math.inf,
                "words": "soon",
            }[kind]
        recorder.call(
            "splice",
            trajectory,
            at_s=at_s,
            name=self.name("seg"),
            may_raise=(TypeError, ValueError),
            **options,
        )

    def op_arm(self) -> None:
        """`arm_branch`: a branch off the active segment, as a callable `Branch` or a `TrajectoryBranch`."""
        rng, recorder, profile = self.rng, self.recorder, self.profile
        controller = recorder.controller
        owner = controller.trajectory
        if owner is None:  # idle: refused, whatever the branch
            owner = self.draw_trajectory()
            branch = self.draw_branch(owner, 0.05, 0, bool(rng.random() < profile.messages))
            recorder.call("arm_branch", branch, may_raise=(SpliceError,))
            return
        clock = controller.clock_s
        roll = rng.random()
        if self.branch_times and roll < 0.2:
            at_s = self.branch_times[
                int(rng.integers(len(self.branch_times)))
            ]  # a second branch at one instant
        elif roll < 0.3:
            at_s = max(clock - float(rng.uniform(0.0, 0.1)), 0.0)  # a decision point already passed
        else:
            at_s = max(self.switch_time(), 0.0)
        spoil = "off" if rng.random() < profile.off else ""
        if controller.status != "aborted" and rng.random() < 0.3:
            # What a planner does: ask the controller where the segment will be, then plan the branch there.
            recorder.call("predicted_state", at_s)
        branch = self.draw_branch(owner, at_s, 1, bool(rng.random() < profile.messages), spoil)
        if recorder.call("arm_branch", branch, may_raise=(SpliceError,)).ok:
            self.branch_times.append(at_s)

    def op_disarm(self) -> None:
        rng = self.rng
        name = "nobody"
        if self.branch_names and rng.random() < 0.75:
            recent = self.branch_names[-6:]
            name = recent[int(rng.integers(len(recent)))]
        self.recorder.call("disarm", name)

    def op_predict(self) -> None:
        rng = self.rng
        controller = self.recorder.controller
        clock = controller.clock_s
        duration = 0.5
        if controller.trajectory is not None:
            duration = float(controller.trajectory.t[-1] - controller.trajectory.t[0])
        times: list[object] = [
            clock,
            clock + float(rng.uniform(0.0, 0.3)),
            float(rng.uniform(-0.1, duration + 0.2)),
            float(rng.uniform(0.0, duration)),
            duration,
            duration - 1e-10,  # inside the end tolerance
            math.inf,
            -math.inf,
            0,
            np.float64(clock + 0.01),
        ]
        at_s = times[int(rng.integers(len(times)))]
        method = "predicted_state" if rng.random() < 0.5 else "predicted_accel"
        self.recorder.call(method, at_s, may_raise=(SpliceError,))  # SpliceError: idle

    def op_jump(self) -> None:
        """A measured state off the path: far, NaN, or inf. With the path guard on, this aborts."""
        rng = self.rng
        positions = self.following()
        joint = int(rng.integers(len(self.names)))
        kind = ["far", "far", "nan", "inf_then_nan", "all_nan", "minus_inf"][int(rng.integers(6))]
        if kind == "far":
            positions[joint] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.0, 3.0))
        elif kind == "nan":
            positions[joint] = math.nan
        elif kind == "inf_then_nan":  # numpy's nan_to_num ranks the NaN joint above the inf one
            positions[0] = math.inf
            positions[-1] = math.nan
        elif kind == "all_nan":
            positions[:] = math.nan
        else:
            positions[joint] = -math.inf
        self.tick(self.next_dt(), self.state(positions))

    def op_drain(self) -> None:
        self.recorder.drain()

    def finish_on_a_state_missing_a_joint(self) -> None:
        """The scenario's last call: a tick whose state lacks the controller's last joint (KeyError, unless
        it is idle and holds whatever it is shown). Compared by its output alone, as CONTRACT amendment 2
        item 5 allows the plain JTC twin: how far the tick got before it raised is not pinned."""
        names = self.names[:-1] or ("gripper",)
        state = JointState(name=names, position=np.zeros(len(names)))
        self.recorder.call_last("tick", state, PERIOD_S, may_raise=(KeyError,))


# --- scenarios that are not walks ----------------------------------------------------------------------


def record_construction(case: Case) -> kit.Script:
    """`BranchingJointTrajectoryController(...)` in each way it is built or refuses to be built."""
    rng = np.random.default_rng([zlib.crc32(b"construct"), case.seed])
    recorder = kit.Recorder(str(case), BranchingJointTrajectoryController, SURFACE)
    names = kit.joint_names(3)
    trajectory = kit.random_trajectory(rng, names, samples=6)
    two = (0.5, 0.25)  # a per-joint setting for two joints, on a three-joint trajectory
    wide = kit.joint_names(64)
    wide_config = JointTrajectoryConfig(
        path_tolerance_rad=tuple(float(v) for v in rng.uniform(5.0, 9.0, size=64)),
        max_effort_nm=tuple(float(v) for v in rng.uniform(0.5, 5.0, size=64)),
    )
    builds = [
        ((), {}, ()),
        ((None, None), {}, ()),
        ((trajectory,), {}, ()),
        ((trajectory, JointTrajectoryConfig(max_effort_nm=2.0)), {"continuity_tol_rad": 1e-3}, ()),
        ((), {"trajectory": trajectory, "config": None, "continuity_tol_rad_s": 0.5}, ()),
        ((None,), {"continuity_tol_rad": 5, "continuity_tol_rad_s": 1}, ()),  # ints: stored as floats
        (("not a trajectory",), {}, (TypeError,)),
        ((JointTrajectory(t=[], joint_names=names, positions=np.zeros((0, 3))),), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(max_effort_nm=two)), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(path_tolerance_rad=two)), {}, (ValueError,)),
        ((kit.random_trajectory(rng, wide, samples=3), wide_config), {}, ()),
        ((None, JointTrajectoryConfig(max_effort_nm=two)), {}, ()),  # sized for two joints: refused at load
    ]
    args, kwargs, may_raise = builds[case.seed]
    if recorder.init(*args, may_raise=may_raise, **kwargs).ok:
        for attribute in ("continuity_tol_rad", "continuity_tol_rad_s", "config"):
            recorder.read(attribute)
        for load in (False, True):
            if load:
                recorder.call("load", trajectory, may_raise=(ValueError,))  # ValueError: a per-joint setting
            active = recorder.controller.trajectory
            state_names = names if active is None else active.joint_names
            state = kit.measured_state(state_names, np.zeros(len(state_names)))
            for dt in (PERIOD_S, 0.013, 0.0):
                recorder.call("tick", state, dt)
            recorder.call("predicted_state", 0.02, may_raise=(SpliceError,))  # SpliceError: idle
            recorder.call("predicted_accel", 0.02, may_raise=(SpliceError,))
        recorder.drain()
    return recorder.script()


CONSTRUCTIONS = 12

INCLUSIVE = ("splice position", "splice velocity", "arm_branch position", "load branch velocity")
"""The joins of `record_inclusive`, each once with the error ON its tolerance and once one float past it."""


def record_inclusive(case: Case) -> kit.Script:
    """A splice or a branch whose start is off the state it joins by EXACTLY the continuity tolerance
    (accepted: the check is `error <= tolerance`), or whose tolerance is one float smaller than its error
    (SpliceError). A twin that compares with `<`, or that computes the error one ULP differently, answers
    the other way.

    WHY a probe: the tolerance must equal the error bit for bit, and the error is only known once the
    controller's prediction is. So a controller with the default tolerances is given the same ticks first,
    the tolerance is set to the error it implies, and the controller under test is built with that.
    """
    rng = np.random.default_rng([zlib.crc32(b"inclusive"), case.seed])
    recorder = kit.Recorder(str(case), BranchingJointTrajectoryController, SURFACE)
    join, quantity = INCLUSIVE[case.seed % len(INCLUSIVE)].rsplit(" ", 1)
    on_the_tolerance = (case.seed // len(INCLUSIVE)) % 2 == 0
    names = kit.joint_names(int(rng.choice([1, 2, 6, 7])))
    count = len(names)
    first = kit.continuing_trajectory(
        rng, names, rng.normal(size=count), rng.normal(size=count), samples=int(rng.integers(8, 20))
    )
    state = kit.measured_state(names, np.zeros(count))
    dts = [float(PERIOD_S * rng.uniform(0.5, 1.5)) for _ in range(int(rng.integers(3, 9)))]
    joint = int(rng.integers(count))
    offset = float(rng.uniform(1e-3, 5e-3)) * float(rng.choice([-1.0, 1.0]))

    probe = BranchingJointTrajectoryController(first)
    for dt in dts:
        probe.tick(state, dt)
    at_s = probe.clock_s + float(rng.uniform(0.0, 0.05))
    predicted = probe.predicted_state(at_s)
    position, velocity = np.array(predicted.position), np.array(predicted.velocity)
    if quantity == "velocity":
        velocity[joint] += offset
        error = float(abs(velocity[joint] - predicted.velocity[joint]))  # the law's own subtraction
        setting = "continuity_tol_rad_s"
    else:
        position[joint] += offset
        error = float(abs(position[joint] - predicted.position[joint]))
        setting = "continuity_tol_rad"
    tolerance = error if on_the_tolerance else math.nextafter(error, 0.0)
    start = kit.continuing_trajectory(rng, names, position, velocity, samples=int(rng.integers(2, 10)))
    name = "on the tolerance" if on_the_tolerance else "one float past it"
    branch = Branch(name, at_s, kit.always(name), start)

    if join == "load branch":
        recorder.init(**{setting: tolerance})
        joined = recorder.call("load", first, branches=(branch,), may_raise=(SpliceError,))
        if not joined.ok:
            recorder.call("load", first)
    else:
        recorder.init(first, **{setting: tolerance})
    for dt in dts:
        recorder.call("tick", state, dt)
    if join == "splice":
        joined = recorder.call("splice", start, at_s=at_s, name=name, may_raise=(SpliceError,))
    elif join == "arm_branch":
        joined = recorder.call("arm_branch", branch, may_raise=(SpliceError,))
    # The scenario is on the boundary by construction; were it not, it would not be this scenario.
    assert joined.ok is on_the_tolerance, (str(case), joined)
    for _ in range(10):
        recorder.call("tick", state, PERIOD_S)
    recorder.drain()
    return recorder.script()


CASES = [
    *(Case(family, seed) for family in FAMILIES for seed in range(SEEDS_PER_FAMILY)),
    *(Case("inclusive", seed) for seed in range(SEEDS_PER_FAMILY)),
    *(Case("construct", seed) for seed in range(CONSTRUCTIONS)),
]


def record(case: Case) -> kit.Script:
    """The scenario of `case`, recorded on the Python branching JTC."""
    if case.family == "inclusive":
        return record_inclusive(case)
    if case.family == "construct":
        return record_construction(case)
    return Walk(case, FAMILIES[case.family]).run()


# --- the tests ----------------------------------------------------------------------------------------


def test_the_cpp_branching_jtc_has_the_whole_surface_of_the_python_one():
    """Same public names, the same properties, the same parameters and defaults on every call."""
    candidate = cpp_class()
    differences = kit.surface_differences(BranchingJointTrajectoryController, candidate)
    assert not differences, f"{candidate.__name__}: " + "; ".join(differences)
    trajectory = kit.random_trajectory(np.random.default_rng(0), kit.joint_names(2), samples=5)
    for arguments in ((), (trajectory,)):  # idle, and loaded
        built = candidate(*arguments)
        missing = kit.attribute_differences(BranchingJointTrajectoryController(*arguments), built)
        assert not missing, f"a built {candidate.__name__} has no attribute " + ", ".join(missing)
        assert (
            isinstance(built, Controller) and isinstance(built, Replannable) and isinstance(built, SelfReport)
        )


def test_the_cpp_branching_jtc_is_built_and_refuses_to_be_built_as_the_python_one():
    """The constructions, one scenario (and one pair of proof files) each, in one test, as in
    tests/test_cpp_parity_submit.py."""
    candidate = cpp_class()
    failures = []
    for case in CASES:
        if case.family == "construct":
            try:
                kit.assert_parity(record(case), candidate)
            except AssertionError as failure:
                failures.append(str(failure))
    assert not failures, "\n\n".join(failures)


@pytest.mark.parametrize("case", [case for case in CASES if case.family != "construct"], ids=str)
def test_the_cpp_branching_jtc_answers_every_call_as_the_python_one(case):
    candidate = cpp_class()
    kit.assert_parity(record(case), candidate)
