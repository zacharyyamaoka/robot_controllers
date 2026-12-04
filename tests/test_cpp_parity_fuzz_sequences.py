"""State-sequence fuzz: the C++ joint trajectory controllers against the Python ones, call by call.

Written by an independent breaker (2026-12-02, round 1), not by whoever ported the law. The lens is STATE
SEQUENCES: long random interleavings of every public call with random arguments (invalid ones included),
several controllers alive at once and sharing trajectories and branches, a controller used again after an
abort, a refusal or a guard that raised, thousands of ticks in a row, and events drained late or never.

How it compares: every call is one `parity_kit.Step`, played on the Python law and then on the C++ twin
through two `parity_kit.Player`s that share one `Labels`. The two transcript lines (the call's answer or
exception, then every public attribute and `diagnostics()`, floats by `float.hex()`) must be equal after EVERY
call; the first call that differs fails the test with the calls that led to it. Unlike the recorded scenarios
of tests/test_cpp_parity_submit.py and tests/test_cpp_parity_branching.py, the next call is drawn while both
run, so a walk can go on for thousands of calls.

    PARITY_FUZZ_SEEDS=64 PARITY_FUZZ_FIRST=100000 pytest tests/test_cpp_parity_fuzz_sequences.py -k walk

runs more seeds than the committed handful (round 1 swept seeds from 100000 on; other rounds start elsewhere).
By default a few seeds of each walk run; PARITY_FUZZ=full runs the committed counts (10 and 6 seeds).

Three parts:

1. The walks (pass): `JtcWalk` and `BranchingWalk`, one to eight controllers alive at once.
2. Boundaries a walk seldom lands on, each aimed at (pass): a switch exactly half-way through a blend, a time
   exactly on a fade's end, a decision a round-off ahead of the clock, a full event backlog. A library with
   one comparison changed fails each of them (and the walks fail the other changes tried), so they can go red.
3. The differences round 1 found (each FAILS on the port as committed): one test per difference, with both
   answers in its message.

The one allowance of CONTRACT amendment 2 item 5 is kept: a tick whose state cannot be read (a joint missing,
or no state at all) is only ever a walk's LAST call, compared by its exception alone.
"""

from __future__ import annotations

import collections
import math
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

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

from robot_controllers.controllers.branching_jtc import Branch, BranchingJointTrajectoryController, Trigger
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

PERIOD_S = kit.PERIOD_S
# WHY one switch for how many seeds (2026-12-02): the full walks take minutes, and a file run on every change
# has to stay quick. The default ("small") runs a few seeds of every walk; PARITY_FUZZ=full runs the counts
# the breaker rounds committed. Every test aimed at an edge and every pinned difference runs in both.
FUZZ_SIZE = os.environ.get("PARITY_FUZZ", "small")
if FUZZ_SIZE not in ("small", "full"):
    raise ValueError(f'PARITY_FUZZ is "small" (the default) or "full", not {FUZZ_SIZE!r}')
FULL = FUZZ_SIZE == "full"

FIRST_SEED = int(os.environ.get("PARITY_FUZZ_FIRST", "100000"))
SEEDS = int(os.environ.get("PARITY_FUZZ_SEEDS", "10" if FULL else "3"))  # an explicit count wins
LONG_WALKS = 2 if FULL else 1

JTC_SURFACE = kit.Surface(
    name="joint_trajectory_controller",
    attributes=(
        "status",
        "message",
        "clock_s",
        "time_remaining_s",
        "active_name",
        "active_input",
        "pending",
        "trajectory",
    ),
)
BRANCHING_SURFACE = kit.Surface(
    name="branching_joint_trajectory_controller",
    attributes=("status", "message", "clock_s", "active", "time_s", "active_input", "trajectory"),
    guards=True,
)

compared_calls = 0
"""Every call compared in this process, so a sweep can say how many it made."""


def jtc_cpp() -> type:
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp

    return JointTrajectoryControllerCpp


def branching_cpp() -> type:
    module = pytest.importorskip("robot_controllers.controllers.branching_jtc_cpp")
    return module.BranchingJointTrajectoryControllerCpp


# --- two implementations, one call at a time ----------------------------------------------------------


class Difference(AssertionError):
    """One call the two implementations answered differently."""


class Pair:
    """The Python law and its C++ twin, built alike and given the very same calls, compared after each."""

    def __init__(self, case: str, reference: type, candidate: type, surface: kit.Surface) -> None:
        self.case = case
        self.labels = kit.Labels()
        self.python = kit.Player(reference, surface, self.labels)
        self.cpp = kit.Player(candidate, surface, self.labels)
        self.count = 0
        self.recent: collections.deque[str] = collections.deque(maxlen=10)

    @property
    def reference(self) -> Any:
        """The Python instance, for a walk to READ while it plans its next call."""
        return self.python.controller

    def call(self, name: str, /, *args: Any, after: bool = True, **kwargs: Any) -> kit.Outcome:
        global compared_calls
        step = kit.Step(name, args, kwargs, after)
        call = kit.render_call(step, self.labels)
        expected, outcome = self.python.play(step, call)
        actual, _ = self.cpp.play(step, call)
        self.count += 1
        compared_calls += 1
        self.recent.append(expected if len(expected) < 400 else expected[:400] + "...")
        if expected != actual:
            before = "\n".join(f"    {line}" for line in list(self.recent)[:-1])
            raise Difference(
                kit.explain(self.case, self.count, self.count, expected, actual, "cpp")
                + f"\n  the calls before it (python's lines):\n{before}"
            )
        return outcome

    def read(self, attribute: str) -> kit.Outcome:
        return self.call(kit.READ, attribute, after=False)

    def drain(self) -> kit.Outcome:
        return self.call("drain_events", after=False)

    def last(self, name: str, /, *args: Any, **kwargs: Any) -> kit.Outcome:
        """A walk's last call, compared by its answer alone (the allowance in the module docstring)."""
        return self.call(name, *args, after=False, **kwargs)


# --- inputs both walks draw ---------------------------------------------------------------------------

NAMES = ("", "next", "it's", 'say "go"', "größer", "x" * 70, 7, None, 2.5, ("t", 1), True)
"""Names beyond n1, n2, ...: quotes (messages spell names with repr), the default, long, and not strings."""

BAD_DTS = (math.nan, math.inf, -math.inf, -0.01, -1e-300, None, "soon", "", [0.01], complex(0.01, 0.0))
ODD_DTS = (
    "0.01",
    " 5e-3 ",
    True,
    False,
    1,
    np.float32(0.01),
    np.int64(0),
    Fraction(1, 128),
    Decimal("0.0100"),
)
"""Not floats, but `float()` reads them: a tick takes them as the Python law does."""

BAD_TIMES = ("soon", None, [1.0], complex(1.0, 0.0), "")
ODD_TIMES = (math.inf, -math.inf, 1e300, -1e300, -0.0, "0.02", True, np.float32(0.25), 3, Fraction(1, 8))


def other_names(count: int) -> tuple[str, ...]:
    return tuple(f"axis_{index}" for index in range(count))


def empty_trajectory(names: tuple[str, ...]) -> JointTrajectory:
    return JointTrajectory(t=np.zeros(0), joint_names=names, positions=np.zeros((0, len(names))))


POW_BLEND_S = 0.9898385602834381
"""A blend for which glibc's pow(d, 2.0) and d * d round differently (found by search on this machine): the
Python law's `fade.duration_s**2` is the libm call."""

GRID_S = 1.0 / 64.0
"""The period of a walk on the binary grid. WHY: 1/64 s and its multiples add up exactly, so a clock lands ON
a switch time, a trajectory's end, a fade's end and the half-way point of a fade; 0.01 s only comes near."""


def trajectory_on(
    rng: np.random.Generator,
    times: np.ndarray,
    names: tuple[str, ...],
    start,
    *,
    velocities: bool,
    accelerations: bool,
    effort: bool,
) -> JointTrajectory:
    """`parity_kit.random_trajectory` / `continuing_trajectory` on sample times given."""
    shape = (len(times), len(names))
    if start is None:
        positions, speeds = rng.normal(0.0, 1.0, size=shape), rng.normal(0.0, 2.0, size=shape)
    else:
        speeds = rng.normal(0.0, 1.0, size=shape)
        speeds[0] = start[1]
        positions = np.empty(shape)
        positions[0] = start[0]
        for index in range(1, len(times)):
            positions[index] = positions[index - 1] + speeds[index - 1] * (times[index] - times[index - 1])
    return JointTrajectory(
        t=times,
        joint_names=names,
        positions=positions,
        velocities=speeds if velocities else None,
        accelerations=rng.normal(0.0, 5.0, size=shape) if accelerations else None,
        effort=rng.normal(0.0, 3.0, size=shape) if effort else None,
    )


class Draws:
    """What both walks draw alike: trajectories, measured states and tick periods."""

    def __init__(self, rng: np.random.Generator, pool: dict[tuple[str, ...], list[JointTrajectory]]) -> None:
        self.rng = rng
        self.pool = pool  # trajectories every walk of the test shares, by joint names
        self.names: tuple[str, ...] = ()
        self.on_grid = False
        self.binary = bool(rng.random() < 0.25)  # every time of this walk is a multiple of 1/64 s
        self.period = GRID_S if self.binary else PERIOD_S
        self.nonfinite = 0.0
        self.long = 0.0
        self.made = 0
        self.order: list[int] = []
        self.extras: dict[str, float] = {}
        self.layout = "same"
        self.last_state: JointState | None = None

    def label(self, prefix: str) -> Any:
        self.made += 1
        if self.rng.random() < 0.06:
            return NAMES[int(self.rng.integers(len(NAMES)))]
        return f"{prefix}{self.made}"

    def trajectory(self, start=None, *, names=None, samples: int | None = None, joins: bool = False):
        """A trajectory for `names`: from (position, velocity) `start` when given, else from anywhere, or one
        another walk already uses (the very object)."""
        rng = self.rng
        names = self.names if names is None else names
        shared = self.pool.setdefault(names, [])
        if start is None and samples is None and shared and rng.random() < 0.12:
            return shared[int(rng.integers(len(shared)))]
        if samples is None:
            samples = int(rng.choice([1, 2, 2, 3, 4, 6, 9, 14, 24, 40, 80]))
            if rng.random() < self.long:
                samples = int(rng.integers(150, 600))
        options = dict(
            samples=samples,
            start=float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.0, 0.2), -rng.uniform(0.0, 0.08)])),
            on_grid=self.on_grid and rng.random() < 0.8,
            velocities=bool(rng.random() < 0.7),
            accelerations=bool(rng.random() < 0.35),
            effort=bool(rng.random() < 0.6),
        )
        if joins:
            options.update(velocities=bool(rng.random() < 0.85))
        if start is None and rng.random() < 0.5:
            count = len(names)
            start = (rng.normal(0.0, 1.0, size=count), rng.normal(0.0, 1.0, size=count))
        if self.binary:
            first = float(rng.choice([0.0, 0.0, 0.0, 2 * GRID_S, -GRID_S]))
            gaps = rng.integers(1, 5, size=samples - 1) * GRID_S
            times = first + np.concatenate([[0.0], np.cumsum(gaps)])
            del options["samples"], options["start"], options["on_grid"]
            trajectory = trajectory_on(rng, times, names, start, **options)
        elif start is None:
            trajectory = kit.random_trajectory(rng, names, **options)
        else:
            trajectory = kit.continuing_trajectory(rng, names, start[0], start[1], **options)
        if not joins:
            if rng.random() < self.nonfinite:
                trajectory = kit.with_nonfinite_samples(rng, trajectory)
            if len(trajectory) >= 4 and rng.random() < 0.08:
                # A slice of another message: its arrays are views into that one's (robot_msgs keeps them).
                trajectory = trajectory[1:] if rng.random() < 0.5 else trajectory[::2]
        if len(shared) < 12:
            shared.append(trajectory)
        return trajectory

    def new_layout(self) -> None:
        rng = self.rng
        self.layout = str(rng.choice(["same", "shuffled", "shuffled", "reshuffled"]))
        self.order = [int(index) for index in rng.permutation(len(self.names))]
        self.extras = {name: float(rng.normal()) for name in ("gripper", "rail")[: int(rng.integers(0, 3))]}
        self.last_state = None

    def state(self, positions: np.ndarray) -> JointState:
        rng = self.rng
        if self.last_state is not None and self.last_state.name == self.names and rng.random() < 0.03:
            return self.last_state  # the very same state object twice (the selector's identity shortcut)
        if self.layout == "same":
            state = kit.measured_state(self.names, positions)
        else:
            order = self.order
            if self.layout == "reshuffled":
                order = [int(index) for index in rng.permutation(len(self.names))]
            state = kit.measured_state(
                self.names, positions, order=order, extras=self.extras, velocity=bool(rng.random() < 0.3)
            )
        self.last_state = state
        return state

    def dt(self) -> Any:
        rng = self.rng
        if self.binary:
            return GRID_S * float(rng.choice([1, 1, 1, 1, 1, 1, 0, 2, 3, 8]))
        if self.on_grid:
            return PERIOD_S
        roll = rng.random()
        if roll < 0.55:
            return float(PERIOD_S * rng.uniform(0.2, 2.0))
        if roll < 0.72:
            return PERIOD_S
        if roll < 0.79:
            return 0.0
        if roll < 0.81:
            return -0.0
        if roll < 0.90:
            return float(PERIOD_S * rng.integers(3, 11))  # a late tick
        if roll < 0.93:
            return 1e-10
        if roll < 0.96:
            return np.float64(PERIOD_S * rng.uniform(0.5, 1.5))
        return ODD_DTS[int(rng.integers(len(ODD_DTS)))]

    def unreadable_state(self) -> Any:
        """A state a tick cannot read its joints from."""
        rng = self.rng
        roll = rng.random()
        if roll < 0.6 or len(self.names) < 2:
            missing = int(rng.integers(len(self.names)))
            kept = tuple(name for index, name in enumerate(self.names) if index != missing)
            return JointState(name=(*kept, "someone_else"), position=np.zeros(len(kept) + 1))
        if roll < 0.8:
            return JointState(name=other_names(len(self.names)), position=np.zeros(len(self.names)))
        return None


# --- the plain joint trajectory controller ------------------------------------------------------------


class JtcWalk(Draws):
    """One `JointTrajectoryController` and its twin, driven through every public call."""

    OPS = {
        "tick": 10.0,
        "burst": 0.5,
        "stall": 0.4,
        "bad_dt": 0.3,
        "submit": 2.2,
        "submit_bad": 0.6,
        "submit_measured": 0.5,
        "cancel": 0.3,
        "replace": 0.4,
        "replace_bad": 0.2,
        "predict": 1.4,
        "predict_bad": 0.2,
        "drain": 0.12,
        "jump": 0.3,
        "knock": 0.25,
        "storm": 0.25,
    }

    def __init__(self, case: str, rng: np.random.Generator, pool: dict) -> None:
        super().__init__(rng, pool)
        self.pair = Pair(case, JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
        self.config = JointTrajectoryConfig()
        self.fresh = True
        self.finished = False
        names = list(self.OPS)
        weights = np.array([self.OPS[name] for name in names], dtype=float)
        self._ops, self._weights = names, weights / weights.sum()
        self.never_drains = bool(rng.random() < 0.3)
        self.nonfinite = 0.25 if rng.random() < 0.2 else 0.0
        self.long = 0.35 if rng.random() < 0.5 else 0.0
        self.build()

    # --- building ---

    def per_joint(self, chance: float, low: float, high: float, count: int | None = None):
        rng = self.rng
        if rng.random() >= chance:
            return None
        if rng.random() < 0.1:
            return 0.0  # only an exact start joins; any measured error at all is off the path
        if rng.random() < 0.5:
            return float(rng.uniform(low, high))
        return tuple(float(value) for value in rng.uniform(low, high, size=count or len(self.names)))

    def build(self) -> None:
        rng = self.rng
        for _ in range(8):
            self.names = kit.joint_names(int(rng.choice([1, 2, 3, 6, 7, 1, 2, 3, 6, 7, 64])))
            self.on_grid = bool(rng.random() < 0.3)
            guarded = rng.random() < 0.45
            wrong = (
                len(self.names) + 1 if rng.random() < 0.04 else None
            )  # a per-joint tuple of another length
            self.config = JointTrajectoryConfig(
                path_tolerance_rad=self.per_joint(1.0 if guarded else 0.0, 0.05, 0.6, wrong),
                max_effort_nm=self.per_joint(0.5, 0.5, 5.0),
                continuity_tol_rad=self.per_joint(0.4, 1e-3, 5e-3),
                continuity_tol_rad_s=self.per_joint(0.4, 1e-2, 5e-2),
                start_tolerance_rad=self.per_joint(0.4, 5e-3, 2e-2),
                blend_s=float(
                    rng.choice([0.0, 0.0, 0.125, 0.25, 0.5, 1.0])
                    if self.binary
                    else rng.choice([0.0, 0.0, 0.0, 0.03, 0.1, 0.4, 1e-9, 5.0, POW_BLEND_S])
                ),
            )
            self.new_layout()
            first = self.trajectory()
            if self.config == JointTrajectoryConfig() and rng.random() < 0.5:
                built = self.pair.call("__init__", first).ok
            else:
                built = self.pair.call("__init__", first, self.config).ok
            if built:
                self.fresh = True
                return
        raise AssertionError(f"{self.pair.case}: no controller was built in 8 tries")

    # --- what the walk reads of the reference to plan a call ---

    @property
    def clock(self) -> float:
        return self.pair.reference.clock_s

    def expected_position(self, ahead_s: float) -> np.ndarray:
        """About where the next tick's reference will be: a measured state there stays on the path."""
        controller = self.pair.reference
        try:
            with np.errstate(all="ignore"):
                return np.array(controller.predicted_state(controller.clock_s + ahead_s).position)
        except Exception:
            return np.zeros(len(self.names))

    def following(self, dt: Any) -> JointState:
        try:
            ahead = 0.0 if self.fresh else float(dt)
        except Exception:
            ahead = 0.0
        noise = 0.0 if self.config.path_tolerance_rad == 0.0 else 0.004
        return self.state(self.expected_position(ahead) + self.rng.normal(0.0, noise, size=len(self.names)))

    def clock_after(self, ticks: int) -> float:
        """The clock after `ticks` ticks of one period, summed the way the clock sums them."""
        clock = self.clock
        for index in range(ticks):
            if index == 0 and self.fresh:
                continue
            clock += self.period
        return clock

    # --- the run ---

    def step(self) -> None:
        rng = self.rng
        if self.pair.reference.status != "running" and rng.random() < 0.3:
            # Done or aborted: the layer above hands over what comes next.
            getattr(self, ("op_submit", "op_submit", "op_replace", "op_storm")[int(rng.integers(4))])()
        else:
            getattr(self, f"op_{self._ops[int(rng.choice(len(self._ops), p=self._weights))]}")()
        if rng.random() < 0.3:
            self.op_predict()  # more of the observable state than the surface shows
        if not self.never_drains and rng.random() < 0.02:
            self.pair.drain()

    def finish(self) -> None:
        """The end of the walk: what is left of the events, then (sometimes) a tick that cannot read its
        state."""
        if self.finished:
            return
        self.finished = True
        self.pair.drain()
        self.pair.call("predicted_state", self.clock + 0.05)
        if self.rng.random() < 0.5:
            self.pair.last("tick", self.unreadable_state(), PERIOD_S)

    # --- the calls ---

    def tick(self, dt: Any, state: JointState | None = None) -> kit.Outcome:
        state = self.following(dt) if state is None else state
        outcome = self.pair.call("tick", state, dt)
        if outcome.ok:
            self.fresh = False
        return outcome

    def op_tick(self) -> None:
        self.tick(self.dt())

    def op_burst(self) -> None:
        for _ in range(int(self.rng.integers(5, 40))):
            self.tick(self.dt())

    def op_stall(self) -> None:
        for _ in range(int(self.rng.integers(2, 6))):
            self.tick(0.0)

    def op_bad_dt(self) -> None:
        dt = BAD_DTS[int(self.rng.integers(len(BAD_DTS)))]
        self.pair.call("tick", self.following(0.0), dt)

    def op_jump(self) -> None:
        rng = self.rng
        if self.binary:
            self.tick(float(rng.choice([16, 32, 64, 640])) * GRID_S)
        elif rng.random() < 0.03:
            self.tick(1e300)  # a loop that slept through everything: finite, and every later dt is lost in it
        else:
            self.tick(float(rng.choice([0.2, 0.7, 3.0, 40.0])) * float(rng.uniform(0.5, 1.5)))

    def op_knock(self) -> None:
        """A measured state off the path (far, NaN or inf on one joint): the abort, when the guard is on."""
        rng = self.rng
        positions = self.expected_position(PERIOD_S)
        joint = int(rng.integers(len(positions)))
        positions[joint] = float(
            rng.choice([positions[joint] + 7.0, positions[joint] - 0.7, math.nan, math.inf])
        )
        self.tick(PERIOD_S, self.state(positions))

    def switch_time(self) -> Any:
        rng = self.rng
        controller = self.pair.reference
        clock = self.clock
        roll = rng.random()
        if roll < 0.14:
            return None
        if self.binary and roll < 0.75:
            # On the grid: at the clock, on a later tick, half-way through a blend, at or past the end.
            ahead = float(rng.choice([0, 0, 1, 1, 2, 3, 4, 8, 16, 32])) * GRID_S
            if rng.random() < 0.2:
                ahead = (
                    max(float(controller.trajectory.t[-1]) - clock, 0.0)
                    + float(rng.choice([0, 0, 1, 4])) * GRID_S
                )
            return clock + ahead + float(rng.choice([0.0, 0.0, 0.0, 0.0, 5e-10, 1e-9, 2e-9, -5e-10]))
        if roll < 0.40:
            return clock + float(rng.uniform(0.0, 0.12))
        if roll < 0.50:
            return clock
        if roll < 0.62:
            on_a_tick = self.clock_after(int(rng.integers(1, 7)))
            return on_a_tick + float(rng.choice([0.0, 0.0, 5e-10, 1e-9, 2e-9, -5e-10]))
        if roll < 0.70:
            return round(clock + PERIOD_S * int(rng.integers(1, 8)), 12)
        if roll < 0.80:
            end = float(controller.trajectory.t[-1])
            return max(end, clock) + float(rng.choice([0.0, 1e-9, rng.uniform(0.0, 0.2)]))
        if roll < 0.87:
            return clock - float(rng.choice([1e-12, 1e-9, 0.01, 0.2]))
        if roll < 0.90:
            return float(np.nextafter(clock, rng.choice([-math.inf, math.inf])))
        if roll < 0.96:
            return ODD_TIMES[int(rng.integers(len(ODD_TIMES)))]
        return BAD_TIMES[int(rng.integers(len(BAD_TIMES)))]

    def joining(self, at_s: Any) -> JointTrajectory:
        """A trajectory for a submit at `at_s`: planned from what the controller predicts there, sometimes a
        set fraction of a tolerance off, or from anywhere."""
        rng = self.rng
        controller = self.pair.reference
        planned = None
        if rng.random() < 0.65:
            try:
                when = self.clock if at_s is None else float(at_s)
                with np.errstate(all="ignore"):
                    state = controller.predicted_state(when)
                planned = (np.array(state.position), np.array(state.velocity))
            except Exception:
                planned = None
        if planned is not None and rng.random() < 0.35:
            joint = int(rng.integers(len(self.names)))
            factor = float(rng.choice([0.5, 0.999, 1.0, 1.001, 3.0, 50.0])) * float(rng.choice([-1.0, 1.0]))
            planned[int(rng.integers(2))][joint] += factor * float(rng.choice([2e-3, 2e-2, 1e-2]))
        samples = int(rng.choice([1, 1, 2, 3, 5, 9, 20]))
        return self.trajectory(
            planned, samples=samples if planned is not None else None, joins=planned is not None
        )

    def submit(self, trajectory: Any, **options: Any) -> kit.Outcome:
        if self.rng.random() < 0.85:
            options.setdefault("name", self.label("n"))
        return self.pair.call("submit", trajectory, **options)

    def op_submit(self) -> None:
        at_s = self.switch_time()
        trajectory = self.joining(at_s)
        if at_s is None and self.rng.random() < 0.5:
            self.submit(trajectory)
        else:
            self.submit(trajectory, at_s=at_s)

    def op_submit_measured(self) -> None:
        rng = self.rng
        at_s = self.switch_time() if rng.random() < 0.5 else None
        trajectory = self.joining(at_s)
        try:
            start = np.array(trajectory.positions[0], dtype=float)
        except Exception:
            start = np.zeros(len(self.names))
        roll = rng.random()
        if roll < 0.5:
            measured: Any = self.state(start + rng.normal(0.0, 2e-3, size=len(self.names)))
        elif roll < 0.7:
            measured = self.state(start + float(rng.choice([0.0, 5e-3, 2e-2, 1.0, math.nan])))
        elif roll < 0.85:
            measured = self.unreadable_state()
        else:
            measured = ("a state", 4, object)[int(rng.integers(2))]
        self.submit(trajectory, at_s=at_s, measured=measured)

    def op_submit_bad(self) -> None:
        rng = self.rng
        count = len(self.names)
        kind = int(rng.integers(9))
        if kind == 0:
            trajectory: Any = None
        elif kind == 1:
            trajectory = "not a trajectory"
        elif kind == 2:
            trajectory = empty_trajectory(self.names)
        elif kind == 3:
            trajectory = self.trajectory(names=other_names(count))
        elif kind == 4:
            trajectory = self.trajectory(names=kit.joint_names(count + 1))
        elif kind == 5 and count > 1:
            trajectory = self.trajectory(names=self.names[:-1])
        elif kind == 6 and count > 1:
            trajectory = self.trajectory(names=self.names[::-1])
        elif kind == 7:
            trajectory = ConditionalJointTrajectory(trajectory=self.trajectory())
        else:
            trajectory = self.state(np.zeros(count))
        at_s = self.switch_time()
        if rng.random() < 0.3:
            self.submit(trajectory, at_s=at_s, measured=self.state(np.zeros(count)))
        else:
            self.submit(trajectory, at_s=at_s)

    def op_cancel(self) -> None:
        self.pair.call("cancel_pending")

    def op_replace(self) -> None:
        rng = self.rng
        names = self.names
        if rng.random() < 0.12:
            names = kit.joint_names(int(rng.choice([1, 2, 3, 6, 7])))
        elif rng.random() < 0.05:
            names = other_names(len(self.names))
        if self.pair.call("replace_input", self.trajectory(names=names)).ok:
            self.fresh = True
            if names != self.names:
                self.names = names
                self.new_layout()

    def op_replace_bad(self) -> None:
        bad = (
            None,
            "not a trajectory",
            empty_trajectory(self.names),
            3,
            self.state(np.zeros(len(self.names))),
        )
        self.pair.call("replace_input", bad[int(self.rng.integers(len(bad)))])

    def op_predict(self) -> None:
        rng = self.rng
        controller = self.pair.reference
        clock = self.clock
        roll = rng.random()
        if roll < 0.2:
            at_s: Any = clock
        elif roll < 0.5 and self.binary:
            at_s = clock + float(rng.integers(-4, 40)) * GRID_S  # on the grid: ends of fades and trajectories
        elif roll < 0.5:
            at_s = clock + float(rng.uniform(0.0, 0.3))
        elif roll < 0.62:
            at_s = float(rng.uniform(-0.3, 1.5))
        elif roll < 0.74 and controller.pending is not None and controller.pending[1] is not None:
            at_s = controller.pending[1] + float(rng.choice([0.0, 0.0, 1e-9, -1e-9, 0.02, -0.02]))
        elif roll < 0.84:
            at_s = float(controller.trajectory.t[-1]) + float(rng.choice([0.0, 1e-9, -1e-9, -2e-9, 0.1]))
        elif roll < 0.9:
            at_s = float(controller.trajectory.t[int(rng.integers(len(controller.trajectory.t)))])
        else:
            at_s = ODD_TIMES[int(rng.integers(len(ODD_TIMES)))]
        self.pair.call("predicted_state", at_s)

    def op_predict_bad(self) -> None:
        self.pair.call("predicted_state", BAD_TIMES[int(self.rng.integers(len(BAD_TIMES)))])

    def op_drain(self) -> None:
        if not self.never_drains:
            self.pair.drain()

    def op_storm(self) -> None:
        """A submit every tick or two (ARCHITECTURE D11's keep-fresh loop): with a blend, more fades than
        MAX_FADES would overlap."""
        rng = self.rng
        for _ in range(int(rng.integers(3, 12))):
            ahead = GRID_S * float(rng.integers(0, 3)) if self.binary else float(rng.uniform(0.0, 0.02))
            at_s = None if rng.random() < 0.4 else self.clock + ahead
            self.submit(self.joining(at_s), at_s=at_s)
            for _ in range(int(rng.integers(1, 3))):
                self.tick(self.dt())


# --- the branching joint trajectory controller --------------------------------------------------------

SIGNALS = {
    "gripper_width_m": (0.0, 0.002, 0.004, 0.0041, 0.03, math.nan, -0.0, math.inf),
    "vacuum_kpa": (0.0, 49.9, 50.0, 50.1, 80.0, math.nan),
}
THRESHOLDS = {"gripper_width_m": 0.004, "vacuum_kpa": 50.0}
PAYLOADS = (
    {},
    {"camera": "wrist"},
    {"io": 3, "value": True},
    {"late_s": "the trigger's own"},
    {"n": (1, 2.5)},
)
CONTINUITY = (None, None, (5e-3, 5e-2), (1e-9, 1e-9), (math.inf, math.inf), (math.inf, math.inf), (0.0, 0.0))


def guard_fails(state: JointState, signals: Any) -> bool:
    raise RuntimeError("the guard could not read its sensor")


@dataclass(frozen=True)
class RawGuard(kit.Guard):
    """A guard that answers with whatever its rule returns (a truthy or falsy value that is not a bool), where
    `parity_kit.Guard` hands the controller a bool. Reported to the ruler the same way."""

    def __call__(self, state: JointState, signals: Any) -> Any:
        answer = self.rule(state, signals)
        kit._guard_calls.append((self, state, signals, bool(answer)))
        return answer


class BranchingWalk(Draws):
    """One `BranchingJointTrajectoryController` and its twin, driven through every public call."""

    OPS = {
        "tick": 10.0,
        "burst": 0.4,
        "stall": 0.4,
        "bad_dt": 0.3,
        "load": 0.5,
        "load_bad": 0.25,
        "splice": 1.4,
        "splice_bad": 0.5,
        "arm": 1.2,
        "arm_bad": 0.4,
        "disarm": 0.4,
        "predict": 1.2,
        "predict_bad": 0.2,
        "drain": 0.12,
        "jump": 0.4,
        "knock": 0.2,
        "reload": 0.1,
    }

    def __init__(self, case: str, rng: np.random.Generator, pool: dict) -> None:
        super().__init__(rng, pool)
        self.pair = Pair(case, BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE)
        self.config: JointTrajectoryConfig | None = None
        self.tol_rad, self.tol_rad_s = 2e-3, 2e-2
        self.fresh = True
        self.finished = False
        self.branch_names: list[Any] = []
        self.branch_times: list[float] = []
        names = list(self.OPS)
        weights = np.array([self.OPS[name] for name in names], dtype=float)
        self._ops, self._weights = names, weights / weights.sum()
        self.never_drains = bool(rng.random() < 0.3)
        self.nonfinite = 0.15 if rng.random() < 0.15 else 0.0
        self.long = 0.35 if rng.random() < 0.5 else 0.0
        self.raising = 0.12 if rng.random() < 0.6 else 0.0  # chance a guard raises instead of answering
        self.build()

    # --- building ---

    def build(self) -> None:
        rng = self.rng
        self.names = kit.joint_names(int(rng.choice([1, 2, 3, 6, 7])))
        self.on_grid = bool(rng.random() < 0.35)
        self.new_layout()
        config = None
        if rng.random() < 0.7:
            count = len(self.names)

            def setting(chance: float, low: float, high: float):
                if rng.random() >= chance:
                    return None
                if rng.random() < 0.5:
                    return float(rng.uniform(low, high))
                return tuple(float(value) for value in rng.uniform(low, high, size=count))

            config = JointTrajectoryConfig(
                path_tolerance_rad=setting(0.45, 0.3, 0.9), max_effort_nm=setting(0.5, 0.5, 5.0)
            )
        self.config = config
        options = {}
        continuity = CONTINUITY[int(rng.integers(len(CONTINUITY)))]
        if continuity is not None:
            self.tol_rad, self.tol_rad_s = continuity
            options = {"continuity_tol_rad": self.tol_rad, "continuity_tol_rad_s": self.tol_rad_s}
        if rng.random() < 0.25:
            arguments = [(), (None,), (None, config)][int(rng.integers(3))]
        else:
            first = self.trajectory()
            arguments = (first,) if config is None else (first, config)
        if not self.pair.call("__init__", *arguments, **options).ok:
            raise AssertionError(f"{self.pair.case}: the controller was not built")
        self.fresh = True

    # --- what the walk reads of the reference to plan a call ---

    @property
    def controller(self) -> Any:
        return self.pair.reference

    @property
    def clock(self) -> float:
        return self.controller.clock_s

    @property
    def idle(self) -> bool:
        return self.controller.trajectory is None

    def expected_position(self, ahead_s: float) -> np.ndarray:
        controller = self.controller
        if controller.trajectory is None:
            return np.zeros(len(self.names))
        try:
            with np.errstate(all="ignore"):
                return np.array(controller.predicted_state(controller.clock_s + ahead_s).position)
        except Exception:
            return np.zeros(len(self.names))

    def following(self, dt: Any) -> JointState:
        try:
            ahead = 0.0 if self.fresh else float(dt)
        except Exception:
            ahead = 0.0
        return self.state(self.expected_position(ahead) + self.rng.normal(0.0, 0.004, size=len(self.names)))

    def clock_after(self, ticks: int) -> float:
        clock = self.clock
        for index in range(ticks):
            if index == 0 and self.fresh:
                continue
            clock += self.period
        return clock

    def signals(self) -> Any:
        rng = self.rng
        roll = rng.random()
        if roll < 0.12:
            return None
        if roll < 0.15:
            return {"gripper_width_m": "wide open"}  # a signal a SignalCondition cannot read as a float
        if roll < 0.17:
            return ["gripper_width_m", 0.001]  # not a mapping at all: what each guard makes of it
        signals = {}
        for signal, values in SIGNALS.items():
            if rng.random() < 0.8:
                signals[signal] = values[int(rng.integers(len(values)))]
        return signals

    def switch_time(self) -> float:
        rng = self.rng
        clock = self.clock
        roll = rng.random()
        if roll < 0.30:
            return self.clock_after(int(rng.integers(1, 7))) + float(
                rng.choice([0.0, 0.0, 5e-10, 1e-9, 2e-9])
            )
        if roll < 0.55:
            return clock + float(rng.uniform(0.0, 0.08))
        if roll < 0.65:
            return clock
        if roll < 0.80 and not self.idle:
            trajectory = self.controller.trajectory
            duration = float(trajectory.t[-1] - trajectory.t[0])
            return max(duration, clock) + float(rng.choice([0.0, rng.uniform(0.0, 0.15)]))
        if roll < 0.86 and self.branch_times:
            return self.branch_times[int(rng.integers(len(self.branch_times)))]  # the instant of a decision
        if self.binary:
            return clock + GRID_S * int(rng.integers(1, 8))
        return round(clock + PERIOD_S * int(rng.integers(1, 8)), 12)

    # --- plans ---

    def event_time(self, owner: JointTrajectory, used: list[float]) -> float:
        rng = self.rng
        duration = float(owner.t[-1] - owner.t[0])
        roll = rng.random()
        if used and roll < 0.2:
            at_s = used[int(rng.integers(len(used)))]
        elif roll < 0.32:
            at_s = 0.0
        elif roll < 0.78:
            at_s = float(rng.uniform(0.0, duration))
        elif roll < 0.85:
            at_s = duration
        else:
            at_s = duration + float(rng.uniform(0.0, 0.1))
        if self.binary and rng.random() < 0.85:
            at_s = round(at_s / GRID_S) * GRID_S
        elif self.on_grid and rng.random() < 0.5:
            at_s = round(round(at_s / PERIOD_S) * PERIOD_S, 12)
        used.append(at_s)
        return at_s

    def guard(self, label: Any, names: tuple[str, ...]) -> kit.Guard:
        rng = self.rng
        label = str(label)
        roll = rng.random()
        if roll < self.raising:
            return kit.Guard(f"raises:{label}", guard_fails)
        roll = rng.random()
        if roll < 0.25:
            return kit.always(label)
        if roll < 0.45:
            return kit.never(label)
        if roll < 0.72:
            return kit.signal_below(label, "gripper_width_m", THRESHOLDS["gripper_width_m"], missing=1.0)
        if roll < 0.9:
            return kit.joint_above(label, names[int(rng.integers(len(names)))], float(rng.normal()))
        answers = ("yes", "", 0, 2, [], [0], np.True_, np.float64(0.0), None, np.zeros(2))
        answer = answers[int(rng.integers(len(answers)))]  # the last has no truth value: asking raises
        return RawGuard(f"answers[{answer!r}]:{label}", lambda state, signals, answer=answer: answer)

    def trigger(self, at_s: float, as_message: bool):
        payload = dict(PAYLOADS[int(self.rng.integers(len(PAYLOADS)))])
        name = self.label("t")
        return TrajectoryTrigger(at_s, name, payload) if as_message else Trigger(at_s, name, payload)

    def branch(self, owner: JointTrajectory, at_s: float, depth: int, as_message: bool, spoil: str = ""):
        rng = self.rng
        position, velocity = kit.state_at(owner, at_s)
        names = owner.joint_names
        if spoil == "off":
            joint = int(rng.integers(len(position)))
            factor = float(rng.choice([0.999, 1.0, 1.001, 3.0, 50.0])) * float(rng.choice([-1.0, 1.0]))
            if rng.random() < 0.5:
                position[joint] += factor * (self.tol_rad if 0.0 < self.tol_rad < math.inf else 2e-3)
            else:
                velocity[joint] += factor * (self.tol_rad_s if 0.0 < self.tol_rad_s < math.inf else 2e-2)
        elif spoil == "other_joints":
            names = other_names(len(names))
        samples = int(rng.choice([1, 1, 2, 3, 5, 9, 20]))
        then: Any = self.trajectory((position, velocity), names=names, samples=samples, joins=True)
        if spoil == "empty":
            then = empty_trajectory(names)
        elif spoil == "none" and not as_message:
            then = None
        triggers, branches = ((), ())
        if rng.random() < 0.6 and isinstance(then, JointTrajectory) and len(then) > 0:
            triggers, branches = self.plan(then, depth, as_message)
        name = self.label("b")
        if self.branch_names and rng.random() < 0.12:
            name = self.branch_names[int(rng.integers(len(self.branch_names)))]  # two branches, one name
        self.branch_names.append(name)
        del self.branch_names[:-30]
        if as_message:
            signal = ("gripper_width_m", "vacuum_kpa")[int(rng.integers(2))]
            condition = SignalCondition(
                signal, ("<", "<=", ">", ">=")[int(rng.integers(4))], THRESHOLDS[signal]
            )
            then_message = ConditionalJointTrajectory(trajectory=then, triggers=triggers, branches=branches)
            return TrajectoryBranch(name, at_s, condition, then_message)
        return Branch(
            name=name,
            at_s=at_s,
            guard=self.guard(name, owner.joint_names),
            trajectory=then,
            triggers=triggers,
            branches=branches,
        )

    def plan(self, owner: JointTrajectory, depth: int, as_message: bool, spoil: str = ""):
        rng = self.rng
        used: list[float] = []
        triggers = tuple(
            self.trigger(self.event_time(owner, used), as_message) for _ in range(int(rng.integers(0, 4)))
        )
        count = int(rng.integers(0, 4)) if depth > 0 else 0
        if spoil:
            count = max(count, 1)
        spoiled = int(rng.integers(count)) if count else 0
        branches = tuple(
            self.branch(
                owner, self.event_time(owner, used), depth - 1, as_message, spoil if index == spoiled else ""
            )
            for index in range(count)
        )
        return triggers, branches

    def planned(self, trajectory: JointTrajectory, spoil: str = ""):
        """`trajectory` with a plan, in one of the forms a call takes: (what to pass, its keyword options)."""
        rng = self.rng
        if rng.random() < 0.25 and not spoil:
            return trajectory, {}
        as_message = bool(rng.random() < 0.4) and spoil != "none"
        triggers, branches = self.plan(trajectory, int(rng.integers(0, 3)), as_message, spoil)
        if as_message:
            message = ConditionalJointTrajectory(trajectory=trajectory, triggers=triggers, branches=branches)
            if rng.random() < 0.25:  # a message, and callable events alongside it
                extra_triggers, extra_branches = self.plan(trajectory, 1, False)
                return message, {"triggers": extra_triggers, "branches": extra_branches}
            return message, {}
        return trajectory, {"triggers": triggers, "branches": branches}

    # --- the run ---

    def step(self) -> None:
        rng = self.rng
        if self.controller.status != "running" and rng.random() < 0.3:
            # Idle, done or aborted: the layer above hands over what comes next.
            getattr(self, ("op_load", "op_load", "op_splice", "op_arm")[int(rng.integers(4))])()
        else:
            getattr(self, f"op_{self._ops[int(rng.choice(len(self._ops), p=self._weights))]}")()
        if rng.random() < 0.25:
            self.op_predict()
        if not self.never_drains and rng.random() < 0.02:
            self.pair.drain()

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        self.pair.drain()
        # WHY only with no branch that could be decided: the Python law asks the guards due this tick BEFORE
        # it reads the state, so with one due the two raise different exceptions (the guard's against the
        # state's). test_a_tick_that_cannot_read_its_state_while_a_guard_is_due holds that case on its own.
        controller = self.controller
        guards_possible = (
            controller.diagnostics()["pending_branches"] or controller._pending_splice is not None
        )
        if not self.idle and not guards_possible and self.rng.random() < 0.6:
            self.pair.last("tick", self.unreadable_state(), PERIOD_S)

    # --- the calls ---

    def tick(self, dt: Any, state: JointState | None = None) -> kit.Outcome:
        rng = self.rng
        state = self.following(dt) if state is None else state
        signals = self.signals()
        how = rng.random()
        if signals is None and how < 0.5:
            outcome = self.pair.call("tick", state, dt)
        elif how < 0.8:
            outcome = self.pair.call("tick", state, dt, signals)
        else:
            outcome = self.pair.call("tick", state, dt, signals=signals)
        if outcome.ok or not isinstance(outcome.error, (ValueError, TypeError)):
            self.fresh = False  # a guard that raised: the tick still moved the clock
        return outcome

    def op_tick(self) -> None:
        self.tick(self.dt())

    def op_burst(self) -> None:
        for _ in range(int(self.rng.integers(5, 40))):
            self.tick(self.dt())

    def op_stall(self) -> None:
        for _ in range(int(self.rng.integers(2, 6))):
            self.tick(0.0)

    def op_bad_dt(self) -> None:
        dt = BAD_DTS[int(self.rng.integers(len(BAD_DTS)))]
        self.pair.call("tick", self.following(0.0), dt)

    def op_jump(self) -> None:
        rng = self.rng
        if self.binary:
            self.tick(float(rng.choice([16, 32, 64, 640])) * GRID_S)
        elif rng.random() < 0.03:
            self.tick(1e300)
        else:
            self.tick(float(rng.choice([0.2, 0.7, 3.0])) * float(rng.uniform(0.5, 1.5)))

    def op_knock(self) -> None:
        if self.idle:
            return
        rng = self.rng
        positions = self.expected_position(PERIOD_S)
        joint = int(rng.integers(len(positions)))
        positions[joint] = float(rng.choice([positions[joint] + 7.0, math.nan, math.inf]))
        self.tick(PERIOD_S, self.state(positions))

    def loaded(self, outcome: kit.Outcome, names: tuple[str, ...]) -> None:
        if not outcome.ok:
            return
        self.fresh = True
        self.branch_times.clear()
        if names != self.names:
            self.names = names
            self.new_layout()

    def op_load(self) -> None:
        rng = self.rng
        names = self.names
        if rng.random() < 0.15:
            names = kit.joint_names(int(rng.choice([1, 2, 3, 6, 7])))
        trajectory = self.trajectory(names=names)
        spoil = str(rng.choice(["", "", "", "", "off", "other_joints", "empty", "none"]))
        what, options = self.planned(trajectory, spoil)
        if rng.random() < 0.3:
            if options:
                return self.op_load()
            self.loaded(self.pair.call("replace_input", what), names)
            return
        if rng.random() < 0.7:
            options["name"] = self.label("seg")
        self.loaded(self.pair.call("load", what, **options), names)

    def op_load_bad(self) -> None:
        bad = (
            None,
            "not a trajectory",
            empty_trajectory(self.names),
            3,
            self.state(np.zeros(len(self.names))),
        )
        what = bad[int(self.rng.integers(len(bad)))]
        if self.rng.random() < 0.5:
            self.pair.call("load", what, name=self.label("seg"))
        else:
            self.pair.call("replace_input", what)

    def op_reload(self) -> None:
        """Loads with no tick between them: each one is an event nobody drains."""
        for _ in range(int(self.rng.integers(3, 30))):
            trajectory = self.trajectory()
            self.loaded(self.pair.call("load", trajectory, name=self.label("seg")), self.names)

    def joining(self, at_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        if self.idle:
            return None
        try:
            with np.errstate(all="ignore"):
                state = self.controller.predicted_state(at_s)
            return np.array(state.position), np.array(state.velocity)
        except Exception:
            return None

    def op_splice(self) -> None:
        rng = self.rng
        at_s = self.switch_time()
        start = self.joining(at_s) if rng.random() < 0.9 else None
        samples = int(rng.choice([1, 1, 2, 3, 5, 9, 20, 40]))
        trajectory = self.trajectory(
            start, samples=samples if start is not None else None, joins=start is not None
        )
        spoil = str(rng.choice(["", "", "", "", "", "off", "other_joints", "empty", "none"]))
        what, options = self.planned(trajectory, spoil)
        self.pair.call("splice", what, at_s=at_s, name=self.label("sp"), **options)

    def op_splice_bad(self) -> None:
        rng = self.rng
        clock = self.clock
        count = len(self.names)
        start = self.joining(clock + 0.03)
        trajectory: Any = self.trajectory(start, samples=4, joins=start is not None)
        at_s: Any = clock + 0.03
        kind = int(rng.integers(10))
        if kind == 0:
            at_s = clock - float(rng.choice([1e-12, 1e-9, 0.01, 0.3]))
        elif kind == 1:
            at_s = (math.nan, math.inf, -math.inf, -0.0, 1e300)[int(rng.integers(5))]
        elif kind == 2:
            at_s = BAD_TIMES[int(rng.integers(len(BAD_TIMES)))]
        elif kind == 3:
            trajectory = None
        elif kind == 4:
            trajectory = empty_trajectory(self.names)
        elif kind == 5:
            trajectory = self.trajectory(names=other_names(count))
        elif kind == 6:
            trajectory = self.trajectory(names=kit.joint_names(count + 1))
        elif kind == 7 and start is not None:
            start[int(rng.integers(2))][int(rng.integers(count))] += float(rng.choice([-1.0, 1.0])) * 0.5
            trajectory = self.trajectory(start, samples=3, joins=True)
        elif kind == 8:
            at_s = ODD_TIMES[int(rng.integers(len(ODD_TIMES)))]
        else:
            at_s, trajectory = "soon", None  # two things wrong: which one is reported first
        self.pair.call("splice", trajectory, at_s=at_s, name=self.label("sp"))

    def op_arm(self) -> None:
        if self.idle:
            return self.op_arm_bad()
        rng = self.rng
        owner = self.controller.trajectory
        at_s = max(self.switch_time(), 0.0)
        as_message = bool(rng.random() < 0.3)
        spoil = str(rng.choice(["", "", "", "", "", "", "off", "other_joints", "empty"]))
        armed = self.pool.setdefault(("branches", *owner.joint_names), [])
        if armed and rng.random() < 0.1:
            branch = armed[int(rng.integers(len(armed)))]  # a branch object armed before, here or on another
            at_s = branch.at_s
        else:
            branch = self.branch(owner, at_s, int(rng.integers(0, 2)), as_message, spoil)
        if self.pair.call("arm_branch", branch).ok:
            self.branch_times.append(at_s)
            del self.branch_times[:-20]
            if len(armed) < 8:
                armed.append(branch)

    def op_arm_bad(self) -> None:
        rng = self.rng
        if self.idle:
            owner = self.trajectory()
            self.pair.call("arm_branch", self.branch(owner, 0.02, 0, bool(rng.random() < 0.3)))
            return
        owner = self.controller.trajectory
        clock = self.clock
        at_s = max(clock - float(rng.choice([0.0, 1e-12, 1e-9, 0.01, 0.3])), 0.0)  # a decision point passed
        self.pair.call("arm_branch", self.branch(owner, at_s, 0, bool(rng.random() < 0.3)))

    def op_disarm(self) -> None:
        rng = self.rng
        if self.branch_names and rng.random() < 0.8:
            name = self.branch_names[int(rng.integers(len(self.branch_names)))]
        else:
            name = ("nobody", "", None, 7)[int(rng.integers(4))]
        self.pair.call("disarm", name)

    def op_predict(self) -> None:
        rng = self.rng
        clock = self.clock
        roll = rng.random()
        if roll < 0.2:
            at_s: Any = clock
        elif roll < 0.55:
            at_s = clock + float(rng.uniform(0.0, 0.3))
        elif roll < 0.7:
            at_s = float(rng.uniform(-0.3, 1.5))
        elif roll < 0.85 and not self.idle:
            trajectory = self.controller.trajectory
            duration = float(trajectory.t[-1] - trajectory.t[0])
            at_s = duration + float(rng.choice([0.0, 1e-9, -1e-9, -2e-9, 0.1]))
        elif roll < 0.92 and not self.idle:
            trajectory = self.controller.trajectory
            at_s = float(trajectory.t[int(rng.integers(len(trajectory.t)))] - trajectory.t[0])
        else:
            at_s = ODD_TIMES[int(rng.integers(len(ODD_TIMES)))]
        self.pair.call("predicted_state" if rng.random() < 0.6 else "predicted_accel", at_s)

    def op_predict_bad(self) -> None:
        method = "predicted_state" if self.rng.random() < 0.5 else "predicted_accel"
        self.pair.call(method, BAD_TIMES[int(self.rng.integers(len(BAD_TIMES)))])

    def op_drain(self) -> None:
        if not self.never_drains:
            self.pair.drain()


# --- the walks ----------------------------------------------------------------------------------------


def run_walks(seed: int, kinds: str, steps: int) -> int:
    """`kinds` is one letter per controller alive at once (j: the JTC, b: the branching one); each makes
    `steps` draws, taken in turn at random so their calls interleave. Returns the calls compared."""
    rng = np.random.default_rng([seed, len(kinds), steps])
    pool: dict[tuple[str, ...], list[JointTrajectory]] = {}
    before = compared_calls
    walks = []
    for index, kind in enumerate(kinds):
        case = f"fuzz-{kinds}-{seed}-{kind}{index}"
        walks.append(JtcWalk(case, rng, pool) if kind == "j" else BranchingWalk(case, rng, pool))
    left = [steps] * len(walks)
    while any(left):
        index = int(rng.choice([i for i, count in enumerate(left) if count]))
        walks[index].step()
        left[index] -= 1
    for walk in walks:
        walk.finish()
    return compared_calls - before


WALK_SEEDS = [FIRST_SEED + index for index in range(SEEDS)]
LONG_SEEDS = WALK_SEEDS[:LONG_WALKS]


@pytest.mark.parametrize("seed", WALK_SEEDS)
def test_walk_of_two_joint_trajectory_controllers(seed):
    assert run_walks(seed, "jj", 260) > 500


@pytest.mark.parametrize("seed", WALK_SEEDS)
def test_walk_of_two_branching_controllers(seed):
    assert run_walks(seed, "bb", 260) > 500


@pytest.mark.parametrize("seed", WALK_SEEDS)
def test_walk_of_four_controllers_sharing_their_trajectories(seed):
    assert run_walks(seed, "jbjb", 140) > 500


@pytest.mark.parametrize("seed", LONG_SEEDS)
def test_long_walk_of_one_joint_trajectory_controller(seed):
    assert run_walks(seed, "j", 2500) > 2500


@pytest.mark.parametrize("seed", LONG_SEEDS)
def test_long_walk_of_one_branching_controller(seed):
    assert run_walks(seed, "b", 2500) > 2500


def test_eight_thousand_ticks_in_a_row_on_each_controller():
    """Drift: a clock that has added eight thousand jittered periods, with a planned switch every thousand."""
    rng = np.random.default_rng(FIRST_SEED + 7)
    names = kit.joint_names(6)
    state = kit.measured_state(names, np.zeros(6), order=[3, 1, 0, 5, 2, 4], extras={"rail": 0.1})
    long = kit.random_trajectory(rng, names, samples=4000)  # about 100 s

    jtc = Pair("drift-jtc", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    jtc.call("__init__", long, JointTrajectoryConfig(blend_s=0.3, max_effort_nm=2.0))
    branching = Pair(
        "drift-branching", BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE
    )
    triggers = tuple(
        Trigger(float(at_s), f"t{index}", {"index": index})
        for index, at_s in enumerate(rng.uniform(0.0, 80.0, size=800))
    )
    branching.call("__init__", continuity_tol_rad=1e-9, continuity_tol_rad_s=1e-9)
    branching.call("load", long, triggers=triggers)
    for index in range(8000):
        dt = float(PERIOD_S * rng.uniform(0.3, 1.7))
        jtc.call("tick", state, dt)
        branching.call("tick", state, dt, {"gripper_width_m": 0.001})
        if index % 997 == 500:
            for pair, method in ((jtc, "submit"), (branching, "splice")):
                at_s = pair.reference.clock_s + 0.05
                predicted = pair.call("predicted_state", at_s).value
                following = kit.continuing_trajectory(
                    rng, names, predicted.position, predicted.velocity, samples=2000
                )
                assert pair.call(method, following, at_s=at_s, name=f"n{index}").ok
    assert [event.kind for event in jtc.drain().value] == ["activated"] * 8
    kinds = [event.kind for event in branching.drain().value]
    assert kinds.count("splice") == 8 and kinds.count("trigger") > 40


# --- boundaries a random walk seldom lands on, each aimed at --------------------------------------------
# These pass. Each one is a place where the two laws could part and the committed scenarios cannot tell
# (CONTRACT amendment 10 item 6 and the port's own notes); a mutated library proved each one can fail.


def grid_trajectory(
    rng: np.random.Generator, names: tuple[str, ...], seconds: float = 4.0
) -> JointTrajectory:
    """Samples every 1/8 s, so a clock that ticks in 1/8 s lands exactly on them."""
    times = np.arange(0.0, seconds + 0.0625, 0.125)
    return trajectory_on(rng, times, names, None, velocities=True, accelerations=True, effort=True)


def test_a_fifth_blended_switch_exactly_half_way_through_the_fourth():
    """`fade_from` lets go of the interrupted fade's new side while its weight is `< 0.5`. smoothstep(0.5) is
    exactly 0.5, so a switch exactly half a blend after the fourth takes the other side."""
    rng = np.random.default_rng(FIRST_SEED)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))
    pair = Pair("half-way", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    pair.call("__init__", grid_trajectory(rng, names), JointTrajectoryConfig(blend_s=1.0))
    pair.call("tick", state, 0.125)
    for index in range(4):
        pair.call("submit", grid_trajectory(rng, names), at_s=pair.reference.clock_s, name=f"n{index}")
        pair.call("tick", state, 0.125)
    assert pair.reference.clock_s == 0.125 and pair.reference._fade.depth == 4
    pair.call("submit", grid_trajectory(rng, names), at_s=0.5, name="fifth")
    for tick in range(14):
        for at_s in (0.0, 0.375, 0.5, 0.625, 1.0, 1.5):
            pair.call("predicted_state", at_s)
        pair.call("tick", state, 0.125)
        if tick == 2:  # the switch: four fades were running and the fourth had weight exactly 0.5
            fade = pair.reference._fade
            assert pair.reference.active_name == "fifth" and fade.shift is not None and fade.under is None
    pair.drain()


def test_a_prediction_exactly_at_the_end_of_a_fade_whose_old_side_is_not_finite():
    """At `time == fade.duration_s` the fade is over (`time < duration` mixes). Mixing there has weight 1,
    which only shows when the old side is inf: 0 * inf is NaN."""
    rng = np.random.default_rng(FIRST_SEED + 1)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))
    first = grid_trajectory(rng, names)
    positions = np.array(first.positions)
    positions[4:, 0] = np.inf  # from 0.5 s on
    first = first.replace(positions=positions)
    pair = Pair("fade-end", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    pair.call("__init__", first, JointTrajectoryConfig(blend_s=0.5, continuity_tol_rad=50.0))
    pair.call("tick", state, 0.125)
    pair.call("tick", state, 0.125)
    pair.call("submit", grid_trajectory(rng, names), at_s=0.25, name="second")
    pair.call("tick", state, 0.125)
    assert pair.reference.active_name == "second" and pair.reference.clock_s == 0.0
    for _ in range(3):
        for at_s in (0.375, 0.5, 0.5 + 1e-9, 0.625):
            pair.call("predicted_state", at_s)
        pair.call("submit", grid_trajectory(rng, names), at_s=0.5, name="checked at the fade's end")
        pair.call("tick", state, 0.125)
    for _ in range(6):
        pair.call("predicted_state", 0.5)
        pair.call("tick", state, 0.125)
    pair.drain()


def test_the_acceleration_inside_a_fade_whose_duration_squares_differently():
    """`curvature / fade.duration_s**2`: for this blend, pow(d, 2.0) and d * d differ by one ulp."""
    assert POW_BLEND_S**2 != POW_BLEND_S * POW_BLEND_S
    rng = np.random.default_rng(FIRST_SEED + 2)
    names = kit.joint_names(3)
    state = kit.measured_state(names, np.zeros(3))
    pair = Pair("pow", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    pair.call("__init__", grid_trajectory(rng, names), JointTrajectoryConfig(blend_s=POW_BLEND_S))
    pair.call("tick", state, 0.01)
    for index in range(3):
        pair.call(
            "submit", grid_trajectory(rng, names), at_s=pair.reference.clock_s + 0.015, name=f"n{index}"
        )
        for _ in range(8):
            pair.call("tick", state, 0.01)
            for ahead in (0.0, 0.013, 0.2, 0.7):
                pair.call("predicted_state", pair.reference.clock_s + ahead)


def test_a_decision_a_round_off_ahead_of_the_clock_is_not_armed_again():
    """A branch decided on the tick that came 5e-10 s short of it leaves `processed_to` at its at_s, AHEAD of
    the clock: a branch armed again at that instant, or before it, is in the past."""
    rng = np.random.default_rng(FIRST_SEED + 3)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))
    owner = grid_trajectory(rng, names)
    pair = Pair("round-off", BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE)
    pair.call("__init__", owner, continuity_tol_rad=math.inf, continuity_tol_rad_s=math.inf)
    pair.call("tick", state, GRID_S)
    pair.call("tick", state, GRID_S)
    at_s = 2 * GRID_S + 5e-10
    assert pair.call("arm_branch", Branch("first", at_s, kit.never("first"), grid_trajectory(rng, names))).ok
    pair.call("tick", state, GRID_S)
    assert pair.reference.clock_s == 2 * GRID_S < at_s
    again = pair.call("arm_branch", Branch("again", at_s, kit.always("again"), grid_trajectory(rng, names)))
    between = pair.call(
        "arm_branch",
        Branch("between", 2 * GRID_S + 2e-10, kit.always("between"), grid_trajectory(rng, names)),
    )
    assert not again.ok and not between.ok
    pair.call(
        "arm_branch", Branch("after", 2 * GRID_S + 6e-10, kit.always("after"), grid_trajectory(rng, names))
    )
    for dt in (0.0, GRID_S, GRID_S):
        pair.call("tick", state, dt)
    pair.drain()


def test_three_thousand_events_nobody_drained():
    """`drain_events` keeps the newest 1024: refusals, replacements and activations, in order."""
    rng = np.random.default_rng(FIRST_SEED + 4)
    names = kit.joint_names(3)
    state = kit.measured_state(names, np.zeros(3))
    pair = Pair("backlog", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    config = JointTrajectoryConfig(continuity_tol_rad=1e-3, blend_s=0.05)
    pair.call("__init__", kit.random_trajectory(rng, names, samples=40), config)
    for index in range(2600):
        roll = rng.random()
        trajectory = kit.random_trajectory(rng, names, samples=3)
        if roll < 0.5:
            pair.call("submit", trajectory, at_s=pair.reference.clock_s + 0.02, name=f"far{index}")
        elif roll < 0.65:
            pair.call("submit", None, name=f"none{index}")
        else:
            pair.call("submit", trajectory, name=f"now{index}")
        if rng.random() < 0.5:
            pair.call("tick", state, 0.004)
        if index in (1299, 2599):  # about 1500 events since the last drain: the oldest are gone
            assert len(pair.drain().value) == 1024


def test_ten_thousand_triggers_in_two_ticks_are_all_drained():
    """Fewer than the twin's ring holds in one tick, more than half of it: the adapter moves them out."""
    rng = np.random.default_rng(FIRST_SEED + 5)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))
    owner = grid_trajectory(rng, names)
    triggers = tuple(Trigger(0.125 * (index % 2), f"t{index}", {"index": index}) for index in range(10000))
    pair = Pair("flood", BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE)
    pair.call("__init__", owner)
    pair.call("load", owner, name="flood", triggers=triggers)
    pair.call("tick", state, 0.125)
    pair.call("tick", state, 0.125)
    assert len(pair.drain().value) == 10002  # two loads and every trigger


# --- differences found (round 1): each of these FAILS on the port as committed ------------------------------


def answers(scenario) -> tuple[str, str]:
    """What `scenario(0)` (run on the Python law) and `scenario(1)` (on the C++ twin) answer or raise, as the
    ruler spells it. A scenario picks its class by `jtc_classes()[index]` or `branching_classes()[index]`."""
    spelled = []
    for index in range(2):
        try:
            with np.errstate(all="ignore"):
                spelled.append(kit.render(scenario(index)))
        except Exception as error:
            spelled.append(kit.render_error(error))
    return spelled[0], spelled[1]


def assert_same(*scenarios: tuple[str, Any]) -> None:
    """Every (what, scenario) answers alike on both laws, else each one that does not with both answers."""
    differences = []
    for what, scenario in scenarios:
        python, cpp = answers(scenario)
        if cpp != python:
            differences.append(f"{what}\n  python: {python}\n  cpp   : {cpp}")
    assert not differences, "\n".join(differences)


def jtc_classes() -> tuple[type, type]:
    return JointTrajectoryController, jtc_cpp()


def branching_classes() -> tuple[type, type]:
    return BranchingJointTrajectoryController, branching_cpp()


def small_trajectory(seed: int, samples: int = 5, joints: int = 2) -> JointTrajectory:
    return kit.random_trajectory(
        np.random.default_rng([FIRST_SEED, seed]), kit.joint_names(joints), samples=samples
    )


LOOSE = {"continuity_tol_rad": math.inf, "continuity_tol_rad_s": math.inf}


def test_predicted_state_at_a_nan_time():
    """The Python sampler raises IndexError at a NaN time (bisect runs off the end); the twin answers.
    The port's own notes name this; CONTRACT does not."""
    trajectory = small_trajectory(1)

    def jtc(index: int):
        return jtc_classes()[index](trajectory).predicted_state(math.nan)

    def branching(index: int):
        return branching_classes()[index](trajectory).predicted_state(math.nan)

    assert_same(("JTC predicted_state(nan)", jtc), ("branching predicted_state(nan)", branching))


def test_a_trajectory_with_no_joints():
    """The Python laws run a trajectory of zero joints (every command is empty); the twins refuse it."""
    nobody = JointTrajectory(t=np.array([0.0, 1.0]), joint_names=(), positions=np.zeros((2, 0)))
    state = JointState(name=("gripper",), position=np.zeros(1))

    def run(classes):
        def scenario(index: int):
            controller = classes()[index](nobody)
            command, _ = controller.tick(state, PERIOD_S)
            return command, controller.status, controller.clock_s

        return scenario

    assert_same(
        ("JointTrajectoryController(no joints), one tick", run(jtc_classes)),
        ("BranchingJointTrajectoryController(no joints), one tick", run(branching_classes)),
    )


def test_loads_nobody_drained_and_no_tick_between_them():
    """Each load is an event. The twin's ring holds 8192 and only a tick moves events out of it, so loads
    without a tick between them lose the oldest; the Python law keeps every one."""
    trajectory = small_trajectory(2)

    def scenario(index: int):
        controller = branching_classes()[index]()
        for count in range(8200):
            controller.load(trajectory, name=f"seg{count}")
        events = controller.drain_events()
        return len(events), events[0].name, events[-1].name

    assert_same(("8200 loads, then drain_events(): how many, the first, the last", scenario))


def test_a_switch_that_drops_more_names_than_the_adapter_drains_at_once():
    """A splice that drops 16385 pending triggers is one event naming them all. The adapter drains name lists
    16384 at a time, so the twin never hands this event over, nor any event after it."""
    first, second = small_trajectory(3), small_trajectory(4)
    state = JointState(name=first.joint_names, position=np.zeros(2))
    triggers = tuple(Trigger(5.0 + index, f"t{index}") for index in range(16385))

    def scenario(index: int):
        controller = branching_classes()[index](**LOOSE)
        controller.load(first, triggers=triggers)
        controller.tick(state, PERIOD_S)
        controller.splice(second, at_s=PERIOD_S, name="sp")
        controller.tick(state, PERIOD_S)
        drained = [
            (e.kind, e.name, len(e.payload.get("dropped_triggers", ()))) for e in controller.drain_events()
        ]
        controller.load(first, name="later")
        controller.tick(state, PERIOD_S)
        later = [(event.kind, event.name) for event in controller.drain_events()]
        return drained, later

    assert_same(("a splice dropping 16385 triggers, then a load: the events of each drain", scenario))


def test_a_trigger_payload_changed_between_the_tick_and_the_drain():
    """The Python law copies a trigger's payload into the event when it fires; the twin reads the payload when
    the events are drained, so a drain that comes late reports what the dict holds by then."""
    trajectory = small_trajectory(5)
    state = JointState(name=trajectory.joint_names, position=np.zeros(2))

    def scenario(index: int):
        payload = {"frame": 1}
        controller = branching_classes()[index]()
        controller.load(trajectory, triggers=(Trigger(0.0, "clear_view", payload),))
        controller.tick(state, PERIOD_S)
        payload["frame"] = 2  # the caller reuses its dict for the next trigger
        return [event.payload for event in controller.drain_events() if event.kind == "trigger"]

    assert_same(("the trigger event's payload", scenario))


def test_a_guard_that_reads_its_own_controller_after_a_switch_in_the_same_tick():
    """A guard may be a closure over the controller. Asked on the tick that spliced, it sees the new segment
    on the Python law (status running, the new trajectory, no message); the twin still shows the old one."""
    first, second = small_trajectory(6, samples=2), small_trajectory(7, samples=6)
    state = JointState(name=first.joint_names, position=np.zeros(2))

    def scenario(index: int):
        controller = branching_classes()[index](first, **LOOSE)
        seen = []

        def guard(measured, signals) -> bool:
            seen.append((controller.status, controller.message, controller.trajectory is second))
            return False

        for _ in range(40):
            controller.tick(state, PERIOD_S)  # the first trajectory ends: done
        branch = Branch("ask", 0.0, guard, small_trajectory(8))
        controller.splice(second, at_s=controller.clock_s + 0.005, name="sp", branches=(branch,))
        controller.tick(state, PERIOD_S)
        return seen

    assert_same(("(status, message, trajectory is the new one) the guard saw", scenario))


REENTRANT_GUARD = """
import math, sys
sys.path[:0] = {paths!r}
import numpy as np
import parity_kit as kit
from robot_msgs.sensor import JointState
from robot_controllers.controllers.branching_jtc import Branch
from {module} import {name} as Controller

def trajectory(seed):
    return kit.random_trajectory(np.random.default_rng(seed), kit.joint_names(2), samples=5)

controller = Controller(trajectory(1), continuity_tol_rad=math.inf, continuity_tol_rad_s=math.inf)
state = JointState(name=kit.joint_names(2), position=np.zeros(2))
log = []

def first(measured, signals):
    log.append("first asked")
    controller.arm_branch(Branch("later", 0.5, lambda measured, signals: False, trajectory(4)))
    return False

def second(measured, signals):
    log.append("second asked")
    return False

controller.arm_branch(Branch("one", 0.02, first, trajectory(2)))
controller.arm_branch(Branch("two", 0.02, second, trajectory(3)))
for _ in range(5):
    try:
        controller.tick(state, 0.01)
        log.append("tick")
    except Exception as error:
        log.append("tick raised " + type(error).__name__)
print(log, [(event.kind, event.name) for event in controller.drain_events()])
"""


def test_a_guard_that_arms_a_branch_on_its_own_controller():
    """Two branches are decided at one instant and the first one's guard arms a third. The Python law asks the
    second guard next. The twin frees the plans of the branches it is deciding (arm_branch collects them) and
    reads the second from freed memory. WHY in a child process: that read may crash the interpreter."""
    outputs = []
    for cls in branching_classes():
        # WHY the parent's sys.path: pytest put src/ and tests/ on it (pyproject), which a child does not get.
        paths = [entry for entry in sys.path if entry]
        code = REENTRANT_GUARD.format(paths=paths, module=cls.__module__, name=cls.__name__)
        result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True)
        tail = result.stderr.strip().splitlines()[-1:] if result.returncode else []
        outputs.append(result.stdout.strip() or f"exit {result.returncode} {tail}")
    python, cpp = outputs
    assert cpp == python, f"what the ticks did, and the events\n  python: {python}\n  cpp   : {cpp}"


def test_a_tick_that_cannot_read_its_state_while_a_guard_is_due():
    """CONTRACT amendment 2 item 5 allows the twin to raise a missing joint's KeyError before the clock moves,
    and says both raise "the same KeyError". With a branch due, the Python law asks its guard first; a guard
    that raises is then what the tick raises, and the twin never asked it."""
    owner = small_trajectory(9)

    def guard_fails_here(measured, signals) -> bool:
        raise RuntimeError("the guard could not read its sensor")

    def scenario(index: int):
        controller = branching_classes()[index](owner, **LOOSE)
        controller.arm_branch(Branch("b", 0.0, guard_fails_here, small_trajectory(10)))
        controller.tick(JointState(name=("joint_0",), position=np.zeros(1)), PERIOD_S)

    assert_same(("tick(a state without joint_1)", scenario))


def test_arguments_of_the_wrong_type_are_refused_in_the_laws_order():
    """The adapter reads a plan's members while it stages them, before the law has run its own checks: what is
    not a Branch or a Trigger raises AttributeError where the Python law first says idle, or in the past."""
    trajectory = small_trajectory(11, samples=40)
    state = JointState(name=trajectory.joint_names, position=np.zeros(2))

    def idle(index: int):
        branching_classes()[index]().arm_branch(None)

    def past(index: int):
        controller = branching_classes()[index](trajectory)
        controller.tick(state, PERIOD_S)
        controller.tick(state, 0.5)
        controller.splice(small_trajectory(12), at_s=0.1, name="late", triggers=(None,))

    assert_same(
        ("arm_branch(None) with nothing loaded", idle),
        ("splice(at_s in the past, triggers=(None,))", past),
    )


def test_a_measured_state_look_alike_with_too_few_positions():
    """`submit(measured=...)` takes anything with `.name` and `.position` (the law catches what it cannot
    read). numpy broadcasts one position over six joints; the twin reads six doubles from an array of one."""
    names = kit.joint_names(6)
    trajectory = JointTrajectory(t=np.array([0.0, 1.0]), joint_names=names, positions=np.full((2, 6), 0.25))

    @dataclass(frozen=True)
    class Measured:
        name: tuple[str, ...]
        position: np.ndarray

    def scenario(index: int):
        controller = jtc_classes()[index](trajectory, JointTrajectoryConfig(start_tolerance_rad=1e-9))
        return controller.submit(trajectory, measured=Measured(names, np.array([0.25])))

    assert_same(("submit(measured=one position for six joints)", scenario))


def test_public_attributes_written_after_the_build():
    """`config`, `continuity_tol_rad` and `time_s` are plain attributes of the Python laws. Written after the
    build they act differently on the twins: the blend and the continuity tolerance were copied into C++ at
    the build, the path tolerance is read from `config` again at every load, and `time_s` cannot be set."""
    trajectory = small_trajectory(13, samples=40)
    state = JointState(name=trajectory.joint_names, position=np.zeros(2))

    def blend(index: int):
        controller = jtc_classes()[index](trajectory)
        controller.config = JointTrajectoryConfig(blend_s=0.5)
        controller.tick(state, PERIOD_S)
        controller.submit(small_trajectory(14, samples=20), at_s=PERIOD_S, name="n")
        controller.tick(state, PERIOD_S)
        return controller.tick(state, PERIOD_S)[0].position, controller.time_remaining_s

    def path_tolerance(index: int):
        controller = jtc_classes()[index](trajectory)
        controller.config = JointTrajectoryConfig(path_tolerance_rad=1e-6)
        controller.replace_input(small_trajectory(15, samples=20))
        controller.tick(state, PERIOD_S)
        return controller.status

    def continuity(index: int):
        controller = branching_classes()[index](trajectory)
        controller.continuity_tol_rad = controller.continuity_tol_rad_s = math.inf
        controller.tick(state, PERIOD_S)
        controller.splice(small_trajectory(16), at_s=0.05, name="far")
        return controller.diagnostics()["pending_splice"]

    def controller_time(index: int):
        controller = branching_classes()[index](trajectory)
        controller.tick(state, PERIOD_S)
        controller.time_s = 0.0
        return controller.time_s

    assert_same(
        ("config.blend_s, then a submit: the command two ticks on", blend),
        ("config.path_tolerance_rad, then replace_input: the status", path_tolerance),
        ("continuity_tol_rad, then a splice: the pending splice", continuity),
        ("time_s = 0.0", controller_time),
    )


# =========================================================================================================
# ROUND 2 (2026-12-02, after the port's fix of round 1, commit 6e94b7e; seeds from 200000)
# =========================================================================================================
# Everything above is round 1 as it was written, and all of it passes on the fixed port: the walks (also on
# this round's seeds: 360 walks from seed 200000, 959,113 calls compared, none different), the boundaries,
# and the eleven tests of its part 3, which hold differences no longer. This round therefore walks where
# round 1 did not:
#
# - a tick that cannot read its state in the MIDDLE of a walk, compared by the state after it (CONTRACT
#   amendment 11 item 2 withdrew the allowance that kept such a tick a walk's last call);
# - guards that call their own controller while it ticks (load, replace_input, splice, arm_branch, disarm,
#   predictions, drain_events, diagnostics) and guards that call ANOTHER controller alive beside it (its
#   tick, its inputs), which amendment 11 item 4 says act as on the Python law;
# - the attributes amendment 11 item 6 says may be written after the build (`config`, the continuity
#   tolerances, `time_s`, `active_input`), written in the middle of a walk;
# - plans with something in `triggers=` that is not a trigger (the load, or the tick that switches, raises);
# - a clock that overflows to inf, NaN times, triggers whose payload is not a mapping, the active trajectory
#   submitted again.
#
#     PARITY_FUZZ2_SEEDS=64 PARITY_FUZZ2_FIRST=200000 \
#         pytest tests/test_cpp_parity_fuzz_sequences.py -k "round_two and walk"
#
# Three parts again:
#
# 1. The walks (pass): 3000 of them over seeds 200000 to 200499 compared 8,201,699 calls, none different, and
#    599 walks more ran on libraries built with -fsanitize=address,undefined (943,793 calls) without a report.
# 2. Sequences a walk seldom lines up, each aimed at (pass; each fails on a library with one line changed).
# 3. The differences this round found (each FAILS on the port as committed, 6e94b7e): nine tests, at the end.
#
# Two things are kept out of the walks. A guard that ticks its OWN controller is refused by the twin with
# RuntimeError, which the contract names (amendment 11 item 4), so a guard here only ticks other controllers.
# And a walk stops calling a controller whose Python law is in the state two of the difference tests hold
# (`BranchingWalk2.parted`), where the twins are known to command differently.

ROUND2_FIRST = int(os.environ.get("PARITY_FUZZ2_FIRST", "200000"))
ROUND2_SEEDS = int(os.environ.get("PARITY_FUZZ2_SEEDS", "6" if FULL else "2"))

NOT_MAPPINGS = (None, [("io", 3)], 5, "text")
"""Payloads a `Trigger` takes (the dataclass does not check) that `{**payload, "late_s": ...}` cannot read."""

NOT_TRIGGERS = (None, {"at_s": 0.01, "name": "a dict"}, (0.01, "a tuple"), "clear_view", 0.02)
"""What a caller may hand over in `triggers=` by mistake: the law reads `at_s` only when a segment starts on
the plan, and raises there."""

TOLERANCES = (2e-3, 2e-2, 5e-3, 1e-9, math.inf, math.inf, 0.0, math.nan, -1.0, 3)
"""Continuity tolerances written after the build: the law reads its attributes at every check."""


class Acting:
    """Which implementation the call in progress runs on, for a guard that calls controllers itself.

    One call runs at a time, so one record serves every pair. `side` 0 is the Python law, 1 the twin; `depth`
    counts guards acting inside one another (only the outermost acts); `log` is what the acting guards of the
    call in progress saw, compared between the two implementations as part of the call's line; `skipped` is
    what the Python side of the call decided not to do (see `BranchingWalk2.parted`), in order, so the twin's
    side of the same call skips the very same actions."""

    side = 0
    depth = 0
    log: list[str] = []
    skipped: list[bool] = []


class Pair2(Pair):
    """`Pair` for controllers whose guards act: each implementation plays the call with `Acting.side` set,
    and what its guards saw is part of the line compared."""

    def controller(self, side: int) -> Any:
        return (self.python, self.cpp)[side].controller

    def call(self, name: str, /, *args: Any, after: bool = True, **kwargs: Any) -> kit.Outcome:
        global compared_calls
        step = kit.Step(name, args, kwargs, after)
        call = kit.render_call(step, self.labels)
        lines, outcomes = [], []
        Acting.skipped.clear()
        for side, player in enumerate((self.python, self.cpp)):
            Acting.side, Acting.depth = side, 0
            Acting.log.clear()
            line, outcome = player.play(step, call)
            if Acting.log:
                line += " | the guards that acted saw: " + "; ".join(Acting.log)
            lines.append(line)
            outcomes.append(outcome)
        Acting.side, Acting.depth = 0, 0
        Acting.log.clear()
        expected, actual = lines
        self.count += 1
        compared_calls += 1
        self.recent.append(expected if len(expected) < 400 else expected[:400] + "...")
        if expected != actual:
            before = "\n".join(f"    {line}" for line in list(self.recent)[:-1])
            raise Difference(
                kit.explain(self.case, self.count, self.count, expected, actual, "cpp")
                + f"\n  the calls before it (python's lines):\n{before}"
            )
        return outcomes[0]


def without_cpp_keys(report: Any) -> dict:
    report = dict(report)
    for key in kit.CPP_ONLY_DIAGNOSTICS:
        report.pop(key, None)
    return report


def acting_guard(label: str, pair: Pair2, action: Any, answer: Any) -> kit.Guard:
    """A guard that calls controllers before it answers. `action(side)` makes the calls on the implementation
    of that side; what it returned or raised goes to `Acting.log`. `answer` True / False, or "raise"."""

    def rule(state: JointState, signals: Any) -> bool:
        if Acting.depth == 0:  # a guard asked by a tick another guard started only answers
            Acting.depth += 1
            try:
                with np.errstate(all="ignore"):
                    seen = kit.render(action(Acting.side), pair.labels)
            except Exception as error:
                seen = kit.render_error(error)
            finally:
                Acting.depth -= 1
            Acting.log.append(f"{label} -> {seen}")
        if answer == "raise":
            raise RuntimeError(f"the guard {label} failed after it acted")
        return bool(answer)

    return kit.Guard(f"acts[{label}]->{answer}", rule)


class JtcWalk2(JtcWalk):
    """`JtcWalk` with the calls round 1 did not make."""

    OPS = {
        **JtcWalk.OPS,
        "bad_state": 0.5,
        "write_config": 0.25,
        "overflow": 0.01,
        "resubmit": 0.3,
        "nan_time": 0.15,
    }

    def step(self) -> None:
        names = self.pair.reference.trajectory.joint_names
        if names != self.names:  # another walk's guard replaced this controller's input: plan for its joints
            self.names = names
            self.new_layout()
        super().step()

    def op_bad_state(self) -> None:
        """A tick that cannot read its state, in the middle of the walk: the clock moved, a switch that was
        due happened, and the state after it is compared."""
        outcome = self.pair.call("tick", self.unreadable_state(), self.dt())
        if not outcome.ok:
            self.fresh = False

    def op_write_config(self) -> None:
        rng = self.rng
        wrong = len(self.names) + 1 if rng.random() < 0.1 else None
        config = JointTrajectoryConfig(
            path_tolerance_rad=self.per_joint(0.3, 0.05, 0.6),  # read at the build: this one is not in force
            max_effort_nm=self.per_joint(0.3, 0.5, 5.0),
            continuity_tol_rad=self.per_joint(0.5, 1e-3, 5e-3, wrong),
            continuity_tol_rad_s=self.per_joint(0.5, 1e-2, 5e-2),
            start_tolerance_rad=self.per_joint(0.5, 5e-3, 2e-2),
            blend_s=float(
                rng.choice([0.0, 0.125, 0.25, 1.0])
                if self.binary
                else rng.choice([0.0, 0.0, 0.03, 0.1, 0.4, 1e-9, POW_BLEND_S])
            ),
        )
        self.pair.call("__setattr__", "config", config)

    def op_overflow(self) -> None:
        """Two periods of 1e308 s: the clock is inf from here on, until an input restarts it."""
        self.tick(1e308)
        self.tick(1e308)

    def op_resubmit(self) -> None:
        """The active trajectory itself, handed over again (the very object the controller runs)."""
        self.submit(self.pair.reference.trajectory, at_s=self.switch_time())

    def op_nan_time(self) -> None:
        if self.rng.random() < 0.5:
            self.pair.call("predicted_state", math.nan)
        else:
            self.submit(self.joining(None), at_s=math.nan)


class BranchingWalk2(BranchingWalk):
    """`BranchingWalk` with the calls round 1 did not make, and guards that call controllers."""

    OPS = {
        **BranchingWalk.OPS,
        "bad_state": 0.5,
        "write": 0.25,
        "overflow": 0.01,
        "nan_time": 0.15,
        "act": 1.2,
        "bad_plan": 0.3,
    }

    def __init__(self, case: str, rng: np.random.Generator, pool: dict) -> None:
        self.acting = 0.2 if rng.random() < 0.7 else 0.0  # chance a callable guard acts before it answers
        self.others: list[Any] = []  # the other walks of the test: their controllers are called from guards
        self.contexts: list[tuple[JointTrajectory, float]] = []
        self.nesting = 0
        super().__init__(case, rng, pool)

    def build(self) -> None:
        if not isinstance(self.pair, Pair2):  # before the first call: the pair that tells a guard its side
            self.pair = Pair2(
                self.pair.case, BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE
            )
        super().build()

    # --- plans whose guards act ---

    def trigger(self, at_s: float, as_message: bool):
        if not as_message and self.rng.random() < 0.05:
            payload = NOT_MAPPINGS[int(self.rng.integers(len(NOT_MAPPINGS)))]
            return Trigger(at_s, self.label("t"), payload)
        return super().trigger(at_s, as_message)

    def branch(self, owner: JointTrajectory, at_s: float, depth: int, as_message: bool, spoil: str = ""):
        if not math.isfinite(at_s):
            at_s = 1e300  # the clock overflowed: a Branch only takes a finite time
        self.contexts.append((owner, at_s))
        try:
            return super().branch(owner, at_s, depth, as_message, spoil)
        finally:
            self.contexts.pop()

    def guard(self, label: Any, names: tuple[str, ...]) -> kit.Guard:
        if self.contexts and self.nesting < 2 and self.rng.random() < self.acting:
            owner, at_s = self.contexts[-1]
            self.nesting += 1
            try:
                what, action = self.action(owner, at_s)
            finally:
                self.nesting -= 1
            answer = (True, False, False, "raise")[int(self.rng.integers(4))]
            return acting_guard(f"{what}:{label}", self.pair, action, answer)
        return super().guard(label, names)

    def action(self, owner: JointTrajectory, at_s: float):
        """What a guard deciding a branch of `owner` at `at_s` does first: (its name, action(side))."""
        rng = self.rng
        pair = self.pair
        names = owner.joint_names
        period = self.period
        kinds = ["load", "replace", "splice", "arm", "disarm", "predict", "drain", "read", "load_arm", "bad"]
        if self.others:
            kinds += ["other", "other"]
        kind = kinds[int(rng.integers(len(kinds)))]
        later = at_s + float(rng.choice([0.0, 1e-9, period, period, 2 * period, rng.uniform(0.0, 0.05)]))

        def own(call):
            return lambda side: call(pair.controller(side))

        if kind in ("load", "replace", "load_arm"):
            new_names = names if rng.random() < 0.8 else kit.joint_names(int(rng.choice([1, 2, 3])))
            trajectory = self.trajectory(names=new_names)
            if kind == "replace":
                return kind, own(lambda controller: controller.replace_input(trajectory))
            what, options = self.planned(trajectory)
            name = self.label("gl")
            if kind == "load":
                return kind, own(lambda controller: controller.load(what, name=name, **options))
            position, velocity = kit.state_at(trajectory, 0.0)
            then = self.trajectory((position, velocity), names=new_names, samples=3, joins=True)
            armed = Branch(self.label("ga"), 0.0, kit.always("armed by a guard"), then)
            return kind, own(
                lambda controller: (controller.load(what, name=name, **options), controller.arm_branch(armed))
            )
        if kind == "splice":
            start = kit.state_at(owner, later) if rng.random() < 0.8 else None
            trajectory = self.trajectory(start, names=names, samples=int(rng.choice([1, 2, 5])), joins=True)
            what, options = self.planned(trajectory)
            name = self.label("gs")
            return kind, own(lambda controller: controller.splice(what, at_s=later, name=name, **options))
        if kind == "arm":
            branch = self.branch(owner, max(later, 0.0), 0, bool(rng.random() < 0.3))
            return kind, own(lambda controller: controller.arm_branch(branch))
        if kind == "disarm":
            known = self.branch_names or ["nobody"]
            name = known[int(rng.integers(len(known)))]
            return kind, own(lambda controller: controller.disarm(name))
        if kind == "predict":
            return kind, own(
                lambda controller: (
                    controller.predicted_state(later),
                    controller.predicted_accel(later),
                    controller.clock_s,
                )
            )
        if kind == "drain":
            return kind, own(lambda controller: controller.drain_events())
        if kind == "read":
            return kind, own(
                lambda controller: (
                    controller.status,
                    controller.message,
                    controller.clock_s,
                    controller.active,
                    controller.time_s,
                    controller.active_input,
                    pair.labels.name(controller.trajectory),
                    without_cpp_keys(controller.diagnostics()),
                )
            )
        if kind == "bad":
            calls = (
                lambda controller: controller.load(None),
                lambda controller: controller.splice(owner, at_s=-1.0, name="past"),
                lambda controller: controller.arm_branch(None),
                lambda controller: controller.predicted_state("soon"),
                lambda controller: controller.splice(empty_trajectory(names), at_s=later, name="empty"),
            )
            return kind, own(calls[int(rng.integers(len(calls)))])
        # Another controller alive beside this one, called while this one ticks.
        other = self.others[int(rng.integers(len(self.others)))]
        state = kit.measured_state(other.names, rng.normal(0.0, 0.004, size=len(other.names)))
        dt = float(rng.choice([0.0, PERIOD_S, GRID_S, 0.05]))
        trajectory = other.trajectory()
        name = self.label("go")

        def controller_of(side: int) -> Any:
            return other.pair.cpp.controller if side else other.pair.python.controller

        if isinstance(other, BranchingWalk):
            calls = (
                lambda controller: controller.tick(state, dt, {"gripper_width_m": 0.001}),
                lambda controller: controller.load(trajectory, name=name),
                lambda controller: (controller.predicted_state(0.02), controller.clock_s, controller.time_s),
                lambda controller: controller.drain_events(),
                lambda controller: controller.splice(trajectory, at_s=controller.clock_s + 0.02, name=name),
            )
        else:
            calls = (
                lambda controller: controller.tick(state, dt),
                lambda controller: controller.submit(trajectory, name=name),
                lambda controller: controller.submit(trajectory, at_s=controller.clock_s + 0.02, name=name),
                lambda controller: (controller.predicted_state(0.02), controller.clock_s, controller.pending),
                lambda controller: controller.drain_events(),
                lambda controller: controller.replace_input(trajectory),
                lambda controller: controller.cancel_pending(),
            )
        call = calls[int(rng.integers(len(calls)))]

        def on_the_other(side: int) -> Any:
            if side == 0:  # decided once, on the Python side, and done alike on the twin's
                Acting.skipped.append(isinstance(other, BranchingWalk2) and other.parted())
            if Acting.skipped.pop(0) if side else Acting.skipped[-1]:
                return "not called: the other controller is in the state parted() names"
            return call(controller_of(side))

        return f"other[{other.pair.case}]", on_the_other

    # --- the calls ---

    def follow_loads(self) -> None:
        """A guard (this walk's, or another walk's) loaded a trajectory of other joints here: the walk plans
        for those from now on."""
        trajectory = self.controller.trajectory
        if trajectory is not None and trajectory.joint_names != self.names:
            self.names = trajectory.joint_names
            self.new_layout()
            self.branch_times.clear()

    def parted(self) -> bool:
        """The Python law is in the state the two tests named
        `..._a_plan_that_raised_as_its_segment_started...` hold: the running segment is not the one the
        loaded trajectory began (their start times differ), or it still holds a switch planned on other
        joints than the ones loaded. The twins are known to command differently from here (a guard's load
        followed, in the same tick, by a switch whose plan raises reaches it too), so the walk makes no more
        calls on this controller."""
        controller = self.controller
        segment = controller._segment
        if segment is None:
            return False
        if segment.start_time != controller._sampler.start_time:
            return True
        names = controller._names
        splice = controller._pending_splice
        if splice is not None and splice.trajectory.joint_names != names:
            return True
        return any(branch.trajectory.joint_names != names for branch in segment.branches)

    def step(self) -> None:
        if self.parted():
            return
        self.follow_loads()
        super().step()

    def tick(self, dt: Any, state: JointState | None = None) -> kit.Outcome:
        if self.parted():
            return kit.Outcome(None, None)
        self.follow_loads()
        return super().tick(dt, state)

    def op_predict(self) -> None:
        if not self.parted():
            super().op_predict()

    def finish(self) -> None:
        if self.parted():
            self.finished = True
            self.pair.drain()
            return
        super().finish()

    def op_bad_state(self) -> None:
        """A tick that cannot read its state in the middle of the walk, whatever is due: the triggers fire and
        the guards are asked first, as on the Python law, then the state is what the tick raises."""
        if self.idle:
            self.pair.call("tick", None, self.dt())
            return
        self.tick(self.dt(), self.unreadable_state())

    def op_act(self) -> None:
        """One to three branches at one instant a few ticks on, each starting exactly where its owner is there
        and each with a guard that calls a controller before it answers; then the ticks that decide them."""
        if self.idle:
            return self.op_load()
        rng = self.rng
        owner = self.controller.trajectory
        at_s = max(self.clock_after(int(rng.integers(1, 4))), 0.0)
        if not math.isfinite(at_s):
            return
        for _ in range(int(rng.integers(1, 4))):
            position, velocity = kit.state_at(owner, at_s)
            samples = int(rng.choice([1, 2, 5, 9]))
            then = self.trajectory((position, velocity), names=owner.joint_names, samples=samples, joins=True)
            triggers, branches = self.plan(then, 1, False) if rng.random() < 0.4 else ((), ())
            name = self.label("ba")
            self.contexts.append((owner, at_s))
            self.nesting += 1
            try:
                what, action = self.action(owner, at_s)
            finally:
                self.nesting -= 1
                self.contexts.pop()
            answer = (True, False, False, "raise")[int(rng.integers(4))]
            guard = acting_guard(f"{what}:{name}", self.pair, action, answer)
            self.branch_names.append(name)
            if self.pair.call("arm_branch", Branch(name, at_s, guard, then, triggers, branches)).ok:
                self.branch_times.append(at_s)
        for _ in range(int(rng.integers(1, 5))):
            self.tick(self.period if rng.random() < 0.7 else self.dt())

    def op_bad_plan(self) -> None:
        """A plan with something in `triggers=` that is not a trigger. The Python law reads a trigger's time
        only when a segment starts on the plan (`_Segment` sorts them): a load raises after the trajectory is
        loaded and the input counted, a splice or a branch raises in the tick that switches to it, and the
        segment before it runs on. WHY every trajectory here begins at the running segment's own start time
        and keeps its joints: the two tests named `..._a_plan_that_raised_as_its_segment_started...` hold the
        differences that show when it does not, and a walk that tripped on them would see nothing after."""
        rng = self.rng
        bad = NOT_TRIGGERS[int(rng.integers(len(NOT_TRIGGERS)))]
        triggers = (self.trigger(0.0, False), bad) if rng.random() < 0.5 else (bad,)
        segment = self.controller._segment
        start = 0.0 if segment is None else segment.start_time

        def from_start(trajectory: JointTrajectory) -> JointTrajectory:
            return trajectory.replace(t=trajectory.t - trajectory.t[0] + start)

        roll = rng.random()
        if segment is None or roll < 0.4:
            names = self.names
            if segment is None and rng.random() < 0.3:
                names = kit.joint_names(int(rng.choice([1, 2, 3])))
            self.pair.call(
                "load", from_start(self.trajectory(names=names)), name=self.label("seg"), triggers=triggers
            )
            self.follow_loads()
        elif roll < 0.7:
            at_s = self.switch_time()
            joins = self.joining(at_s)
            trajectory = self.trajectory(joins, samples=int(rng.choice([1, 2, 5])), joins=joins is not None)
            name = self.label("sp")
            self.pair.call("splice", from_start(trajectory), at_s=at_s, name=name, triggers=triggers)
        else:
            owner = self.controller.trajectory
            at_s = max(self.clock_after(int(rng.integers(1, 4))), 0.0)
            if not math.isfinite(at_s):
                return
            then = self.trajectory(kit.state_at(owner, at_s), names=owner.joint_names, samples=3, joins=True)
            name = self.label("bb")
            guard = kit.always(str(name)) if rng.random() < 0.7 else self.guard(name, owner.joint_names)
            self.pair.call("arm_branch", Branch(name, at_s, guard, from_start(then), triggers=triggers))
        for _ in range(int(rng.integers(1, 5))):
            self.tick(self.period if rng.random() < 0.7 else self.dt())

    def op_write(self) -> None:
        rng = self.rng
        roll = rng.random()
        if roll < 0.6:
            value = TOLERANCES[int(rng.integers(len(TOLERANCES)))]
            which = "continuity_tol_rad" if rng.random() < 0.5 else "continuity_tol_rad_s"
            self.pair.call("__setattr__", which, value)
            if which == "continuity_tol_rad":
                self.tol_rad = float(value)
            else:
                self.tol_rad_s = float(value)
        elif roll < 0.85:
            self.pair.call("__setattr__", "time_s", float(rng.choice([0.0, 12.5, -3.0, 1e17])))
        else:
            self.pair.call("__setattr__", "active_input", int(rng.integers(-2, 50)))

    def op_overflow(self) -> None:
        self.tick(1e308)
        self.tick(1e308)

    def op_nan_time(self) -> None:
        roll = self.rng.random()
        if roll < 0.4:
            self.pair.call("predicted_state", math.nan)
        elif roll < 0.8:
            self.pair.call("predicted_accel", math.nan)
        else:
            self.pair.call("splice", self.trajectory(), at_s=math.nan, name=self.label("sp"))


def run_walks_two(seed: int, kinds: str, steps: int) -> int:
    """`run_walks` with the round-2 walks; every branching walk's guards may call the other walks'
    controllers."""
    rng = np.random.default_rng([seed, len(kinds), steps, 2])
    pool: dict[tuple[str, ...], list[JointTrajectory]] = {}
    before = compared_calls
    walks: list[Any] = []
    for index, kind in enumerate(kinds):
        case = f"fuzz2-{kinds}-{seed}-{kind}{index}"
        walk = JtcWalk2(case, rng, pool) if kind == "j" else BranchingWalk2(case, rng, pool)
        for earlier in walks:
            if isinstance(walk, BranchingWalk2):
                walk.others.append(earlier)
            if isinstance(earlier, BranchingWalk2):
                earlier.others.append(walk)
        walks.append(walk)
    left = [steps] * len(walks)
    while any(left):
        index = int(rng.choice([i for i, count in enumerate(left) if count]))
        walks[index].step()
        left[index] -= 1
    for walk in walks:
        walk.finish()
    return compared_calls - before


ROUND2_WALK_SEEDS = [ROUND2_FIRST + index for index in range(ROUND2_SEEDS)]


@pytest.mark.parametrize("seed", ROUND2_WALK_SEEDS)
def test_round_two_walk_of_two_joint_trajectory_controllers(seed):
    assert run_walks_two(seed, "jj", 260) > 500


@pytest.mark.parametrize("seed", ROUND2_WALK_SEEDS)
def test_round_two_walk_of_two_branching_controllers_whose_guards_act(seed):
    assert run_walks_two(seed, "bb", 260) > 500


@pytest.mark.parametrize("seed", ROUND2_WALK_SEEDS)
def test_round_two_walk_of_four_controllers_whose_guards_call_one_another(seed):
    assert run_walks_two(seed, "jbjb", 140) > 500


@pytest.mark.parametrize("seed", ROUND2_WALK_SEEDS[:LONG_WALKS])
def test_round_two_long_walk_of_one_branching_controller_whose_guards_act(seed):
    assert run_walks_two(seed, "b", 2500) > 2500


# --- round 2: sequences a walk seldom lines up, each aimed at ----------------------------------------------
# These pass. Each was checked against a library with one line changed (named in its docstring), which it
# fails, so it can go red.


def test_round_two_ticks_that_cannot_read_their_state_around_a_switch_and_the_end():
    """The state is read after the clock, the switch and the sample: a tick that cannot read it still
    switches, still goes done (with no `done` event, then or later), and the next tick goes on from there.
    (Fails on a library whose tick reports the end although the state could not be read.)"""
    rng = np.random.default_rng(ROUND2_FIRST + 11)
    names = kit.joint_names(2)
    good = kit.measured_state(names, np.zeros(2))
    lacking = JointState(name=("joint_0", "someone_else"), position=np.zeros(2))
    states = (good, lacking, None, lacking, good, lacking, good, good, lacking, good)
    periods = (PERIOD_S, PERIOD_S, PERIOD_S, 0.05, 0.0, PERIOD_S, PERIOD_S, 0.2, PERIOD_S, PERIOD_S)

    jtc = Pair("unread-jtc", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    config = JointTrajectoryConfig(path_tolerance_rad=50.0, blend_s=0.02)
    jtc.call("__init__", kit.random_trajectory(rng, names, samples=4, on_grid=True), config)
    jtc.call("tick", good, PERIOD_S)
    jtc.call("submit", kit.random_trajectory(rng, names, samples=3, on_grid=True), at_s=0.02, name="n")
    for state, dt in zip(states, periods, strict=True):
        jtc.call("tick", state, dt)
    assert [event.kind for event in jtc.drain().value] == ["activated"]  # done, and nobody was told

    branching = Pair("unread-b", BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE)
    owner = kit.random_trajectory(rng, names, samples=6, on_grid=True)
    then = kit.continuing_trajectory(rng, names, *kit.state_at(owner, 0.03), samples=2, on_grid=True)
    branching.call("__init__", owner, JointTrajectoryConfig(path_tolerance_rad=50.0), **LOOSE)
    branching.call(
        "load",
        owner,
        triggers=(Trigger(0.0, "t0"), Trigger(0.02, "t2"), Trigger(0.04, "t4")),
        branches=(Branch("b", 0.03, kit.always("b"), then, triggers=(Trigger(0.0, "x"),)),),
    )
    spliced = kit.random_trajectory(rng, names, samples=3, on_grid=True)
    plan = (Trigger(0.0, "s0"), Trigger(0.01, "s1"))
    branching.call("splice", spliced, at_s=0.02, name="sp", triggers=plan)
    for state, dt in zip((lacking, *states), (PERIOD_S, *periods), strict=True):
        branching.call("tick", state, dt, {"gripper_width_m": 0.001})
    kinds = [event.kind for event in branching.drain().value]
    assert kinds.count("splice") == 1 and kinds.count("done") == 1 and kinds.count("trigger") >= 4


def test_round_two_submits_nobody_drains_until_the_adapter_forgets_words():
    """The adapter keeps every name and refusal text until there are four times as many as the law can still
    refer to; then it asks the law which those are and lets the others go. Submits nobody drains, up to that
    moment and a few past it: the newest 1024 events still read as the Python law's.
    (Fails on a library whose live references leave out an event's detail.)"""
    rng = np.random.default_rng(ROUND2_FIRST + 12)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))
    pair = Pair("many-words", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    config = JointTrajectoryConfig(continuity_tol_rad=1e-3)
    pair.call("__init__", kit.random_trajectory(rng, names, samples=40), config)
    trajectories = [kit.random_trajectory(rng, names, samples=3) for _ in range(7)]

    def kept() -> int:  # the words the adapter holds (its private table; 0 if a later adapter has none)
        return len(getattr(pair.cpp.controller, "_refs", ()))

    most, let_go, index = 0, None, 0
    while index < 20000 and (let_go is None or index < let_go + 40):
        trajectory = trajectories[index % 7]
        if index % 3 == 0:
            at_s = pair.reference.clock_s + 0.5
            pair.call("submit", trajectory, at_s=at_s, name=f"far{index}", after=False)
        elif index % 3 == 1:
            pair.call("submit", None, name=f"none{index}", after=False)
        else:
            pair.call("submit", trajectory, name=f"now{index}", after=False)
        if index % 50 == 0:
            pair.call("tick", state, 0.004)
        if let_go is None and kept() < most:
            let_go = index
        most = max(most, kept())
        index += 1
    assert let_go is not None and most > 8000, "the adapter never let go of a word: this test aims at nothing"
    assert len(pair.drain().value) == 1024
    pair.call("tick", state, 0.004)
    assert [event.kind for event in pair.drain().value] == ["activated"]


def test_round_two_a_clock_that_overflows():
    """Two periods of 1e308 s make the clock inf. A switch time ahead of it is crossed infinitely late, a
    prediction at inf on the next-tick trajectory is at inf - inf (the IndexError of a NaN time), and an
    input restarts the clock. (Fails on a library that carries no infinite overshoot into a switch.)"""
    rng = np.random.default_rng(ROUND2_FIRST + 13)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))

    jtc = Pair("inf-jtc", JointTrajectoryController, jtc_cpp(), JTC_SURFACE)
    jtc.call("__init__", kit.random_trajectory(rng, names, samples=40), JointTrajectoryConfig(blend_s=0.5))
    jtc.call("tick", state, PERIOD_S)
    jtc.call("submit", kit.random_trajectory(rng, names, samples=6), at_s=1.5e308, name="far")
    for dt in (1e308, 1e308, PERIOD_S):
        jtc.call("tick", state, dt)
    assert jtc.reference.clock_s == math.inf and jtc.reference.active_name == "far"
    jtc.call("submit", kit.random_trajectory(rng, names, samples=6), name="now")
    for at_s in (math.inf, 1.0, 1e308):
        jtc.call("predicted_state", at_s)
    jtc.call("submit", kit.random_trajectory(rng, names, samples=6), at_s=math.inf, name="never")
    for _ in range(3):
        jtc.call("tick", state, PERIOD_S)
    assert jtc.reference.clock_s < 1.0 and jtc.reference.active_name == "now"
    jtc.drain()

    branching = Pair("inf-branching", BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE)
    owner = kit.random_trajectory(rng, names, samples=40)
    then = kit.continuing_trajectory(rng, names, *kit.state_at(owner, 1.0), samples=6)
    branching.call("__init__", **LOOSE)
    branching.call(
        "load",
        owner,
        triggers=(Trigger(0.1, "t"), Trigger(5.0, "t5")),
        branches=(Branch("b", 1.0, kit.never("b"), then, triggers=(Trigger(0.0, "x"),)),),
    )
    branching.call("tick", state, PERIOD_S)
    plan = (Trigger(0.0, "s0"), Trigger(1e300, "s-far"))
    spliced = kit.random_trajectory(rng, names, samples=6)
    branching.call("splice", spliced, at_s=1.5e308, name="far", triggers=plan)
    for dt in (1e308, 1e308, PERIOD_S):
        branching.call("tick", state, dt)
    assert branching.reference.clock_s == math.inf and branching.reference.time_s == math.inf
    for at_s in (math.inf, 1.0):
        branching.call("predicted_state", at_s)
        branching.call("predicted_accel", at_s)
    branching.call("splice", kit.random_trajectory(rng, names, samples=6), at_s=math.inf, name="never")
    late = Branch("late", 1e308, kit.always("late"), kit.random_trajectory(rng, names, samples=6))
    branching.call("arm_branch", late)
    branching.call("load", owner, name="again")
    for _ in range(2):
        branching.call("tick", state, PERIOD_S)
    kinds = [event.kind for event in branching.drain().value]
    assert kinds.count("splice") == 1 and kinds.count("trigger") == 4 and branching.reference.clock_s < 1.0


def test_round_two_every_call_a_guard_makes_on_its_own_controller():
    """One branch whose guard calls its controller before it answers, a second at the same instant that
    would be taken, a third later: for every input and query the guard can make, with each answer (no, yes,
    raise), the ticks, the events and what the guard saw are the Python law's.
    (Fails on a library that forgets which segment a decision began on once a guard has loaded another.)"""
    rng = np.random.default_rng(ROUND2_FIRST + 14)
    names = kit.joint_names(2)
    state = kit.measured_state(names, np.zeros(2))
    owner = kit.random_trajectory(rng, names, samples=40, on_grid=True)
    loaded = kit.random_trajectory(rng, names, samples=12, on_grid=True)
    other_joints = kit.random_trajectory(rng, kit.joint_names(3), samples=5, on_grid=True)
    late_start = kit.random_trajectory(rng, names, samples=12, start=0.3, on_grid=True)

    def joining(at_s: float) -> JointTrajectory:
        return kit.continuing_trajectory(rng, names, *kit.state_at(owner, at_s), samples=5, on_grid=True)

    at_zero = Branch("gb", 0.0, kit.always("gb"), kit.continuing_trajectory(
        rng, names, *kit.state_at(loaded, 0.0), samples=4, on_grid=True
    ))
    plan = {"triggers": (Trigger(0.0, "g0"), Trigger(0.01, "g1")), "branches": (at_zero,)}
    spliced, armed_now, armed_later = joining(0.045), joining(0.03), joining(0.04)
    actions = {
        "load": lambda c: c.load(loaded, name="guard's", **plan),
        "load other joints": lambda c: c.load(other_joints, name="guard's"),
        "load a later start": lambda c: c.load(late_start, name="guard's"),
        "replace_input": lambda c: c.replace_input(loaded),
        "splice now": lambda c: c.splice(armed_now, at_s=0.03, name="gs"),
        "splice later": lambda c: c.splice(spliced, at_s=0.045, name="gs"),
        "arm now": lambda c: c.arm_branch(Branch("ga", 0.03, kit.always("ga"), armed_now)),
        "arm later": lambda c: c.arm_branch(Branch("ga", 0.04, kit.always("ga"), armed_later)),
        "disarm two": lambda c: c.disarm("two"),
        "disarm three": lambda c: c.disarm("three"),
        "drain": lambda c: c.drain_events(),
        "read": lambda c: (c.status, c.message, c.clock_s, c.active, c.time_s, c.active_input),
        "diagnostics": lambda c: without_cpp_keys(c.diagnostics()),
        "predict": lambda c: (c.predicted_state(0.035), c.predicted_accel(0.035)),
        "load twice": lambda c: (c.load(loaded, name="l1"), c.load(late_start, name="l2")),
        "load, splice": lambda c: (c.load(loaded, name="l"), c.splice(at_zero.trajectory, at_s=0.0, name="")),
        "load, arm": lambda c: (c.load(loaded, name="l1"), c.arm_branch(at_zero)),
        "load, drain": lambda c: (c.load(loaded, name="l1"), c.drain_events()),
        "drain, load": lambda c: (c.drain_events(), c.load(loaded, name="l1")),
        "load nothing": lambda c: c.load(None),
    }
    for what, action in actions.items():
        for answer in (False, True, "raise"):
            case = f"guard-{what}-{answer}"
            pair = Pair2(case, BranchingJointTrajectoryController, branching_cpp(), BRANCHING_SURFACE)

            def act(side: int, pair=pair, action=action) -> Any:
                return action(pair.controller(side))

            pair.call("__init__", owner, **LOOSE)
            triggers = (Trigger(0.0, "t0"), Trigger(0.03, "t3"), Trigger(0.2, "t20"))
            pair.call("load", owner, name="first", triggers=triggers)
            first = Branch(
                "one", 0.03, acting_guard(what, pair, act, answer), joining(0.03), (Trigger(0.0, "b0"),)
            )
            for branch in (
                first,
                Branch("two", 0.03, kit.always("two"), joining(0.03)),
                Branch("three", 0.05, kit.never("three"), joining(0.05)),
            ):
                assert pair.call("arm_branch", branch).ok
            for _ in range(7):
                # After a guard loaded three joints the state lacks one: both raise the KeyError, alike.
                pair.call("tick", state, PERIOD_S, {"gripper_width_m": 0.001})
            pair.drain()


# --- differences found (round 2): each of these FAILS on the port as committed (6e94b7e) --------------------
# The walks above pass. What follows is where the two still part, each test one difference with both answers
# in its message. The first five are the same controller used again after a call that raised:
#
# - numpy told to raise (`numpy.errstate(all="raise")`, or `python -W error`; CONTRACT amendment 11 item 1
#   says both then "raise on both"): the Python law stops AT the operation, the twin finishes the call in C++
#   and raises afterwards, so the state after the raise differs, and one case leaves the C++ law reading the
#   arrays of a trajectory the adapter no longer keeps alive;
# - a plan that raised as its segment started (something in `triggers=` that is not a trigger): the Python law
#   has by then loaded the trajectory while the segment before it runs on, and the twin does not keep that
#   segment's start time, nor read the state again when a later switch changes the joints.

import copy  # noqa: E402
import pickle  # noqa: E402
import types  # noqa: E402


def attempt(call: Any) -> Any:
    """What `call()` returned, or the exception it raised as the ruler spells it."""
    try:
        return call()
    except Exception as error:
        return kit.render_error(error)


def two_joint_state(value: float = 0.0) -> JointState:
    return JointState(name=kit.joint_names(2), position=np.full(2, value))


def later_trajectory(seed: int, start: float, samples: int = 40, joints: int = 2) -> JointTrajectory:
    """Random samples on a time axis that begins at `start` s (a trajectory's t need not begin at 0)."""
    rng = np.random.default_rng([ROUND2_FIRST, seed])
    return kit.random_trajectory(rng, kit.joint_names(joints), samples=samples, start=start)


def test_a_numpy_error_raised_in_a_tick_leaves_the_state_the_python_law_has():
    """The path-tolerance guard subtracts the measured position from the reference; +1e308 - (-1e308)
    overflows. With numpy told to raise, the Python tick stops at that subtraction: nothing aborted. The twin
    has by then aborted, latched its hold and (the JTC) queued the event, and raises afterwards."""
    names = kit.joint_names(2)
    far_out = np.full((2, 2), 1e308)
    resting_far_out = JointTrajectory(t=np.array([0.0, 1.0]), joint_names=names, positions=far_out)
    config = JointTrajectoryConfig(path_tolerance_rad=0.1)

    def run(classes):
        def scenario(index: int):
            controller = classes()[index](resting_far_out, config)
            with np.errstate(over="raise"):
                raised = attempt(lambda: controller.tick(two_joint_state(-1e308), PERIOD_S))
            after = (controller.status, controller.message)
            command = attempt(lambda: controller.tick(two_joint_state(1e308), PERIOD_S)[0].position)
            kinds = [event.kind for event in controller.drain_events()]
            return raised, after, command, kinds

        return scenario

    what = "errstate(over='raise'): the tick, (status, message) after it, the next command, the events"
    assert_same((f"JTC, {what}", run(jtc_classes)), (f"branching, {what}", run(branching_classes)))


def test_a_submit_numpy_made_raise_changes_nothing():
    """`submit` samples the new trajectory's start and the active one at `at_s` with numpy. Told to raise,
    the Python law raises out of `submit` and nothing has changed. The twin runs the whole submit in C++
    first: a refusal is already an event, whose words the adapter then never stores (the next
    `drain_events()` raises KeyError and the backlog is gone), and an acceptance is already pending, with the
    adapter not holding the trajectory: the tick that switches to it raises KeyError, and if the caller has
    let the trajectory go, the C++ law samples freed arrays (seen with the library built with
    -fsanitize=address: heap-use-after-free in Sampler::sample; not run here)."""
    names = kit.joint_names(2)
    state = two_joint_state()
    at_rest = JointTrajectory(t=np.array([0.0, 1.0]), joint_names=names, positions=np.full((2, 2), 0.25))

    def refused(index: int):
        # The first sample of an all-inf trajectory is 1 * inf + 0 * inf: an invalid value.
        unbounded = at_rest.replace(positions=np.full((2, 2), np.inf))
        controller = jtc_classes()[index](at_rest, JointTrajectoryConfig(continuity_tol_rad=0.1))
        controller.tick(state, PERIOD_S)
        with np.errstate(invalid="raise"):
            raised = attempt(lambda: controller.submit(unbounded, at_s=0.5, name="n"))
        return raised, attempt(controller.drain_events), attempt(controller.drain_events)

    def accepted(index: int):
        # The active trajectory's feed-forward is inf at its last sample: sampled AT 0.5 s that is 0 * inf.
        effort = np.zeros((3, 2))
        effort[2, 0] = np.inf
        active = JointTrajectory(
            t=np.array([0.0, 0.5, 1.0]), joint_names=names, positions=np.zeros((3, 2)), effort=effort
        )
        controller = jtc_classes()[index](active, JointTrajectoryConfig(continuity_tol_rad=1.0))
        controller.tick(state, PERIOD_S)
        with np.errstate(invalid="raise"):
            raised = attempt(lambda: controller.submit(at_rest, at_s=0.5, name="n"))
        pending = controller.pending
        ticks = [attempt(lambda: controller.tick(state, 0.3)[0].position) for _ in range(3)]
        return raised, pending, ticks, controller.active_name, controller.active_input

    assert_same(
        ("errstate(invalid='raise'), a submit numpy stops: the submit, then two drain_events()", refused),
        ("errstate(invalid='raise'), a submit numpy stops: it, pending, three ticks, the active", accepted),
    )


def test_a_branching_input_numpy_made_raise_changes_nothing():
    """The same for `load`, `splice` and `arm_branch`: the Python law raises out of its continuity check and
    nothing has changed; the twin has loaded the trajectory (its own `trajectory` attribute still shows the
    old one), set the pending splice or armed the branch, and raises afterwards."""
    names = kit.joint_names(2)
    state = two_joint_state()
    still = np.zeros((3, 2))
    effort = np.zeros((3, 2))
    effort[1:, 0] = np.inf
    # At rest everywhere, with an infinite feed-forward from 0.5 s on: sampled AT a sample time, 0 * inf.
    owner = JointTrajectory(
        t=np.array([0.0, 0.5, 1.0]), joint_names=names, positions=still, velocities=still, effort=effort
    )
    joins = owner[:2].replace(effort=None)
    first = small_trajectory(21, samples=40)

    def no(measured: JointState, signals: Any) -> bool:
        return False

    def load(index: int):
        controller = branching_classes()[index](first)
        controller.tick(state, PERIOD_S)
        with np.errstate(invalid="raise"):
            branches = (Branch("b", 0.0, no, joins),)
            raised = attempt(lambda: controller.load(owner, name="inf", branches=branches))
        shown = (controller.active, controller.active_input, controller.trajectory is owner)
        command = attempt(lambda: controller.tick(state, PERIOD_S)[0].position)
        return raised, shown, command, [(event.kind, event.name) for event in controller.drain_events()]

    def splice_and_arm(index: int):
        controller = branching_classes()[index](owner)
        controller.tick(state, PERIOD_S)
        with np.errstate(invalid="raise"):
            spliced = attempt(lambda: controller.splice(joins, at_s=0.5, name="sp"))
            armed = attempt(lambda: controller.arm_branch(Branch("b", 0.5, no, joins)))
        report = controller.diagnostics()
        return spliced, armed, report["pending_splice"], report["pending_branches"]

    assert_same(
        ("errstate(invalid='raise'): load, (active, active_input, trajectory is it), a tick, events", load),
        ("errstate(invalid='raise'): splice, arm_branch, pending_splice, pending_branches", splice_and_arm),
    )


def test_the_ticks_after_a_plan_that_raised_as_its_segment_started_keep_that_segments_start_time():
    """`load(trajectory, triggers=...)` reads a trigger's `at_s` only when it makes the segment, after it has
    loaded the trajectory: with something in `triggers=` that is not a trigger it raises there, and the
    segment that was running goes on, now sampling the NEW trajectory at its own `start_time + clock`
    (`_Segment.start_time`). The twin samples at the new trajectory's start time + clock, so the two command
    different positions from the next tick on whenever the two trajectories' time axes begin differently. The
    same after a splice whose plan raises in the tick that switches to it. CONTRACT amendment 11 item 5
    says such a member is "raised where ... `_Segment` reads it"; it is, and the state after it is not."""
    first = small_trajectory(31, samples=40)  # its t begins at 0
    later = later_trajectory(32, start=0.5)  # its t begins at 0.5 s
    state = two_joint_state()

    def load(index: int):
        controller = branching_classes()[index](first, **LOOSE)
        controller.tick(state, PERIOD_S)
        controller.tick(state, PERIOD_S)
        raised = attempt(lambda: controller.load(later, triggers=({"at_s": 0.01, "name": "a dict"},)))
        command = controller.tick(state, PERIOD_S)[0].position
        return raised, controller.clock_s, command, controller.predicted_accel(PERIOD_S)

    def splice(index: int):
        controller = branching_classes()[index](first, **LOOSE)
        controller.tick(state, PERIOD_S)
        controller.splice(later, at_s=2 * PERIOD_S, name="sp", triggers=(None,))
        ticks = [attempt(lambda: controller.tick(state, PERIOD_S)[0].position) for _ in range(4)]
        return ticks, controller.clock_s, controller.active

    assert_same(
        ("load(triggers=(a dict,)) raises; then clock_s, the next command, predicted_accel(0.01)", load),
        ("splice(triggers=(None,)); four ticks (the third raises), clock_s, active", splice),
    )


def test_a_switch_to_other_joints_after_a_plan_that_raised_as_its_segment_started_reads_the_state_again():
    """After such a load the trajectory loaded has one joint while the segment that runs on still holds a
    splice planned on three. The tick that takes it switches back to three joints, and the Python law reads
    the state for those: a state of one joint is a KeyError. The twin read the state before the tick, for one
    joint, and commands three joints it never read. With a path tolerance set the C++ guard then reads three
    measured positions from an array of one (built with -fsanitize=address: heap-buffer-overflow in
    path_guard; not run here, this scenario sets no tolerance)."""

    def scenario(index: int):
        controller = branching_classes()[index](small_trajectory(41, samples=40, joints=3), **LOOSE)
        controller.tick(JointState(name=kit.joint_names(3), position=np.zeros(3)), PERIOD_S)
        controller.splice(small_trajectory(42, samples=40, joints=3), at_s=3 * PERIOD_S, name="sp")
        on_one_joint = small_trajectory(43, samples=40, joints=1)
        raised = attempt(lambda: controller.load(on_one_joint, triggers=(None,)))
        one = JointState(name=kit.joint_names(1), position=np.zeros(1))
        ticks = []
        for _ in range(5):
            command = attempt(lambda: controller.tick(one, PERIOD_S)[0])
            ticks.append(command if isinstance(command, str) else command.name)
        return raised, ticks, controller.active

    assert_same(("load(one joint, triggers=(None,)) raises; five ticks on a state of one joint", scenario))


def test_what_is_not_a_trigger_is_read_where_the_python_law_reads_it():
    """`triggers=` takes whatever has the attributes the law reads (it never checks the type). The Python law
    reads `at_s` when the segment starts and `name` and `payload` only as the trigger fires, and passes `at_s`
    on as it is. The twin reads `name` when the plan is staged (a trigger without one raises at the load, not
    two ticks later) and turns `at_s` into a float (the event's `clock_s` is 0.0, not 0)."""
    first, second = small_trajectory(51, samples=40), small_trajectory(52, samples=40)
    state = two_joint_state()

    def nameless(index: int):
        controller = branching_classes()[index](first)
        trigger = types.SimpleNamespace(at_s=0.02, payload={})
        loaded = attempt(lambda: controller.load(second, triggers=(trigger,)))
        ticks = [attempt(lambda: controller.tick(state, PERIOD_S)[0].position) for _ in range(4)]
        return loaded, ticks, [event.kind for event in controller.drain_events()]

    def whole_number(index: int):
        controller = branching_classes()[index](first)
        controller.load(second, triggers=(types.SimpleNamespace(at_s=0, name="zero", payload={}),))
        controller.tick(state, PERIOD_S)
        return [event.clock_s for event in controller.drain_events() if event.kind == "trigger"]

    assert_same(
        ("load(triggers=(something with at_s and payload, no name,)), four ticks, the event kinds", nameless),
        ("a trigger whose at_s is the int 0: the trigger event's clock_s", whole_number),
    )


def test_more_public_attributes_written_after_the_build():
    """CONTRACT amendment 11 item 6 made `config`, the continuity tolerances, `time_s` and the branching
    controller's `active_input` act as on the Python laws when written. These are plain attributes of the
    Python laws too, and still act differently: the JTC's `active_input`, `active_name` and `status` (the twin
    keeps its own count, name and status in C++ and overwrites or ignores what was written), a continuity
    tolerance set to None (`start_mismatch` reads None as "not checked") or to one value per joint, the
    branching controller's `status`, and `time_s` written as an int (the twin shows a float)."""
    trajectory = small_trajectory(61, samples=40)
    short = small_trajectory(62, samples=3)
    state = two_joint_state()

    def active_input(index: int):
        controller = jtc_classes()[index](trajectory)
        controller.active_input = 7
        controller.tick(state, PERIOD_S)
        controller.submit(small_trajectory(63), at_s=PERIOD_S, name="n")
        controller.tick(state, PERIOD_S)
        return controller.active_input, controller.diagnostics()["active_trajectory"]

    def active_name(index: int):
        controller = jtc_classes()[index](short)
        controller.active_name = "mine"
        for _ in range(12):
            controller.tick(state, 0.05)
        return [(event.kind, event.name) for event in controller.drain_events()]

    def jtc_status(index: int):
        controller = jtc_classes()[index](short)
        for _ in range(12):
            controller.tick(state, 0.05)
        controller.status = "running"  # the layer above arms it again
        controller.tick(state, 0.05)
        return controller.status, [event.kind for event in controller.drain_events()]

    def no_tolerance(index: int):
        controller = branching_classes()[index](trajectory)
        controller.continuity_tol_rad = controller.continuity_tol_rad_s = None
        controller.tick(state, PERIOD_S)
        controller.splice(small_trajectory(64), at_s=0.05, name="far")
        return controller.diagnostics()["pending_splice"]

    def per_joint_tolerance(index: int):
        controller = branching_classes()[index](trajectory)
        controller.continuity_tol_rad = controller.continuity_tol_rad_s = np.array([1e9, 1e9])
        controller.tick(state, PERIOD_S)
        controller.splice(small_trajectory(64), at_s=0.05, name="far")
        return controller.diagnostics()["pending_splice"]

    def branching_status(index: int):
        controller = branching_classes()[index](trajectory, **LOOSE)
        controller.tick(state, PERIOD_S)
        controller.status = "aborted"  # the layer above stops it
        controller.splice(small_trajectory(64), at_s=0.05, name="far")
        return controller.diagnostics()["pending_splice"]

    def whole_time(index: int):
        controller = branching_classes()[index](trajectory)
        controller.tick(state, PERIOD_S)
        controller.time_s = 0
        controller.load(short, name="again")
        return controller.time_s, [event.time_s for event in controller.drain_events()]

    assert_same(
        ("JTC active_input = 7, then a switch: active_input, diagnostics' active_trajectory", active_input),
        ("JTC active_name = 'mine', then the trajectory ends: the events", active_name),
        ("JTC status = 'running' after done, one tick: status, the events", jtc_status),
        ("branching continuity_tol_rad(_s) = None, then a splice off the path: pending_splice", no_tolerance),
        ("branching continuity_tol_rad(_s) = one value per joint, then a splice", per_joint_tolerance),
        ("branching status = 'aborted', then a splice", branching_status),
        ("branching time_s = 0 (an int), then a load: time_s, the events' time_s", whole_time),
    )


def test_a_controller_deep_copied_or_pickled():
    """A Python law is an ordinary object: `copy.deepcopy` forks it (a what-if roll-out from the present
    state) and `pickle` sends it to another process. A twin is neither: its state lives behind a C handle."""
    trajectory = small_trajectory(71, samples=40)
    state = two_joint_state()

    def run(classes, clone):
        def scenario(index: int):
            controller = classes()[index](trajectory)
            controller.tick(state, PERIOD_S)
            controller.tick(state, PERIOD_S)
            other = clone(controller)
            other.tick(state, 0.5)
            return controller.clock_s, other.clock_s

        return scenario

    def through_pickle(controller: Any) -> Any:
        return pickle.loads(pickle.dumps(controller))

    assert_same(
        ("JTC: copy.deepcopy, a tick of the copy: both clocks", run(jtc_classes, copy.deepcopy)),
        ("branching: copy.deepcopy, a tick of the copy: both clocks", run(branching_classes, copy.deepcopy)),
        ("JTC: pickle and back, a tick of the copy: both clocks", run(jtc_classes, through_pickle)),
        ("branching: pickle and back, a tick of the copy: clocks", run(branching_classes, through_pickle)),
    )


def test_a_measured_state_look_alike_whose_one_position_is_off_the_path():
    """A tick takes anything with `.name` and `.position` as its state. With ONE position for two joints numpy
    broadcasts the path-tolerance check, and on the path both laws command alike. Off the path the Python law
    marks itself aborted and then cannot build its hold from a position that is not 1-D: every tick raises
    ValueError, there is no hold and no event. The twin broadcasts the position into a hold and commands
    it."""
    trajectory = small_trajectory(81, samples=40)

    @dataclass(frozen=True)
    class Measured:
        name: tuple[str, ...]
        position: Any

    def scenario(index: int):
        controller = jtc_classes()[index](trajectory, JointTrajectoryConfig(path_tolerance_rad=0.01))
        state = Measured(kit.joint_names(2), np.float64(9.0))
        ticks = [attempt(lambda: controller.tick(state, PERIOD_S)[0].position) for _ in range(2)]
        return ticks, controller.status, [event.kind for event in controller.drain_events()]

    assert_same(("two ticks on a state with one position, 9 rad off: the ticks, status, events", scenario))
