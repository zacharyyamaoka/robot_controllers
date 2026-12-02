"""Numeric-edge fuzz of the C++ joint trajectory controllers against the Python ones (breaker round 1).

An independent breaker's file: it did not write the port, and it only adds scenarios. Every comparison is
tests/parity_kit.py's own: `Recorder` records a scenario on the Python law, `assert_parity` replays the very
same calls on the C++ twin and compares the line after EVERY call (floats by `float.hex()`).

The lens is numeric edges: NaN, inf, -0.0, subnormals, 1e300 and 1e-300 magnitudes, sample times 1 ULP
apart, single-sample trajectories, dt of 0 / 5e-324 / 1e300 / exactly a sample time, clocks landing exactly
on a knot, on the end, on the end tolerance and on a fade's end, `at_s` exactly now / on a tick / 1 ULP in
the past / exactly the crossing tolerance ahead, tolerances of 0, -0.0 and the largest double, 64 joints,
blend durations from 5e-324 s to 1.8e308 s (longer than any trajectory), a fade let go at a weight of
exactly 0.5, and for the branching controller event times of 0.0 and -0.0 at one instant, one-sample
splices and branches, and continuity tolerances of 0, inf and NaN.

Seeds start at 100000 (round 1), so later rounds do not repeat them. The walk tests compare about 202,000
calls (1300 + 1200 seeds) under PARITY_FUZZ=full, 200 seeds by default; to run more, with every difference
printed:

    python tests/test_cpp_parity_fuzz_numeric.py [first_seed [seeds [jtc|branching|both]]]

RESULT OF ROUND 1. On every input the walks draw, the two implementations agree bit for bit (the walk
tests pass). The differences found are all at the edges below; each is pinned by its own test at the
bottom, which FAILS while the difference stands. The walks stay clear of exactly these inputs so they
keep looking for others:

1. `predicted_state` inside a fade with `blend_s` under about 1.5e-162 s: Python raises ZeroDivisionError
   (`curvature / fade.duration_s**2`, the square underflows to 0), the C++ answers with NaN accelerations.
2. `predicted_state` inside a fade with `blend_s` over about 1.34e154 s: Python raises OverflowError (the
   float `**`), the C++ answers with numbers.
3. A NaN time in `predicted_state` (the JTC's and the branching controller's): Python raises IndexError out
   of the sampler's bisect, the C++ clamps and answers. Reached by `predicted_state(nan)`, and with no NaN
   given by `predicted_state(inf)` once the clock has overflowed to inf (`inf - inf`).
4. A trajectory of zero joints: Python runs it, both C++ twins refuse it.
5. A switch that drops more than 16384 pending triggers and branches: the C++ twin's `drain_events()`
   returns nothing from that event on.
6. Branches nested about 500 to 990 deep: the adapter raises RecursionError, the Python law loads them.
7. Arithmetic that overflows: numpy warns in the Python law, the C++ law is silent (so `python -W error`
   or `numpy.seterr(all="raise")` makes the Python tick raise where the C++ tick returns).

ROUND 2 (after CONTRACT amendment 11 made the seven above the Python's behaviour; seeds from 200000) is the
second half of this file, from `RESULT OF ROUND 2` on: walks that also compare what numpy warned on every
call, and the differences that round found, each pinned by a test that fails while it stands.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import math
import os
import struct
import sys
import threading
import warnings
import zlib
from collections.abc import Callable

import numpy as np
import parity_kit as kit
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers.branching_jtc import Branch, BranchingJointTrajectoryController, Trigger
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

# WHY one switch for how many seeds (2026-12-02): the full walks take minutes, and a file run on every change
# has to stay quick. The default ("small") runs a few seeds of every walk; PARITY_FUZZ=full runs the counts
# the breaker rounds committed. Every test aimed at an edge and every pinned difference runs in both.
FUZZ_SIZE = os.environ.get("PARITY_FUZZ", "small")
if FUZZ_SIZE not in ("small", "full"):
    raise ValueError(f'PARITY_FUZZ is "small" (the default) or "full", not {FUZZ_SIZE!r}')
FULL = FUZZ_SIZE == "full"

FIRST_SEED = 100000  # round 1
NAN, INF = math.nan, math.inf
MAX = sys.float_info.max
MIN_NORMAL = sys.float_info.min
TINY = 5e-324  # the smallest subnormal
ULP1 = math.ulp(1.0)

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

FINITE_EDGES = (
    0.0,
    -0.0,
    TINY,
    -TINY,
    MIN_NORMAL,
    -MIN_NORMAL,
    1e-300,
    -1e-300,
    1e-162,
    1e-9,
    1.0,
    -1.0,
    1.0 + ULP1,
    1.0 - ULP1 / 2,
    0.1,
    1.0 / 3.0,
    -2.0 / 3.0,
    1e16,
    1e154,
    -1e154,
    1e300,
    -1e300,
    MAX,
    -MAX,
)
NONFINITE = (NAN, INF, -INF)
# blend_s the walks use: inside (1.5e-162, 1.34e154), where the Python law's `duration_s**2` neither
# underflows to 0 nor overflows (the two pinned differences at the bottom are outside it).
BLENDS = (2e-162, 1e-100, 1e-12, 5e-10, 1e-9, 2e-9, 0.01, 0.03125, 0.05, 0.5, 1.0, 1e3, 1e100, 1e154)
# blend_s outside it, for walks that never call predicted_state: every tick and submit still has to agree.
UNSAFE_BLENDS = (TINY, MIN_NORMAL, 1e-300, 1e-170, 1.4e154, 1e300, MAX)
TOLERANCES = (0.0, -0.0, TINY, 1e-300, 1e-12, 2e-3, 0.5, 1e300, MAX)
EDGE_DTS = (0.0, -0.0, TINY, 1e-300, 1e-9, math.nextafter(1e-9, 0.0), math.nextafter(1e-9, 1.0), 2e-9)


def cpp_jtc() -> type:
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp

    return JointTrajectoryControllerCpp


def cpp_branching() -> type:
    from robot_controllers.controllers.branching_jtc_cpp import BranchingJointTrajectoryControllerCpp

    return BranchingJointTrajectoryControllerCpp


# --- inputs made of edges ------------------------------------------------------------------------------


def aim(clock: float, target: float) -> float | None:
    """A dt >= 0 with `clock + dt == target` exactly when one is within an ULP of `target - clock`."""
    dt = target - clock
    if not (dt >= 0.0 and math.isfinite(dt)):
        return None
    for candidate in (dt, math.nextafter(dt, INF), math.nextafter(dt, 0.0)):
        if candidate >= 0.0 and clock + candidate == target:
            return candidate
    return dt


def around(value: float) -> tuple[float, float, float]:
    """`value`, and the doubles one ULP either side of it."""
    return (value, math.nextafter(value, INF), math.nextafter(value, -INF))


def finite(values) -> list[float]:
    return [float(value) for value in values if math.isfinite(value)]


def edge_times(rng: np.random.Generator, samples: int) -> np.ndarray:
    """Strictly increasing finite sample times with numeric edges in them."""
    style = str(
        rng.choice(["grid", "grid", "ulp", "subnormal", "huge", "mixed", "mixed", "negative", "late"])
    )
    if samples == 1:
        return np.array([float(rng.choice([0.0, -0.0, 0.25, -0.25, TINY, 1e300, -1e300, MAX]))])
    if style == "grid":
        return np.round(0.01 * np.arange(samples), 12)
    if style == "ulp":
        times = [float(rng.choice([0.0, 1.0, 0.1, -1.0, 1e-9, 0.02]))]
        for _ in range(samples - 1):
            times.append(math.nextafter(times[-1], INF))
        return np.array(times)
    if style == "subnormal":
        offset = int(rng.integers(0, 3))
        return np.array([(index - offset) * TINY for index in range(samples)])
    if style == "huge":
        pool = [-MAX, -1e300, -1.0, 0.0, 1e-300, 1.0, 1e300, MAX]
        picks = sorted(rng.choice(len(pool), size=min(samples, len(pool)), replace=False))
        return np.array([pool[int(pick)] for pick in picks])
    start = {"mixed": 0.0, "negative": -0.03, "late": 0.02}[style]
    below, above = math.nextafter(1e-9, 0.0), math.nextafter(1e-9, 1.0)
    gaps = (TINY, 1e-300, 1e-12, 1e-9, below, above, 2e-9, 0.01, 0.01, 0.02, 1.0)
    times = [start]
    for _ in range(samples - 1):
        following = times[-1] + float(rng.choice(gaps))
        times.append(following if following > times[-1] else math.nextafter(times[-1], INF))
    return np.array(times)


def edge_values(
    rng: np.random.Generator, shape: tuple[int, int], density: float, nonfinite: float
) -> np.ndarray:
    """Random numbers with a share `density` of finite edges and `nonfinite` of NaN / inf written in."""
    values = rng.normal(0.0, 1.0, size=shape)
    if density > 0.0:
        mask = rng.random(shape) < density
        values[mask] = rng.choice(FINITE_EDGES, size=int(mask.sum()))
    if nonfinite > 0.0:
        mask = rng.random(shape) < nonfinite
        values[mask] = rng.choice(NONFINITE, size=int(mask.sum()))
    return values


def edge_trajectory(
    rng: np.random.Generator,
    names: tuple[str, ...],
    *,
    samples: int | None = None,
    start: tuple[np.ndarray, np.ndarray] | None = None,
    wild: float = 0.5,
) -> JointTrajectory:
    """A trajectory of edges. `start`: its first sample is exactly that (position, velocity), on t[0] = 0."""
    samples = int(rng.choice([1, 2, 2, 3, 5])) if samples is None else samples
    density = float(rng.choice([0.0, 0.05, 0.3, 1.0])) if rng.random() < wild else 0.0
    nonfinite = float(rng.choice([0.0, 0.0, 0.0, 0.05, 0.3])) if rng.random() < wild else 0.0
    shape = (samples, len(names))
    times = edge_times(rng, samples)
    has_velocities = bool(rng.random() < 0.7) or start is not None
    positions = edge_values(rng, shape, density, nonfinite)
    velocities = edge_values(rng, shape, density, nonfinite) if has_velocities else None
    if start is not None:
        with np.errstate(all="ignore"):
            shifted = times - times[0]  # its t = 0 is its first sample
            usable = bool(np.all(np.isfinite(shifted)) and np.all(np.diff(shifted) > 0.0))
        times = shifted if usable else np.round(0.01 * np.arange(samples), 12)
        positions[0] = start[0]
        velocities[0] = start[1]
    return JointTrajectory(
        t=times,
        joint_names=names,
        positions=positions,
        velocities=velocities,
        accelerations=edge_values(rng, shape, density, nonfinite) if rng.random() < 0.4 else None,
        effort=edge_values(rng, shape, density, nonfinite) if rng.random() < 0.6 else None,
    )


def per_joint_setting(rng: np.random.Generator, count: int, chance: float, pool: tuple[float, ...]):
    """Off, one value for every joint, or one per joint, drawn from `pool`."""
    if rng.random() >= chance:
        return None
    if rng.random() < 0.6:
        return float(rng.choice(pool))
    return tuple(float(value) for value in rng.choice(pool, size=count))


def tolerance_of(setting, joint: int) -> float:
    if setting is None:
        return 0.0
    return float(setting[joint]) if isinstance(setting, tuple) else float(setting)


def knock(rng: np.random.Generator, values: np.ndarray, tolerance) -> np.ndarray:
    """`values` as they are, or with one entry an ULP off, exactly its tolerance off, or an edge."""
    values = np.array(values, dtype=np.float64)
    joint = int(rng.integers(values.shape[0]))
    roll = rng.random()
    if roll < 0.5:
        return values
    if roll < 0.65:
        values[joint] = math.nextafter(values[joint], float(rng.choice([-INF, INF])))
    elif roll < 0.85:
        with np.errstate(all="ignore"):
            values[joint] = values[joint] + float(rng.choice([-1.0, 1.0])) * tolerance_of(tolerance, joint)
    elif roll < 0.95:
        values[joint] = float(rng.choice((*FINITE_EDGES, *NONFINITE)))
    else:
        values[:] = NAN
    return values


# --- the joint trajectory controller ---------------------------------------------------------------------


class JtcWalk:
    """One seeded scenario on `JointTrajectoryController`, every input drawn from the edges above."""

    def __init__(self, seed: int, *, joints: int | None = None, steps: int = 60) -> None:
        self.rng = np.random.default_rng([zlib.crc32(b"numeric-jtc"), seed])
        self.recorder = kit.Recorder(f"numeric-jtc-{seed}", JointTrajectoryController, JTC_SURFACE)
        self.steps = steps
        count = int(self.rng.choice([1, 2, 3])) if joints is None else joints
        self.names = kit.joint_names(count)
        self.wild = float(self.rng.choice([0.0, 0.3, 0.8]))
        self.fresh = True
        self.submits = 0
        self.predicts = True
        self.unbounded = False

    @property
    def controller(self) -> JointTrajectoryController:
        return self.recorder.controller

    def call(self, method: str, *args, **kwargs) -> kit.Outcome:
        # Whatever the Python law does, an exception included, is the behaviour to match.
        return self.recorder.call(method, *args, may_raise=(Exception,), **kwargs)

    def run(self) -> kit.Script:
        rng = self.rng
        count = len(self.names)
        self.config = JointTrajectoryConfig(
            path_tolerance_rad=per_joint_setting(rng, count, 0.45, TOLERANCES),
            max_effort_nm=per_joint_setting(rng, count, 0.5, (0.0, TINY, 2.5, 1e300, MAX)),
            continuity_tol_rad=per_joint_setting(rng, count, 0.4, TOLERANCES),
            continuity_tol_rad_s=per_joint_setting(rng, count, 0.4, TOLERANCES),
            start_tolerance_rad=per_joint_setting(rng, count, 0.3, TOLERANCES),
            blend_s=float(rng.choice(BLENDS)) if rng.random() < 0.6 else 0.0,
        )
        roll = rng.random()
        if roll < 0.12:
            # A blend whose square underflows or overflows: predicted_state inside its fade is one of the
            # pinned differences, so this walk never predicts (ticks, submits and the rest still compare).
            self.config = dataclasses.replace(self.config, blend_s=float(rng.choice(UNSAFE_BLENDS)))
            self.predicts = False
        elif roll < 0.17:
            # A clock allowed to overflow to inf (dts of 1e308): `inf - inf` in predicted_state is another
            # pinned difference, so this walk never predicts either.
            self.unbounded = True
            self.predicts = False
        first = edge_trajectory(rng, self.names, wild=self.wild)
        if not self.recorder.init(first, self.config, may_raise=(Exception,)).ok:
            return self.recorder.script()
        ops = {
            "tick": 10.0,
            "submit_timed": 2.0,
            "submit_joining": 1.6,
            "submit_now": 0.7,
            "cancel": 0.3,
            "replace": 0.4,
            "predict": 2.0,
            "storm": 0.25,
            "drain": 0.5,
        }
        names = list(ops)
        weights = np.array([ops[name] for name in names])
        weights /= weights.sum()
        for _ in range(self.steps):
            if self.controller.status == "aborted" and rng.random() < 0.5:
                getattr(self, str(rng.choice(["op_replace", "op_submit_now"])))()
                continue
            getattr(self, f"op_{names[int(rng.choice(len(names), p=weights))]}")()
        self.recorder.drain()
        return self.recorder.script()

    # --- times worth aiming at ---

    def marks(self) -> list[float]:
        """Times on the active clock where something changes: knots, the end and its tolerance, the pending
        switch, the end of a fade."""
        controller = self.controller
        times = [float(value) for value in controller.trajectory.t]
        end = times[-1]
        marks = [*times, end - 1e-9, end + 1e-9, math.nextafter(end - 1e-9, -INF)]
        blend = self.config.blend_s
        if blend > 0.0:
            marks += [blend, blend / 2.0, math.nextafter(blend, 0.0)]
        pending = controller.pending
        if pending is not None and pending[1] is not None:
            at_s = pending[1]
            marks += [at_s, at_s - 1e-9, math.nextafter(at_s - 1e-9, -INF), at_s + blend, at_s + blend / 2.0]
        return finite(marks)

    def draw_dt(self) -> float:
        rng = self.rng
        clock = self.controller.clock_s
        roll = rng.random()
        if roll < 0.4:
            ahead = [mark for mark in self.marks() if mark >= clock]
            if ahead:
                dt = aim(clock, float(rng.choice(ahead)))
                if dt is not None:
                    return float(rng.choice(around(dt))) if rng.random() < 0.3 and dt > 0.0 else dt
        if roll < 0.55:
            return float(rng.choice(EDGE_DTS))
        if roll < 0.6:
            # A dt that is itself one of the active trajectory's sample times.
            knots = [float(time) for time in self.controller.trajectory.t if time >= 0.0]
            return float(rng.choice(knots)) if knots else 0.0
        if roll < (0.66 if self.unbounded else 0.606):
            # Rare: every later dt vanishes beside the clock (an unbounded walk goes on to a clock of inf).
            return float(rng.choice([1e154, 1e300, MAX]))
        if roll < 0.8:
            return 0.01
        return float(rng.uniform(0.001, 0.02))

    def draw_at(self) -> float:
        rng = self.rng
        clock = self.controller.clock_s
        roll = rng.random()
        if roll < 0.08:
            return float(rng.choice([math.nextafter(clock, -INF), clock - 1e-9, -1.0, -MAX]))  # in the past
        if roll < 0.35:
            return float(
                rng.choice(
                    [
                        clock,
                        clock,
                        math.nextafter(clock, INF),
                        clock + 1e-9,
                        math.nextafter(clock + 1e-9, INF),
                        math.nextafter(clock + 1e-9, -INF),
                        clock + TINY,
                        -0.0 if clock == 0.0 else clock,
                    ]
                )
            )
        if roll < 0.7:
            ahead = [mark for mark in self.marks() if mark >= clock]
            if ahead:
                return float(rng.choice(around(float(rng.choice(ahead)))))
        if roll < 0.72:
            return float(rng.choice([1e300, MAX, 1e154]))
        return clock + float(rng.choice([0.01, 0.02, 0.005, float(rng.uniform(0.0, 0.05))]))

    def state(self, positions: np.ndarray) -> JointState:
        if self.rng.random() < 0.5:
            return JointState(name=self.names, position=positions)
        order = [int(index) for index in self.rng.permutation(len(self.names))]
        return JointState(
            name=(*(self.names[index] for index in order), "gripper"),
            position=np.array([*(positions[index] for index in order), 0.25]),
        )

    def name(self) -> str:
        self.submits += 1
        return f"s{self.submits}"

    # --- the calls ---

    def tick(self, dt: float) -> None:
        rng = self.rng
        count = len(self.names)
        if self.config.path_tolerance_rad is None or not self.predicts:
            positions = np.zeros(count) if rng.random() < 0.8 else np.full(count, NAN)
        else:
            # Where the controller will command: measured exactly there, an ULP off, on the tolerance, or NaN.
            clock = self.controller.clock_s
            ahead = clock if self.fresh else clock + dt
            predicted = self.call("predicted_state", ahead)
            told = predicted.value.position if predicted.ok else np.zeros(count)
            positions = knock(rng, told, self.config.path_tolerance_rad)
        if self.call("tick", self.state(positions), dt).ok:
            self.fresh = False

    def op_tick(self) -> None:
        dt = self.draw_dt()
        # A clock of inf only in a walk that never predicts: `inf - inf` is a NaN time in predicted_state, one
        # of the pinned differences.
        self.tick(dt if self.unbounded or math.isfinite(self.controller.clock_s + dt) else 0.01)

    def submit(self, trajectory: JointTrajectory, **options) -> None:
        rng = self.rng
        if rng.random() < 0.8:
            options["name"] = self.name()
        if self.config.start_tolerance_rad is not None and rng.random() < 0.6:
            first = knock(rng, trajectory.positions[0], self.config.start_tolerance_rad)
            options["measured"] = self.state(first)
        self.call("submit", trajectory, **options)

    def op_submit_timed(self) -> None:
        self.submit(edge_trajectory(self.rng, self.names, wild=self.wild), at_s=self.draw_at())

    def op_submit_joining(self) -> None:
        """A submit planned from the prediction at its switch time: exactly on it, an ULP off, on the
        continuity tolerance."""
        rng = self.rng
        at_s = self.draw_at()
        if not self.predicts:
            self.submit(edge_trajectory(rng, self.names, wild=self.wild), at_s=at_s)
            return
        predicted = self.call("predicted_state", at_s)
        if not predicted.ok:
            return
        position = knock(rng, predicted.value.position, self.config.continuity_tol_rad)
        velocity = knock(rng, predicted.value.velocity, self.config.continuity_tol_rad_s)
        trajectory = edge_trajectory(
            rng, self.names, samples=int(rng.choice([1, 2, 3, 5])), start=(position, velocity), wild=self.wild
        )
        self.submit(trajectory, at_s=at_s)

    def op_submit_now(self) -> None:
        trajectory = edge_trajectory(self.rng, self.names, wild=self.wild)
        if self.rng.random() < 0.5:
            self.submit(trajectory)
        else:
            self.submit(trajectory, at_s=None)

    def op_cancel(self) -> None:
        self.call("cancel_pending")

    def op_replace(self) -> None:
        if self.call("replace_input", edge_trajectory(self.rng, self.names, wild=self.wild)).ok:
            self.fresh = True

    def op_predict(self) -> None:
        rng = self.rng
        if not self.predicts:
            self.op_tick()
            return
        clock = self.controller.clock_s
        times = [
            clock,
            math.nextafter(clock, INF),
            math.nextafter(clock, -INF),
            clock + 1e-9,
            0.0,
            -0.0,
            TINY,
            -TINY,
            -1e-9,
            -1.0,
            1e300,
            -1e300,
            MAX,
            -MAX,
            INF,
            -INF,
        ]
        for mark in self.marks():
            times += around(mark)
        self.call("predicted_state", float(rng.choice(times)))

    def op_storm(self) -> None:
        """Blended switches a fraction of the blend apart, then one exactly half a blend after the last: with
        `MAX_FADES` running that one lets a fade go at a weight of exactly 0.5."""
        rng = self.rng
        blend = self.config.blend_s
        step = blend / 8.0 if 0.0 < blend < 1e100 else 0.01
        for _ in range(int(rng.integers(3, 7))):
            trajectory = edge_trajectory(rng, self.names, wild=self.wild)
            if rng.random() < 0.5:
                self.submit(trajectory)
            else:
                self.submit(trajectory, at_s=self.controller.clock_s)
            self.tick(step)
        self.submit(edge_trajectory(rng, self.names, wild=self.wild))
        clock = self.controller.clock_s
        part = float(rng.choice([0.5, 0.5, 0.75, 0.25, math.nextafter(0.5, 0.0), math.nextafter(0.5, 1.0)]))
        pause = aim(clock, blend * part)
        self.tick(pause if pause is not None and rng.random() < 0.8 else step)
        if self.predicts:
            ahead = float(rng.choice([0.0, step, blend / 2.0, blend]))
            self.call("predicted_state", self.controller.clock_s + ahead)

    def op_drain(self) -> None:
        self.recorder.drain()


def record_jtc(seed: int) -> kit.Script:
    wide = seed % 40 == 0  # one walk in 40 on the C++ law's 64 joints
    return JtcWalk(seed, joints=64 if wide else None, steps=18 if wide else 60).run()


# --- the branching joint trajectory controller ----------------------------------------------------------

CONTINUITY = (
    (2e-3, 2e-2),  # the constructor's defaults
    (0.0, 0.0),  # only a start that is the very same doubles joins
    (TINY, TINY),
    (-0.0, -0.0),
    (INF, INF),  # every start without a NaN joins
    (INF, INF),
    (MAX, MAX),
    (INF, 0.0),
    (0.0, INF),
    (1e-9, 1e-9),
    (NAN, NAN),  # nothing joins: every refusal spells a NaN tolerance
    (-1.0, 1.0),
)
SIGNAL_VALUES = (0.0, -0.0, TINY, 1.0, -1.0, 1e300, -1e300, INF, -INF, NAN)


class BranchingWalk:
    """One seeded scenario on `BranchingJointTrajectoryController`: event times, switch times, tolerances and
    samples drawn from the edges above."""

    def __init__(self, seed: int, *, joints: int | None = None, steps: int = 60) -> None:
        self.rng = np.random.default_rng([zlib.crc32(b"numeric-branching"), seed])
        self.recorder = kit.Recorder(
            f"numeric-branching-{seed}", BranchingJointTrajectoryController, BRANCHING_SURFACE
        )
        self.steps = steps
        count = int(self.rng.choice([1, 2, 3])) if joints is None else joints
        self.names = kit.joint_names(count)
        self.wild = float(self.rng.choice([0.0, 0.0, 0.3, 0.8]))
        self.labels = 0

    @property
    def controller(self) -> BranchingJointTrajectoryController:
        return self.recorder.controller

    def call(self, method: str, *args, **kwargs) -> kit.Outcome:
        return self.recorder.call(method, *args, may_raise=(Exception,), **kwargs)

    def label(self, prefix: str) -> str:
        self.labels += 1
        return f"{prefix}{self.labels}"

    def run(self) -> kit.Script:
        rng = self.rng
        count = len(self.names)
        self.config = JointTrajectoryConfig(
            path_tolerance_rad=per_joint_setting(rng, count, 0.3, TOLERANCES),
            max_effort_nm=per_joint_setting(rng, count, 0.4, (0.0, TINY, 2.5, 1e300, MAX)),
        )
        self.tolerances = CONTINUITY[int(rng.integers(len(CONTINUITY)))]
        options = {}
        if rng.random() < 0.85:
            options = {"continuity_tol_rad": self.tolerances[0], "continuity_tol_rad_s": self.tolerances[1]}
        else:
            self.tolerances = CONTINUITY[0]
        first = None if rng.random() < 0.1 else self.trajectory()
        if not self.recorder.init(first, self.config, may_raise=(Exception,), **options).ok:
            return self.recorder.script()
        ops = {
            "tick": 10.0,
            "load": 0.9,
            "splice": 1.8,
            "arm": 1.4,
            "disarm": 0.3,
            "predict": 1.4,
            "accel": 0.8,
            "drain": 0.5,
        }
        names = list(ops)
        weights = np.array([ops[name] for name in names])
        weights /= weights.sum()
        for _ in range(self.steps):
            if self.controller.status in ("idle", "aborted") and rng.random() < 0.5:
                self.op_load()
                continue
            getattr(self, f"op_{names[int(rng.choice(len(names), p=weights))]}")()
        self.recorder.drain()
        return self.recorder.script()

    # --- inputs ---

    def trajectory(self, start=None, samples: int | None = None) -> JointTrajectory:
        return edge_trajectory(self.rng, self.names, samples=samples, start=start, wild=self.wild)

    def joining(self, owner: JointTrajectory, at_s: float) -> JointTrajectory:
        """A trajectory that starts at `owner`'s state at `at_s` on its clock: exactly, an ULP off, or on the
        continuity tolerance; sometimes of one sample (its velocity is then not at rest)."""
        rng = self.rng
        with np.errstate(all="ignore"):
            position, velocity = kit.state_at(owner, at_s)
        offsets = [tolerance if math.isfinite(tolerance) else 1.0 for tolerance in self.tolerances]
        position = knock(rng, position, offsets[0])
        velocity = knock(rng, velocity, offsets[1])
        return self.trajectory(start=(position, velocity), samples=int(rng.choice([1, 1, 2, 3, 5])))

    def event_times(self, owner: JointTrajectory, clock: float = 0.0) -> list[float]:
        """Times on `owner`'s clock (0 = its first sample) worth putting an event on, at or after `clock`."""
        first = float(owner.t[0])
        with np.errstate(all="ignore"):
            knots = [float(time) - first for time in owner.t]
        span = knots[-1]
        pool = [
            0.0,
            -0.0,
            TINY,
            1e-9,
            math.nextafter(1e-9, 0.0),
            math.nextafter(1e-9, 1.0),
            2e-9,
            0.005,
            0.01,
            0.02,
            *knots,
            span - 1e-9,
            span + 1e-9,
            span + 0.01,
            *around(clock),
            clock + 1e-9,
            math.nextafter(clock + 1e-9, INF),
            clock + 0.01,
            1e300,
            MAX,
        ]
        return [time for time in finite(pool) if time >= 0.0]

    def guard(self) -> kit.Guard:
        rng = self.rng
        roll = rng.random()
        if roll < 0.35:
            return kit.always(self.label("g"))
        if roll < 0.6:
            return kit.never(self.label("g"))
        if roll < 0.72:  # asks the measured state, which may hold a NaN or an inf
            joint = self.names[int(rng.integers(len(self.names)))]
            return kit.joint_above(self.label("g"), joint, float(rng.choice(SIGNAL_VALUES[:7])))
        return kit.signal_below(
            self.label("g"), "s", float(rng.choice(SIGNAL_VALUES[:7])), float(rng.choice(SIGNAL_VALUES))
        )

    def trigger(self, at_s: float) -> Trigger:
        payload = [{}, {"camera": "wrist"}, {"late_s": "shadowed"}, {"gain": 0.5}][int(self.rng.integers(4))]
        return Trigger(at_s=at_s, name=self.label("t"), payload=payload)

    def branch(self, owner: JointTrajectory, at_s: float, depth: int) -> Branch:
        rng = self.rng
        trajectory = self.joining(owner, at_s)
        triggers, branches = (), ()
        if depth < 2 and rng.random() < 0.4:
            triggers, branches = self.plan(trajectory, depth + 1)
        return Branch(
            name=self.label("b"),
            at_s=at_s,
            guard=self.guard(),
            trajectory=trajectory,
            triggers=triggers,
            branches=branches,
        )

    def plan(self, owner: JointTrajectory, depth: int = 0) -> tuple[tuple[Trigger, ...], tuple[Branch, ...]]:
        """Triggers and branches for `owner`, several of them at one instant now and then."""
        rng = self.rng
        times = self.event_times(owner)
        shared = float(rng.choice(times))  # an instant several events share (0.0 and -0.0 are one instant)
        pick = lambda: shared if rng.random() < 0.35 else float(rng.choice(times))  # noqa: E731
        triggers = tuple(self.trigger(pick()) for _ in range(int(rng.integers(0, 4))))
        branches = tuple(self.branch(owner, pick(), depth) for _ in range(int(rng.integers(0, 3))))
        return triggers, branches

    def marks(self) -> list[float]:
        """Times on the active segment's clock where something happens (read off the reference)."""
        controller = self.controller
        segment = controller._segment
        if segment is None:
            return []
        marks = [trigger.at_s for trigger in segment.triggers] + [branch.at_s for branch in segment.branches]
        if controller._pending_splice is not None:
            marks.append(controller._pending_splice.at_s)
        with np.errstate(all="ignore"):
            knots = [float(time) - segment.start_time for time in controller.trajectory.t]
        marks += [*knots, knots[-1] - 1e-9]
        marks += [mark - 1e-9 for mark in marks[:6]]  # a tick exactly the crossing tolerance short of it
        return finite(marks)

    def draw_dt(self) -> float:
        rng = self.rng
        clock = self.controller.clock_s
        roll = rng.random()
        if roll < 0.45:
            ahead = [mark for mark in self.marks() if mark >= clock]
            if ahead:
                dt = aim(clock, float(rng.choice(ahead)))
                if dt is not None:
                    return float(rng.choice(around(dt))) if rng.random() < 0.3 and dt > 0.0 else dt
        if roll < 0.62:
            return float(rng.choice(EDGE_DTS))
        if roll < 0.626:
            huge = float(rng.choice([1e154, 1e300, MAX]))
            fits = math.isfinite(clock + huge) and math.isfinite(self.controller.time_s + huge)
            return huge if fits else 0.01
        if roll < 0.8:
            return 0.01
        if roll < 0.9:
            return float(rng.uniform(0.02, 0.2))  # a late tick: several events at once
        return float(rng.uniform(0.001, 0.02))

    def state(self, positions: np.ndarray) -> JointState:
        if self.rng.random() < 0.5:
            return JointState(name=self.names, position=positions)
        order = [int(index) for index in self.rng.permutation(len(self.names))]
        return JointState(
            name=(*(self.names[index] for index in order), "gripper"),
            position=np.array([*(positions[index] for index in order), 0.25]),
        )

    # --- the calls ---

    def op_tick(self) -> None:
        rng = self.rng
        dt = self.draw_dt()
        count = len(self.names)
        controller = self.controller
        if self.config.path_tolerance_rad is None or controller._segment is None:
            positions = np.zeros(count) if rng.random() < 0.8 else np.full(count, NAN)
        else:
            ahead = controller.clock_s if controller._segment.fresh else controller.clock_s + dt
            predicted = self.call("predicted_state", ahead)
            told = predicted.value.position if predicted.ok else np.zeros(count)
            positions = knock(rng, told, self.config.path_tolerance_rad)
        roll = rng.random()
        if roll < 0.3:
            self.call("tick", self.state(positions), dt)
        elif roll < 0.4:
            self.call("tick", self.state(positions), dt, {})
        else:
            self.call("tick", self.state(positions), dt, {"s": float(rng.choice(SIGNAL_VALUES))})

    def op_load(self) -> None:
        trajectory = self.trajectory()
        options = {}
        if self.rng.random() < 0.7:
            triggers, branches = self.plan(trajectory)
            options = {"triggers": triggers, "branches": branches}
        if self.rng.random() < 0.5:
            options["name"] = self.label("load")
        self.call("load", trajectory, **options)

    def switch_time(self) -> float:
        rng = self.rng
        clock = self.controller.clock_s
        roll = rng.random()
        if roll < 0.08:
            return float(rng.choice([math.nextafter(clock, -INF), clock - 1e-9, -1.0, -MAX, INF, -INF]))
        if roll < 0.35:
            return float(
                rng.choice(
                    [
                        clock,
                        clock,
                        math.nextafter(clock, INF),
                        clock + 1e-9,
                        math.nextafter(clock + 1e-9, INF),
                        math.nextafter(clock + 1e-9, -INF),
                        clock + TINY,
                        -0.0 if clock == 0.0 else clock,
                    ]
                )
            )
        if roll < 0.75:
            ahead = [mark for mark in self.marks() if mark >= clock]
            if ahead:
                return float(rng.choice(around(float(rng.choice(ahead)))))
        if roll < 0.78:
            return float(rng.choice([1e300, MAX, 1e154]))
        return clock + float(rng.choice([0.01, 0.02, 0.005, float(rng.uniform(0.0, 0.05))]))

    def op_splice(self) -> None:
        rng = self.rng
        if self.controller._segment is None:
            self.call("splice", self.trajectory(), at_s=0.0, name=self.label("s"))
            return
        at_s = self.switch_time()
        predicted = self.call("predicted_state", at_s)
        if not predicted.ok:
            return
        offsets = [tolerance if math.isfinite(tolerance) else 1.0 for tolerance in self.tolerances]
        position = knock(rng, predicted.value.position, offsets[0])
        velocity = knock(rng, predicted.value.velocity, offsets[1])
        trajectory = self.trajectory(start=(position, velocity), samples=int(rng.choice([1, 1, 2, 3, 5])))
        options = {}
        if rng.random() < 0.5:
            triggers, branches = self.plan(trajectory)
            options = {"triggers": triggers, "branches": branches}
        self.call("splice", trajectory, at_s=at_s, name=self.label("s"), **options)

    def op_arm(self) -> None:
        rng = self.rng
        controller = self.controller
        if controller._segment is None:
            return
        clock = controller.clock_s
        times = self.event_times(controller.trajectory, clock)
        if rng.random() < 0.8:  # mostly a decision point still ahead (one already passed is refused)
            times = [time for time in times if time >= clock] or [clock]
        ahead = [mark for mark in self.marks() if mark >= clock]
        at_s = float(rng.choice(ahead)) if ahead and rng.random() < 0.4 else float(rng.choice(times))
        if not (math.isfinite(at_s) and at_s >= 0.0):  # Branch itself refuses those, before any controller
            at_s = 0.0
        self.call("arm_branch", self.branch(controller.trajectory, at_s, depth=1))

    def op_disarm(self) -> None:
        controller = self.controller
        segment = controller._segment
        names = [] if segment is None else [branch.name for branch in segment.branches]
        self.call("disarm", str(self.rng.choice(names)) if names and self.rng.random() < 0.8 else "nobody")

    def query_time(self) -> float:
        clock = self.controller.clock_s
        times = [*around(clock), clock + 1e-9, 0.0, -0.0, TINY, -TINY, -1e-9, -1.0]
        times += [1e300, -1e300, MAX, -MAX, INF, -INF]
        for mark in self.marks():
            times += around(mark)
        return float(self.rng.choice(times))

    def op_predict(self) -> None:
        self.call("predicted_state", self.query_time())

    def op_accel(self) -> None:
        self.call("predicted_accel", self.query_time())

    def op_drain(self) -> None:
        self.recorder.drain()


def record_branching(seed: int) -> kit.Script:
    wide = seed % 40 == 0
    return BranchingWalk(seed, joints=64 if wide else None, steps=18 if wide else 60).run()


# --- running walks -----------------------------------------------------------------------------------------


def differences(
    record: Callable[[int], kit.Script], candidate: type, seeds: range
) -> tuple[int, list[tuple[int, str]]]:
    """Replays each seed's scenario on `candidate`. Returns (calls compared, [(seed, what differed)])."""
    compared = 0
    found = []
    for seed in seeds:
        script = record(seed)
        try:
            kit.assert_parity(script, candidate, proof=False)
        except AssertionError as failure:
            found.append((seed, str(failure)))
        compared += len(script.steps)
    return compared, found


SEEDS_PER_TEST = 50
JTC_SEEDS = 1300 if FULL else 100
BRANCHING_SEEDS = 1200 if FULL else 100
COMPARED = {"jtc": [0, 0], "branching": [0, 0]}  # [calls compared, chunks run] by the two tests below


def run_chunk(which: str, record: Callable[[int], kit.Script], candidate: type, first: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # numpy's overflow and invalid warnings: the inputs are edges
        compared, found = differences(record, candidate, range(first, first + SEEDS_PER_TEST))
    COMPARED[which][0] += compared
    COMPARED[which][1] += 1
    assert not found, (
        f"{len(found)} of {SEEDS_PER_TEST} seeds from {first} differ; the first:\n"
        f"seed {found[0][0]}: {found[0][1]}"
    )


@pytest.mark.parametrize("first", range(FIRST_SEED, FIRST_SEED + JTC_SEEDS, SEEDS_PER_TEST))
def test_the_cpp_jtc_matches_python_on_numeric_edges(first):
    run_chunk("jtc", record_jtc, cpp_jtc(), first)


@pytest.mark.parametrize("first", range(FIRST_SEED, FIRST_SEED + BRANCHING_SEEDS, SEEDS_PER_TEST))
def test_the_cpp_branching_jtc_matches_python_on_numeric_edges(first):
    run_chunk("branching", record_branching, cpp_branching(), first)


def test_the_walks_compared_at_least_200000_calls():
    """How much the two tests above compared (printed; `pytest -s` shows it)."""
    chunks = JTC_SEEDS // SEEDS_PER_TEST, BRANCHING_SEEDS // SEEDS_PER_TEST
    if (COMPARED["jtc"][1], COMPARED["branching"][1]) != chunks:
        pytest.skip("only counted when every walk test ran in this process")
    if not FULL:
        pytest.skip("the 200,000-call floor is the full run's: PARITY_FUZZ=full")
    jtc, branching = COMPARED["jtc"][0], COMPARED["branching"][0]
    total = jtc + branching
    print(f"numeric walks: {jtc} jtc + {branching} branching = {total} calls compared")
    assert total >= 200_000


# --- the differences found, each pinned by a test that FAILS while it stands ------------------------------
#
# Each scenario runs on the Python class and on its C++ twin, and the two answers are spelled by the ruler's
# own `render` / `render_error` (floats in hex, any NaN equal to any NaN, an exception by type and message).

ONE = ("a",)
REST = JointState(name=ONE, position=np.zeros(1))


def line(first: float, last: float, *, velocities: bool = False) -> JointTrajectory:
    """One joint from `first` at t = 0 to `last` at t = 1."""
    return JointTrajectory(
        t=[0.0, 1.0],
        joint_names=ONE,
        positions=np.array([[first], [last]]),
        velocities=np.zeros((2, 1)) if velocities else None,
    )


def answers(scenario: Callable[[type], object], *classes: type) -> list[str]:
    spelled = []
    for cls in classes:
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spelled.append(kit.render(scenario(cls)))
        except Exception as error:
            spelled.append(kit.render_error(error))
    return spelled


def assert_same_answer(scenario: Callable[[type], object], reference: type, candidate: type) -> None:
    python, cpp = answers(scenario, reference, candidate)
    assert python == cpp, f"python is the reference\n  python: {python[:600]}\n  cpp   : {cpp[:600]}"


def predict_at_a_pending_switch(blend_s: float) -> Callable[[type], object]:
    def scenario(cls):
        controller = cls(line(0.0, 1.0), JointTrajectoryConfig(blend_s=blend_s))
        controller.tick(REST, 0.0)
        controller.submit(line(5.0, 6.0), at_s=0.5)
        return controller.predicted_state(0.5)  # the switch instant: 0 s into the fade

    return scenario


@pytest.mark.parametrize("blend_s", [TINY, 1e-170, 1e-162])
def test_predicted_state_inside_a_fade_whose_blend_squared_underflows(blend_s):
    """DIFFERENCE 1. `acceleration_commanded_at` divides by `fade.duration_s**2`. For blend_s under about
    1.5e-162 s the square is 0.0 and Python raises ZeroDivisionError; the C++ divides in IEEE and answers
    with NaN accelerations. (2e-162 s and up agree: the walks use those.)"""
    assert_same_answer(predict_at_a_pending_switch(blend_s), JointTrajectoryController, cpp_jtc())


@pytest.mark.parametrize("blend_s", [1.4e154, 1e300, MAX])
def test_predicted_state_inside_a_fade_whose_blend_squared_overflows(blend_s):
    """DIFFERENCE 2. The same `fade.duration_s**2` is a Python float power, which raises OverflowError
    past the largest double (blend_s over about 1.34e154 s); the C++ `pow` returns inf and the answer is
    numbers. (1e154 s agrees: the walks use it.)"""
    assert_same_answer(predict_at_a_pending_switch(blend_s), JointTrajectoryController, cpp_jtc())


def test_jtc_predicted_state_at_nan():
    """DIFFERENCE 3a (named in the port's own report; not in CONTRACT). `predicted_state(nan)`: Python's
    bisect runs off the end of the sample times and raises IndexError; the C++ sampler clamps the bracket
    and answers."""
    scenario = lambda cls: cls(line(0.0, 1.0)).predicted_state(NAN)  # noqa: E731
    assert_same_answer(scenario, JointTrajectoryController, cpp_jtc())


def test_branching_predicted_state_at_nan():
    """DIFFERENCE 3b. The same on the branching controller's `predicted_state`."""
    scenario = lambda cls: cls(line(0.0, 1.0)).predicted_state(NAN)  # noqa: E731
    assert_same_answer(scenario, BranchingJointTrajectoryController, cpp_branching())


def test_jtc_predicted_state_at_inf_once_the_clock_is_inf():
    """DIFFERENCE 3c: the same NaN time with no NaN given. Two ticks of dt = 1.8e308 s overflow the clock
    to inf; with a submit waiting for the next tick, `predicted_state(inf)` samples it at `inf - inf`.
    sampling.hpp says "No scenario samples at NaN: the clock is a sum of finite dts"; a sum of finite dts
    can be inf."""

    def scenario(cls):
        controller = cls(line(0.0, 1.0))
        for dt in (0.0, MAX, MAX):
            controller.tick(REST, dt)
        controller.submit(line(0.0, 1.0))
        return controller.clock_s, controller.predicted_state(INF)

    assert_same_answer(scenario, JointTrajectoryController, cpp_jtc())


def zero_joints(cls):
    trajectory = JointTrajectory(t=[0.0, 1.0], joint_names=(), positions=np.zeros((2, 0)))
    controller = cls(trajectory)
    command, _ = controller.tick(JointState(name=(), position=np.zeros(0)), 0.01)
    return command, controller.status


def test_jtc_runs_a_trajectory_of_zero_joints():
    """DIFFERENCE 4a. The other end of the 64-joint limit: robot_msgs builds a JointTrajectory of no
    joints and the Python law runs it (an empty command); the C++ law refuses it ("no joints") with a
    ValueError."""
    assert_same_answer(zero_joints, JointTrajectoryController, cpp_jtc())


def test_branching_runs_a_trajectory_of_zero_joints():
    """DIFFERENCE 4b. The branching twin refuses it with RuntimeError("... refused a call with code 10")."""
    assert_same_answer(zero_joints, BranchingJointTrajectoryController, cpp_branching())


def test_a_switch_that_drops_more_than_16384_pending_events_stalls_drain_events():
    """DIFFERENCE 5. A splice (or a taken branch) names every pending trigger and branch it drops, in its
    event. The adapter drains through a buffer of 16384 names (`_DRAIN_LIST`): an event with more never
    fits, so `drain_events()` returns nothing from that event on, for good (the trigger fired afterwards
    is never seen). 16384 dropped names agree; 16385 do not. Past 65536 (the C++ list ring) the events
    before it go too."""
    flat = line(0.0, 0.0, velocities=True)

    def scenario(cls):
        controller = cls()
        controller.load(flat, triggers=tuple(Trigger(at_s=0.9, name=f"t{index}") for index in range(16385)))
        controller.tick(REST, 0.0)
        controller.splice(flat, at_s=0.5, name="s", triggers=(Trigger(at_s=0.2, name="after"),))
        controller.tick(REST, 0.6)  # the splice: 16385 triggers dropped, named in one event
        first = [
            (event.kind, event.name, len(event.payload.get("dropped_triggers", ())))
            for event in controller.drain_events()
        ]
        controller.tick(REST, 0.3)  # crosses the spliced trajectory's own trigger
        return first, [(event.kind, event.name) for event in controller.drain_events()]

    assert_same_answer(scenario, BranchingJointTrajectoryController, cpp_branching())


def test_branches_nested_600_deep_load():
    """DIFFERENCE 6 (structure, not numbers; found in passing). The adapter stages a plan with two Python
    frames per nesting level (`_stage` / `_stage_branch`), the Python law checks it with one
    (`_check_branches`): between about 500 and 990 levels the Python law loads the plan and the twin
    raises RecursionError."""
    flat = line(0.0, 0.0, velocities=True)

    def scenario(cls):
        branch = None
        for level in range(600):
            inner = () if branch is None else (branch,)
            branch = Branch(
                name=f"b{level}", at_s=0.0, guard=kit.never(f"g{level}"), trajectory=flat, branches=inner
            )
        controller = cls()
        controller.load(flat, branches=(branch,))
        return controller.status

    assert_same_answer(scenario, BranchingJointTrajectoryController, cpp_branching())


@pytest.mark.parametrize("branching", [False, True], ids=["jtc", "branching"])
def test_a_tick_that_overflows_warns_alike(branching):
    """DIFFERENCE 7. On samples whose arithmetic overflows (here +-1.8e308, so the segment slope is -inf)
    numpy warns in the Python law ("overflow encountered in subtract"); the C++ law computes the same
    doubles in silence. Under `python -W error` or `numpy.seterr(all="raise")` the Python tick therefore
    raises and the C++ tick returns."""
    reference, candidate = JointTrajectoryController, cpp_jtc()
    if branching:
        reference, candidate = BranchingJointTrajectoryController, cpp_branching()

    def warned(cls) -> list[str]:
        controller = cls(line(MAX, -MAX))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            controller.tick(REST, 0.0)
            controller.tick(REST, 0.25)
        return sorted({str(warning.message) for warning in caught})

    python, cpp = warned(reference), warned(candidate)
    assert python == cpp, f"python is the reference\n  python warns: {python}\n  cpp warns   : {cpp}"


# ============================================================================================================
# ROUND 2 (breaker round 2, after CONTRACT amendment 11; seeds from 200000)
# ============================================================================================================
#
# What is new in the walks. Round 1's walks ran under the ruler's own player, which ignores numpy's warnings,
# and stayed clear of the inputs its pinned differences were on. These replay every call with what numpy
# WARNED in the line too (`EdgePlayer`), and go where round 1 could not: `predicted_state` inside a fade
# whose blend squared underflows or overflows and on a clock that has overflowed to inf, a NaN or infinite
# dt, switch time and prediction time, a blend written to the config between switches (so the fades under
# one another have different durations, some of them ended), blended switches piled on one instant, the
# continuity tolerances and `time_s` written between calls, 4 to 8 joints, and sample arrays in column-major
# memory. About 79,000 calls are compared by the tests below (500 + 400 seeds); to run more:
#
#     python tests/test_cpp_parity_fuzz_numeric.py 200000 5000 round2
#
# RESULT OF ROUND 2. On every input the walks draw the two implementations agree, warnings included:
# 1,124,227 calls over 6500 + 6500 seeds from 200000, none differing (and 51,582 more on the laws built with
# -O3 -march=native, as another project's Release build might build them, none differing). The differences
# found are around what amendment 11 added (the record of what the Python law does beside its numbers), each
# pinned at the bottom by a test that FAILS while it stands:
#
# 8.  The record is per thread and only the newest C ABI calls clear it. Through the earlier C ABI
#     (`rc_jtc_tick`, `rc_jtc_tick2`, `rc_jtc_tick3`, `rc_bjtc_tick`) or the header itself, as a C++ caller
#     uses it, ONE `predicted_state(nan)` makes every later tick of every controller on that thread return
#     its fault code and command nothing, for good. The Python law raises IndexError once and ticks on.
# 9.  A numpy error that is raised (`numpy.errstate(over="raise")`, or warnings as errors, `python -W error`)
#     stops the Python law where the ufunc ran; the twin finishes the whole call first and raises
#     afterwards. So after the same exception the Python tick has not aborted and the twin has; a Python
#     `submit` changed nothing and the twin holds the trajectory as pending (and its tick then raises
#     KeyError); a Python `load` / `splice` / `arm_branch` changed nothing and the twin's took effect.
# 10. Underflow is not recorded: under `numpy.errstate(all="raise")` the Python tick raises
#     FloatingPointError("underflow encountered in multiply") and the twin returns; under `under="warn"`
#     only the Python warns. (CONTRACT amendment 11 item 1 says underflow is not tracked, and also that
#     `numpy.seterr(all="raise")` raises on both.)
# 11. A signaling NaN in a sample or in the measured state: numpy reports "invalid value" (the FPU raises
#     it for any signaling operand); the twin works the flag out from the values, where a NaN operand never
#     counts, and is silent.
# 12. One call that makes more than 512 numpy calls warn (a `load` with 513 branches whose start is sampled
#     with a warning): the twin's record holds 512, so it warns 512 times and the Python law 513.
# 13. `numpy.errstate(all="print")`: numpy writes its line to the C stderr, the twin prints it to
#     `sys.stdout`.
# 14. Under Python's default warning filter (one warning per source line) the Python law shows one per law
#     line that warned and the twin one per calling line: 6 against 2 for the same two ticks.
# 15. Written attributes (amendment 11 item 6 says `time_s` and `active_input` can be written). Branching:
#     `active_input` is a C int, so written 2**31 - 1 the next load shows -2147483648 (Python 2147483648),
#     2**40 shows 1, and 2.5 shows 3 (Python 3.5); `time_s = 5` reads back 5.0 (Python keeps the int 5, in
#     the events too). JTC: a written `active_input` is forgotten at the next submitted switch (found in
#     passing; not numbers).
# 16. 65 joints (the declared limit of the C++ laws; the Python laws run them): the branching twin raises
#     RuntimeError("... refused a call with code 10"), not the ValueError the port's report and the JTC twin
#     give.

SECOND_SEED = 200000  # round 2
SET = "setattr"
"""The step that writes one public attribute: `setattr('config', JointTrajectoryConfig(...))`."""
ALL_BLENDS = (*BLENDS, *UNSAFE_BLENDS)
BAD_TIMES = (NAN, INF, -INF)
BAD_DTS = (NAN, INF, -INF, -TINY, -1.0)


class EdgePlayer(kit.Player):
    """The ruler's `Player` with two additions. It runs each call under numpy's default error state (divide
    by zero, overflow and invalid value warn; the ruler's own player ignores them all) and writes what numpy
    warned during the call into the line, in order. And it has a step that writes a public attribute."""

    def play(self, step: kit.Step, call: str) -> tuple[str, kit.Outcome]:
        if step.name != "__init__" and self.controller is None:
            return f"{call} -> not run: no controller was built", kit.Outcome(None, None)
        kit._guard_calls.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with np.errstate(divide="warn", over="warn", invalid="warn", under="ignore"):
                    if step.name == "__init__":
                        self.controller = self.build(*step.args, **step.kwargs)
                        value = None
                    elif step.name == kit.READ:
                        value = getattr(self.controller, *step.args)
                    elif step.name == SET:
                        setattr(self.controller, *step.args)
                        value = None
                    else:
                        value = getattr(self.controller, step.name)(*step.args, **step.kwargs)
                outcome = kit.Outcome(value, None)
                line = f"{call} -> {kit.render(value, self.labels)}"
            except Exception as error:
                outcome = kit.Outcome(None, error)
                line = f"{call} -> {kit.render_error(error)}"
        asked = list(kit._guard_calls)
        kit._guard_calls.clear()
        said = [str(warning.message) for warning in caught if issubclass(warning.category, RuntimeWarning)]
        line += f" ! numpy warned {said!r}"
        if step.after and self.controller is not None:
            line += " | " + self._shown_afterwards(step, asked)
        self._keep_command(outcome.value)
        return line, outcome


class EdgeRecorder(kit.Recorder):
    """The ruler's `Recorder` on an `EdgePlayer`."""

    def __init__(self, case: str, reference: Callable[..., object], surface: kit.Surface) -> None:
        super().__init__(case, reference, surface)
        self._player = EdgePlayer(reference, surface, self.labels)

    def set(self, attribute: str, value: object) -> kit.Outcome:
        """Write a public attribute of the controller (the candidate gets the very same write)."""
        return self._record(kit.Step(SET, (attribute, value), {}), ())


def assert_parity_with_warnings(script: kit.Script, candidate: type, label: str = "cpp") -> None:
    """`kit.assert_parity` on an `EdgePlayer`: the first call whose line differs fails, in the ruler's
    words."""
    player = EdgePlayer(candidate, script.surface, script.labels)
    recorded = zip(script.steps, script.calls, script.lines, strict=True)
    for number, (step, call, expected) in enumerate(recorded, start=1):
        line, _ = player.play(step, call)
        if line != expected:
            raise AssertionError(kit.explain(script.case, number, len(script.lines), expected, line, label))


def relaid(rng: np.random.Generator, trajectory: JointTrajectory) -> JointTrajectory:
    """`trajectory`, now and then with its sample arrays in column-major memory (the same numbers): robot_msgs
    keeps that layout, the Python law reads strided rows of it and the twin has to read a C array."""
    if rng.random() >= 0.15:
        return trajectory
    changes = {
        name: np.asfortranarray(getattr(trajectory, name))
        for name in ("positions", "velocities", "accelerations", "effort")
        if getattr(trajectory, name) is not None
    }
    return trajectory.replace(**changes)


class JtcWalk2(JtcWalk):
    """Round 1's walk on `JointTrajectoryController`, with numpy's warnings compared and nothing left out:
    every blend (those whose square underflows or overflows too) and an unbounded clock are predicted, the
    blend is rewritten between switches, and NaN and infinite times are given."""

    def __init__(self, seed: int, *, joints: int | None = None, steps: int = 60) -> None:
        super().__init__(seed, joints=joints, steps=steps)
        self.rng = np.random.default_rng([zlib.crc32(b"numeric2-jtc"), seed])
        self.recorder = EdgeRecorder(f"numeric2-jtc-{seed}", JointTrajectoryController, JTC_SURFACE)
        count = int(self.rng.choice([1, 2, 3, 4, 5, 8])) if joints is None else joints
        self.names = kit.joint_names(count)
        self.wild = float(self.rng.choice([0.0, 0.3, 0.8]))

    def run(self) -> kit.Script:
        rng = self.rng
        count = len(self.names)
        self.config = JointTrajectoryConfig(
            path_tolerance_rad=per_joint_setting(rng, count, 0.45, TOLERANCES),
            max_effort_nm=per_joint_setting(rng, count, 0.5, (0.0, TINY, 2.5, 1e300, MAX)),
            continuity_tol_rad=per_joint_setting(rng, count, 0.35, TOLERANCES),
            continuity_tol_rad_s=per_joint_setting(rng, count, 0.35, TOLERANCES),
            start_tolerance_rad=per_joint_setting(rng, count, 0.3, TOLERANCES),
            blend_s=float(rng.choice(ALL_BLENDS)) if rng.random() < 0.7 else 0.0,
        )
        self.unbounded = bool(rng.random() < 0.1)  # the clock may overflow to inf, and is still predicted
        first = relaid(rng, edge_trajectory(rng, self.names, wild=self.wild))
        if not self.recorder.init(first, self.config, may_raise=(Exception,)).ok:
            return self.recorder.script()
        ops = {
            "tick": 10.0,
            "submit_timed": 2.0,
            "submit_joining": 1.6,
            "submit_now": 0.7,
            "cancel": 0.3,
            "replace": 0.4,
            "predict": 2.0,
            "storm": 0.25,
            "drain": 0.5,
            "blend": 0.8,
            "pile": 0.3,
            "bad": 0.4,
        }
        names = list(ops)
        weights = np.array([ops[name] for name in names])
        weights /= weights.sum()
        for _ in range(self.steps):
            if self.controller.status == "aborted" and rng.random() < 0.5:
                getattr(self, str(rng.choice(["op_replace", "op_submit_now"])))()
                continue
            getattr(self, f"op_{names[int(rng.choice(len(names), p=weights))]}")()
        self.recorder.drain()
        return self.recorder.script()

    def submit(self, trajectory: JointTrajectory, **options) -> None:
        super().submit(relaid(self.rng, trajectory), **options)

    def op_blend(self) -> None:
        """Another blend from the next switch on: the Python law reads `config.blend_s` at every switch."""
        blend = float(self.rng.choice(ALL_BLENDS)) if self.rng.random() < 0.8 else 0.0
        self.config = dataclasses.replace(self.config, blend_s=blend)
        self.recorder.set("config", self.config)

    def op_pile(self) -> None:
        """Blended switches on one instant (ticks of 0 s), each with its own blend: every fade is 0 s in, the
        fades under one another have different durations, and `MAX_FADES` of them are let go at weight 0."""
        rng = self.rng
        for _ in range(int(rng.integers(2, 7))):
            if rng.random() < 0.7:
                self.op_blend()
            trajectory = edge_trajectory(rng, self.names, wild=self.wild)
            if rng.random() < 0.5:
                self.submit(trajectory)
            else:
                self.submit(trajectory, at_s=self.controller.clock_s)
            self.tick(float(rng.choice([0.0, 0.0, -0.0, TINY])))
        clock = self.controller.clock_s
        self.call("predicted_state", float(rng.choice([clock, 0.0, TINY, math.nextafter(clock, INF)])))

    def op_bad(self) -> None:
        """A time that is no time: a NaN, infinite or negative dt, a prediction or a switch at NaN or inf."""
        rng = self.rng
        roll = rng.random()
        if roll < 0.3:
            self.call("tick", self.state(np.zeros(len(self.names))), float(rng.choice(BAD_DTS)))
        elif roll < 0.65:
            self.call("predicted_state", float(rng.choice(BAD_TIMES)))
        else:
            trajectory = edge_trajectory(rng, self.names, wild=self.wild)
            self.submit(trajectory, at_s=float(rng.choice(BAD_TIMES)))


def record_jtc_2(seed: int) -> kit.Script:
    wide = seed % 40 == 0  # one walk in 40 on the C++ law's 64 joints
    return JtcWalk2(seed, joints=64 if wide else None, steps=18 if wide else 60).run()


class BranchingWalk2(BranchingWalk):
    """Round 1's walk on `BranchingJointTrajectoryController`, with numpy's warnings compared, NaN and
    infinite times given, and the continuity tolerances and `time_s` written between calls."""

    def __init__(self, seed: int, *, joints: int | None = None, steps: int = 60) -> None:
        super().__init__(seed, joints=joints, steps=steps)
        self.rng = np.random.default_rng([zlib.crc32(b"numeric2-branching"), seed])
        self.recorder = EdgeRecorder(
            f"numeric2-branching-{seed}", BranchingJointTrajectoryController, BRANCHING_SURFACE
        )
        count = int(self.rng.choice([1, 2, 3, 4, 5, 8])) if joints is None else joints
        self.names = kit.joint_names(count)
        self.wild = float(self.rng.choice([0.0, 0.0, 0.3, 0.8]))

    def run(self) -> kit.Script:
        rng = self.rng
        count = len(self.names)
        self.config = JointTrajectoryConfig(
            path_tolerance_rad=per_joint_setting(rng, count, 0.3, TOLERANCES),
            max_effort_nm=per_joint_setting(rng, count, 0.4, (0.0, TINY, 2.5, 1e300, MAX)),
        )
        self.tolerances = CONTINUITY[int(rng.integers(len(CONTINUITY)))]
        options = {}
        if rng.random() < 0.85:
            options = {"continuity_tol_rad": self.tolerances[0], "continuity_tol_rad_s": self.tolerances[1]}
        else:
            self.tolerances = CONTINUITY[0]
        first = None if rng.random() < 0.1 else self.trajectory()
        if not self.recorder.init(first, self.config, may_raise=(Exception,), **options).ok:
            return self.recorder.script()
        ops = {
            "tick": 10.0,
            "load": 0.9,
            "splice": 1.8,
            "arm": 1.4,
            "disarm": 0.3,
            "predict": 1.4,
            "accel": 0.8,
            "drain": 0.5,
            "retune": 0.4,
            "rewind": 0.25,
        }
        names = list(ops)
        weights = np.array([ops[name] for name in names])
        weights /= weights.sum()
        for _ in range(self.steps):
            if self.controller.status in ("idle", "aborted") and rng.random() < 0.5:
                self.op_load()
                continue
            getattr(self, f"op_{names[int(rng.choice(len(names), p=weights))]}")()
        self.recorder.drain()
        return self.recorder.script()

    def trajectory(self, start=None, samples: int | None = None) -> JointTrajectory:
        return relaid(self.rng, super().trajectory(start, samples))

    def query_time(self) -> float:
        if self.rng.random() < 0.08:
            return float(self.rng.choice(BAD_TIMES))
        return super().query_time()

    def draw_dt(self) -> float:
        if self.rng.random() < 0.02:
            return float(self.rng.choice(BAD_DTS))
        return super().draw_dt()

    def switch_time(self) -> float:
        if self.rng.random() < 0.03:
            return NAN
        return super().switch_time()

    def op_retune(self) -> None:
        """Other continuity tolerances from the next check on: the Python law reads its attributes there."""
        self.tolerances = CONTINUITY[int(self.rng.integers(len(CONTINUITY)))]
        self.recorder.set("continuity_tol_rad", self.tolerances[0])
        self.recorder.set("continuity_tol_rad_s", self.tolerances[1])

    def op_rewind(self) -> None:
        """Controller time written (a float): the next tick adds to it and the events carry it."""
        written = float(self.rng.choice([0.0, -0.0, 5.0, -1.0, 1e300, MAX, INF, -INF, NAN]))
        self.recorder.set("time_s", written)


def record_branching_2(seed: int) -> kit.Script:
    wide = seed % 40 == 0
    return BranchingWalk2(seed, joints=64 if wide else None, steps=18 if wide else 60).run()


def differences_with_warnings(
    record: Callable[[int], kit.Script], candidate: type, seeds: range
) -> tuple[int, list[tuple[int, str]]]:
    """`differences`, with what numpy warned on every call compared too."""
    compared = 0
    found = []
    for seed in seeds:
        script = record(seed)
        try:
            assert_parity_with_warnings(script, candidate)
        except AssertionError as failure:
            found.append((seed, str(failure)))
        compared += len(script.steps)
    return compared, found


JTC_SEEDS_2 = 500 if FULL else 100
BRANCHING_SEEDS_2 = 400 if FULL else 100
COMPARED_2 = {"jtc": [0, 0], "branching": [0, 0]}  # [calls compared, chunks run] by the two tests below


def run_chunk_2(which: str, record: Callable[[int], kit.Script], candidate: type, first: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # numpy's warnings while inputs are built (a call records its own)
        compared, found = differences_with_warnings(record, candidate, range(first, first + SEEDS_PER_TEST))
    COMPARED_2[which][0] += compared
    COMPARED_2[which][1] += 1
    assert not found, (
        f"{len(found)} of {SEEDS_PER_TEST} seeds from {first} differ; the first:\n"
        f"seed {found[0][0]}: {found[0][1]}"
    )


@pytest.mark.parametrize("first", range(SECOND_SEED, SECOND_SEED + JTC_SEEDS_2, SEEDS_PER_TEST))
def test_round_2_the_cpp_jtc_matches_python_warnings_included(first):
    run_chunk_2("jtc", record_jtc_2, cpp_jtc(), first)


@pytest.mark.parametrize("first", range(SECOND_SEED, SECOND_SEED + BRANCHING_SEEDS_2, SEEDS_PER_TEST))
def test_round_2_the_cpp_branching_jtc_matches_python_warnings_included(first):
    run_chunk_2("branching", record_branching_2, cpp_branching(), first)


def test_round_2_walks_compared_at_least_75000_calls():
    """How much the two tests above compared (printed; `pytest -s` shows it). The file has to stay under
    90 s, so the bulk of round 2 was run from the command line (see RESULT OF ROUND 2)."""
    chunks = JTC_SEEDS_2 // SEEDS_PER_TEST, BRANCHING_SEEDS_2 // SEEDS_PER_TEST
    if (COMPARED_2["jtc"][1], COMPARED_2["branching"][1]) != chunks:
        pytest.skip("only counted when every round 2 walk test ran in this process")
    if not FULL:
        pytest.skip("the 75,000-call floor is the full run's: PARITY_FUZZ=full")
    jtc, branching = COMPARED_2["jtc"][0], COMPARED_2["branching"][0]
    total = jtc + branching
    print(f"round 2 walks: {jtc} jtc + {branching} branching = {total} calls compared")
    assert total >= 75_000


# --- round 2: the differences found, each pinned by a test that FAILS while it stands ---------------------


def in_its_own_thread(function: Callable[[], object]) -> object:
    """`function()`, run in a thread of its own. WHY: the C++ laws keep what the Python law does beside its
    numbers in a `thread_local`; what a test leaves there must not reach the tests after it."""
    box: dict[str, object] = {}

    def run() -> None:
        try:
            box["value"] = function()
        except BaseException as error:
            box["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["value"]


def python_ticks_on_after_a_prediction_at_nan(cls: type) -> tuple[bool, float, float]:
    controller = cls(line(0.0, 1.0))
    controller.tick(REST, 0.0)
    controller.tick(REST, 0.25)
    with pytest.raises(IndexError):
        controller.predicted_state(NAN)
    command, _ = controller.tick(REST, 0.25)
    return True, float(command.position[0]), controller.clock_s


def test_the_jtc_c_abi_ticks_on_after_a_prediction_at_nan():
    """DIFFERENCE 8a. The header keeps where the Python law would raise in a `thread_local`
    (`python_effects.fault`), and its tick stops with `kTickFault` whenever that is set. Only the newest C ABI
    calls (`rc_jtc_tick4`, `rc_jtc_predict2`, `rc_jtc_submit2`) clear it. Through the earlier ones, which
    amendment 9 keeps for the bam_ws moteus node, or through the header itself as a C++ caller uses it, one
    `predicted_state(nan)` leaves it set for good: every later tick, of every controller on that thread,
    returns -1 ("dt invalid, nothing changed") while its clock runs on, and commands nothing. The Python law
    raises IndexError for that one call and ticks on."""

    def c_abi() -> tuple[bool, float, float]:
        from robot_controllers.controllers import joint_trajectory_cpp as adapter

        library = adapter.load_library()
        times, positions = np.array([0.0, 1.0]), np.array([[0.0], [1.0]])
        handle = library.rc_jtc_create()
        try:
            loaded = library.rc_jtc_load2(
                handle, 0, 2, 1, times.ctypes.data, positions.ctypes.data, None, None, None, 1, None, None, 0
            )
            assert loaded == 0
            out, scratch = np.empty(3), np.empty(3)
            assert library.rc_jtc_tick3(handle, None, 0.0, out.ctypes.data) == 0
            assert library.rc_jtc_tick3(handle, None, 0.25, out.ctypes.data) == 0
            address = scratch.ctypes.data
            library.rc_jtc_predict(handle, NAN, address, address + 8, address + 16)
            out[:] = NAN
            code = library.rc_jtc_tick3(handle, None, 0.25, out.ctypes.data)
            return code >= 0, float(out[0]), library.rc_jtc_clock(handle)
        finally:
            library.rc_jtc_destroy(handle)

    python = kit.render(python_ticks_on_after_a_prediction_at_nan(JointTrajectoryController))
    cpp = kit.render(in_its_own_thread(c_abi))
    assert python == cpp, (
        "(the tick after predicted_state(nan) returned a command, its position, the clock); python is the "
        f"reference\n  python: {python}\n  c abi : {cpp}"
    )


def test_the_branching_c_abi_ticks_on_after_a_prediction_at_nan():
    """DIFFERENCE 8b. The same through the branching law's `rc_bjtc_predict` and `rc_bjtc_tick`: every tick
    after one prediction at NaN returns -5 (`kFaultRaised`) and commands nothing."""

    def c_abi() -> tuple[bool, float, float]:
        from robot_controllers.controllers import branching_jtc_cpp as adapter

        library = adapter.load_library()
        times, positions = np.array([0.0, 1.0]), np.array([[0.0], [1.0]])
        no_guard = adapter.GUARD(lambda context, branch: 0)
        handle = library.rc_bjtc_create(2e-3, 2e-2)
        try:
            node = library.rc_bjtc_stage_node(
                handle, 2, 1, times.ctypes.data, positions.ctypes.data, None, None, None, 1, 1, 0
            )
            check = adapter._Check()
            assert library.rc_bjtc_load(handle, node, 0, None, None, 0, ctypes.byref(check)) == 0
            out, scratch = np.empty(3), np.empty(2)
            assert library.rc_bjtc_tick(handle, None, 0.0, out.ctypes.data, no_guard, None) >= 0
            assert library.rc_bjtc_tick(handle, None, 0.25, out.ctypes.data, no_guard, None) >= 0
            library.rc_bjtc_predict(handle, NAN, scratch.ctypes.data, scratch.ctypes.data + 8)
            out[:] = NAN
            code = library.rc_bjtc_tick(handle, None, 0.25, out.ctypes.data, no_guard, None)
            return code >= 0, float(out[0]), library.rc_bjtc_clock(handle)
        finally:
            library.rc_bjtc_destroy(handle)

    python = kit.render(python_ticks_on_after_a_prediction_at_nan(BranchingJointTrajectoryController))
    cpp = kit.render(in_its_own_thread(c_abi))
    assert python == cpp, (
        "(the tick after predicted_state(nan) returned a command, its position, the clock); python is the "
        f"reference\n  python: {python}\n  c abi : {cpp}"
    )


RAISING = ("errstate", "W_error")  # numpy.errstate(...="raise"), and warnings as errors (python -W error)


@contextlib.contextmanager
def numpy_errors_are_raised(how: str):
    """Inside, a numpy overflow, invalid value or division by zero is an exception: FloatingPointError under
    `numpy.errstate(...="raise")`, RuntimeWarning with warnings turned into errors (`python -W error`)."""
    if how == "errstate":
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            yield
    else:
        with warnings.catch_warnings(), np.errstate(divide="warn", over="warn", invalid="warn"):
            warnings.simplefilter("error")
            yield


def outcome(action: Callable[[], object]) -> str:
    """What `action()` returned or raised, in the ruler's spelling."""
    try:
        return kit.render(action())
    except Exception as error:
        return kit.render_error(error)


@pytest.mark.parametrize("how", RAISING)
@pytest.mark.parametrize("branching", [False, True], ids=["jtc", "branching"])
def test_a_tick_that_raises_a_numpy_error_stops_where_pythons_does(branching, how):
    """DIFFERENCE 9a. The samples are +-1.8e308, so the segment slope overflows ("overflow encountered in
    subtract") while the tick samples. With that an exception the Python tick stops there: the path
    tolerance is never checked and the status stays running. The twin runs the whole tick in C++ (it aborts:
    the measured position is far off the path), keeps the abort and its event, and only then raises the same
    exception."""
    reference, candidate = JointTrajectoryController, cpp_jtc()
    if branching:
        reference, candidate = BranchingJointTrajectoryController, cpp_branching()

    def scenario(cls):
        controller = cls(line(MAX, -MAX), JointTrajectoryConfig(path_tolerance_rad=0.5))
        controller.tick(JointState(name=ONE, position=np.array([MAX])), 0.0)  # measured on the path
        controller.drain_events()
        with numpy_errors_are_raised(how):
            raised = outcome(lambda: controller.tick(REST, 0.25))  # measured far off the path
        events = [(event.kind, event.name) for event in controller.drain_events()]
        return raised, controller.status, controller.message, events

    assert_same_answer(scenario, reference, candidate)


@pytest.mark.parametrize("how", RAISING)
def test_a_submit_that_raises_a_numpy_error_changes_nothing(how):
    """DIFFERENCE 9b. Sampling the submitted trajectory's start overflows. The Python `submit` raises there,
    before anything is pending. The twin's law accepts the trajectory, then the adapter raises the same
    exception without having kept the trajectory by its tag: `pending` shows it, and the tick that switches
    to it raises KeyError (and nothing in the adapter keeps the arrays the law now reads alive)."""

    def scenario(cls):
        controller = cls(line(0.0, 1.0))
        controller.tick(REST, 0.0)
        following = line(MAX, -MAX)  # held until the end, so the twin's law never reads freed arrays
        with numpy_errors_are_raised(how):
            raised = outcome(lambda: controller.submit(following, at_s=0.5, name="next"))
        pending = controller.pending
        ticked = outcome(lambda: controller.tick(REST, 0.6)[0].name)
        return raised, pending, ticked, controller.active_name, controller.clock_s

    assert_same_answer(scenario, JointTrajectoryController, cpp_jtc())


@pytest.mark.parametrize("how", RAISING)
@pytest.mark.parametrize("call", ["load", "splice", "arm_branch"])
def test_a_branching_input_that_raises_a_numpy_error_changes_nothing(call, how):
    """DIFFERENCE 9c. The new trajectory's effort is [0, inf]: sampling its start (`0 * inf`) is "invalid
    value encountered in multiply". The Python `load` / `splice` / `arm_branch` raises in its checks, before
    it changes anything. The twin's law has loaded the plan (pended the splice, armed the branch) by the time
    the adapter raises the same exception."""
    flat = line(0.0, 0.0, velocities=True)
    noisy = JointTrajectory(
        t=[0.0, 1.0],
        joint_names=ONE,
        positions=np.zeros((2, 1)),
        velocities=np.zeros((2, 1)),
        effort=np.array([[0.0], [INF]]),
    )

    def scenario(cls):
        controller = cls(flat)
        controller.tick(REST, 0.0)
        controller.drain_events()
        branch = Branch(name="b", at_s=0.5, guard=kit.never("g"), trajectory=noisy)
        with numpy_errors_are_raised(how):
            if call == "load":
                raised = outcome(lambda: controller.load(flat, name="second", branches=(branch,)))
            elif call == "splice":
                raised = outcome(lambda: controller.splice(noisy, at_s=0.5, name="s"))
            else:
                raised = outcome(lambda: controller.arm_branch(branch))
        report = controller.diagnostics()
        pending = (report["pending_branches"], report["pending_splice"])
        shown = (controller.active, controller.active_input, *pending)
        return raised, shown, [(event.kind, event.name) for event in controller.drain_events()]

    assert_same_answer(scenario, BranchingJointTrajectoryController, cpp_branching())


def numpy_warnings(
    scenario: Callable[[type], object], cls: type, *, action: str = "always", **modes
) -> list[str]:
    """What numpy warned while `scenario(cls)` ran, in order, under numpy's default error state (plus
    `modes`) and the warning filter `action`."""
    modes = {"divide": "warn", "over": "warn", "invalid": "warn", "under": "ignore", **modes}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action)
        with np.errstate(**modes):
            scenario(cls)
    return [str(warning.message) for warning in caught if issubclass(warning.category, RuntimeWarning)]


def assert_same_warnings(
    scenario: Callable[[type], object], reference: type, candidate: type, **options
) -> None:
    python = numpy_warnings(scenario, reference, **options)
    cpp = numpy_warnings(scenario, candidate, **options)
    assert python == cpp, (
        "python is the reference\n"
        f"  python warns {len(python)} times: {python[:6]}\n"
        f"  cpp warns    {len(cpp)} times: {cpp[:6]}"
    )


def halve_the_smallest_double(cls: type) -> object:
    """Two ticks on a line from 5e-324 to 0: halfway, `0.5 * 5e-324` underflows (it is not exact)."""
    controller = cls(line(TINY, 0.0))
    controller.tick(REST, 0.0)
    return controller.tick(REST, 0.5)[0].position


@pytest.mark.parametrize("branching", [False, True], ids=["jtc", "branching"])
def test_an_underflow_raises_alike_under_errstate_all_raise(branching):
    """DIFFERENCE 10a. `numpy.errstate(all="raise")` (or `numpy.seterr(all="raise")`, which CONTRACT amendment
    11 item 1 names as raising on both): the Python tick raises FloatingPointError("underflow encountered in
    multiply"); the twin's record has no underflow, so its tick returns the command."""
    reference, candidate = JointTrajectoryController, cpp_jtc()
    if branching:
        reference, candidate = BranchingJointTrajectoryController, cpp_branching()

    def scenario(cls):
        with np.errstate(all="raise"):
            return halve_the_smallest_double(cls)

    assert_same_answer(scenario, reference, candidate)


@pytest.mark.parametrize("branching", [False, True], ids=["jtc", "branching"])
def test_an_underflow_warns_alike_when_numpy_is_told_to_warn(branching):
    """DIFFERENCE 10b. `numpy.errstate(under="warn")`: the Python tick warns "underflow encountered in
    multiply", the twin is silent (the adapter can replay an underflow; the law never records one)."""
    reference, candidate = JointTrajectoryController, cpp_jtc()
    if branching:
        reference, candidate = BranchingJointTrajectoryController, cpp_branching()
    assert_same_warnings(halve_the_smallest_double, reference, candidate, under="warn")


SIGNALING_NAN = struct.pack("<Q", 0x7FF0000000000001)
"""The bytes of a signaling NaN: arithmetic on one raises the FPU's invalid flag and answers a quiet NaN."""


def signaling_nan_then(value: float) -> np.ndarray:
    return np.frombuffer(SIGNALING_NAN + struct.pack("<d", value), dtype=np.float64).reshape(2, 1)


@pytest.mark.parametrize("where", ["sample", "measured"])
@pytest.mark.parametrize("branching", [False, True], ids=["jtc", "branching"])
def test_a_signaling_nan_warns_alike(branching, where):
    """DIFFERENCE 11. A signaling NaN (a sensor frame decoded from raw bytes can hold one) as a position
    sample, or as the measured position under a path tolerance. numpy reports "invalid value encountered in
    multiply" / "... in subtract": the FPU raises invalid for any signaling operand. The twin works each
    flag out from the operands' values (`np_flags`: a NaN operand never counts) and is silent, so under
    `numpy.errstate(invalid="raise")` or `python -W error` only the Python law raises. The numbers agree."""
    reference, candidate = JointTrajectoryController, cpp_jtc()
    if branching:
        reference, candidate = BranchingJointTrajectoryController, cpp_branching()
    if where == "sample":
        trajectory = JointTrajectory(t=[0.0, 1.0], joint_names=ONE, positions=signaling_nan_then(1.0))
        config, state = JointTrajectoryConfig(), REST
        kept = trajectory.positions.tobytes()[:8]
    else:
        trajectory = line(0.0, 1.0)
        config = JointTrajectoryConfig(path_tolerance_rad=0.5)
        state = JointState(name=ONE, position=signaling_nan_then(0.0)[:1, 0])
        kept = state.position.tobytes()
    if kept != SIGNALING_NAN:
        pytest.skip("this platform quiets a signaling NaN when robot_msgs copies it")

    def scenario(cls):
        controller = cls(trajectory, config)
        controller.tick(state, 0.0)
        controller.tick(state, 0.25)

    assert_same_warnings(scenario, reference, candidate)


def test_a_load_that_makes_513_numpy_calls_warn_warns_513_times():
    """DIFFERENCE 12. One `load` with 513 branches, each of which is sampled at its start with a warning
    (`0 * inf` in its effort): the Python law warns 513 times. The twin records at most 512 numpy calls a
    call (`PythonEffects::kCapacity`) and drops the rest, so it warns 512 times. (512 branches agree.)"""
    flat = line(0.0, 0.0, velocities=True)
    noisy = JointTrajectory(
        t=[0.0, 1.0],
        joint_names=ONE,
        positions=np.zeros((2, 1)),
        velocities=np.zeros((2, 1)),
        effort=np.array([[0.0], [INF]]),
    )
    branches = tuple(
        Branch(name=f"b{index}", at_s=0.5, guard=kit.never(f"g{index}"), trajectory=noisy)
        for index in range(513)
    )
    scenario = lambda cls: cls().load(flat, branches=branches)  # noqa: E731
    assert_same_warnings(scenario, BranchingJointTrajectoryController, cpp_branching())


def test_numpy_print_mode_prints_where_numpy_prints(capfd):
    """DIFFERENCE 13. `numpy.errstate(all="print")`: numpy writes "Warning: overflow encountered in
    subtract" to the C stderr; the adapter's replay prints it with `print()`, to `sys.stdout`."""

    def printed(cls) -> tuple[str, str]:
        controller = cls(line(MAX, -MAX))
        sys.stdout.flush()
        sys.stderr.flush()
        capfd.readouterr()
        with np.errstate(all="print"):
            controller.tick(REST, 0.0)
        sys.stdout.flush()
        sys.stderr.flush()
        streams = capfd.readouterr()
        return streams.out, streams.err

    python, cpp = printed(JointTrajectoryController), printed(cpp_jtc())
    assert python == cpp, f"(stdout, stderr); python is the reference\n  python: {python}\n  cpp   : {cpp}"


def test_the_default_warning_filter_shows_as_many_warnings():
    """DIFFERENCE 14 (how the warnings are shown, not which). Python's default filter shows a warning once
    per source line. numpy's are raised on the law's own lines (position, velocity and effort are three), so
    two ticks that each warn on all three show 6; the twin replays every warning from the one line that
    called `tick`, so the same two ticks show 2 (and each points at the caller, not at the law)."""
    both = np.array([[INF], [-INF]])
    trajectory = JointTrajectory(t=[0.0, 1.0], joint_names=ONE, positions=both, velocities=both, effort=both)

    def scenario(cls):
        controller = cls(trajectory)
        controller.tick(REST, 0.0)  # `0 * -inf` three times: invalid value encountered in multiply
        controller.tick(REST, 0.25)  # `inf + -inf` three times: invalid value encountered in add

    assert_same_warnings(scenario, JointTrajectoryController, cpp_jtc(), action="default")


@pytest.mark.parametrize("written", [2**31 - 1, 2**40, 2.5])
def test_branching_active_input_counts_on_from_what_was_written(written):
    """DIFFERENCE 15a (CONTRACT amendment 11 item 6: "`time_s` and `active_input` can be written"). The twin
    keeps `active_input` in a C int: written 2**31 - 1 the next load shows -2147483648 (the Python law
    2147483648), 2**40 is truncated to 0 by ctypes, and 2.5 becomes 2 (the Python law counts on to 3.5)."""

    def scenario(cls):
        controller = cls(line(0.0, 1.0))
        controller.active_input = written
        controller.load(line(0.0, 1.0))
        return controller.active_input, controller.diagnostics()["active_trajectory"]

    assert_same_answer(scenario, BranchingJointTrajectoryController, cpp_branching())


def test_branching_time_s_written_as_an_int_stays_an_int():
    """DIFFERENCE 15b. `time_s = 5`: the Python law keeps the int 5 until a tick adds a dt to it, and an
    event before that carries it; the twin's setter makes it 5.0."""

    def scenario(cls):
        controller = cls(line(0.0, 1.0))
        controller.drain_events()
        controller.time_s = 5
        controller.load(line(0.0, 1.0), name="second")
        carried = [event.time_s for event in controller.drain_events()]
        return controller.time_s, controller.diagnostics()["time_s"], carried

    assert_same_answer(scenario, BranchingJointTrajectoryController, cpp_branching())


def test_jtc_active_input_written_survives_a_submitted_switch():
    """DIFFERENCE 15c (found in passing; not numbers). `active_input` is a plain attribute on both. The
    Python law adds 1 to it at every switch; the twin overwrites it with the C++ law's own count at a
    submitted switch, so a value written before is forgotten (10 -> 11 on the Python law, 10 -> 1 on the
    twin)."""

    def scenario(cls):
        controller = cls(line(0.0, 1.0))
        controller.tick(REST, 0.0)
        controller.active_input = 10
        controller.submit(line(0.0, 1.0))
        controller.tick(REST, 0.01)
        return controller.active_input, controller.diagnostics()["active_trajectory"]

    assert_same_answer(scenario, JointTrajectoryController, cpp_jtc())




@pytest.mark.parametrize("branching", [False, True], ids=["jtc", "branching"])
def test_65_joints_are_refused_as_the_port_says(branching):
    """DIFFERENCE 16 (the one difference the port declares: the Python laws run any number of joints, the
    C++ laws hold 64). The port's report says the 65th joint is refused "with a ValueError (the C++ capacity,
    the same as the JTC twin)". The JTC twin does that; the branching twin raises RuntimeError("the C++
    branching law refused a call with code 10"): its law answers kBadPlan before the adapter's ValueError
    is asked for. 64 joints run on both (one walk in 40)."""
    candidate = cpp_branching() if branching else cpp_jtc()
    names = kit.joint_names(65)
    trajectory = JointTrajectory(t=[0.0, 1.0], joint_names=names, positions=np.zeros((2, 65)))
    with pytest.raises(ValueError, match="at most 64"):
        candidate(trajectory)


if __name__ == "__main__":
    import time as _time

    warnings.simplefilter("ignore")
    start = int(sys.argv[1]) if len(sys.argv) > 1 else FIRST_SEED
    span = int(sys.argv[2]) if len(sys.argv) > 2 else JTC_SEEDS
    which = sys.argv[3] if len(sys.argv) > 3 else "both"
    walks = {
        "jtc": (record_jtc, cpp_jtc, differences),
        "branching": (record_branching, cpp_branching, differences),
        "jtc2": (record_jtc_2, cpp_jtc, differences_with_warnings),
        "branching2": (record_branching_2, cpp_branching, differences_with_warnings),
    }
    chosen = {"both": ("jtc", "branching"), "round2": ("jtc2", "branching2")}.get(which, (which,))
    total = 0
    for name in chosen:
        record, candidate, compare = walks[name]
        began = _time.perf_counter()
        compared, found = compare(record, candidate(), range(start, start + span))
        total += compared
        print(
            f"{name}: {compared} calls compared over {span} seeds from {start}, {len(found)} seeds differ, "
            f"{_time.perf_counter() - began:.1f} s"
        )
        for seed, message in found[:12]:
            print(f"--- seed {seed}\n{message}")
    print(f"total: {total} calls compared")
