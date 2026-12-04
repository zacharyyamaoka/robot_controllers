"""The C++ joint trajectory controller against the Python one on what main added after the v2 twin (CONTRACT
amendment 14): `prediction()`, per-submit path-tolerance windows (`ToleranceWindow`: `submit(...,
path_tolerance=)`, `replace_input(..., path_tolerance=)`, the constructor's `path_tolerance=`) and per-submit
dwell exits (`DwellExit`: `submit(..., dwell_exits=)`, `tick(state, dt, signals)`). The same black box, two
implementations.

The ruler, written 2026-12-04 BEFORE the twin has any of it, and read-only to whoever writes that C++: a twin
that cannot pass a scenario is reported FAIL; this file, tests/test_cpp_parity_submit.py and
tests/parity_kit.py are never edited to make it pass.

Each case records one seeded, randomized walk (tests/test_cpp_parity_submit.py's `Walk`, every call it
makes, plus the calls below) on `JointTrajectoryController` and replays the very same calls on
`JointTrajectoryControllerCpp`. After EVERY call the two must agree bit for bit, exactly as
tests/parity_kit.py compares them: the ServoCommand, the returned Submission or PredictedState, the drained
TrajectoryEvents (`dwell_ended` included), an exception's type and message, and status, message (the window
an abort was in), clock_s (the jump a dwell exit makes), time_remaining_s, active_name, active_input,
pending, which trajectory is active, and diagnostics().

Two helper calls, the same on both sides (a mixin on each class; nothing else of either class changes):
- `take_prediction()` keeps `controller.prediction()` and `ask_prediction(index, at_s)` asks a kept one,
  any number of calls later: a Prediction must answer as the controller did when it was taken, however the
  controller moved on (ticks, switches, fades, aborts, cancels, replace_input).
- `holds_asked()` returns (and forgets) every `holds(signals)` the dwell-exit conditions were asked since the
  last time, in order, with what they answered: how often and when a condition is asked is behaviour a
  condition with a side effect can see.

    PARITY_PROOF_DIR=/some/dir  pytest tests/test_cpp_parity_windows.py

also writes the two transcripts and compares the files byte for byte.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
import parity_kit as kit
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory
from robot_msgs.trajectory.conditional_joint_trajectory import SignalCondition
from test_cpp_parity_submit import EVERYTHING, PERIOD_S, SURFACE, Case, Profile, Walk

from robot_controllers.controllers.joint_trajectory import (
    DwellExit,
    JointTrajectoryConfig,
    JointTrajectoryController,
    ToleranceWindow,
)

ASKED: list[tuple[str, object, bool]] = []
"""Every condition asked, in order: (label, the signal it read, what it answered). One call runs at a time."""


@dataclass(frozen=True)
class Above:
    """A dwell-exit condition that reports every time it is asked: `signals[signal] > threshold`."""

    label: str
    signal: str
    threshold: float

    def holds(self, signals) -> bool:
        value = signals.get(self.signal, -math.inf)
        answer = bool(value > self.threshold)
        ASKED.append((self.label, value, answer))
        return answer


@dataclass(frozen=True)
class Broken:
    """A condition whose sensor is gone: asking it raises (the tick raises it, where the Python's does)."""

    label: str

    def holds(self, signals) -> bool:
        ASKED.append((self.label, "raised", False))
        raise RuntimeError(f"{self.label}: the gripper's signal is gone")


class Helpers:
    """The two helper calls of the module docstring, mixed into both classes."""

    def take_prediction(self) -> int:
        kept = self.__dict__.setdefault("_kept_predictions", [])
        kept.append(self.prediction())
        return len(kept) - 1

    def ask_prediction(self, index: int, at_s: object):
        return self.__dict__["_kept_predictions"][index].predicted_state(at_s)

    def holds_asked(self) -> list[tuple[str, object, bool]]:
        asked = list(ASKED)
        ASKED.clear()
        return asked


class PythonUnderTest(Helpers, JointTrajectoryController):
    pass


def cpp_class() -> type:
    """The class under test, imported when a test runs so this file always collects."""
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp

    return type("CppUnderTest", (Helpers, JointTrajectoryControllerCpp), {})


BAD_WINDOWS = (
    "reversed",
    "nan",
    "inf",
    "words",
    "short_tuple",
    "mapping_missing",
    "mapping_unknown",
    "not_a_window",
    "one_window",
    "string",
    "negative",
)

BAD_EXITS = (
    "over_motion",
    "reversed",
    "outside",
    "nan",
    "no_holds",
    "not_an_exit",
    "one_exit",
    "string",
    "words",
    "none_time",
)


class WindowWalk(Walk):
    """`Walk`, with the windows, dwell exits, signals and predictions of the module docstring."""

    def __init__(self, case: Case, profile: Profile, extra: WindowProfile) -> None:
        super().__init__(case, profile)
        ASKED.clear()
        self.extra = extra
        self.rng = np.random.default_rng([zlib.crc32(b"windows"), zlib.crc32(case.family.encode()), case.seed])
        self.recorder = kit.Recorder(str(case), PythonUnderTest, SURFACE)
        self.kept = 0  # predictions taken
        self.grip = 0.0  # the gripper signal the ticks carry, drifting
        self.nested = False  # inside an extra call (its own ticks make none)

    def run(self) -> kit.Script:
        names = list(self.extra.ops)
        weights = np.array([self.extra.ops[name] for name in names], dtype=float)
        self._extra_ops = (names, weights / weights.sum())
        script = super().run()
        return script

    def build(self) -> bool:
        rng, profile = self.rng, self.profile
        self.names = kit.joint_names(int(rng.choice(profile.joints)))
        self.on_grid = rng.random() < profile.on_grid
        self.config = self.draw_config()
        self.new_state_layout()
        first = self.draw_trajectory()
        options = {}
        roll = rng.random()
        if roll < self.extra.windows_at_build:
            options["path_tolerance"] = self.draw_windows(first)
        elif roll < self.extra.windows_at_build + 0.05:
            options["path_tolerance"] = self.bad_windows()
        return self.recorder.init(first, self.config, may_raise=(ValueError,), **options).ok

    # --- the extra calls ride on Walk's ops: every op draws one of them now and then ---

    def tick(self, dt: float, state: JointState | None = None) -> None:
        rng = self.rng
        if state is None:
            reuse = self.last_state is not None and rng.random() < 0.08
            state = self.last_state if reuse else self.state()
        signals = self.signals()
        arguments: tuple = (state, dt)
        options: dict = {}
        if signals is not None or rng.random() < 0.3:
            if rng.random() < 0.5:
                arguments = (state, dt, signals)
            else:
                options["signals"] = signals
        outcome = self.recorder.call("tick", *arguments, may_raise=(ValueError, RuntimeError), **options)
        if outcome.ok:
            self.last_command = outcome.value[0]
            self.fresh = False
        self.last_state = state
        if not self.nested and rng.random() < self.extra.extra_rate:
            # WHY after the tick, never before: a crafted state (op_jump, op_nudge) is for the joints of now.
            names, weights = self._extra_ops
            self.nested = True
            try:
                getattr(self, f"op_{names[int(rng.choice(len(names), p=weights))]}")()
            finally:
                self.nested = False

    def signals(self) -> dict | None:
        rng = self.rng
        if rng.random() >= self.extra.signals:
            return None
        self.grip += float(rng.normal(0.0, 0.4))
        roll = rng.random()
        if roll < 0.1:
            return {}
        if roll < 0.2:
            return {"other": 1.0}
        return {"grip": self.grip, "force": float(rng.normal())}

    def submit(self, trajectory, **options):
        rng = self.rng
        if rng.random() < self.extra.windows_on_submit and "path_tolerance" not in options:
            options["path_tolerance"] = self.draw_windows(trajectory)
        return super().submit(trajectory, **options)

    # --- windows ---

    def window_tolerance(self) -> object:
        rng = self.rng
        roll = rng.random()
        if roll < 0.25:
            return None
        if roll < 0.55:
            return float(rng.uniform(0.002, 0.8))
        if roll < 0.8:
            return tuple(float(value) for value in rng.uniform(0.002, 0.8, size=len(self.names)))
        order = [int(index) for index in rng.permutation(len(self.names))]
        return {self.names[index]: float(rng.uniform(0.002, 0.8)) for index in order}

    def draw_windows(self, trajectory) -> list[ToleranceWindow] | tuple[ToleranceWindow, ...]:
        rng = self.rng
        try:
            end = float(trajectory.t[-1])
        except (AttributeError, IndexError, TypeError):
            end = 0.5
        windows = []
        for _ in range(int(rng.integers(0, 4))):
            start = float(rng.uniform(-0.05, end + 0.1))
            length = float(rng.choice([0.0, rng.uniform(0.0, 0.05), rng.uniform(0.0, end + 0.2)]))
            if rng.random() < 0.1:
                start = float(round(start / PERIOD_S) * PERIOD_S)
            windows.append(ToleranceWindow(start, start + length, self.window_tolerance()))
        if rng.random() < 0.15:
            return self.bad_windows()
        return tuple(windows) if rng.random() < 0.3 else windows

    def bad_windows(self) -> object:
        rng = self.rng
        kind = BAD_WINDOWS[int(rng.integers(len(BAD_WINDOWS)))]
        good = ToleranceWindow(0.0, 0.1, 0.2)
        count = len(self.names)
        if kind == "reversed":
            return [good, ToleranceWindow(0.3, 0.2, 0.1)]
        if kind == "nan":
            return [ToleranceWindow(math.nan, 0.2, 0.1)]
        if kind == "inf":
            return [ToleranceWindow(0.0, math.inf, 0.1)]
        if kind == "words":
            return [ToleranceWindow("soon", 0.2, 0.1)]
        if kind == "short_tuple":
            return [ToleranceWindow(0.0, 0.2, tuple([0.1] * (count + 1)))]
        if kind == "mapping_missing":
            return [ToleranceWindow(0.0, 0.2, {name: 0.1 for name in self.names[1:]} or {"nobody": 0.1})]
        if kind == "mapping_unknown":
            return [ToleranceWindow(0.0, 0.2, {**{name: 0.1 for name in self.names}, "gripper": 0.1})]
        if kind == "not_a_window":
            return [good, (0.0, 0.1, 0.2)]
        if kind == "one_window":
            return good
        if kind == "string":
            return "windows"
        return [ToleranceWindow(0.0, 0.2, -0.1)]

    def op_submit_windows(self) -> None:
        """A submit with tolerance windows, planned from the prediction so it is accepted (and runs)."""
        rng, recorder = self.rng, self.recorder
        at_s = self.switch_time() if rng.random() < 0.6 else None
        predicted = recorder.call("predicted_state", recorder.controller.clock_s if at_s is None else at_s).value
        trajectory = self.draw_trajectory((predicted.position, predicted.velocity), joins=True)
        windows = self.draw_windows(trajectory) if rng.random() < 0.9 else self.bad_windows()
        self.submit(trajectory, at_s=at_s, path_tolerance=windows)

    def op_replace_windows(self) -> None:
        rng, recorder = self.rng, self.recorder
        names = self.names if rng.random() < 0.85 else kit.joint_names(int(rng.choice(self.profile.joints)))
        trajectory = self.draw_trajectory(names=names)
        if rng.random() < 0.85:
            windows = self.draw_windows(trajectory)
        else:
            windows = self.bad_windows()
        if rng.random() < 0.1:
            trajectory = "not a trajectory"
        outcome = recorder.call(
            "replace_input", trajectory, path_tolerance=windows, may_raise=(ValueError, TypeError)
        )
        if outcome.ok:
            self.fresh = True
            self.planned_dts.clear()
            self.last_command = None
            if names != self.names:
                self.names = names
                self.new_state_layout()

    def op_nudge(self) -> None:
        """A measured state a little off the path on one joint: between a window's tolerance and the config's."""
        rng = self.rng
        positions = self.following()
        joint = int(rng.integers(len(self.names)))
        positions[joint] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.0, 1.0))
        self.tick(self.next_dt(), self.state(positions))

    # --- dwell exits ---

    def condition(self) -> object:
        rng = self.rng
        roll = rng.random()
        threshold = float(rng.normal(0.0, 0.5))
        if roll < 0.6:
            return Above(f"c{int(rng.integers(100))}", "grip", threshold)
        if roll < 0.9:
            return SignalCondition("grip", str(rng.choice(["<", "<=", ">", ">="])), threshold)
        return Broken(f"b{int(rng.integers(100))}")

    def resting(self, start) -> tuple[JointTrajectory, list[tuple[float, float]]]:
        """A trajectory from `start` with one or two rests in it, and the rests' (start, end) on its own clock."""
        rng = self.rng
        base = self.draw_trajectory(start, joins=start is not None)
        samples = len(base)
        if samples < 3:
            base = kit.continuing_trajectory(
                rng, self.names, np.array(base.positions[0]), np.zeros(len(self.names)), samples=8,
                on_grid=self.on_grid, velocities=bool(rng.random() < 0.7),
            )
            samples = len(base)
        with np.errstate(all="ignore"):  # NaN and inf samples are legal inputs
            return self._rested(base, samples)

    def _rested(self, base: JointTrajectory, samples: int) -> tuple[JointTrajectory, list[tuple[float, float]]]:
        rng = self.rng
        times = np.asarray(base.t, dtype=float)
        positions = np.array(base.positions, dtype=float)
        velocities = None if base.velocities is None else np.array(base.velocities, dtype=float)
        rests = []
        lower = 0
        for _ in range(int(rng.integers(1, 3))):
            if lower >= samples - 2:
                break
            first = int(rng.integers(lower, samples - 1))
            last = int(rng.integers(first + 1, samples))
            shift = positions[last] - positions[first]
            positions[first : last + 1] = positions[first]
            positions[last + 1 :] -= shift
            if velocities is not None:
                velocities[first : last + 1] = 0.0
            rests.append((float(times[first] - times[0]), float(times[last] - times[0])))
            lower = last + 1
        trajectory = base.replace(positions=positions, velocities=velocities)
        return trajectory, rests

    def draw_exits(self, rests: list[tuple[float, float]]) -> list[DwellExit]:
        rng = self.rng
        exits = []
        for start, end in rests:
            roll = rng.random()
            if roll < 0.5:
                window = (start, end)
            elif roll < 0.8:  # a part of the rest
                inside = sorted(float(value) for value in rng.uniform(start, end, size=2))
                window = (inside[0], inside[1]) if inside[1] > inside[0] else (start, end)
            else:
                window = (start, end)
                exits.append(DwellExit(start, end, self.condition()))  # two exits over one rest
            exits.append(DwellExit(window[0], window[1], self.condition()))
        return exits

    def bad_exits(self, trajectory: JointTrajectory, rests) -> object:
        rng = self.rng
        kind = BAD_EXITS[int(rng.integers(len(BAD_EXITS)))]
        end = float(trajectory.t[-1] - trajectory.t[0])
        good = DwellExit(*rests[0], Above("good", "grip", 0.0)) if rests else DwellExit(0.0, end, Above("g", "grip", 0))
        if kind == "over_motion":
            return [DwellExit(0.0, end, Above("all", "grip", 0.0))]
        if kind == "reversed":
            return [good, DwellExit(0.2, 0.1, Above("r", "grip", 0.0))]
        if kind == "outside":
            return [DwellExit(end, end + 0.5, Above("o", "grip", 0.0))]
        if kind == "nan":
            return [DwellExit(math.nan, 0.1, Above("n", "grip", 0.0))]
        if kind == "no_holds":
            return [DwellExit(*(rests[0] if rests else (0.0, 0.0)), "grip > 0")]
        if kind == "not_an_exit":
            return [good, (0.0, 0.1)]
        if kind == "one_exit":
            return good
        if kind == "string":
            return "exits"
        if kind == "words":
            return [DwellExit("soon", 0.1, Above("w", "grip", 0.0))]
        return [DwellExit(None, 0.1, Above("x", "grip", 0.0))]  # float(None): a TypeError, raised by submit

    def op_submit_dwell(self) -> None:
        """A trajectory with rests and dwell exits over them (now and then malformed: refused, or raised)."""
        rng, recorder = self.rng, self.recorder
        at_s = self.switch_time() if rng.random() < 0.6 else None
        start = None
        if rng.random() < 0.8:
            predicted = recorder.call("predicted_state", recorder.controller.clock_s if at_s is None else at_s).value
            start = (predicted.position, predicted.velocity)
        trajectory, rests = self.resting(start)
        exits = self.draw_exits(rests) if rng.random() < 0.85 else self.bad_exits(trajectory, rests)
        options: dict = {"dwell_exits": exits}
        if rng.random() < 0.25:
            options["path_tolerance"] = self.draw_windows(trajectory)
        if rng.random() < 0.85:
            options["name"] = self.next_name()
        if at_s is not None or rng.random() < 0.5:
            options["at_s"] = at_s
        recorder.call("submit", trajectory, may_raise=(TypeError,), **options)

    def op_dwell(self) -> None:
        """Ticks through a stretch with the signal now false, now true."""
        rng = self.rng
        for _ in range(int(rng.integers(2, 12))):
            if rng.random() < 0.3:
                self.grip = float(rng.choice([-2.0, 2.0]))
            self.tick(self.next_dt())

    def op_asked(self) -> None:
        self.recorder.call("holds_asked")

    # --- predictions ---

    def op_take(self) -> None:
        self.recorder.call("take_prediction")
        self.kept += 1

    def op_ask(self) -> None:
        rng = self.rng
        if not self.kept:
            self.op_take()
        controller = self.recorder.controller
        clock = controller.clock_s
        end = float(controller.trajectory.t[-1])
        times: list[object] = [
            clock,
            clock + float(rng.uniform(0.0, 0.3)),
            clock - float(rng.uniform(0.0, 0.3)),
            float(rng.uniform(-0.1, end + 0.2)),
            end,
            end - 1e-10,
            math.inf,
            math.nan,
            0,
            np.float64(clock + 0.01),
        ]
        pending = controller.pending
        if pending is not None and pending[1] is not None:
            times += [pending[1], math.nextafter(pending[1], -math.inf), pending[1] + float(rng.uniform(0.0, 0.3))]
        index = self.kept - 1 if rng.random() < 0.4 else int(rng.integers(self.kept))
        for _ in range(int(rng.integers(1, 4))):
            self.recorder.call("ask_prediction", index, times[int(rng.integers(len(times)))], may_raise=(IndexError,))


@dataclass(frozen=True)
class WindowProfile:
    """How often the extra calls ride on Walk's own, and which."""

    ops: dict
    extra_rate: float = 0.35  # chance a tick first makes one extra call
    signals: float = 0.6  # chance a tick carries signals
    windows_on_submit: float = 0.3  # chance Walk's own submits carry windows
    windows_at_build: float = 0.5


GENTLE = dict(gentle=1.0, continuous=0.8)

FAMILIES: dict[str, tuple[Profile, WindowProfile]] = {
    # Windows over a config guard: aborts inside and outside windows, the hold after the end on the config's.
    "windows": (
        Profile({"tick": 8, "submit": 1.0, "submit_now": 0.6, "jump": 0.4, "predict": 0.5, "cancel": 0.2},
                path_tolerance=1.0, **GENTLE),
        WindowProfile({"submit_windows": 2.0, "nudge": 2.0, "replace_windows": 0.4, "asked": 0.1}),
    ),
    # Windows with no config guard: checked only inside them.
    "windows_only": (
        Profile({"tick": 8, "submit": 1.0, "submit_now": 0.6, "jump": 0.3, "replace": 0.2}, **GENTLE),
        WindowProfile({"submit_windows": 2.0, "nudge": 2.5, "replace_windows": 0.6}, windows_at_build=0.8),
    ),
    # Windows and a blend: the guard watches the faded reference.
    "windows_blend": (
        Profile({"tick": 8, "submit": 1.6, "fade_storm": 0.2, "predict": 0.6}, path_tolerance=0.6, blend=1.0,
                **GENTLE),
        WindowProfile({"submit_windows": 2.0, "nudge": 1.5, "take": 0.5, "ask": 0.6}),
    ),
    # Dwell exits: jumps, a pending switch inside the span, conditions that raise, malformed exits.
    "dwell": (
        Profile({"tick": 8, "submit": 0.6, "submit_now": 0.3, "cancel": 0.2, "predict": 0.5}, on_grid=0.5,
                **GENTLE),
        WindowProfile({"submit_dwell": 3.0, "dwell": 2.0, "asked": 1.0, "take": 0.3, "ask": 0.3},
                      extra_rate=0.4, signals=0.85, windows_on_submit=0.1, windows_at_build=0.1),
    ),
    # Dwell exits with a guard and a blend: a dwell that ends while a fade runs, an abort inside a dwell.
    "dwell_guarded": (
        Profile({"tick": 8, "submit": 0.8, "submit_now": 0.3, "jump": 0.3, "fade_storm": 0.1}, path_tolerance=0.7,
                blend=0.6, **GENTLE),
        WindowProfile({"submit_dwell": 3.0, "dwell": 2.0, "asked": 0.5, "nudge": 0.5, "submit_windows": 0.5},
                      extra_rate=0.4, signals=0.85),
    ),
    # Predictions taken and asked any number of calls later, across everything that moves the controller.
    "prediction": (
        Profile(dict(EVERYTHING), path_tolerance=0.4, continuity=0.3, blend=0.6, nonfinite=0.2),
        WindowProfile({"take": 2.0, "ask": 3.0, "submit_dwell": 0.5, "submit_windows": 0.5}, extra_rate=0.5),
    ),
    # Everything at once.
    "mixed": (
        Profile(dict(EVERYTHING), path_tolerance=0.5, continuity=0.3, start_tolerance=0.2, blend=0.4,
                nonfinite=0.15),
        WindowProfile(
            {"submit_windows": 1.0, "submit_dwell": 1.0, "replace_windows": 0.3, "nudge": 0.8, "dwell": 0.5,
             "asked": 0.3, "take": 0.6, "ask": 0.8},
        ),
    ),
}
SEEDS_PER_FAMILY = 16

CASES = [Case(f"windows-{family}", seed) for family in FAMILIES for seed in range(SEEDS_PER_FAMILY)]


def record(case: Case) -> kit.Script:
    profile, extra = FAMILIES[case.family.removeprefix("windows-")]
    script = WindowWalk(case, profile, extra).run()
    ASKED.clear()  # what the reference's conditions were asked after its last holds_asked() is not the replay's
    return script


def record_constructions(case: Case) -> kit.Script:
    """The constructor's `path_tolerance=`: good windows, each malformed kind, and None, then a few ticks off the
    path inside and outside them."""
    rng = np.random.default_rng([zlib.crc32(b"windows-construct"), case.seed])
    recorder = kit.Recorder(str(case), PythonUnderTest, SURFACE)
    names = kit.joint_names(3)
    trajectory = kit.continuing_trajectory(rng, names, np.zeros(3), np.zeros(3), samples=12, on_grid=True)
    kinds = ["none", "empty", "good", "good", *BAD_WINDOWS]
    kind = kinds[case.seed % len(kinds)]
    options: dict = {}
    if kind == "empty":
        options["path_tolerance"] = []
    elif kind == "good":
        options["path_tolerance"] = [ToleranceWindow(0.02, 0.06, 0.05), ToleranceWindow(0.04, 0.09, None),
                                     ToleranceWindow(0.0, 1.0, (0.3, 0.2, 0.1))]
    elif kind != "none":
        options["path_tolerance"] = _bad_windows(kind, names)
    config = JointTrajectoryConfig(path_tolerance_rad=0.5 if case.seed % 2 else None)
    if recorder.init(trajectory, config, may_raise=(ValueError,), **options).ok:
        for index in range(12):
            positions = np.array(trajectory.positions[min(index, len(trajectory) - 1)])
            positions[index % 3] += float(rng.uniform(0.0, 0.4))
            recorder.call("tick", kit.measured_state(names, positions), PERIOD_S)
        recorder.drain()
    ASKED.clear()
    return recorder.script()


def _bad_windows(kind: str, names: tuple[str, ...]) -> object:
    """`WindowWalk.bad_windows` of one `kind`, for these joints."""
    walker = WindowWalk.__new__(WindowWalk)
    walker.names = names

    class _Fixed:
        def integers(self, high):
            return BAD_WINDOWS.index(kind)

    walker.rng = _Fixed()
    return walker.bad_windows()


CONSTRUCTIONS = 4 + len(BAD_WINDOWS)


CAPS = ("inside", "on_the_end", "after", "next_tick", "none", "at_the_start", "a_tick_before")


def record_dwell_cap(case: Case) -> kit.Script:
    """A dwell that ends early while a submit waits for a switch time: inside the span (the jump stops there and
    the switch happens on that very tick), on its end, after it, for the next tick, none; and a window whose
    start is exactly a tick (the 1e-9 s slack on each side of the window)."""
    rng = np.random.default_rng([zlib.crc32(b"windows-dwell-cap"), case.seed])
    recorder = kit.Recorder(str(case), PythonUnderTest, SURFACE)
    names = kit.joint_names(2)
    times = np.round(np.arange(0.0, 0.8 + PERIOD_S / 2, PERIOD_S), 12)
    shoulder = np.interp(times, [0.0, 0.1, 0.5, 0.8], [0.0, 0.3, 0.3, 0.6])
    trajectory = JointTrajectory(t=times, joint_names=names, positions=np.stack([shoulder, 0.1 + 0 * times], axis=1))
    kind = CAPS[case.seed % len(CAPS)]
    recorder.init(trajectory, JointTrajectoryConfig(path_tolerance_rad=0.2 if case.seed % 2 else None))
    state = kit.measured_state(names, np.array([0.0, 0.1]))

    def tick(*signals) -> None:
        nonlocal state
        outcome = recorder.call("tick", state, PERIOD_S, *signals)
        state = kit.measured_state(names, np.array(outcome.value[0].position) + 1e-3)  # following, a little off

    tick()
    start = 0.1 if kind != "a_tick_before" else 0.1 + 1e-9
    exits = [DwellExit(start, 0.5, Above("gripped", "grip", 0.5)), DwellExit(0.1, 0.5, SignalCondition("grip", ">", 0.0))]
    recorder.call("submit", trajectory, name="dwell", dwell_exits=exits)
    tick()
    recorder.call("take_prediction")
    for _ in range(int(rng.integers(8, 12))):
        tick({"grip": 0.0})
    after = kit.continuing_trajectory(rng, names, np.array([0.3, 0.1]), np.zeros(2), samples=6, on_grid=True)
    at_s = {"inside": 0.3, "on_the_end": 0.5, "after": 0.65, "next_tick": None, "none": None,
            "at_the_start": 0.1, "a_tick_before": 0.3}[kind]
    if kind != "none":
        recorder.call("submit", after, at_s=at_s, name="next")
    recorder.call("take_prediction")
    for index in range(30):
        tick({"grip": 1.0} if index >= 3 else {"grip": -0.2})
        recorder.call("ask_prediction", index % 2, recorder.controller.clock_s + 0.05)
    recorder.call("holds_asked")
    recorder.drain()
    ASKED.clear()
    return recorder.script()


def test_the_windows_ruler_reaches_what_it_claims():
    """The scenarios do what this file says they do (on the Python law alone): aborts inside a window and
    outside every window, dwells ended early (and a switch inside one), each refusal, a condition that raises,
    and kept predictions asked after the controller moved on."""
    seen: set[str] = set()
    for case in CASES:
        script = record(case)
        text = "\n".join(script.lines)
        for mark in ("window 0", "window 1", "deg); holding", "dwell_ended", "'bad_tolerance'",
                     "'bad_dwell_exit'", "gripper's signal is gone", "ask_prediction", "float() argument"):
            if mark in text:
                seen.add(mark)
        for line, call in zip(script.lines, script.calls, strict=True):
            if call.startswith("tick(") and "dwell_ended" in line:
                seen.add("dwell_ended")
    missing = {"window 0", "deg); holding", "dwell_ended", "'bad_tolerance'", "'bad_dwell_exit'",
               "gripper's signal is gone", "ask_prediction", "float() argument"} - seen
    assert not missing, f"no scenario reaches {sorted(missing)}"


def test_every_windows_scenario_is_green_on_a_second_python_instance():
    """Python against Python, so a red line against the C++ is the C++ and not the scenario."""
    for case in CASES:
        kit.assert_parity(record(case), PythonUnderTest, label="python again", proof=False)
    for seed in range(CONSTRUCTIONS):
        kit.assert_parity(
            record_constructions(Case("windows-construct", seed)), PythonUnderTest, label="python again", proof=False
        )
    for seed in range(2 * len(CAPS)):
        kit.assert_parity(record_dwell_cap(Case("windows-dwell-cap", seed)), PythonUnderTest, label="python again",
                          proof=False)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_the_cpp_jtc_answers_windows_dwell_exits_and_predictions_as_the_python_jtc(case):
    kit.assert_parity(record(case), cpp_class())


@pytest.mark.parametrize("seed", range(CONSTRUCTIONS))
def test_the_cpp_jtc_is_built_with_windows_and_refuses_bad_ones_as_the_python_jtc(seed):
    kit.assert_parity(record_constructions(Case("windows-construct", seed)), cpp_class())


@pytest.mark.parametrize("seed", range(2 * len(CAPS)))
def test_the_cpp_jtc_caps_a_dwell_jump_at_a_pending_switch_as_the_python_jtc(seed):
    kit.assert_parity(record_dwell_cap(Case("windows-dwell-cap", seed)), cpp_class())
