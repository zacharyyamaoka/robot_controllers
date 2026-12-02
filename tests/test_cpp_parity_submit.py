"""The C++ joint trajectory controller against the Python one, contract v2 (CONTRACT amendment 8):
`submit`, `cancel_pending`, `predicted_state`, `time_remaining_s`, `pending`, `drain_events`, `active_name`
and the opt-in blend, on top of the law tests/test_cpp_parity.py already holds it to. The same black box,
two implementations.

The ruler, written 2026-12-02 BEFORE the C++ has any of it, and read-only to whoever writes that C++: a
twin that cannot pass a scenario is reported FAIL; this file and tests/parity_kit.py are never edited to
make it pass.

Each case records one seeded, randomized scenario on `JointTrajectoryController` and replays the very same
calls on `robot_controllers.controllers.joint_trajectory_cpp.JointTrajectoryControllerCpp`. After EVERY
call the two must agree bit for bit (tests/parity_kit.py says exactly how): the ServoCommand, the returned
Submission or PredictedState, the drained TrajectoryEvents, an exception's type and message, and status,
message, clock_s, time_remaining_s, active_name, active_input, pending, which trajectory is active, and
diagnostics().

    PARITY_PROOF_DIR=/some/dir  pytest tests/test_cpp_parity_submit.py

also writes `submit-<family>-<seed>.python.txt` and `.cpp.txt` there (one line per call, floats in hex)
and compares the two files byte for byte.

What the families reach, between them (tests/test_parity_kit.py measures it against the law's source):
future-start submits that are accepted and every kind that is refused (`in_the_past`,
`discontinuous_position`, `discontinuous_velocity`, `start_far_from_measured`, `aborted`, `bad_trajectory`
in each of its forms); a start exactly ON its tolerance and one float past it; a switch time exactly on a
tick, between ticks, a round-off short of one, at the clock, and past the active end; late, zero and
irregular dt; `cancel_pending`; `replace_input` mid-run, with one pending, onto other joints, and refused;
the blend on and off, submits during a fade up to `MAX_FADES` overlapping and past it (each way a fade is
let go), a trajectory shorter than its fade; the path-tolerance abort (far, NaN and inf measurements) with
one pending, and the recovery from it; the hold at the end; 1, 2, 6, 7 and 64 joints; trajectories without
velocities, effort or accelerations, of one sample, starting late, with NaN or inf samples; a measured
state with extra joints, in another order, and missing one.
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
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController
from robot_controllers.core import Controller, Replannable, SelfReport

PERIOD_S = kit.PERIOD_S

SURFACE = kit.Surface(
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


def cpp_class() -> type:
    """The class under test, imported when a test runs so this file always collects."""
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp

    return JointTrajectoryControllerCpp


# --- how a family of scenarios is drawn ---------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """One family: how often each kind of call is made, and which parts of the config are switched on."""

    ops: Mapping[str, float]  # relative weight of each `Walk.op_<name>`
    steps: int = 70
    joints: tuple[int, ...] = (1, 2, 6, 7)
    samples: tuple[int, int] = (2, 24)  # fewest and most samples of a trajectory
    path_tolerance: float = 0.0  # chance the path guard is on
    continuity: float = 0.0  # chance each of the two continuity checks is on
    start_tolerance: float = 0.0  # chance the start check is on
    blend: float = 0.0  # chance blend_s > 0
    on_grid: float = 0.25  # chance every dt is exactly one period
    gentle: float = 0.3  # chance a trajectory moves at about 1 rad/s (else every sample is random)
    continuous: float = 0.5  # chance a timed submit is planned from predicted_state
    measured: float = 0.15  # chance a submit passes measured=
    nonfinite: float = 0.0  # chance a trajectory carries NaN or inf samples


EVERYTHING = {
    "tick": 10.0,
    "stall": 0.5,
    "bad_dt": 0.3,
    "submit": 1.4,
    "submit_offset": 0.5,
    "submit_now": 0.5,
    "submit_bad": 0.6,
    "cancel": 0.3,
    "replace": 0.4,
    "predict": 1.0,
    "jump": 0.25,
    "drain": 0.3,
    "fade_storm": 0.2,
}

FAMILIES: dict[str, Profile] = {
    # The law of amendment 2 alone: no submit. Still a v2 scenario, because every line reads the v2 status.
    "plain": Profile(
        {"tick": 10, "stall": 0.8, "bad_dt": 0.5, "replace": 0.8, "jump": 0.3, "drain": 0.3},
        path_tolerance=0.4,
        gentle=0.6,
    ),
    "timed": Profile(
        {
            "tick": 10,
            "stall": 0.6,
            "submit": 2.2,
            "submit_now": 0.4,
            "cancel": 0.4,
            "predict": 1.2,
            "replace": 0.15,
        }
    ),
    "boundary": Profile(
        {"tick": 10, "submit": 2.4, "cancel": 0.3, "predict": 0.8, "drain": 0.3}, on_grid=1.0
    ),
    "checked": Profile(
        {"tick": 10, "stall": 0.3, "submit": 1.6, "submit_offset": 1.8, "cancel": 0.3, "predict": 1.0},
        continuity=0.9,
        continuous=0.85,
    ),
    "refused": Profile(
        {
            "tick": 8,
            "submit_bad": 3.2,
            "submit": 1.0,
            "submit_now": 0.5,
            "replace": 0.5,
            "jump": 0.3,
            "bad_dt": 0.4,
        },
        continuity=0.5,
        start_tolerance=0.5,
        path_tolerance=0.3,
        gentle=0.8,
        measured=0.3,
    ),
    "measured": Profile(
        {"tick": 8, "submit_now": 2.2, "submit": 1.4, "submit_bad": 0.4, "stall": 0.5, "predict": 0.5},
        samples=(1, 6),
        start_tolerance=1.0,
        measured=0.9,
    ),
    "blend": Profile(
        {
            "tick": 10,
            "stall": 0.3,
            "submit": 2.6,
            "submit_now": 0.6,
            "cancel": 0.2,
            "predict": 1.6,
            "fade_storm": 0.4,
        },
        blend=1.0,
        continuous=0.3,
    ),
    # Blended switches faster than the blend lasts: more than MAX_FADES would overlap, so fades are let go.
    "storm": Profile(
        {"tick": 8, "fade_storm": 2.6, "submit": 0.8, "predict": 1.6, "cancel": 0.2},
        steps=40,
        blend=1.0,
        continuous=0.3,
        measured=0.0,
    ),
    "blend_guarded": Profile(
        {"tick": 10, "submit": 2.0, "submit_offset": 0.7, "submit_now": 0.4, "predict": 1.0, "jump": 0.25},
        blend=1.0,
        path_tolerance=1.0,
        continuity=0.5,
        gentle=1.0,
        continuous=0.7,
    ),
    "abort": Profile(
        {
            "tick": 8,
            "jump": 0.9,
            "submit": 1.2,
            "submit_now": 0.9,
            "replace": 0.5,
            "predict": 1.0,
            "cancel": 0.2,
            "submit_bad": 0.3,
        },
        path_tolerance=1.0,
        gentle=1.0,
        blend=0.3,
        continuous=0.8,
    ),
    "replace": Profile(
        {
            "tick": 8,
            "replace": 2.2,
            "submit": 1.6,
            "submit_now": 0.5,
            "submit_bad": 0.4,
            "predict": 0.8,
            "stall": 0.3,
        },
        continuity=0.5,
        start_tolerance=0.3,
        blend=0.3,
    ),
    "hold": Profile(
        {"tick": 10, "stall": 1.0, "submit": 1.0, "submit_now": 0.3, "predict": 1.0, "cancel": 0.2},
        samples=(1, 5),
        blend=0.4,
    ),
    "mixed": Profile(
        EVERYTHING, steps=90, path_tolerance=0.5, continuity=0.5, start_tolerance=0.5, blend=0.5, gentle=0.7
    ),
    "wide": Profile(
        EVERYTHING,
        steps=28,
        joints=(64,),
        samples=(1, 8),
        path_tolerance=0.4,
        continuity=0.5,
        start_tolerance=0.4,
        blend=0.5,
        gentle=0.7,
    ),
    "nonfinite": Profile(
        EVERYTHING, path_tolerance=0.4, continuity=0.4, start_tolerance=0.3, blend=0.4, nonfinite=0.6
    ),
}
SEEDS_PER_FAMILY = 16

NAMES = ("it's", 'say "go"', "", 7, "größer")
"""Submit names beyond s0, s1, ...: quotes (messages spell names with repr), the default, a non-string."""

BAD_SUBMITS = (
    "none",
    "string",
    "empty",
    "other_joints",
    "fewer_joints",
    "more_joints",
    "another_order",
    "past",
    "just_past",
    "nan",
    "inf",
    "minus_inf",
    "words",
    "list",
)


@dataclass(frozen=True)
class Case:
    family: str
    seed: int

    def __str__(self) -> str:
        return f"submit-{self.family}-{self.seed:02d}"


class Walk:
    """One seeded scenario: build a controller, then make `profile.steps` calls drawn by `profile.ops`."""

    def __init__(self, case: Case, profile: Profile) -> None:
        self.profile = profile
        # WHY the family in the seed: seed 3 of two families must not be the same random numbers.
        self.rng = np.random.default_rng([zlib.crc32(case.family.encode()), case.seed])
        self.recorder = kit.Recorder(str(case), JointTrajectoryController, SURFACE)
        self.names: tuple[str, ...] = ()
        self.config: JointTrajectoryConfig | None = None
        self.on_grid = False
        self.fresh = True  # the next tick is the first after an input: it samples t = 0 and adds no dt
        self.planned_dts: list[float] = []  # the dts of the next ticks, when a switch time was aimed at them
        self.last_command = None
        self.last_state: JointState | None = None
        self.submits = 0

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
        self.config = self.draw_config()
        self.new_state_layout()
        first = self.draw_trajectory()
        if self.config == JointTrajectoryConfig() and rng.random() < 0.5:
            return self.recorder.init(first).ok
        return self.recorder.init(first, self.config).ok

    def draw_config(self) -> JointTrajectoryConfig:
        rng, profile = self.rng, self.profile
        return JointTrajectoryConfig(
            path_tolerance_rad=self.per_joint(profile.path_tolerance, 0.3, 0.9),
            max_effort_nm=self.per_joint(0.6, 0.5, 5.0),
            continuity_tol_rad=self.per_joint(profile.continuity, 1e-3, 5e-3),
            continuity_tol_rad_s=self.per_joint(profile.continuity, 1e-2, 5e-2),
            start_tolerance_rad=self.per_joint(profile.start_tolerance, 5e-3, 2e-2),
            blend_s=float(rng.uniform(0.03, 0.25)) if rng.random() < profile.blend else 0.0,
        )

    def per_joint(self, chance: float, low: float, high: float) -> float | tuple[float, ...] | None:
        """A per-joint setting: off, one value for every joint, or one per joint."""
        rng = self.rng
        if rng.random() >= chance:
            return None
        if rng.random() < 0.5:
            return float(rng.uniform(low, high))
        return tuple(float(value) for value in rng.uniform(low, high, size=len(self.names)))

    def tolerance_of(self, setting: str, joint: int, otherwise: float) -> float:
        value = getattr(self.config, setting)
        if value is None:
            return otherwise
        if isinstance(value, tuple):
            return value[joint] if joint < len(value) else otherwise
        return value

    # --- inputs ---

    def draw_trajectory(self, start=None, *, names=None, joins: bool = False) -> JointTrajectory:
        """A trajectory for `names`: from (position, velocity) `start` when given, else from anywhere.
        `joins`: built so that what it commands at its own t = 0 is exactly `start`."""
        rng, profile = self.rng, self.profile
        names = self.names if names is None else names
        samples = int(rng.integers(profile.samples[0], profile.samples[1] + 1))
        begins = float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.0, 0.2), -rng.uniform(0.0, 0.05)]))
        options = dict(
            samples=samples,
            start=begins,
            on_grid=self.on_grid and rng.random() < 0.8,
            velocities=bool(rng.random() < 0.7),
            accelerations=bool(rng.random() < 0.3),
            effort=bool(rng.random() < 0.6),
        )
        if joins or (start is not None and rng.random() < 0.8):
            options.update(start=0.0, velocities=True, samples=max(samples, 2))
        if start is None and rng.random() < profile.gentle:
            count = len(names)
            start = (rng.normal(0.0, 1.0, size=count), rng.normal(0.0, 1.0, size=count))
        if start is None:
            trajectory = kit.random_trajectory(rng, names, **options)
        else:
            trajectory = kit.continuing_trajectory(rng, names, start[0], start[1], **options)
        if rng.random() < profile.nonfinite:
            trajectory = kit.with_nonfinite_samples(rng, trajectory)
        return trajectory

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
        if self.last_command is not None and self.last_command.name == self.names:
            told = self.last_command.position
        else:
            told = self.recorder.controller.trajectory.positions[0]
        return told + self.rng.normal(0.0, 0.01, size=len(self.names))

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

    def next_name(self):
        self.submits += 1
        if self.rng.random() < 0.12:
            return NAMES[int(self.rng.integers(len(NAMES)))]
        return f"s{self.submits}"

    def clock_after(self, dts: list[float]) -> float:
        """The clock after ticks with these dts, summed the way the clock sums them: the very float."""
        clock = self.recorder.controller.clock_s
        for index, dt in enumerate(dts):
            if index == 0 and self.fresh:
                continue
            clock += dt
        return clock

    def switch_time(self) -> float:
        """A switch time for a submit, on the active clock."""
        rng = self.rng
        controller = self.recorder.controller
        clock = controller.clock_s
        roll = rng.random()
        if roll < 0.30 or roll >= 0.92:
            # Exactly on a tick: plan the next ticks' dts and aim at the clock they add up to.
            self.planned_dts = [self.draw_dt() for _ in range(int(rng.integers(1, 6)))]
            on_a_tick = self.clock_after(self.planned_dts)
            # ... or 5e-10 s past it: the tick is then a round-off short of at_s and still switches.
            return on_a_tick if roll < 0.30 else on_a_tick + 5e-10
        if roll < 0.55:
            return clock + float(rng.uniform(0.0, 0.08))  # between two ticks
        if roll < 0.63:
            return clock  # at the clock itself: the earliest time that is not in the past
        if roll < 0.80:
            end = float(controller.trajectory.t[-1])
            return max(end, clock) + float(rng.uniform(0.0, 0.15))  # past the active trajectory's end
        # A time a planner writes down: a multiple of the period, a few ulps off the summed clock.
        return round(clock + PERIOD_S * int(rng.integers(1, 8)), 12)

    def measured_for(self, trajectory) -> object:
        """`measured=` for a submit: at the trajectory's first sample, off it, or not a readable state."""
        rng = self.rng
        count = len(self.names)
        usable = (
            isinstance(trajectory, JointTrajectory)
            and len(trajectory) > 0
            and trajectory.joint_names == self.names
        )
        first = np.array(trajectory.positions[0]) if usable else np.zeros(count)
        roll = rng.random()
        if roll < 0.40:
            return self.state(first + rng.uniform(-1e-3, 1e-3, size=count))
        if roll < 0.75:
            joint = int(rng.integers(count))
            factor = float(rng.choice([0.5, 0.999, 1.001, 3.0])) * float(rng.choice([-1.0, 1.0]))
            first[joint] += factor * self.tolerance_of("start_tolerance_rad", joint, 1e-2)
            return self.state(first)
        if roll < 0.85:
            return JointState(name=("wrist",), position=np.array([0.0]))  # none of the controller's joints
        if roll < 0.92:
            return "not a state"
        return self.state(first + rng.normal(0.0, 1.0, size=count))

    # --- the calls ---

    def tick(self, dt: float, state: JointState | None = None) -> None:
        rng = self.rng
        if state is None:
            # Now and then the very same state object twice (the selector's identity shortcut).
            reuse = self.last_state is not None and rng.random() < 0.08
            state = self.last_state if reuse else self.state()
        if type(dt) is float and rng.random() < 0.04:
            dt = np.float64(dt)  # a loop that measures its period with numpy
        outcome = self.recorder.call("tick", state, dt, may_raise=(ValueError,))
        if outcome.ok:
            self.last_command = outcome.value[0]
            self.fresh = False
        self.last_state = state

    def submit(self, trajectory, **options):
        rng = self.rng
        if rng.random() < 0.85:
            options["name"] = self.next_name()
        if rng.random() < self.profile.measured:
            options["measured"] = self.measured_for(trajectory)
        if type(options.get("at_s")) is float and math.isfinite(options["at_s"]) and rng.random() < 0.06:
            options["at_s"] = np.float64(options["at_s"])
        return self.recorder.call("submit", trajectory, **options)

    def op_tick(self) -> None:
        self.tick(self.next_dt())

    def op_stall(self) -> None:
        self.tick(
            1 if self.rng.random() < 0.1 else float(self.rng.uniform(0.05, 0.4))
        )  # 1: an int, a whole second

    def op_bad_dt(self) -> None:
        self.tick([math.nan, -0.001, math.inf, -math.inf, -5e-324][int(self.rng.integers(5))])

    def op_submit(self) -> None:
        """A submit for a time ahead: planned from the prediction there, or from anywhere."""
        rng, recorder = self.rng, self.recorder
        at_s = self.switch_time()
        if recorder.controller.pending is not None and rng.random() < 0.4:
            recorder.call("cancel_pending")
        start = None
        if rng.random() < self.profile.continuous:
            predicted = recorder.call("predicted_state", at_s).value
            start = (predicted.position, predicted.velocity)
        self.submit(self.draw_trajectory(start), at_s=at_s)

    def op_submit_offset(self) -> None:
        """A submit that starts a set fraction of the continuity tolerance off the prediction, on one joint:
        just inside, on it, just outside."""
        rng, recorder = self.rng, self.recorder
        at_s = self.switch_time()
        if recorder.controller.pending is not None and rng.random() < 0.6:
            recorder.call("cancel_pending")
        predicted = recorder.call("predicted_state", at_s).value
        position, velocity = np.array(predicted.position), np.array(predicted.velocity)
        joint = int(rng.integers(len(self.names)))
        factor = float(rng.choice([0.5, 0.999, 1.0, 1.001, 3.0])) * float(rng.choice([-1.0, 1.0]))
        if rng.random() < 0.5:
            position[joint] += factor * self.tolerance_of("continuity_tol_rad", joint, 2e-3)
        else:
            velocity[joint] += factor * self.tolerance_of("continuity_tol_rad_s", joint, 2e-2)
        self.submit(self.draw_trajectory((position, velocity), joins=True), at_s=at_s)

    def op_submit_now(self) -> None:
        """A submit for the next tick (at_s None, given or left out)."""
        rng, recorder = self.rng, self.recorder
        start = None
        if rng.random() < 0.5:
            predicted = recorder.call("predicted_state", recorder.controller.clock_s).value
            start = (predicted.position, predicted.velocity)
        trajectory = self.draw_trajectory(start)
        if rng.random() < 0.5:
            self.submit(trajectory)
        else:
            self.submit(trajectory, at_s=None)

    def op_submit_bad(self) -> None:
        """A submit the controller has to refuse, as data."""
        rng = self.rng
        clock = self.recorder.controller.clock_s
        count = len(self.names)
        kind = BAD_SUBMITS[int(rng.integers(len(BAD_SUBMITS)))]
        trajectory: object = None
        at_s: object = clock + float(rng.uniform(0.0, 0.1))
        if kind == "string":
            trajectory = "not a trajectory"
        elif kind == "empty":
            trajectory = JointTrajectory(t=[], joint_names=self.names, positions=np.zeros((0, count)))
        elif kind == "other_joints" or (kind == "another_order" and count == 1):
            trajectory = self.draw_trajectory(names=tuple(f"other_{index}" for index in range(count)))
        elif kind == "fewer_joints" and count > 1:
            trajectory = self.draw_trajectory(names=self.names[:-1])
        elif kind in ("more_joints", "fewer_joints"):
            trajectory = self.draw_trajectory(names=(*self.names, "one_more"))
        elif kind == "another_order":
            trajectory = self.draw_trajectory(names=self.names[::-1])
        elif kind != "none":
            trajectory = self.draw_trajectory()
            at_s = {
                "past": clock - float(rng.uniform(1e-6, 0.3)),
                "just_past": math.nextafter(clock, -math.inf),
                "nan": math.nan,
                "inf": math.inf,
                "minus_inf": -math.inf,
                "words": "soon",
                "list": [0.5],
            }[kind]
        if kind in ("none", "string", "empty", "other_joints") and rng.random() < 0.3:
            self.submit(trajectory)  # refused for the next tick too
        else:
            self.submit(trajectory, at_s=at_s)

    def op_fade_storm(self) -> None:
        """Blended switches faster than the blend lasts: a burst of them a tick apart, a pause, one more.
        With `MAX_FADES` fades still running the last one lets a fade go: the newest trajectory when the
        pause was short (it had hardly come in), everything under it when the pause was long. With the blend
        off these are plain switches."""
        rng, recorder = self.rng, self.recorder
        blend_s = self.config.blend_s
        burst_dt = min(PERIOD_S, blend_s / 10.0) if blend_s > 0.0 else PERIOD_S
        for _ in range(int(rng.integers(3, 8))):
            if rng.random() < 0.5:
                self.submit(self.draw_trajectory())
            else:
                self.submit(self.draw_trajectory(), at_s=recorder.controller.clock_s)
            self.tick(PERIOD_S if self.on_grid else float(burst_dt * rng.uniform(0.2, 1.0)))
        # The pause: anywhere up to past the blend, or (half the time) aimed at its second half, where the
        # newest trajectory has mostly come in while the fades under it still run.
        pause_s = blend_s * float(rng.uniform(0.0, 1.1) if rng.random() < 0.5 else rng.uniform(0.5, 0.8))
        for _ in range(min(int(pause_s / PERIOD_S), 30)):
            self.tick(PERIOD_S)
        self.submit(self.draw_trajectory())
        if rng.random() < 0.6:  # the prediction of a switch that will let a fade go
            ahead = float(rng.uniform(0.0, max(blend_s, 0.02)))
            recorder.call("predicted_state", recorder.controller.clock_s + ahead)
        self.tick(self.next_dt())
        ahead = float(rng.uniform(0.0, max(blend_s, 0.02)))
        recorder.call("predicted_state", recorder.controller.clock_s + ahead)

    def op_cancel(self) -> None:
        self.recorder.call("cancel_pending")

    def op_replace(self) -> None:
        """`replace_input`: usually accepted, sometimes onto other joints, sometimes not a trajectory."""
        rng, recorder = self.rng, self.recorder
        roll = rng.random()
        if roll < 0.07:
            recorder.call("replace_input", None, may_raise=(TypeError,))
            return
        if roll < 0.12:
            recorder.call("replace_input", "not a trajectory", may_raise=(TypeError,))
            return
        if roll < 0.17:
            empty = JointTrajectory(t=[], joint_names=self.names, positions=np.zeros((0, len(self.names))))
            recorder.call("replace_input", empty, may_raise=(ValueError,))
            return
        names = self.names
        if roll < 0.35:
            names = kit.joint_names(int(rng.choice(self.profile.joints)))
        # ValueError: a per-joint max_effort_nm or path_tolerance_rad sized for the joints before.
        outcome = recorder.call("replace_input", self.draw_trajectory(names=names), may_raise=(ValueError,))
        if outcome.ok:
            self.fresh = True
            self.planned_dts.clear()
            self.last_command = None
            if names != self.names:
                self.names = names
                self.new_state_layout()

    def op_predict(self) -> None:
        rng = self.rng
        controller = self.recorder.controller
        clock = controller.clock_s
        end = float(controller.trajectory.t[-1])
        times: list[object] = [
            clock,
            clock + float(rng.uniform(0.0, 0.3)),
            float(rng.uniform(-0.1, end + 0.2)),
            end,
            end - 1e-10,  # inside the end tolerance
            math.inf,
            -math.inf,
            0,
            np.float64(clock + 0.01),
        ]
        pending = controller.pending
        if pending is not None and pending[1] is not None:
            # Around the pending switch: before it, on it, and into the pending trajectory (and its fade).
            times += [
                pending[1],
                math.nextafter(pending[1], -math.inf),
                pending[1] + float(rng.uniform(0.0, 0.3)),
            ] * 2
        self.recorder.call("predicted_state", times[int(rng.integers(len(times)))])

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
        """The scenario's last call: a tick whose state lacks one of the controller's joints (KeyError).
        Compared by the exception alone: CONTRACT amendment 2 item 5 lets the two differ in what is left."""
        names = self.names[:-1] or ("gripper",)
        state = JointState(name=names, position=np.zeros(len(names)))
        self.recorder.call_last("tick", state, PERIOD_S, may_raise=(KeyError,))


# --- scenarios that are not walks ----------------------------------------------------------------------


def record_construction(case: Case) -> kit.Script:
    """`JointTrajectoryController(trajectory, config)` in each way it is built or refuses to be built."""
    rng = np.random.default_rng([zlib.crc32(b"construct"), case.seed])
    recorder = kit.Recorder(str(case), JointTrajectoryController, SURFACE)
    names = kit.joint_names(3)
    trajectory = kit.random_trajectory(rng, names, samples=6)
    two = (0.5, 0.25)  # a per-joint setting for two joints, on a three-joint trajectory
    wide = kit.joint_names(64)
    builds = [
        ((trajectory,), {}, ()),
        ((trajectory, None), {}, ()),
        ((trajectory,), {"config": JointTrajectoryConfig(max_effort_nm=2.0, blend_s=0.1)}, ()),
        ((None,), {}, (TypeError,)),
        (("not a trajectory",), {}, (TypeError,)),
        ((JointTrajectory(t=[], joint_names=names, positions=np.zeros((0, 3))),), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(max_effort_nm=two)), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(path_tolerance_rad=two)), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(continuity_tol_rad=two)), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(continuity_tol_rad_s=two)), {}, (ValueError,)),
        ((trajectory, JointTrajectoryConfig(start_tolerance_rad=two)), {}, (ValueError,)),
        (
            (
                kit.random_trajectory(rng, wide, samples=3),
                JointTrajectoryConfig(
                    path_tolerance_rad=tuple(float(v) for v in rng.uniform(5.0, 9.0, size=64)),
                    max_effort_nm=tuple(float(v) for v in rng.uniform(0.5, 5.0, size=64)),
                    continuity_tol_rad=tuple(float(v) for v in rng.uniform(1e-3, 5e-3, size=64)),
                    continuity_tol_rad_s=1e-2,
                    start_tolerance_rad=tuple(float(v) for v in rng.uniform(5e-3, 2e-2, size=64)),
                    blend_s=0.05,
                ),
            ),
            {},
            (),
        ),
    ]
    args, kwargs, may_raise = builds[case.seed]
    if recorder.init(*args, may_raise=may_raise, **kwargs).ok:
        recorder.read("config")
        state = kit.measured_state(args[0].joint_names, np.zeros(args[0].n_joints))
        for dt in (PERIOD_S, 0.013, 0.0):
            recorder.call("tick", state, dt)
        recorder.call("predicted_state", 0.02)
        recorder.drain()
    return recorder.script()


CONSTRUCTIONS = 12

INCLUSIVE = (
    "continuity_tol_rad",
    "continuity_tol_rad per joint",
    "continuity_tol_rad_s",
    "start_tolerance_rad",
)
"""The checks of `record_inclusive`, each once with the error ON its tolerance and once one float past it."""


def record_inclusive(case: Case) -> kit.Script:
    """A submit whose start is off by EXACTLY its tolerance (accepted: every check is `error <= tolerance`),
    or whose tolerance is one float smaller than its error (refused). A twin that compares with `<`, or that
    computes the error one ULP differently, answers the other way.

    WHY a probe: the tolerance must equal the error bit for bit, and the error is only known once the
    controller's prediction is. So a controller without the check is given the same ticks first, the
    tolerance is set to the error it implies, and the controller under test is built with that.
    """
    rng = np.random.default_rng([zlib.crc32(b"inclusive"), case.seed])
    recorder = kit.Recorder(str(case), JointTrajectoryController, SURFACE)
    check = INCLUSIVE[case.seed % len(INCLUSIVE)]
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

    probe = JointTrajectoryController(first)
    for dt in dts:
        probe.tick(state, dt)
    at_s = probe.clock_s + float(rng.uniform(0.0, 0.05))
    predicted = probe.predicted_state(at_s)
    position, velocity = np.array(predicted.position), np.array(predicted.velocity)
    options: dict = {"at_s": at_s, "name": "on the tolerance" if on_the_tolerance else "one float past it"}
    if check == "start_tolerance_rad":
        measured = position.copy()
        measured[joint] -= offset
        error = float(abs(position[joint] - measured[joint]))  # the law's own subtraction: start - measured
        options["measured"] = kit.measured_state(names, measured)
    elif check == "continuity_tol_rad_s":
        velocity[joint] += offset
        error = float(abs(velocity[joint] - predicted.velocity[joint]))
    else:
        position[joint] += offset
        error = float(abs(position[joint] - predicted.position[joint]))
    tolerance = error if on_the_tolerance else math.nextafter(error, 0.0)
    setting: float | tuple[float, ...] = tolerance
    if check.endswith("per joint"):
        setting = tuple(
            tolerance if index == joint else float(rng.uniform(0.0, 1.0)) for index in range(count)
        )
    config = JointTrajectoryConfig(**{check.split()[0]: setting})
    start = kit.continuing_trajectory(rng, names, position, velocity, samples=int(rng.integers(2, 10)))

    recorder.init(first, config)
    for dt in dts:
        recorder.call("tick", state, dt)
    answer = recorder.call("submit", start, **options).value
    # The scenario is on the boundary by construction; were it not, it would not be this scenario.
    assert answer.accepted is on_the_tolerance, (str(case), answer)
    for _ in range(8):
        recorder.call("tick", state, PERIOD_S)
    recorder.drain()
    return recorder.script()


def record_backlog(case: Case) -> kit.Script:
    """More events than `drain_events` keeps between two calls (1024): the newest are the ones kept."""
    rng = np.random.default_rng([zlib.crc32(b"backlog"), case.seed])
    recorder = kit.Recorder(str(case), JointTrajectoryController, SURFACE)
    names = kit.joint_names(2)
    recorder.init(kit.random_trajectory(rng, names, samples=4))
    state = kit.measured_state(names, np.zeros(2))
    recorder.call("tick", state, PERIOD_S)
    for index in range(1024 + 10):
        recorder.call("submit", None, name=f"bad{index}")
    recorder.call("tick", state, PERIOD_S)
    recorder.drain()
    recorder.drain()
    return recorder.script()


CASES = [
    *(Case(family, seed) for family in FAMILIES for seed in range(SEEDS_PER_FAMILY)),
    *(Case("inclusive", seed) for seed in range(SEEDS_PER_FAMILY)),
    *(Case("construct", seed) for seed in range(CONSTRUCTIONS)),
    Case("backlog", 0),
]


def record(case: Case) -> kit.Script:
    """The scenario of `case`, recorded on the Python JTC."""
    if case.family == "inclusive":
        return record_inclusive(case)
    if case.family == "construct":
        return record_construction(case)
    if case.family == "backlog":
        return record_backlog(case)
    return Walk(case, FAMILIES[case.family]).run()


# --- the tests ----------------------------------------------------------------------------------------


def test_the_cpp_jtc_has_the_whole_surface_of_the_python_jtc():
    """Same public names, the same properties, the same parameters and defaults on every call."""
    candidate = cpp_class()
    differences = kit.surface_differences(JointTrajectoryController, candidate)
    assert not differences, f"{candidate.__name__}: " + "; ".join(differences)
    trajectory = kit.random_trajectory(np.random.default_rng(0), kit.joint_names(2), samples=5)
    built = candidate(trajectory)
    missing = kit.attribute_differences(JointTrajectoryController(trajectory), built)
    assert not missing, f"a built {candidate.__name__} has no attribute " + ", ".join(missing)
    assert isinstance(built, Controller) and isinstance(built, Replannable) and isinstance(built, SelfReport)


def test_the_cpp_jtc_is_built_and_refuses_to_be_built_as_the_python_jtc():
    """The constructions, one scenario (and one pair of proof files) each, in one test. WHY one test: five
    of them are refusals the first C++ twin already gives, and no test of this file is to pass before the
    v2 twin exists."""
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
def test_the_cpp_jtc_answers_every_call_as_the_python_jtc(case):
    candidate = cpp_class()
    kit.assert_parity(record(case), candidate)
