"""Seeded controller runs for tests/test_call_log.py, the ruler of `robot_controllers.controllers.call_log`.

Not a test module (pytest does not collect it). It holds what the tests drive a controller with and how they write
down what the caller saw, and nothing that depends on the module under test: every run takes "a controller" and
does not know whether it was handed the real one or the logging proxy around it. That is the point of the first
test (transparency): the same function, the same seed, with and without the proxy.

The trajectories are built the way the repository's own tests build them (tests/test_branching_jtc.py:
`trajectory_from`, `cruise`, `brake_from`, `regrasp_plan`).

Run as a script it logs both seeded runs into a folder, so the determinism test can do that in two separate
processes:  python call_log_scenarios.py <seed> <folder>
"""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

from robot_controllers.controllers import Branch, BranchingJointTrajectoryController, SpliceError, Trigger
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

JOINTS = ("shoulder", "elbow")
PERIOD_S = 0.01
TICKS = 2000
TICK_ONLY_TICKS = 600
EMPTY_HAND = SignalCondition("gripper_width_m", "<", 0.004)
MEASUREMENT_NOISE_RAD = 1e-4


# --- what the caller saw, as text that changes with any bit ------------------------------------------


def written(value: Any) -> str:
    """`value` as text in which every float is float.hex(): two values give the same text only when they are the
    same to the last bit. The tests' own recorder; it shares no code with the call log it checks."""
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value)
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, np.bool_):
        return repr(bool(value))
    if isinstance(value, np.integer):
        return repr(int(value))
    if isinstance(value, np.ndarray):
        numbers = ",".join(float(number).hex() for number in value.ravel())
        return f"array{value.shape}[{numbers}]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key!r}: {written(value[key])}" for key in sorted(value)) + "}"
    if dataclasses.is_dataclass(value):
        parts = (f"{item.name}={written(getattr(value, item.name))}" for item in dataclasses.fields(value))
        return f"{type(value).__name__}({', '.join(parts)})"
    if isinstance(value, (tuple, list)):
        return f"{type(value).__name__}({', '.join(written(item) for item in value)})"
    raise TypeError(f"the recorder does not know how to write a {type(value).__name__}")


@dataclass
class Run:
    """What one seeded run did and what its caller saw."""

    seen: list[str] = field(default_factory=list)  # every answer and every readable state, through `written`
    calls: list[str] = field(default_factory=list)  # method names in call order; a drain that came back empty is left out
    returned: list[tuple[str, Any]] = field(default_factory=list)  # (method, the object it handed back or raised)
    exchanges: list[tuple[JointState, float, Any, Any]] = field(default_factory=list)  # per tick: measured, dt, signals, command (None = refused)
    after_tick: list[dict[str, Any]] = field(default_factory=list)  # the readable state right after each tick
    drained: list[list[Any]] = field(default_factory=list)  # the events of each drain that returned any

    def saw(self, label: str, *values: Any) -> None:
        self.seen.append(f"{label}: " + "; ".join(written(value) for value in values))

    def answers(self, method: str) -> list[Any]:
        return [value for name, value in self.returned if name == method]

    def event_kinds(self) -> list[str]:
        return [event.kind for events in self.drained for event in events]


def ask(run: Run, controller: Any, method: str, *arguments: Any, **named: Any) -> Any:
    """Call `controller.method(...)`, note the call and write down what came back."""
    run.calls.append(method)
    answer = getattr(controller, method)(*arguments, **named)
    run.returned.append((method, answer))
    run.saw(method, answer)
    return answer


def read_state(controller: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: getattr(controller, name) for name in names}


# --- trajectories (the recipes of tests/test_branching_jtc.py) ---------------------------------------


def sample_times(duration_s: float, step_s: float = PERIOD_S) -> np.ndarray:
    return np.round(np.arange(0.0, duration_s + step_s / 2, step_s), 12)


def trajectory_from(motion: Callable[[float], tuple[Any, Any]], duration_s: float) -> JointTrajectory:
    """Sample `motion(time_s) -> (positions, velocities)` on [0, duration_s]."""
    positions, velocities = zip(*(motion(float(time_s)) for time_s in sample_times(duration_s)), strict=True)
    return JointTrajectory(
        t=sample_times(duration_s),
        joint_names=JOINTS,
        positions=np.array(positions),
        velocities=np.array(velocities),
    )


def cruise(speed: float = 0.5, start: float = 0.0, duration_s: float = 2.0) -> JointTrajectory:
    """Shoulder at constant speed from `start`, elbow still at 0.2 rad."""
    return trajectory_from(lambda time_s: ((start + speed * time_s, 0.2), (speed, 0.0)), duration_s)


def braking_from(position: Any, velocity: Any, duration_s: float = 1.0) -> JointTrajectory:
    """Starts at (position, velocity), one value per joint, and brakes to rest with constant deceleration."""
    position, velocity = np.asarray(position, dtype=float), np.asarray(velocity, dtype=float)
    deceleration = velocity / duration_s
    return trajectory_from(
        lambda time_s: (
            position + velocity * time_s - 0.5 * deceleration * time_s * time_s,
            velocity - deceleration * time_s,
        ),
        duration_s,
    )


def swing(duration_s: float = 4.0) -> JointTrajectory:
    """Shoulder swinging, elbow drifting, with accelerations and feed-forward effort: every array a trajectory
    can carry is in it, and none of them is constant."""
    times = sample_times(duration_s)
    positions = np.stack([0.3 * np.sin(1.7 * times), 0.2 - 0.05 * times * times], axis=1)
    velocities = np.stack([0.51 * np.cos(1.7 * times), -0.1 * times], axis=1)
    accelerations = np.stack([-0.867 * np.sin(1.7 * times), np.full_like(times, -0.1)], axis=1)
    effort = np.stack([1.2 * np.cos(0.9 * times), 0.4 + 0.1 * times], axis=1)
    return JointTrajectory(
        t=times,
        joint_names=JOINTS,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        effort=effort,
    )


def pick_plan() -> ConditionalJointTrajectory:
    """A cruise with a camera trigger (with a payload) at 0.25 s, an empty-hand regrasp decision at 1.0 s and a
    release trigger at 1.5 s: tests/test_branching_jtc.py's `regrasp_plan`, plus the payload."""
    nominal = cruise()
    bottom = nominal.joint_state_at(1.0)
    regrasp = braking_from(bottom.position, bottom.velocity)
    return ConditionalJointTrajectory(
        trajectory=nominal,
        triggers=(
            TrajectoryTrigger(0.25, "camera", {"exposure_s": 0.004, "frames": 2}),
            TrajectoryTrigger(1.5, "release"),
        ),
        branches=(
            TrajectoryBranch("regrasp@bottom", 1.0, EMPTY_HAND, ConditionalJointTrajectory.plain(regrasp)),
        ),
    )


def hand_is_wide_open(state: JointState, signals: Mapping[str, float]) -> bool:
    """A callable guard (the controller's in-process `Branch`), false throughout these runs."""
    return signals.get("gripper_width_m", 0.0) > 0.05


# --- the seeded runs ---------------------------------------------------------------------------------


def seeded_dt(rng: np.random.Generator, tick_number: int) -> float:
    """A jittered control period; every 97th tick comes three periods late and every 211th has dt = 0."""
    jitter = float(rng.uniform(-0.2, 0.2))  # drawn every tick, so the stream does not depend on the branch taken
    if tick_number % 211 == 210:
        return 0.0
    if tick_number % 97 == 96:
        return 3 * PERIOD_S
    return PERIOD_S * (1.0 + jitter)


def measured_near(commanded: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The plant of these runs: the arm is where it was last commanded, plus sensor noise. WHY closed like
    this: a proxy that changed one command would change every state after it, so the run would show it."""
    return commanded + rng.normal(0.0, MEASUREMENT_NOISE_RAD, size=len(commanded))


JTC_STATE = ("status", "clock_s", "active_name", "time_remaining_s", "pending")
BRANCHING_STATE = ("status", "clock_s", "time_s", "active")
TICK_ONLY_STATE = ("status", "clock_s")


def jtc_controller() -> JointTrajectoryController:
    config = JointTrajectoryConfig(
        max_effort_nm=(3.0, 2.0),
        continuity_tol_rad=0.05,
        continuity_tol_rad_s=0.5,
        start_tolerance_rad=0.2,
        blend_s=0.05,
    )
    return JointTrajectoryController(swing(), config)


def submit_from_prediction(run: Run, controller: Any, *, lead_s: float, name: str) -> None:
    """Ask what will be commanded `lead_s` from now and submit a trajectory that starts exactly there."""
    at_s = controller.clock_s + lead_s
    predicted = ask(run, controller, "predicted_state", at_s)
    ask(run, controller, "submit", braking_from(predicted.position, predicted.velocity), at_s=at_s, name=name)


def jtc_run(controller: Any, seed: int, ticks: int = TICKS) -> Run:
    """The plain JointTrajectoryController through 2000 jittered ticks: a blended submit that activates, one that
    is replaced while pending, a cancel_pending that drops one and one that finds none, a submit refused as in
    the past, a submit for the next tick checked against the measured state, a replace_input, and every tick's
    events drained."""
    rng = np.random.default_rng(seed)
    run = Run()
    commanded = np.array(controller.trajectory.positions[0], dtype=float)
    for tick_number in range(ticks):
        dt = seeded_dt(rng, tick_number)
        measured = JointState(name=JOINTS, position=measured_near(commanded, rng), velocity=np.zeros(2))
        if tick_number == 300:
            submit_from_prediction(run, controller, lead_s=0.5, name="second")
        elif tick_number == 700:
            submit_from_prediction(run, controller, lead_s=0.4, name="third")
        elif tick_number == 710:
            submit_from_prediction(run, controller, lead_s=0.3, name="third_again")
        elif tick_number in (720, 721):
            ask(run, controller, "cancel_pending")
        elif tick_number == 1000:
            ask(run, controller, "submit", cruise(), at_s=controller.clock_s - 0.1, name="too_late")
        elif tick_number == 1200:
            fourth = braking_from(commanded, (0.4, -0.2), duration_s=3.0)
            ask(run, controller, "submit", fourth, name="fourth", measured=measured)
        elif tick_number == 1700:
            ask(run, controller, "replace_input", cruise(start=float(commanded[0])))
        run.calls.append("tick")
        command, extra = controller.tick(measured, dt)
        state = read_state(controller, JTC_STATE)
        events = controller.drain_events()
        if events:
            run.calls.append("drain_events")
            run.drained.append(events)
        run.exchanges.append((measured, dt, None, command))
        run.after_tick.append(state)
        run.saw(f"tick {tick_number}", command, extra, state, events)
        commanded = np.array(command.position, dtype=float)
    return run


def branching_controller() -> BranchingJointTrajectoryController:
    return BranchingJointTrajectoryController(config=JointTrajectoryConfig(max_effort_nm=2.5))


def branching_run(controller: Any, seed: int, ticks: int = TICKS) -> Run:
    """The BranchingJointTrajectoryController through 2000 jittered ticks with signals: idle ticks, a load of a
    plan message (a trigger with a payload fires, the empty-hand branch is taken, the later trigger is dropped),
    a callable branch armed and declined, a message branch armed and disarmed, a splice planned from the
    predicted state and acceleration, a splice refused as in the past (SpliceError), a load with a callable-side
    Trigger, a replace_input, and a second plan whose branch is declined."""
    rng = np.random.default_rng(seed)
    run = Run()
    commanded = np.array([0.0, 0.2])
    plan = pick_plan()
    for tick_number in range(ticks):
        dt = seeded_dt(rng, tick_number)
        measured = JointState(name=JOINTS, position=measured_near(commanded, rng), velocity=np.zeros(2))
        hand_is_empty = 60 <= tick_number < 1000
        width_m = (0.001 if hand_is_empty else 0.02) + float(rng.normal(0.0, 1e-5))
        signals = {"vacuum_kpa": 12.0, "gripper_width_m": width_m}
        if tick_number == 10:
            ask(run, controller, "load", plan, name="pick")
        elif tick_number == 40:
            inspect_from = plan.trajectory.joint_state_at(0.6)
            inspect = braking_from(inspect_from.position, inspect_from.velocity)
            ask(run, controller, "arm_branch", Branch(name="inspect", at_s=0.6, guard=hand_is_wide_open, trajectory=inspect))
        elif tick_number == 50:
            top = plan.trajectory.joint_state_at(1.5)
            regrasp_at_top = ConditionalJointTrajectory.plain(braking_from(top.position, top.velocity, 0.4))
            high_vacuum = SignalCondition("vacuum_kpa", ">", 50.0)
            ask(run, controller, "arm_branch", TrajectoryBranch("regrasp@top", 1.5, high_vacuum, regrasp_at_top))
        elif tick_number in (55, 56):
            ask(run, controller, "disarm", "regrasp@top")
        elif tick_number == 150:
            at_s = controller.clock_s + 0.3
            start = ask(run, controller, "predicted_state", at_s)
            ask(run, controller, "predicted_accel", at_s)
            stop = ConditionalJointTrajectory(
                trajectory=braking_from(start.position, start.velocity),
                triggers=(TrajectoryTrigger(0.0, "stopping"),),
            )
            ask(run, controller, "splice", stop, at_s=at_s, name="next_pick")
        elif tick_number == 160:
            run.calls.append("splice")
            try:
                controller.splice(cruise(), at_s=controller.clock_s - 0.2, name="too_late")
            except SpliceError as error:
                run.returned.append(("splice", error))
                run.saw("splice refused", type(error).__name__, str(error))
        elif tick_number == 400:
            second = cruise(start=float(commanded[0]))
            camera = Trigger(0.3, "camera", {"exposure_s": 0.002})
            ask(run, controller, "load", second, name="second_pick", triggers=(camera,))
        elif tick_number == 700:
            ask(run, controller, "replace_input", cruise())
        elif tick_number == 1200:
            ask(run, controller, "load", pick_plan(), name="third_pick")
        run.calls.append("tick")
        command, extra = controller.tick(measured, dt, signals)
        state = read_state(controller, BRANCHING_STATE)
        events = controller.drain_events()
        if events:
            run.calls.append("drain_events")
            run.drained.append(events)
        run.exchanges.append((measured, dt, signals, command))
        run.after_tick.append(state)
        run.saw(f"tick {tick_number}", command, extra, state, events)
        commanded = np.array(command.position, dtype=float)
    return run


def tick_only_controller(controller_class: type) -> Any:
    """Either language's joint trajectory controller, built the same way, with the path-tolerance guard on."""
    return controller_class(swing(), JointTrajectoryConfig(max_effort_nm=(3.0, 2.0), path_tolerance_rad=0.5))


def tick_only_run(
    controller: Any, seed: int, ticks: int = TICK_ONLY_TICKS, *, shift_measured_at: int | None = None
) -> Run:
    """tick and replace_input alone (what the C++ twin has on this branch): a replace_input mid-run, a
    measurement far off the path that aborts into the latched hold, a replace_input that recovers from it, a
    tick refused for a NaN dt, and the hold at the end.

    `shift_measured_at` moves one joint of that tick's MEASURED position by one ULP: a change of input the
    controller does not answer to (its command comes from the trajectory)."""
    rng = np.random.default_rng(seed)
    run = Run()
    commanded = np.array(swing().positions[0], dtype=float)
    for tick_number in range(ticks):
        dt = seeded_dt(rng, tick_number)
        position = measured_near(commanded, rng)
        if tick_number in (250, 350):
            replacement = swing(duration_s=1.5)
            ask(run, controller, "replace_input", replacement)
            position = position - commanded + replacement.positions[0]  # the arm starts where the new one does
        if tick_number == 300:
            position = position + 0.9
        if tick_number == 450:
            dt = math.nan
        if tick_number == shift_measured_at:
            position[0] = math.nextafter(position[0], math.inf)
        measured = JointState(name=JOINTS, position=position, velocity=np.zeros(2))
        run.calls.append("tick")
        try:
            command, extra = controller.tick(measured, dt)
        except ValueError as error:
            command, extra = None, {}
            run.returned.append(("tick", error))
            run.saw(f"tick {tick_number} refused", type(error).__name__, str(error))
        state = read_state(controller, TICK_ONLY_STATE)
        run.exchanges.append((measured, dt, None, command))
        run.after_tick.append(state)
        run.saw(f"tick {tick_number}", command, extra, state)
        if command is not None:
            commanded = np.array(command.position, dtype=float)
    return run


class OneUlpOnOneCommand:
    """A controller whose command on one tick has joint 0's position one ULP higher, and is otherwise the
    controller it wraps: the smallest change of an output there is, which a call log must report."""

    def __init__(self, controller: Any, at_tick: int) -> None:
        object.__setattr__(self, "_controller", controller)
        object.__setattr__(self, "_at_tick", at_tick)
        object.__setattr__(self, "_ticks_so_far", 0)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._controller, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._controller, name, value)

    def tick(self, state: JointState, dt: float, *signals: Any) -> tuple[Any, Any]:
        tick_number = self._ticks_so_far
        object.__setattr__(self, "_ticks_so_far", tick_number + 1)
        command, extra = self._controller.tick(state, dt, *signals)
        if tick_number == self._at_tick:
            position = np.array(command.position, dtype=float)
            position[0] = math.nextafter(position[0], math.inf)
            command = dataclasses.replace(command, position=position)
        return command, extra


# --- two processes, one seed (the determinism test) --------------------------------------------------

SCENARIOS: dict[str, tuple[Callable[[], Any], Callable[[Any, int], Run]]] = {
    "jtc": (jtc_controller, jtc_run),
    "branching": (branching_controller, branching_run),
}


def log_both_runs(seed: int, folder: Path) -> None:
    """Log each seeded run to `<folder>/<scenario>.log` through the module under test."""
    from robot_controllers.controllers.call_log import logged

    for scenario, (build, run) in SCENARIOS.items():
        proxy = logged(build(), folder / f"{scenario}.log")
        run(proxy, seed)
        proxy.close()


if __name__ == "__main__":
    log_both_runs(int(sys.argv[1]), Path(sys.argv[2]))
