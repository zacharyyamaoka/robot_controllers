"""The ruler that holds a C++ twin of a Python controller to it, bit for bit, on every call.

Written BEFORE the C++ exists (2026-12-02) and read-only to whoever writes it: a twin that cannot pass a
scenario is reported FAIL; these files are never edited to make it pass. The Python law is the reference.

Zach, 2026-12-02: "For me success here looks like its the same. for the same inputs we get the same outputs,
and its faster!"

How it works:

1. A scenario is ordinary Python driving the REFERENCE (Python) controller through a `Recorder`. Every call
   becomes one `Step` (the inputs) and one transcript line (the inputs, the output, and what the controller
   shows afterwards). The scenario may read the reference's answers to plan its next call (a trajectory that
   starts at `predicted_state(at_s)`), so the script is fixed once it is recorded.
2. `assert_parity(script, candidate)` replays the very same steps, the same objects, on the candidate and
   compares its line with the reference's right after EVERY call.
3. A line is `name(inputs) -> output | what the controller shows afterwards`. Every float is written by
   `float.hex()`, so two lines are equal exactly when every float64 has the same bytes, with one allowance:
   any NaN equals any NaN (`float.hex` writes them all as `nan`), which is what tests/test_cpp_parity.py's
   `both_nan` rule already allows. -0.0 and 0.0 are different. Types count too: an int is not a float, a
   numpy scalar is not a Python one, a float32 array is not a float64 one, a list is not a tuple, and a class
   with the right name from another module is not the class.
4. With the environment variable `PARITY_PROOF_DIR` set, each scenario also writes `<case>.python.txt` and
   `<case>.cpp.txt` there, and the test then asserts the two FILES are byte-identical, naming the first line
   that differs. Without it nothing is written.

What a line holds after the `|`: every public attribute the `Surface` lists, `diagnostics()` (without the two
keys CONTRACT amendment 2 lets a C++ twin add, `implementation` and `law_cpu_ns`), each guard the call ran
with what it was given, and whether the commands returned by earlier calls still hold the bytes they had
(`earlier_commands_unchanged`: a twin that hands out views of one reused output buffer goes red here).

One allowance, taken from CONTRACT amendment 2 item 5 ("a state missing one of the trajectory's joints
raises the same KeyError, but before the clock advances; the Python law advances first"): such a tick is only
ever a scenario's LAST call (`Recorder.call_last`), and only its exception is compared, not the state after.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.std import Header
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

from robot_controllers.controllers._sampling import TrajectorySampler
from robot_controllers.controllers._switching import sample_held
from robot_controllers.controllers.branching_jtc import Branch, ControllerEvent, SignalGuard, Trigger
from robot_controllers.controllers.joint_trajectory import (
    JointTrajectoryConfig,
    PredictedState,
    Submission,
    TrajectoryEvent,
)

PROOF_ENV = "PARITY_PROOF_DIR"
PERIOD_S = 0.01
UNRENDERABLE = "<?"
"""How a value the ruler has no spelling for starts. The reference must never produce one (`Recorder` raises);
a candidate that does differs from the reference there."""

CPP_ONLY_DIAGNOSTICS = ("implementation", "law_cpu_ns")
"""CONTRACT amendment 2 item 3: a C++ twin's `diagnostics()` adds these two. `law_cpu_ns` is a measurement, so
neither is compared; every other key is."""

# The classes a line may name by their short name. WHY by identity: `Submission` from any other module is a
# different class to every caller that imports this one, so it is spelled with its module and differs.
_SHORT_NAMES: dict[type, str] = {
    cls: cls.__name__
    for cls in (
        Branch,
        ConditionalJointTrajectory,
        ControllerEvent,
        Header,
        JointState,
        JointTrajectoryConfig,
        PredictedState,
        ServoCommand,
        SignalCondition,
        SignalGuard,
        Submission,
        TrajectoryBranch,
        TrajectoryEvent,
        TrajectoryTrigger,
        Trigger,
    )
}
_TRAJECTORY_FIELDS = ("joint_names", "t", "positions", "velocities", "accelerations", "effort")
"""What a controller reads of a JointTrajectory, so what a line spells of one."""


# --- one spelling for every value ---------------------------------------------------------------------


class Labels:
    """T0, T1, ... for the trajectories of one scenario, by identity.

    A trajectory is spelled out in full the first time a call takes it and by its label afterwards, so
    `trajectory=T3` after a call says WHICH trajectory the controller holds, not only an equal one.
    """

    def __init__(self) -> None:
        self._labels: dict[int, str] = {}
        self._alive: list[JointTrajectory] = []  # keeps every labelled trajectory alive, so no id is reused
        self._spelled_out: set[str] = set()

    def introduce(self, trajectory: JointTrajectory) -> str:
        """A trajectory given to a call: `T3=JointTrajectory(...)` the first time, `T3` after that."""
        label = self._labels.get(id(trajectory))
        if label is None:
            label = f"T{len(self._alive)}"
            self._labels[id(trajectory)] = label
            self._alive.append(trajectory)
        if label in self._spelled_out:
            return label
        self._spelled_out.add(label)
        fields = ", ".join(
            f"{name}={render(getattr(trajectory, name), self, inputs=True)}" for name in _TRAJECTORY_FIELDS
        )
        return f"{label}=JointTrajectory({fields})"

    def name(self, trajectory: JointTrajectory) -> str:
        """A trajectory a controller answered with: its label, or a spelling no reference line has."""
        return self._labels.get(id(trajectory), "<a JointTrajectory the scenario never gave>")


def type_name(cls: type) -> str:
    """`ValueError` for a builtin, the short name of a class this ruler knows, else module and name."""
    if cls in _SHORT_NAMES:
        return _SHORT_NAMES[cls]
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def render(value: Any, labels: Labels | None = None, *, inputs: bool = False) -> str:
    """`value` as text in which every float is `float.hex()` and every type shows (module docstring, 3).

    `inputs=True` is a call's arguments: a trajectory is introduced (spelled out once) instead of only named.
    """
    kind = type(value)
    if value is None:
        return "None"
    if kind is bool:
        return "True" if value else "False"
    if kind is int or kind is str:
        return repr(value)
    if kind is float:
        return value.hex()
    if kind is tuple:
        inside = ", ".join(render(item, labels, inputs=inputs) for item in value)
        return f"({inside},)" if len(value) == 1 else f"({inside})"
    if kind is list:
        return "[" + ", ".join(render(item, labels, inputs=inputs) for item in value) + "]"
    if isinstance(value, np.ndarray):
        if value.dtype == np.float64:
            return f"array({_floats(value.tolist())})"
        return f"array({render(value.tolist())}, dtype={value.dtype})"
    if isinstance(value, np.generic):
        return f"numpy.{kind.__name__}({render(value.item())})"
    if isinstance(value, Guard):
        return value.label
    if kind is JointTrajectory:
        if labels is None:
            return "<a JointTrajectory, and no labels to name it with>"
        return labels.introduce(value) if inputs else labels.name(value)
    if isinstance(value, Mapping):
        items = sorted(
            (render(key, labels, inputs=inputs), render(item, labels, inputs=inputs))
            for key, item in value.items()
        )
        return "{" + ", ".join(f"{key}: {item}" for key, item in items) + "}"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        names = [field.name for field in dataclasses.fields(value)]
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        names = list(value._fields)  # a NamedTuple (PredictedState)
    else:
        return f"{UNRENDERABLE}{type_name(kind)} {value!r}>"
    inside = ", ".join(f"{name}={render(getattr(value, name), labels, inputs=inputs)}" for name in names)
    return f"{type_name(kind)}({inside})"


def _floats(values: Any) -> str:
    if isinstance(values, list):
        return "[" + ", ".join(_floats(item) for item in values) + "]"
    return values.hex()


def render_error(error: BaseException) -> str:
    """An exception a call raised: its type (with its module, unless builtin) AND its message."""
    return f"raise {type_name(type(error))}({str(error)!r})"


# --- guards the ruler can see being asked -------------------------------------------------------------

_guard_calls: list[tuple[Guard, Any, Any, bool]] = []
"""The guards run by the call in progress, in order. One call runs at a time, so one list serves both
implementations."""


@dataclass(frozen=True)
class Guard:
    """A branch guard (the callable form `Branch.guard` takes) that reports every time it is asked.

    WHY: how often a guard runs, in what order and with what, is behaviour the layer above can see (a guard
    may log or count). The first true guard at an instant wins and the ones after it are not asked.
    `rule(state, signals) -> bool` must depend on nothing else.
    """

    label: str
    rule: Callable[[JointState, Mapping[str, float]], bool]

    def __call__(self, state: JointState, signals: Mapping[str, float]) -> bool:
        answer = bool(self.rule(state, signals))
        _guard_calls.append((self, state, signals, answer))
        return answer


def always(label: str) -> Guard:
    return Guard(f"always:{label}", lambda state, signals: True)


def never(label: str) -> Guard:
    return Guard(f"never:{label}", lambda state, signals: False)


def signal_below(label: str, signal: str, threshold: float, missing: float) -> Guard:
    """True when `signals[signal] < threshold`; a missing signal reads as `missing`."""
    return Guard(
        f"{signal}<{threshold.hex()}(missing={missing.hex()}):{label}",
        lambda state, signals: signals.get(signal, missing) < threshold,
    )


def joint_above(label: str, joint: str, threshold: float) -> Guard:
    """True when the MEASURED position of `joint` is above `threshold` (the guard reads the state)."""
    return Guard(
        f"measured[{joint}]>{threshold.hex()}:{label}",
        lambda state, signals: bool(state.position[state.index_of(joint)] > threshold),
    )


# --- one implementation, driven call by call ----------------------------------------------------------


@dataclass(frozen=True)
class Surface:
    """What a controller shows the layer above after every call: public attributes, read by name."""

    name: str
    attributes: tuple[str, ...]
    guards: bool = False  # the controller runs branch guards: a line lists the ones the call ran


READ = "getattr"
"""The step that reads one public attribute: `getattr('config') -> JointTrajectoryConfig(...)`."""


@dataclass(frozen=True)
class Step:
    """One call: `name` is `__init__` (build the controller), `getattr` (read an attribute) or a method."""

    name: str
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]
    after: bool = True  # compare what the controller shows afterwards (False: the output alone)


class Outcome(NamedTuple):
    value: Any  # what the call returned (None when it raised)
    error: Exception | None

    @property
    def ok(self) -> bool:
        return self.error is None


def render_call(step: Step, labels: Labels) -> str:
    arguments = [render(argument, labels, inputs=True) for argument in step.args]
    arguments += [f"{key}={render(value, labels, inputs=True)}" for key, value in step.kwargs.items()]
    return f"{step.name}({', '.join(arguments)})"


def _command_bytes(command: ServoCommand) -> bytes:
    arrays = (getattr(command, field.name) for field in dataclasses.fields(command))
    return b"|".join(array.tobytes() for array in arrays if isinstance(array, np.ndarray))


class Player:
    """Runs steps on one implementation and writes each as a transcript line."""

    KEPT_COMMANDS = 3

    def __init__(self, build: Callable[..., Any], surface: Surface, labels: Labels) -> None:
        self.build = build
        self.surface = surface
        self.labels = labels
        self.controller: Any = None
        self._earlier: list[tuple[ServoCommand, bytes]] = []

    def play(self, step: Step, call: str) -> tuple[str, Outcome]:
        if step.name != "__init__" and self.controller is None:
            return f"{call} -> not run: no controller was built", Outcome(None, None)
        _guard_calls.clear()
        try:
            with np.errstate(all="ignore"):  # NaN and inf samples are legal inputs; their warnings are noise
                if step.name == "__init__":
                    self.controller = self.build(*step.args, **step.kwargs)
                    value = None
                elif step.name == READ:
                    value = getattr(self.controller, *step.args)
                else:
                    value = getattr(self.controller, step.name)(*step.args, **step.kwargs)
            outcome = Outcome(value, None)
            line = f"{call} -> {render(value, self.labels)}"
        except Exception as error:  # a refusal the law raises, or a method the candidate does not have
            outcome = Outcome(None, error)
            line = f"{call} -> {render_error(error)}"
        asked = list(_guard_calls)
        _guard_calls.clear()
        if step.after and self.controller is not None:
            line += " | " + self._shown_afterwards(step, asked)
        self._keep_command(outcome.value)
        return line, outcome

    def _shown_afterwards(self, step: Step, asked: list[tuple[Guard, Any, Any, bool]]) -> str:
        shown = [f"{name}={self._read(name)}" for name in self.surface.attributes]
        shown.append(f"diagnostics={self._diagnostics()}")
        if self.surface.guards:
            state_given = step.args[0] if step.name == "tick" and step.args else None
            calls = []
            for guard, state, signals, answer in asked:
                # WHY "the state given": the Python law hands the guard the very object the tick got.
                state_text = "the state given" if state is state_given else render(state, self.labels)
                calls.append(f"{guard.label}(state={state_text}, signals={render(signals)}) -> {answer}")
            shown.append("guards=[" + ", ".join(calls) + "]")
        unchanged = all(_command_bytes(command) == before for command, before in self._earlier)
        shown.append(f"earlier_commands_unchanged={unchanged}")
        return ", ".join(shown)

    def _read(self, attribute: str) -> str:
        try:
            return render(getattr(self.controller, attribute), self.labels)
        except Exception as error:
            return render_error(error)

    def _diagnostics(self) -> str:
        try:
            report = dict(self.controller.diagnostics())
        except Exception as error:
            return render_error(error)
        for key in CPP_ONLY_DIAGNOSTICS:
            report.pop(key, None)
        return render(report, self.labels)

    def _keep_command(self, value: Any) -> None:
        if isinstance(value, tuple) and value and isinstance(value[0], ServoCommand):
            self._earlier.append((value[0], _command_bytes(value[0])))
            del self._earlier[: -self.KEPT_COMMANDS]


@dataclass(frozen=True)
class Script:
    """A recorded scenario: the steps, and the reference's line for each."""

    case: str
    surface: Surface
    steps: tuple[Step, ...]
    calls: tuple[str, ...]  # each step's call as text, its inputs spelled out
    lines: tuple[str, ...]  # the reference's transcript, one line per step
    labels: Labels


class Recorder:
    """Drives the reference implementation for a scenario and records every call it makes.

    `may_raise` names the exceptions the scenario expects the reference might raise on that call. Any other
    exception is a mistake in the scenario (or a change in the Python law) and stops the recording, so a typo
    is never recorded as "the behaviour to match".
    """

    def __init__(self, case: str, reference: Callable[..., Any], surface: Surface) -> None:
        self.case = case
        self.surface = surface
        self.labels = Labels()
        self._player = Player(reference, surface, self.labels)
        self._steps: list[Step] = []
        self._calls: list[str] = []
        self._lines: list[str] = []
        self._closed = False

    @property
    def controller(self) -> Any:
        """The reference instance, for the scenario to READ. A call made here would be missing from the
        script, so the candidate would never get it."""
        return self._player.controller

    def init(self, /, *args: Any, may_raise: tuple[type, ...] = (), **kwargs: Any) -> Outcome:
        return self._record(Step("__init__", args, kwargs), may_raise)

    def call(self, method: str, /, *args: Any, may_raise: tuple[type, ...] = (), **kwargs: Any) -> Outcome:
        """Call `method` on the reference with `args` and `kwargs` (every keyword but `may_raise` is the
        method's own, `name=` included)."""
        return self._record(Step(method, args, kwargs), may_raise)

    def call_last(
        self, method: str, /, *args: Any, may_raise: tuple[type, ...] = (), **kwargs: Any
    ) -> Outcome:
        """The scenario's last call, compared by its output alone (module docstring: the one allowance)."""
        outcome = self._record(Step(method, args, kwargs, after=False), may_raise)
        self._closed = True
        return outcome

    def drain(self) -> Outcome:
        """`drain_events()`: its line is the events, and nothing else changes."""
        return self._record(Step("drain_events", (), {}, after=False), ())

    def read(self, attribute: str) -> Outcome:
        """Read a public attribute that is not on the `Surface` (one that never changes, like `config`)."""
        return self._record(Step(READ, (attribute,), {}, after=False), ())

    def script(self) -> Script:
        return Script(
            self.case, self.surface, tuple(self._steps), tuple(self._calls), tuple(self._lines), self.labels
        )

    def _record(self, step: Step, may_raise: tuple[type, ...]) -> Outcome:
        if self._closed:
            raise AssertionError(f"{self.case}: a call after call_last")
        call = render_call(step, self.labels)
        line, outcome = self._player.play(step, call)
        if outcome.error is not None and not isinstance(outcome.error, may_raise):
            raise AssertionError(
                f"{self.case}: the reference raised {render_error(outcome.error)} on {call[:200]}, which "
                "the scenario did not expect"
            ) from outcome.error
        if UNRENDERABLE in line:
            where = line.index(UNRENDERABLE)
            raise AssertionError(f"{self.case}: the ruler cannot spell {line[where : where + 200]}")
        if "earlier_commands_unchanged=False" in line:
            raise AssertionError(
                f"{self.case}: the reference changed a command it had returned, on {call[:200]}"
            )
        self._steps.append(step)
        self._calls.append(call)
        self._lines.append(line)
        return outcome


# --- the comparison -----------------------------------------------------------------------------------


def first_difference(reference: Sequence[str], candidate: Sequence[str]) -> int | None:
    """The 1-based number of the first line that differs (a missing line differs), or None."""
    for number, (expected, actual) in enumerate(itertools.zip_longest(reference, candidate), start=1):
        if expected != actual:
            return number
    return None


def explain(case: str, number: int, total: int, expected: str | None, actual: str | None, label: str) -> str:
    """The failure message: which call, and where in its line the two implementations part."""
    if expected is None or actual is None:
        missing = "python" if expected is None else label
        return f"{case}: line {number} of {total} is missing from the {missing} transcript"
    column = next(
        (index for index, (a, b) in enumerate(zip(expected, actual, strict=False)) if a != b),
        min(len(expected), len(actual)),
    )
    start, stop = max(column - 60, 0), column + 200
    fields = re.findall(r"(\w+)=", expected[:column])
    call = expected.split("(", 1)[0]
    return (
        f"{case}: line {number} of {total}, a call to {call}, differs at character {column + 1}"
        f"{f' (after {fields[-1]}=)' if fields else ''}; python is the reference\n"
        f"  python: ...{expected[start:stop]}...\n"
        f"  {label.ljust(6)}: ...{actual[start:stop]}...\n"
        f"  the call: {expected[:240]}{'...' if len(expected) > 240 else ''}"
    )


def proof_dir() -> Path | None:
    """Where the proof files go: `$PARITY_PROOF_DIR`, or None (write nothing) when it is not set."""
    value = os.environ.get(PROOF_ENV)
    return Path(value) if value else None


def write_proof(directory: Path, case: str, label: str, lines: Sequence[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case}.{label}.txt"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def assert_same_files(reference: Path, candidate: Path, *, case: str, label: str) -> None:
    """The two proof files are byte-identical, else the first line that differs and its number."""
    expected, actual = reference.read_bytes(), candidate.read_bytes()
    if expected == actual:
        return
    expected_lines = expected.decode("utf-8").splitlines()
    actual_lines = actual.decode("utf-8").splitlines()
    number = first_difference(expected_lines, actual_lines)
    assert number is not None  # the bytes differ, so some line does
    message = explain(
        case,
        number,
        len(expected_lines),
        expected_lines[number - 1] if number <= len(expected_lines) else None,
        actual_lines[number - 1] if number <= len(actual_lines) else None,
        label,
    )
    raise AssertionError(f"{reference.name} and {candidate.name} are not byte-identical\n{message}")


def assert_parity(
    script: Script, candidate: Callable[..., Any], *, label: str = "cpp", proof: bool = True
) -> None:
    """Replay `script` on `candidate` (a class, built as the reference was) and compare after every call.

    Without a proof directory the first differing call fails the test at once. With one, the replay runs to
    its end so both files are whole, and the files themselves are compared.
    """
    directory = proof_dir() if proof else None
    player = Player(candidate, script.surface, script.labels)
    produced: list[str] = []
    recorded = zip(script.steps, script.calls, script.lines, strict=True)
    for number, (step, call, expected) in enumerate(recorded, start=1):
        line, _ = player.play(step, call)
        produced.append(line)
        if line != expected and directory is None:
            raise AssertionError(explain(script.case, number, len(script.lines), expected, line, label))
    if directory is not None:
        reference_file = write_proof(directory, script.case, "python", script.lines)
        candidate_file = write_proof(directory, script.case, label, produced)
        assert_same_files(reference_file, candidate_file, case=script.case, label=label)


# --- the API a twin must have --------------------------------------------------------------------------


def _parameters(function: Any) -> list[tuple[str, Any, Any]]:
    import inspect

    return [
        (parameter.name, parameter.kind, parameter.default)
        for parameter in inspect.signature(function).parameters.values()
    ]


def surface_differences(reference: type, candidate: type) -> list[str]:
    """Every way `candidate`'s public class surface differs from `reference`'s: a missing name, a property
    that became a method (or the reverse), or a call with other parameter names, kinds or defaults."""
    differences = []
    names = ["__init__", *sorted(name for name in dir(reference) if not name.startswith("_"))]
    for name in names:
        expected = getattr(reference, name)
        if not hasattr(candidate, name):
            differences.append(f"{name}: missing")
            continue
        actual = getattr(candidate, name)
        if isinstance(expected, property) != isinstance(actual, property):
            differences.append(f"{name}: a property on one, not on the other")
        elif callable(expected) and not callable(actual):
            differences.append(f"{name}: not callable")
        elif callable(expected) and _parameters(expected) != _parameters(actual):
            differences.append(f"{name}: takes {_parameters(actual)}, the reference {_parameters(expected)}")
    return differences


def attribute_differences(reference: Any, candidate: Any) -> list[str]:
    """The public instance attributes of a built `reference` that a built `candidate` does not have."""
    return sorted(
        name for name in vars(reference) if not name.startswith("_") and not hasattr(candidate, name)
    )


# --- inputs: trajectories and measured states ---------------------------------------------------------


def joint_names(count: int) -> tuple[str, ...]:
    return tuple(f"joint_{index}" for index in range(count))


def sample_times(rng: np.random.Generator, samples: int, start: float, *, on_grid: bool) -> np.ndarray:
    """Strictly increasing sample times from `start`: on the tick grid, or irregular (1 to 50 ms apart)."""
    if on_grid:
        return np.round(start + PERIOD_S * np.arange(samples), 12)
    steps = rng.uniform(0.001, 0.05, size=samples - 1)
    return start + np.concatenate([[0.0], np.cumsum(steps)])


def random_trajectory(
    rng: np.random.Generator,
    names: tuple[str, ...],
    *,
    samples: int,
    start: float = 0.0,
    on_grid: bool = False,
    velocities: bool = True,
    accelerations: bool = False,
    effort: bool = True,
) -> JointTrajectory:
    """Random numbers in every field: nothing about it is smooth, so every interpolation weight matters."""
    shape = (samples, len(names))
    return JointTrajectory(
        t=sample_times(rng, samples, start, on_grid=on_grid),
        joint_names=names,
        positions=rng.normal(0.0, 1.0, size=shape),
        velocities=rng.normal(0.0, 2.0, size=shape) if velocities else None,
        accelerations=rng.normal(0.0, 5.0, size=shape) if accelerations else None,
        effort=rng.normal(0.0, 3.0, size=shape) if effort else None,
    )


def continuing_trajectory(
    rng: np.random.Generator,
    names: tuple[str, ...],
    position: np.ndarray,
    velocity: np.ndarray,
    *,
    samples: int,
    start: float = 0.0,
    on_grid: bool = False,
    velocities: bool = True,
    accelerations: bool = False,
    effort: bool = True,
) -> JointTrajectory:
    """A trajectory whose first sample is exactly (`position`, `velocity`): what a planner hands over after
    planning from the predicted state. Without velocities its first segment has that slope instead."""
    times = sample_times(rng, samples, start, on_grid=on_grid)
    shape = (samples, len(names))
    speeds = rng.normal(0.0, 1.0, size=shape)
    speeds[0] = velocity
    positions = np.empty(shape)
    positions[0] = position
    for index in range(1, samples):
        positions[index] = positions[index - 1] + speeds[index - 1] * (times[index] - times[index - 1])
    return JointTrajectory(
        t=times,
        joint_names=names,
        positions=positions,
        velocities=speeds if velocities else None,
        accelerations=rng.normal(0.0, 5.0, size=shape) if accelerations else None,
        effort=rng.normal(0.0, 3.0, size=shape) if effort else None,
    )


def with_nonfinite_samples(rng: np.random.Generator, trajectory: JointTrajectory) -> JointTrajectory:
    """`trajectory` with a NaN and an inf written into its samples (robot_msgs allows both: a NaN position
    is "no position target")."""
    changes = {}
    for name in ("positions", "velocities", "effort"):
        values = getattr(trajectory, name)
        if values is None or rng.random() < 0.3:
            continue
        values = np.array(values)
        for bad in (np.nan, np.inf, -np.inf)[: int(rng.integers(1, 4))]:
            values[int(rng.integers(0, values.shape[0])), int(rng.integers(0, values.shape[1]))] = bad
        changes[name] = values
    return trajectory.replace(**changes)


def state_at(trajectory: JointTrajectory, at_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(position, velocity) `trajectory` commands `at_s` after its first sample, its end held at rest: where a
    branch off it at `at_s` has to start. A planning aid for scenarios, from the Python law's own helpers."""
    sampler = TrajectorySampler(trajectory)
    position, velocity, _ = sample_held(sampler, sampler.start_time + at_s)
    return np.array(position), np.array(velocity)


def measured_state(
    names: Sequence[str],
    positions: np.ndarray,
    *,
    order: Sequence[int] | None = None,
    extras: Mapping[str, float] | None = None,
    velocity: bool = False,
) -> JointState:
    """A measured state holding `positions` for `names`: in another `order` (a permutation of range(len)),
    with `extras` (other joints) mixed in, so the controller has to select its joints by name."""
    order = range(len(names)) if order is None else order
    listed = [(names[index], float(positions[index])) for index in order]
    for place, (name, value) in enumerate((extras or {}).items()):
        listed.insert(min(2 * place + 1, len(listed)), (name, value))
    return JointState(
        name=tuple(name for name, _ in listed),
        position=np.array([value for _, value in listed]),
        velocity=np.zeros(len(listed)) if velocity else None,
    )
