"""A text log of every call that crosses a controller's boundary, inputs and outputs, to the last bit.

WHY (Zach, 2026-12-02): one line switches a robot stack between Python and C++, and his test is "for the same
inputs we get the same outputs, and its faster". A seeded sim run is deterministic, but its event files cannot see
a 1-ULP change in a command. So a proxy around the controller's Python-facing object writes one line per call (but
none for a drain_events that hands back nothing, see CallLogWriter.call), and the same Python code writes the log
whichever language is inside: two runs are the same when their logs are byte-identical apart from comment lines.

    with logged(controller, "run.log") as jtc:          # use `jtc` wherever `controller` was used
        ...
    python -m robot_controllers.controllers.call_log compare python.log cpp.log     # exit 0 = same, 1 = different
    python -m robot_controllers.controllers.call_log summary python.log

A line is  name#N(inputs) -> output | state  where N counts that method's calls from 0, every float is
float.hex(), and the state is what a caller can read between calls (status, clock_s, ...). A trajectory is written
as traj(n=<samples>, end=<last time>, sha=<digest>) with its numbers once per digest in a sidecar folder.

numpy and the standard library only.
"""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import hashlib
import inspect
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# WHY not __doc__: under `python -OO` every docstring is None, and the command line must still start.
DESCRIPTION = "A text log of every call that crosses a controller's boundary, inputs and outputs, to the last bit."
READABLE_STATE = ("status", "clock_s", "time_s", "active", "active_name", "time_remaining_s", "pending")
TRAJECTORY_ARRAYS = ("t", "positions", "velocities", "accelerations", "effort")
ANSWERED_DIFFERENTLY = "the controller answered differently to identical inputs"
INPUTS_ALREADY_DIFFER = "the inputs already differ (the difference entered earlier, through the plant or the planner)"
ARROW = " -> "
BAR = " | "
WRITE_BUFFER_BYTES = 1 << 20
MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_MISSING = object()


# --- values as text: equal text <=> equal bits ----------------------------------------------------------


def is_plain_trajectory(value: Any) -> bool:
    return not isinstance(value, np.ndarray) and hasattr(value, "t") and hasattr(value, "positions")


def is_conditional_trajectory(value: Any) -> bool:
    """A ConditionalJointTrajectory (a trajectory plus triggers and branches). A branch has the same three parts
    and an `at_s`; it is written as the message it is, with its trajectory as a digest inside."""
    has_parts = all(hasattr(value, name) for name in ("trajectory", "triggers", "branches"))
    return has_parts and not hasattr(value, "at_s")


def is_trajectory(value: Any) -> bool:
    return is_plain_trajectory(value) or is_conditional_trajectory(value)


def array_text(values: np.ndarray, describe_trajectory: Callable[[Any], str] | None = None) -> str:
    """A 1-D array as [hex,...]; any other shape carries it: array(2, 3)[hex,...] (flattened in C order)."""
    if values.dtype.kind == "f":
        numbers = ",".join(float(number).hex() for number in values.ravel())
    elif values.dtype.kind in "biu":
        numbers = ",".join(repr(number) for number in values.ravel().tolist())
    else:
        numbers = ",".join(text_of(item, describe_trajectory) for item in values.ravel().tolist())
    return f"[{numbers}]" if values.ndim == 1 else f"array{values.shape}[{numbers}]"


def sorted_keys(mapping: Mapping[Any, Any]) -> list[Any]:
    try:
        return sorted(mapping)
    except TypeError:  # keys of mixed types: order them by their text
        return sorted(mapping, key=lambda key: text_of(key))


def text_of(value: Any, describe_trajectory: Callable[[Any], str] | None = None) -> str:
    """`value` as text in which two values read the same only when they are the same to the last bit.

    Floats as float.hex(), None/bool/int/str by repr, mappings with keys sorted, messages (dataclasses and named
    tuples) by their fields in declared order, trajectories through `describe_trajectory` (inline digest when
    None). WHY no memory addresses and no set order: a Python and a C++ run are two processes, and what differs
    between two processes of the same code must not reach a line.
    """
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return repr(value)
    if isinstance(value, np.bool_):
        return repr(bool(value))
    if isinstance(value, np.integer):
        return repr(int(value))
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, np.ndarray):
        return array_text(value, describe_trajectory)
    if is_trajectory(value):
        return (describe_trajectory or trajectory_summary)(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = (f"{item.name}={text_of(getattr(value, item.name), describe_trajectory)}" for item in dataclasses.fields(value))
        return f"{type(value).__name__}({', '.join(fields)})"
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # a NamedTuple, e.g. PredictedState
        fields = (f"{name}={text_of(getattr(value, name), describe_trajectory)}" for name in value._fields)
        return f"{type(value).__name__}({', '.join(fields)})"
    if isinstance(value, Mapping):
        items = (f"{text_of(key)}: {text_of(value[key], describe_trajectory)}" for key in sorted_keys(value))
        return "{" + ", ".join(items) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(text_of(item, describe_trajectory) for item in value) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(text_of(item, describe_trajectory) for item in value) + ")"
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(text_of(item, describe_trajectory) for item in value)) + "}"
    if isinstance(value, BaseException):
        return f"{type(value).__name__}({str(value)!r})"
    if inspect.isroutine(value) or isinstance(value, type):  # a callable guard: its name, never its address
        return f"<{type(value).__name__} {getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', '?')}>"
    return MEMORY_ADDRESS.sub("", repr(value))


# --- trajectories: a digest on the line, the numbers in the sidecar ---------------------------------------


def trajectory_parts(item: Any, where: str = "") -> Iterator[tuple[str, Any]]:
    """(label, value) for every number and event a trajectory carries, its branches' own trajectories included,
    in a fixed order. The digest is taken over these, and the sidecar file lists them."""
    plain = getattr(item, "trajectory", item)
    yield f"{where}joint_names", tuple(getattr(plain, "joint_names", ()) or ())
    for name in TRAJECTORY_ARRAYS:
        yield f"{where}{name}", getattr(plain, name, None)
    for index, trigger in enumerate(getattr(item, "triggers", ()) or ()):
        yield f"{where}trigger[{index}]", (trigger.at_s, trigger.name, getattr(trigger, "payload", None))
    for index, branch in enumerate(getattr(item, "branches", ()) or ()):
        condition = getattr(branch, "condition", getattr(branch, "guard", None))
        yield f"{where}branch[{index}]", (branch.name, branch.at_s, condition)
        then = getattr(branch, "then", branch)  # a message branch has `then`; a callable Branch is its own
        yield from trajectory_parts(then, f"{where}branch[{index}].")


def trajectory_digest(trajectory: Any) -> str:
    """16 hex digits of sha256 over the float64 bytes of every array (with its shape) and the text of every
    trigger and branch, nested.

    Every numeric array is cast to float64 before it is hashed, so an int or float32 array holding the same values
    as a float64 one has the same digest. WHY: the controllers' laws compute in float64, so those are the same
    trajectory to them; a dtype that changes a value (float32 rounding) changes the digest through the value.
    """
    digest = hashlib.sha256()
    for label, value in trajectory_parts(trajectory):
        digest.update(label.encode() + b"=")
        if value is None:
            digest.update(b"None")
        elif isinstance(value, np.ndarray) and value.dtype.kind in "fiub":
            numbers = np.ascontiguousarray(value, dtype=np.float64)
            digest.update(repr(numbers.shape).encode() + numbers.tobytes())
        else:
            digest.update(text_of(value).encode())
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def trajectory_summary(trajectory: Any, digest: str | None = None) -> str:
    plain = getattr(trajectory, "trajectory", trajectory)
    times = np.asarray(plain.t, dtype=float)
    end = float(times[-1]).hex() if len(times) else "None"
    return f"traj(n={len(times)}, end={end}, sha={digest or trajectory_digest(trajectory)})"


def trajectory_file_text(trajectory: Any, digest: str) -> str:
    """What the sidecar holds for one digest: every part on its own line, floats as hex."""
    lines = [f"# trajectory {digest}: {type(trajectory).__name__}"]
    lines += [f"{label} = {text_of(value)}" for label, value in trajectory_parts(trajectory)]
    return "\n".join(lines) + "\n"


# --- the log writer -------------------------------------------------------------------------------------


class CallLogWriter:
    """Owns the log file, the sidecar folder and the per-method call counters of one proxy."""

    def __init__(self, path: Path, sidecar: Path, readable_state: tuple[str, ...], implementation: str) -> None:
        self.path = path
        self.sidecar = sidecar
        self.readable_state = tuple(readable_state)
        self.calls: Counter[str] = Counter()
        self.digests_written: set[str] = set()
        self.handle = open(path, "w", encoding="utf-8", newline="\n", buffering=WRITE_BUFFER_BYTES)
        # WHY atexit: a run that never closes its log (sys.exit, an unhandled exception) still leaves every line.
        atexit.register(self.close)
        self.write(f"# implementation: {implementation}")

    def write(self, line: str) -> None:
        self.handle.write(line + "\n")  # a failed write raises to the caller: never swallowed

    def close(self) -> None:
        if self.handle.closed:
            return
        atexit.unregister(self.close)
        self.handle.close()  # flushes; a failure here raises

    def describe_trajectory(self, trajectory: Any) -> str:
        digest = trajectory_digest(trajectory)
        if digest not in self.digests_written:
            self.sidecar.mkdir(parents=True, exist_ok=True)
            (self.sidecar / f"{digest}.txt").write_text(trajectory_file_text(trajectory, digest), encoding="utf-8")
            self.digests_written.add(digest)
        return trajectory_summary(trajectory, digest)

    def state_text(self, controller: Any) -> str:
        pieces = []
        for name in self.readable_state:
            value = getattr(controller, name, _MISSING)
            if value is not _MISSING:
                pieces.append(f"{name}={text_of(value, self.describe_trajectory)}")
        return " ".join(pieces)

    def call(self, controller: Any, name: str, method: Callable[..., Any], arguments: tuple, named: dict) -> Any:
        """Run one call and write its line: inputs as they were handed over (before the callee or the caller can
        change them), the answer or the exception, then the state after."""
        number = self.calls[name]
        self.calls[name] += 1
        describe = self.describe_trajectory
        written = [text_of(argument, describe) for argument in arguments]
        # WHY sorted: the same call spelt with its keywords in another order is the same call, and one line.
        written += [f"{key}={text_of(named[key], describe)}" for key in sorted(named)]
        inputs = f"{name}#{number}({', '.join(written)})"
        try:
            answer = method(*arguments, **named)
        except Exception as error:  # a refusal is an answer too: written, then raised unchanged
            self.write(f"{inputs}{ARROW}raise {type(error).__name__}({str(error)!r}){BAR}{self.state_text(controller)}")
            raise
        # WHY: an empty drain every tick says nothing the tick line does not (its number is still used up).
        if name == "drain_events" and not answer:
            return answer
        self.write(f"{inputs}{ARROW}{text_of(answer, describe)}{BAR}{self.state_text(controller)}")
        return answer


def is_bound_method(value: Any) -> bool:
    """A method bound to some object (Python or a C extension), as opposed to a value or a class."""
    if isinstance(value, type) or not callable(value):
        return False
    owner = getattr(value, "__self__", None)
    return owner is not None and not inspect.ismodule(owner)


_PROXY_OWN = frozenset({"close", "__class__", "__enter__", "__exit__"})


class LoggedController:
    """A proxy that delegates everything to the controller inside and writes one line per public method call
    (none for an empty drain_events).

    Only calls made from OUTSIDE are lines: the controller's calls on itself (splice calling predicted_state)
    run on the real object, never through the proxy, as a C++ core never makes them through Python. Attribute
    reads and writes pass through without a line. Methods are found by name at call time, so any controller's
    methods are logged without a table.

    `__class__` answers the inner controller's class (the way unittest.mock does), so code that asks
    isinstance(proxy, JointTrajectoryController) still gets True. The proxy's own `close()` and `with` shadow
    any method of those names on the controller.
    """

    def __init__(self, controller: Any, writer: CallLogWriter) -> None:
        object.__setattr__(self, "_controller", controller)
        object.__setattr__(self, "_writer", writer)

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return type(object.__getattribute__(self, "_controller"))

    def __getattribute__(self, name: str) -> Any:
        # WHY __getattribute__ and not __getattr__: the class of each proxy mirrors the controller's names (see
        # proxy_class_for), and those mirrors must never answer a lookup: every lookup goes to the controller.
        if name in _PROXY_OWN:
            return object.__getattribute__(self, name)
        controller = object.__getattribute__(self, "_controller")
        value = getattr(controller, name)
        if name.startswith("_") or not is_bound_method(value):
            return value
        writer = object.__getattribute__(self, "_writer")

        def logged_call(*arguments: Any, **named: Any) -> Any:
            return writer.call(controller, name, value, arguments, named)

        return logged_call

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_controller"), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(object.__getattribute__(self, "_controller"), name)

    def __dir__(self) -> list[str]:
        return dir(object.__getattribute__(self, "_controller"))

    def __repr__(self) -> str:
        return f"logged({object.__getattribute__(self, '_controller')!r})"

    def close(self) -> None:
        """Write out every buffered line. Closing twice does no harm; a write that fails raises here."""
        object.__getattribute__(self, "_writer").close()

    def __enter__(self) -> LoggedController:
        return self

    def __exit__(self, *exception: Any) -> None:
        self.close()


def proxy_class_for(controller: Any) -> type:
    """A LoggedController subclass whose class dictionary names every public attribute the controller has.

    WHY: isinstance against a runtime_checkable Protocol (core.Controller, Replannable, SelfReport) reads the
    instance with inspect.getattr_static (Python 3.12+), which never calls __getattribute__ and looks only in
    the instance's and its class's own dictionaries. Mirroring what getattr_static finds on the controller gives
    the proxy the same Protocol answers as the controller. The mirrored values are never read through the proxy.
    """
    mirror = {}
    for name in dir(controller):
        if name.startswith("_") or name in _PROXY_OWN:
            continue
        found = inspect.getattr_static(controller, name, _MISSING)
        if found is not _MISSING:
            mirror[name] = found
    return type(f"Logged{type(controller).__name__}", (LoggedController,), mirror)


def logged(
    controller: Any,
    path: str | Path,
    *,
    sidecar: str | Path | None = None,
    readable_state: tuple[str, ...] = READABLE_STATE,
) -> Any:
    """`controller` behind a proxy that logs every call to `path`; trajectories' numbers go to `sidecar`
    (default `<path>.trajectories/`, made at the first trajectory). `readable_state` names what is written after
    each call's ` | `, each only if the controller has it: narrow it to what both of two compared controllers
    can be asked, because a state one side does not report is a difference."""
    path = Path(path)
    sidecar_folder = Path(sidecar) if sidecar is not None else Path(f"{path}.trajectories")
    implementation = f"{type(controller).__module__}:{type(controller).__qualname__}"
    return proxy_class_for(controller)(controller, CallLogWriter(path, sidecar_folder, readable_state, implementation))


# --- comparing two logs ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Difference:
    """Where two logs part. `line_number_a` counts lines of log A (comments included), `line_number_b` of log B;
    a line is None where that log has already ended."""

    line_number_a: int
    line_number_b: int
    line_a: str | None
    line_b: str | None
    verdict: str


def call_entries(path: str | Path) -> tuple[list[tuple[int, str]], int]:
    """(line number, text) of every line that is not a comment, and the number of lines in all."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [(number, line) for number, line in enumerate(lines, start=1) if not line.startswith("#")], len(lines)


OPENING_BRACKETS = "([{"
CLOSING_BRACKETS = ")]}"
QUOTES = "'\""


def inputs_part(line: str) -> str:
    """`name#N(inputs)` of a line: everything up to the bracket that closes the call.

    WHY not the first " -> ": an input can be a string that holds " -> " (or a bracket). The written inputs are
    reprs, so a quote opens a string that runs to the same quote not escaped by a backslash; brackets outside
    strings nest. A line that does not scan (it was not written by this module) falls back to the first arrow.
    """
    start = line.find("(")
    depth, quote, index = 0, "", max(start, 0)
    while start >= 0 and index < len(line):
        character = line[index]
        if quote:
            if character == "\\":
                index += 1  # the escaped character cannot end the string
            elif character == quote:
                quote = ""
        elif character in QUOTES:
            quote = character
        elif character in OPENING_BRACKETS:
            depth += 1
        elif character in CLOSING_BRACKETS:
            depth -= 1
            if depth == 0:
                if line.startswith(ARROW, index + 1):
                    return line[: index + 1]
                break
        index += 1
    return line.split(ARROW, 1)[0]


def verdict_for(line_a: str | None, line_b: str | None) -> str:
    if line_a is None or line_b is None:
        ended = "A" if line_a is None else "B"
        return f"log {ended} ends here while the other goes on (a run cut short, or one that made more calls)"
    if inputs_part(line_a) == inputs_part(line_b):
        return ANSWERED_DIFFERENTLY
    return INPUTS_ALREADY_DIFFER


def compare(path_a: str | Path, path_b: str | Path) -> Difference | None:
    """None when the two logs are byte-identical apart from comment lines; else the first difference. After it a
    closed-loop run diverges, so only the first one means anything. Two logs with no call at all are not "the
    same": there is nothing to compare, and that is reported as a difference."""
    entries_a, length_a = call_entries(path_a)
    entries_b, length_b = call_entries(path_b)
    if not entries_a and not entries_b:
        return Difference(1, 1, None, None, "neither log has a call in it: there is nothing to compare")
    for index in range(max(len(entries_a), len(entries_b))):
        number_a, line_a = entries_a[index] if index < len(entries_a) else (length_a + 1, None)
        number_b, line_b = entries_b[index] if index < len(entries_b) else (length_b + 1, None)
        if line_a != line_b:
            return Difference(number_a, number_b, line_a, line_b, verdict_for(line_a, line_b))
    return None


def summary(path: str | Path) -> tuple[Counter[str], int]:
    """(calls per method, number of lines in all)."""
    entries, length = call_entries(path)
    return Counter(line.split("#", 1)[0] for _, line in entries), length


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robot_controllers.controllers.call_log", description=DESCRIPTION)
    commands = parser.add_subparsers(dest="command", required=True)
    compare_command = commands.add_parser("compare", help="exit 0 when two logs are the same apart from comments, else 1")
    compare_command.add_argument("log_a", type=Path)
    compare_command.add_argument("log_b", type=Path)
    summary_command = commands.add_parser("summary", help="calls per method and the number of lines")
    summary_command.add_argument("log", type=Path)
    options = parser.parse_args(arguments)
    try:
        if options.command == "summary":
            calls, length = summary(options.log)
            for method, count in sorted(calls.items()):
                print(f"{method:<24} {count}")
            print(f"{sum(calls.values())} calls, {length} lines in all")
            return 0
        difference = compare(options.log_a, options.log_b)
    except OSError as error:
        print(f"cannot read a log: {error}", file=sys.stderr)
        return 2
    if difference is None:
        calls = len(call_entries(options.log_a)[0])
        print(f"same: {calls} calls, byte-identical apart from comment lines")
        return 0
    print(f"different at line {difference.line_number_a} of A, line {difference.line_number_b} of B: {difference.verdict}")
    print(f"  A: {difference.line_a}")
    print(f"  B: {difference.line_b}")
    if difference.line_a is not None and difference.line_b is not None:
        column = next(
            (index for index, (one, other) in enumerate(zip(difference.line_a, difference.line_b)) if one != other),
            min(len(difference.line_a), len(difference.line_b)),
        )
        print(f"  first differing character at column {column + 1}: ...{difference.line_a[max(column - 40, 0):column + 40]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
