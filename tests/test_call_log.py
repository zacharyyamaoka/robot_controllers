"""The ruler of the controller call log (`robot_controllers.controllers.call_log`), written before the module.

WHY a call log (Zach, 2026-12-02: one line switches a robot stack between Python and C++, and his test is "for
the same inputs we get the same outputs, and its faster"): a seeded sim pick loop is deterministic, but its event
files cannot see a 1-ULP change in a command. The proof is a text log of EVERY call that crosses the controller's
boundary, inputs and outputs, written by a proxy around the controller's Python-facing object, so the same Python
code writes the log whichever language is inside. Two runs are the same when the two logs are byte-identical apart
from comment lines.

What these tests call, and so what the module has to offer:

    logged(controller, path, *, sidecar=None, readable_state=<the seven names below>) -> proxy
        the proxy delegates everything; it also has close() and works as a context manager
    compare(path_a, path_b) -> None | a difference with .line_number_a .line_number_b .line_a .line_b .verdict
    python -m robot_controllers.controllers.call_log compare A B        exit 0 = same, 1 = different
    python -m robot_controllers.controllers.call_log summary A

    line shape   name#N(inputs) -> output | state        N counts that method's calls from 0
    first line   # implementation: <module>:<qualname>   comment lines never count in a comparison

Every test imports the module inside its own body (`call_log()`), so while the module does not exist each test
fails on its own line. The tests named "... without the proxy" never touch the module: they pass from the start and
hold the seeded runs themselves to what the other tests rely on.

Read-only to whoever builds the module: a test that cannot be passed is reported FAIL, never edited.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from call_log_scenarios import (
    JOINTS,
    PERIOD_S,
    SCENARIOS,
    TICK_ONLY_TICKS,
    TICKS,
    OneUlpOnOneCommand,
    Run,
    branching_controller,
    branching_run,
    cruise,
    jtc_controller,
    jtc_run,
    measured_near,
    pick_plan,
    seeded_dt,
    tick_only_controller,
    tick_only_run,
    written,
)
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import ConditionalJointTrajectory, SignalCondition, TrajectoryTrigger

import robot_controllers
from robot_controllers.controllers import BranchingJointTrajectoryController, SpliceError
from robot_controllers.controllers.joint_trajectory import JointTrajectoryController
from robot_controllers.core import Controller, Replannable, SelfReport

SEED = 20261202
ULP_TICK = 137  # the tick whose command (or measured state) the mutation tests move by one ULP
READABLE_STATE = ("status", "clock_s", "time_s", "active", "active_name", "time_remaining_s", "pending")
ANSWERED_DIFFERENTLY = "the controller answered differently to identical inputs"
INPUTS_ALREADY_DIFFER = "the inputs already differ"
QUIET_COST_MS = 2.0  # what a quiet machine should show per logged call at the 95th percentile (printed)
LOADED_COST_LIMIT_MS = 20.0  # what fails the cost test: a pathological implementation, not a busy machine

SCENARIOS_FILE = Path(__file__).with_name("call_log_scenarios.py")
SOURCE_ROOT = Path(robot_controllers.__file__).resolve().parents[1]
ARCHIVE_SCRATCH = Path("/archive/datasets/pick_bt/cpp_switch/call_log")
RUN_MARKER = ".call_log_test_run"
RUNS_KEPT = 3
ONE_DAY_S = 86400.0


def call_log() -> Any:
    """The module under test. Imported here, inside each test, so a missing module fails that test on this line."""
    return importlib.import_module("robot_controllers.controllers.call_log")


# --- where the logs go ---------------------------------------------------------------------------------


def scratch_root() -> Path | None:
    """The folder for everything these tests write, or None for pytest's own temporary folder.

    WHY not always pytest's tmp_path: on Zach's box scratch output stays off /tmp and out of the repository; it
    goes to the archive disk (the folder the C++ switch work already uses). $CALL_LOG_TEST_SCRATCH points
    somewhere else; a machine without that disk falls back to pytest's temporary folder.
    """
    override = os.environ.get("CALL_LOG_TEST_SCRATCH")
    if override:
        return Path(override)
    return ARCHIVE_SCRATCH if ARCHIVE_SCRATCH.parent.is_dir() else None


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One folder for this session's logs; the logs shared between tests are in its `shared` subfolder."""
    root = scratch_root()
    if root is None:
        folder = tmp_path_factory.mktemp("call_log")
    else:
        runs = root / "pytest"
        folder = runs / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        folder.mkdir(parents=True)
        (folder / RUN_MARKER).write_text("written by tests/test_call_log.py; safe to delete\n")
        # As pytest keeps its last three temporary folders: older runs of this file go, and only folders this
        # fixture marked. WHY a day's grace: another agent's session may still be writing into a recent one.
        marked = sorted(path for path in runs.glob("run-*") if (path / RUN_MARKER).is_file())
        for old in marked[:-RUNS_KEPT]:
            if time.time() - old.stat().st_mtime > ONE_DAY_S:
                shutil.rmtree(old, ignore_errors=True)
    (folder / "shared").mkdir()
    return folder


@pytest.fixture
def folder(run_folder: Path, request: pytest.FixtureRequest) -> Path:
    """A folder of this test's own."""
    path = run_folder / re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)
    path.mkdir()
    return path


# --- reading a log -------------------------------------------------------------------------------------

CALL = re.compile(r"^(?P<name>[A-Za-z_]\w*)#(?P<number>\d+)\(")
TRAJECTORY_TEXT = re.compile(r"traj\(n=(?P<samples>\d+), ?end=(?P<end>[^,() ]+), ?sha=(?P<sha>[0-9a-f]{16})\)")
MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def lines_of(log: Path) -> list[str]:
    return Path(log).read_text().splitlines()


def call_lines(log: Path) -> list[str]:
    """The lines a comparison counts: every line that is not a comment."""
    return [line for line in lines_of(log) if not line.startswith("#")]


def method_of(line: str) -> str:
    found = CALL.match(line)
    assert found, f"not a call line (name#N(...) expected): {line[:120]!r}"
    return found["name"]


def lines_calling(log: Path, method: str) -> list[str]:
    return [line for line in call_lines(log) if method_of(line) == method]


def inputs_of(line: str) -> str:
    """`name#N(inputs)`: everything left of the arrow."""
    return line.split(" -> ", 1)[0]


def arguments_of(line: str) -> str:
    """What stands between the brackets of `name#N(...)`."""
    return inputs_of(line).split("(", 1)[1][:-1]


def output_of(line: str) -> str:
    return line.split(" -> ", 1)[1].rsplit(" | ", 1)[0]


def state_of(line: str) -> str:
    return line.rsplit(" | ", 1)[1]


def array_text(values: Any) -> str:
    """A 1-D array as the log writes it: [hex,hex,...]."""
    return "[" + ",".join(float(value).hex() for value in values) + "]"


def pieces_of(value: Any) -> list[str]:
    """The text each part of `value` must leave on its line: floats as float.hex(), strings and the other plain
    values by repr, messages and containers by their parts (a mapping's keys too)."""
    if value is None or isinstance(value, (bool, int, str)):
        return [repr(value)]
    if isinstance(value, (float, np.floating)):
        return [float(value).hex()]
    if isinstance(value, np.ndarray):
        return [float(number).hex() for number in value.ravel()]
    if isinstance(value, Mapping):
        return [piece for key in value for piece in (str(key), *pieces_of(value[key]))]
    if dataclasses.is_dataclass(value):
        return [piece for item in dataclasses.fields(value) for piece in pieces_of(getattr(value, item.name))]
    if isinstance(value, (tuple, list)):
        return [piece for item in value for piece in pieces_of(item)]
    raise TypeError(f"no pieces for a {type(value).__name__}")


def assert_state_says(line: str, expected: Mapping[str, Any]) -> None:
    """After ` | ` the line names each readable state in `expected` with its value, and none of the other
    readable-state names."""
    state = state_of(line)
    for name, value in expected.items():
        if name == "pending" and value is not None:
            pending_name, at_s = value
            after = state.split("pending=", 1)[1]
            assert repr(pending_name) in after, line
            assert at_s is None or float(at_s).hex() in after, line
        else:
            (text,) = pieces_of(value)
            assert f"{name}={text}" in state, f"{name}={text} is not in {state!r}"
    for name in READABLE_STATE:
        if name not in expected:
            assert not re.search(rf"(?<![A-Za-z_]){name}=", state), f"{name} is in {state!r}; the controller has none"


def sidecar_of(log: Path) -> Path:
    """The default sidecar folder: the log's path with `.trajectories` added."""
    return Path(f"{log}.trajectories")


def files_in(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(Path(directory).rglob("*"))
        if path.is_file()
    }


def first_difference(ours: list[str], theirs: list[str]) -> str:
    """Words for an assert message: where two records part."""
    for index, (one, other) in enumerate(zip(ours, theirs, strict=False)):
        if one != other:
            return f"entry {index} differs:\n  through the proxy: {one[:400]}\n  bare controller:   {other[:400]}"
    return f"one record has {len(ours)} entries, the other {len(theirs)}"


# --- running a controller through the proxy --------------------------------------------------------------


@dataclass
class LoggedRun:
    run: Run  # what the caller saw through the proxy
    controller: Any  # the real controller inside the proxy
    log: Path


def logged_run(build: Callable[[], Any], drive: Callable[[Any], Run], log: Path, **options: Any) -> LoggedRun:
    """Drive a fresh controller through the proxy, then close the log."""
    controller = build()
    proxy = call_log().logged(controller, log, **options)
    run = drive(proxy)
    proxy.close()
    return LoggedRun(run, controller, log)


_SHARED: dict[str, Any] = {}


def shared(key: str, make: Callable[[], Any]) -> Any:
    """`make()` once per session. Called inside test bodies, never from a fixture, so that a failure to make it
    fails the test that asked, on its own line."""
    if key not in _SHARED:
        _SHARED[key] = make()
    return _SHARED[key]


def jtc_logged(run_folder: Path) -> LoggedRun:
    log = run_folder / "shared" / "jtc.log"
    return shared("jtc", lambda: logged_run(jtc_controller, lambda controller: jtc_run(controller, SEED), log))


def branching_logged(run_folder: Path) -> LoggedRun:
    log = run_folder / "shared" / "branching.log"
    return shared(
        "branching", lambda: logged_run(branching_controller, lambda controller: branching_run(controller, SEED), log)
    )


def tick_only_logs(run_folder: Path) -> dict[str, LoggedRun]:
    """The tick-only run of the Python JTC logged four times: plain, plain again, with one ULP added to one
    command, and with one ULP added to one measured state."""

    def python_jtc() -> Any:
        return tick_only_controller(JointTrajectoryController)

    def make() -> dict[str, LoggedRun]:
        where = run_folder / "shared"
        return {
            "plain": logged_run(python_jtc, lambda controller: tick_only_run(controller, SEED), where / "tick_only.log"),
            "again": logged_run(
                python_jtc, lambda controller: tick_only_run(controller, SEED), where / "tick_only_again.log"
            ),
            "one_ulp_command": logged_run(
                lambda: OneUlpOnOneCommand(python_jtc(), ULP_TICK),
                lambda controller: tick_only_run(controller, SEED),
                where / "tick_only_one_ulp_command.log",
            ),
            "one_ulp_measured": logged_run(
                python_jtc,
                lambda controller: tick_only_run(controller, SEED, shift_measured_at=ULP_TICK),
                where / "tick_only_one_ulp_measured.log",
            ),
        }

    return shared("tick_only", make)


class StandIn:
    """A controller the call log has never heard of: a readable status and clock, and methods of its own."""

    def __init__(self) -> None:
        self.status = "running"
        self.clock_s = 0.0
        self.answer: Any = None  # what `ask` hands back: this very object
        self.received: Any = None  # what `take` was last handed: that very object
        self.error = ValueError("too far")
        self.events: list[Any] = []

    def nudge(self, amount: float) -> float:
        self.clock_s += 0.25
        return 3.0 * amount

    def ask(self) -> Any:
        return self.answer

    def take(self, value: Any) -> None:
        self.received = value

    def refuse(self) -> None:
        raise self.error

    def drain_events(self) -> list[Any]:
        events, self.events = self.events, []
        return events

    def weigh(self, mass_kg: float = 0.0, scale: float = 1.0) -> float:
        return mass_kg * scale

    def ask_about(self, question: str) -> Any:
        return self.answer


class StandInReportingPending(StandIn):
    """The stand-in, with one more readable state."""

    pending = None


def stand_in_log(folder: Path, name: str = "stand_in", **options: Any) -> tuple[Any, StandIn, Path]:
    """(the proxy, the stand-in inside it, the log's path)."""
    stand_in = StandIn()
    log = folder / f"{name}.log"
    return call_log().logged(stand_in, log, **options), stand_in, log


def outputs_of_asking(folder: Path, answers: list[Any], name: str = "asking") -> list[str]:
    """What the log writes after the arrow when a method hands back each of `answers`."""
    proxy, stand_in, log = stand_in_log(folder, name)
    for answer in answers:
        stand_in.answer = answer
        proxy.ask()
    proxy.close()
    return [output_of(line) for line in call_lines(log)]


def arguments_of_taking(folder: Path, values: list[Any], name: str = "taking") -> list[str]:
    """What the log writes between the brackets when a method is handed each of `values`."""
    proxy, _, log = stand_in_log(folder, name)
    for value in values:
        proxy.take(value)
    proxy.close()
    return [arguments_of(line) for line in call_lines(log)]


def run_python(arguments: list[str], **environment: str) -> subprocess.CompletedProcess[str]:
    """A Python process that imports robot_controllers from where this test session does."""
    paths = [str(SOURCE_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), **environment}
    return subprocess.run(
        [sys.executable, *arguments], env=env, capture_output=True, text=True, timeout=600, check=False
    )


def run_cli(*arguments: Any) -> subprocess.CompletedProcess[str]:
    return run_python(["-m", "robot_controllers.controllers.call_log", *(str(argument) for argument in arguments)])


def cpp_twin_class(monkeypatch: pytest.MonkeyPatch) -> type:
    """JointTrajectoryControllerCpp, or a skip with the reason where it cannot be built."""
    compilers = [name for name in (os.environ.get("CXX"), "c++", "g++", "clang++") if name]
    if not os.environ.get("ROBOT_CONTROLLERS_JTC_LIB") and not any(shutil.which(name) for name in compilers):
        pytest.skip("no C++17 compiler (c++, g++, clang++) and no $ROBOT_CONTROLLERS_JTC_LIB: no C++ twin here")
    root = scratch_root()
    if root is not None:
        # WHY: the first build of the twin lands in $ROBOT_CONTROLLERS_CACHE, by default under the home folder.
        monkeypatch.setenv("ROBOT_CONTROLLERS_CACHE", str(root / "cache"))
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp

    return JointTrajectoryControllerCpp


# === the seeded runs themselves, without the proxy (these pass before the module exists) ===============


def test_the_plain_jtc_run_is_repeatable_and_does_what_the_log_tests_rely_on_without_the_proxy():
    first, second = jtc_run(jtc_controller(), SEED), jtc_run(jtc_controller(), SEED)
    assert first.seen == second.seen and len(first.exchanges) == TICKS
    assert jtc_run(jtc_controller(), SEED + 1).seen != first.seen  # the seed reaches what the caller sees
    submissions = first.answers("submit")
    assert [answer.accepted for answer in submissions] == [True, True, True, False, True]
    assert submissions[2].replaced == "third" and submissions[3].reason == "in_the_past"
    assert first.answers("cancel_pending") == [True, False]
    assert len(first.answers("predicted_state")) == 3 and len(first.answers("replace_input")) == 1
    assert first.event_kinds() == ["activated", "done", "replaced", "refused", "activated", "done", "done"]
    assert {state["status"] for state in first.after_tick} == {"running", "done"}
    assert any(state["pending"] is not None for state in first.after_tick)


def test_the_branching_jtc_run_is_repeatable_and_does_what_the_log_tests_rely_on_without_the_proxy():
    first, second = branching_run(branching_controller(), SEED), branching_run(branching_controller(), SEED)
    assert first.seen == second.seen and len(first.exchanges) == TICKS
    assert branching_run(branching_controller(), SEED + 1).seen != first.seen
    events = [(event.kind, event.name) for events in first.drained for event in events]
    assert events[:7] == [
        ("load", "pick"),
        ("trigger", "camera"),
        ("branch_declined", "inspect"),
        ("branch_taken", "regrasp@bottom"),
        ("splice", "next_pick"),
        ("trigger", "stopping"),
        ("done", "next_pick"),
    ]
    assert ("branch_declined", "regrasp@bottom") in events and ("trigger", "release") in events
    assert first.answers("disarm") == [True, False]
    refused = [answer for answer in first.answers("splice") if isinstance(answer, SpliceError)]
    assert len(refused) == 1 and "in the past" in str(refused[0])
    assert Counter(first.calls)["load"] == 3 and Counter(first.calls)["arm_branch"] == 2
    assert {state["status"] for state in first.after_tick} == {"idle", "running", "done"}
    camera = next(event for events in first.drained for event in events if event.name == "camera")
    assert camera.payload["exposure_s"] == 0.004 and isinstance(camera.payload["late_s"], float)


def test_python_and_cpp_command_the_same_bits_on_the_tick_only_run_without_the_proxy(monkeypatch):
    """The oracle of the two-language log test: with this green, a log that tells the two apart is wrong."""
    cpp_class = cpp_twin_class(monkeypatch)
    python = tick_only_run(tick_only_controller(JointTrajectoryController), SEED)
    cpp = tick_only_run(tick_only_controller(cpp_class), SEED)
    assert python.seen == cpp.seen, first_difference(python.seen, cpp.seen)
    assert {state["status"] for state in python.after_tick} == {"running", "aborted", "done"}
    assert [str(answer) for answer in python.answers("tick")] == ["dt must be finite and >= 0 s, got nan"]
    assert Counter(python.calls) == {"tick": TICK_ONLY_TICKS, "replace_input": 2}
    one_ulp = tick_only_run(OneUlpOnOneCommand(tick_only_controller(JointTrajectoryController), ULP_TICK), SEED)
    assert one_ulp.seen != python.seen  # and the recorder itself sees one ULP


# === 1. the proxy does not change the run ================================================================


def test_a_plain_jtc_run_is_the_same_to_the_last_bit_with_and_without_the_proxy(run_folder):
    through_proxy = jtc_logged(run_folder)
    bare_controller = jtc_controller()
    bare = jtc_run(bare_controller, SEED)
    assert len(bare.seen) > TICKS
    assert through_proxy.run.seen == bare.seen, first_difference(through_proxy.run.seen, bare.seen)
    assert written(through_proxy.controller.diagnostics()) == written(bare_controller.diagnostics())


def test_a_branching_jtc_run_is_the_same_to_the_last_bit_with_and_without_the_proxy(run_folder):
    through_proxy = branching_logged(run_folder)
    bare_controller = branching_controller()
    bare = branching_run(bare_controller, SEED)
    assert len(bare.seen) > TICKS
    assert through_proxy.run.seen == bare.seen, first_difference(through_proxy.run.seen, bare.seen)
    assert written(through_proxy.controller.diagnostics()) == written(bare_controller.diagnostics())


def test_the_proxy_hands_over_and_hands_back_the_very_same_objects(folder):
    proxy, stand_in, _ = stand_in_log(folder)
    command = np.array([0.5, -0.25])
    stand_in.answer = command
    assert proxy.ask() is command
    measured = np.array([1.0, 2.0])
    proxy.take(measured)
    assert stand_in.received is measured
    proxy.close()
    # A real one: after an abort the JTC hands back its latched hold, the same object tick after tick.
    jtc = call_log().logged(tick_only_controller(JointTrajectoryController), folder / "latched_hold.log")
    far_off_the_path = JointState(name=JOINTS, position=np.array([5.0, 5.0]), velocity=np.zeros(2))
    held, _ = jtc.tick(far_off_the_path, PERIOD_S)
    assert jtc.status == "aborted"
    assert jtc.tick(far_off_the_path, PERIOD_S)[0] is held
    jtc.close()


def test_a_line_keeps_the_numbers_its_call_had_when_the_caller_changes_the_arrays_afterwards(folder):
    proxy, stand_in, log = stand_in_log(folder)
    stand_in.answer = np.array([0.5, -0.25])
    handed_back = proxy.ask()
    handed_back[0] = 99.0  # the caller scales its command in place
    given = np.array([1.5, 2.5])
    proxy.take(given)
    given[1] = -7.0
    proxy.close()
    asked, took = call_lines(log)
    assert output_of(asked) == array_text([0.5, -0.25])
    assert array_text([1.5, 2.5]) in arguments_of(took)


def test_the_log_has_one_line_per_call_in_call_order_and_none_for_calls_a_controller_makes_on_itself(run_folder):
    """The branching controller's splice calls its own predicted_state and its replace_input calls its own load;
    a C++ core never makes those calls through Python, so they must not be lines."""
    for logged_one in (jtc_logged(run_folder), branching_logged(run_folder)):
        assert [method_of(line) for line in call_lines(logged_one.log)] == logged_one.run.calls


# === 2. the same run gives the same bytes ================================================================


def test_the_same_seeded_run_logged_twice_gives_byte_identical_logs_and_sidecar_folders(run_folder, folder):
    for name, first in (("jtc", jtc_logged(run_folder)), ("branching", branching_logged(run_folder))):
        build, drive = SCENARIOS[name]
        second = logged_run(build, lambda controller, drive=drive: drive(controller, SEED), folder / f"{name}_again.log")
        assert first.log.read_bytes() and second.log.read_bytes() == first.log.read_bytes()
        numbers = files_in(sidecar_of(first.log))
        assert numbers and files_in(sidecar_of(second.log)) == numbers
        other_seed = logged_run(
            build, lambda controller, drive=drive: drive(controller, SEED + 1), folder / f"{name}_other_seed.log"
        )
        assert other_seed.log.read_bytes() != first.log.read_bytes()  # and the log does follow the run


def test_two_processes_with_different_hash_seeds_write_byte_identical_logs_with_no_memory_address_in_them(folder):
    """Python and C++ runs are two processes. Whatever differs between two processes of the SAME code (a hash
    seed ordering a set, an object's address in a default repr, as a callable guard has) must not reach a line."""
    call_log()
    written_by: dict[str, Path] = {}
    for hash_seed in ("1", "2"):
        written_by[hash_seed] = folder / f"hash_seed_{hash_seed}"
        written_by[hash_seed].mkdir()
        result = run_python([str(SCENARIOS_FILE), str(SEED), str(written_by[hash_seed])], PYTHONHASHSEED=hash_seed)
        assert result.returncode == 0, result.stderr
    one, other = files_in(written_by["1"]), files_in(written_by["2"])
    assert {"jtc.log", "branching.log"} <= set(one)
    assert one == other, sorted(name for name in set(one) | set(other) if one.get(name) != other.get(name))
    for name, content in one.items():
        assert not MEMORY_ADDRESS.search(content.decode()), f"{name} carries a memory address"


# === 3. the log can fail =================================================================================


def test_one_ulp_on_one_joint_of_one_command_is_found_at_that_ticks_line_as_the_controller_answering_differently(
    run_folder,
):
    logs = tick_only_logs(run_folder)
    plain, mutated = logs["plain"].log, logs["one_ulp_command"].log
    difference = call_log().compare(plain, mutated)
    assert difference is not None
    line_number = ULP_TICK + 2  # line 1 is the comment, ticks 0 .. ULP_TICK - 1 are lines 2 .. ULP_TICK + 1
    assert difference.line_number_a == line_number
    assert difference.line_a == lines_of(plain)[line_number - 1]
    assert difference.line_b == lines_of(mutated)[line_number - 1]
    assert difference.line_a.startswith(f"tick#{ULP_TICK}(")
    assert inputs_of(difference.line_a) == inputs_of(difference.line_b)
    assert ANSWERED_DIFFERENTLY in difference.verdict
    assert INPUTS_ALREADY_DIFFER not in difference.verdict
    # One ULP, on one joint, and nothing else: the two commands differ by exactly that.
    plain_command = logs["plain"].run.exchanges[ULP_TICK][3]
    mutated_command = logs["one_ulp_command"].run.exchanges[ULP_TICK][3]
    assert mutated_command.position[0] == math.nextafter(plain_command.position[0], math.inf)
    assert mutated_command.position[1] == plain_command.position[1]


def test_one_ulp_on_one_ticks_measured_state_is_found_at_that_ticks_line_as_inputs_that_already_differ(run_folder):
    logs = tick_only_logs(run_folder)
    plain, shifted = logs["plain"].log, logs["one_ulp_measured"].log
    difference = call_log().compare(plain, shifted)
    assert difference is not None
    assert difference.line_number_a == ULP_TICK + 2
    assert difference.line_a == lines_of(plain)[ULP_TICK + 1] and difference.line_b == lines_of(shifted)[ULP_TICK + 1]
    assert inputs_of(difference.line_a) != inputs_of(difference.line_b)
    assert output_of(difference.line_a) == output_of(difference.line_b)  # the controller did answer the same
    assert INPUTS_ALREADY_DIFFER in difference.verdict
    assert ANSWERED_DIFFERENTLY not in difference.verdict


def test_compare_says_what_a_byte_comparison_of_the_lines_that_are_not_comments_says(run_folder, folder):
    compare = call_log().compare
    logs = tick_only_logs(run_folder)
    plain = logs["plain"].log
    assert call_lines(plain) == call_lines(logs["again"].log) and len(call_lines(plain)) == TICK_ONLY_TICKS + 2
    assert compare(plain, logs["again"].log) is None
    assert compare(str(plain), str(plain)) is None  # a path as text is a path
    # Comment lines never count: another implementation named on line 1, a note in the middle.
    lines = lines_of(plain)
    annotated = folder / "annotated.log"
    annotated.write_text(
        "\n".join(["# implementation: somewhere:Else", *lines[1:300], "# a note", *lines[300:]]) + "\n"
    )
    assert compare(plain, annotated) is None
    # A log that stops early is not the same, whichever side it is on.
    cut_short = folder / "cut_short.log"
    cut_short.write_text("\n".join(lines[:400]) + "\n")
    stopped = compare(plain, cut_short)
    assert stopped is not None and stopped.line_number_a == 401
    assert compare(cut_short, plain) is not None
    # Nor is a log with no call in it, or no log at all.
    only_the_comment, empty = folder / "only_the_comment.log", folder / "empty.log"
    only_the_comment.write_text(lines[0] + "\n")
    empty.write_text("")
    assert compare(plain, only_the_comment) is not None and compare(empty, plain) is not None
    with pytest.raises(OSError):
        compare(plain, folder / "never_written.log")


def test_a_controller_that_reports_a_state_the_other_does_not_is_a_difference_until_both_log_the_same_state(folder):
    """The comparison is byte for byte: it does not guess that a missing `pending` means "nothing pending".
    `readable_state` narrows what is written after each call to what both controllers can be asked."""
    logged, compare = call_log().logged, call_log().compare

    def nudged_twice(build: type, name: str, **options: Any) -> Path:
        log = folder / f"{name}.log"
        with logged(build(), log, **options) as proxy:
            proxy.nudge(1.0)
            proxy.nudge(2.0)
        return log

    without, with_pending = nudged_twice(StandIn, "without"), nudged_twice(StandInReportingPending, "with_pending")
    assert "pending=None" in state_of(call_lines(with_pending)[0])
    assert "pending" not in state_of(call_lines(without)[0])
    difference = compare(without, with_pending)
    assert difference is not None and difference.line_number_a == 2
    assert ANSWERED_DIFFERENTLY in difference.verdict
    both = ("status", "clock_s")
    narrowed = nudged_twice(StandInReportingPending, "with_pending_narrowed", readable_state=both)
    assert compare(nudged_twice(StandIn, "without_narrowed", readable_state=both), narrowed) is None
    assert_state_says(call_lines(narrowed)[1], {"status": "running", "clock_s": 0.5})


# === 4. two languages ====================================================================================


def test_python_and_cpp_logs_of_the_same_tick_only_run_compare_equal_and_each_names_its_implementation(
    folder, monkeypatch
):
    logged, compare = call_log().logged, call_log().compare
    cpp_class = cpp_twin_class(monkeypatch)
    # WHY narrowed: on this branch the twin reports status and clock_s only, the Python JTC also active_name,
    # time_remaining_s and pending, and a state one side cannot be asked for is a difference. What both report
    # is compared; once the twin reports all of it, this is all of it.
    python, cpp = tick_only_controller(JointTrajectoryController), tick_only_controller(cpp_class)
    reported_by_both = tuple(name for name in READABLE_STATE if hasattr(python, name) and hasattr(cpp, name))
    assert {"status", "clock_s"} <= set(reported_by_both)
    logs: dict[str, Path] = {}
    for label, controller in (("python", python), ("cpp", cpp)):
        logs[label] = folder / f"{label}.log"
        with logged(controller, logs[label], readable_state=reported_by_both) as proxy:
            tick_only_run(proxy, SEED)
    assert compare(logs["python"], logs["cpp"]) is None
    assert call_lines(logs["python"]) == call_lines(logs["cpp"])
    assert len(call_lines(logs["python"])) == TICK_ONLY_TICKS + 2  # every tick, the refused one too, and 2 replace_input
    assert lines_of(logs["python"])[0] == (
        "# implementation: robot_controllers.controllers.joint_trajectory:JointTrajectoryController"
    )
    assert lines_of(logs["cpp"])[0] == (
        "# implementation: robot_controllers.controllers.joint_trajectory_cpp:JointTrajectoryControllerCpp"
    )
    # And across the two languages the log can fail: one ULP on one C++ command is found at its line.
    mutated = folder / "cpp_one_ulp.log"
    with logged(
        OneUlpOnOneCommand(tick_only_controller(cpp_class), ULP_TICK), mutated, readable_state=reported_by_both
    ) as proxy:
        tick_only_run(proxy, SEED)
    difference = compare(logs["python"], mutated)
    assert difference is not None and difference.line_number_a == ULP_TICK + 2
    assert ANSWERED_DIFFERENTLY in difference.verdict


# === 5. what a line looks like ===========================================================================


def test_the_first_line_is_a_comment_naming_the_implementation_inside(run_folder, folder):
    for logged_one, controller_class in (
        (jtc_logged(run_folder), JointTrajectoryController),
        (branching_logged(run_folder), BranchingJointTrajectoryController),
    ):
        first_line = lines_of(logged_one.log)[0]
        assert first_line == f"# implementation: {controller_class.__module__}:{controller_class.__qualname__}"
    proxy, _, log = stand_in_log(folder)
    proxy.close()
    assert lines_of(log) == [f"# implementation: {StandIn.__module__}:StandIn"]


def test_each_method_numbers_its_own_calls_from_zero(run_folder):
    for logged_one in (jtc_logged(run_folder), branching_logged(run_folder)):
        numbers: dict[str, list[int]] = {}
        for line in call_lines(logged_one.log):
            found = CALL.match(line)
            numbers.setdefault(found["name"], []).append(int(found["number"]))
        assert numbers["tick"] == list(range(TICKS))
        for name, numbers_seen in numbers.items():
            if name == "drain_events":
                # Whether a drain that returned nothing uses up a number is the builder's choice.
                assert numbers_seen == sorted(set(numbers_seen))
            else:
                assert numbers_seen == list(range(len(numbers_seen))), name


def test_a_tick_line_has_the_measured_state_and_dt_then_the_command_then_the_state_after_the_tick(run_folder):
    logged_one = jtc_logged(run_folder)
    tick_lines = lines_calling(logged_one.log, "tick")
    assert len(tick_lines) == TICKS
    for line, (measured, dt, _, command), state in zip(
        tick_lines, logged_one.run.exchanges, logged_one.run.after_tick, strict=True
    ):
        inputs, output = inputs_of(line), output_of(line)
        for piece in (*pieces_of(measured), float(dt).hex()):
            assert piece in inputs, f"{piece} is not in {inputs[:300]!r}"
        for piece in pieces_of(command):
            assert piece in output, f"{piece} is not in {output[:300]!r}"
        assert_state_says(line, state)
    # A message is written by its fields in declared order, and a 1-D array as [hex,hex].
    command = logged_one.run.exchanges[150][3]
    output = output_of(tick_lines[150])
    in_declared_order = [
        output.index(array_text(values))
        for values in (command.position, command.velocity, command.feedforward_effort, command.max_effort)
    ]
    assert in_declared_order == sorted(set(in_declared_order))


def test_a_branching_tick_line_has_the_signals_with_sorted_keys_and_the_state_that_controller_has(run_folder):
    logged_one = branching_logged(run_folder)
    tick_lines = lines_calling(logged_one.log, "tick")
    assert len(tick_lines) == TICKS
    for line, (measured, dt, signals, command), state in zip(
        tick_lines, logged_one.run.exchanges, logged_one.run.after_tick, strict=True
    ):
        inputs, output = inputs_of(line), output_of(line)
        for piece in (*pieces_of(measured), float(dt).hex(), *pieces_of(signals)):
            assert piece in inputs, f"{piece} is not in {inputs[:300]!r}"
        assert inputs.index("gripper_width_m") < inputs.index("vacuum_kpa")  # the run builds it the other way round
        for piece in pieces_of(command):
            assert piece in output
        assert_state_says(line, state)  # status, clock_s, time_s, active; no active_name, time_remaining_s, pending
    assert state_of(tick_lines[0]).count("status='idle'") == 1


def test_the_state_after_the_bar_is_the_state_after_the_call(run_folder):
    branching = branching_logged(run_folder)
    first_load = lines_calling(branching.log, "load")[0]
    assert_state_says(first_load, {"status": "running", "clock_s": 0.0, "time_s": None, "active": "pick"} | {
        "time_s": branching.run.after_tick[9]["time_s"]
    })
    jtc = jtc_logged(run_folder)
    first_submit = lines_calling(jtc.log, "submit")[0]
    at_s = jtc.run.answers("submit")[0].at_s
    assert f"pending=" in state_of(first_submit)
    assert_state_says(
        first_submit,
        {
            "status": "running",
            "clock_s": jtc.run.after_tick[299]["clock_s"],
            "active_name": "",
            "time_remaining_s": jtc.run.after_tick[299]["time_remaining_s"],
            "pending": ("second", at_s),
        },
    )
    first_cancel, second_cancel = lines_calling(jtc.log, "cancel_pending")
    assert "pending=None" in state_of(first_cancel) and output_of(first_cancel) == "True"
    assert output_of(second_cancel) == "False"


def test_every_answer_of_a_real_run_is_on_its_line_to_the_last_bit(run_folder):
    for logged_one in (jtc_logged(run_folder), branching_logged(run_folder)):
        lines = [line for line in call_lines(logged_one.log) if method_of(line) not in ("tick", "drain_events")]
        assert len(lines) == len(logged_one.run.returned) > 0
        for line, (method, answer) in zip(lines, logged_one.run.returned, strict=True):
            assert method_of(line) == method
            output = output_of(line)
            if isinstance(answer, Exception):
                assert output == f"raise {type(answer).__name__}({str(answer)!r})"
            elif answer is None:
                assert output == "None"
            else:
                for piece in pieces_of(answer):
                    assert piece in output, f"{method}: {piece} is not in {output[:300]!r}"


def test_a_float_is_written_as_float_hex_as_an_input_and_as_an_output(folder):
    numbers = [0.1, 1.0, -2.5e-300, 5e-324, 1.7976931348623157e308, math.pi, 137.0]
    assert outputs_of_asking(folder, numbers) == [number.hex() for number in numbers]
    for number, arguments in zip(numbers, arguments_of_taking(folder, numbers), strict=True):
        assert number.hex() in arguments


def test_nan_the_infinities_and_negative_zero_are_each_written_as_themselves(folder):
    specials = [math.nan, math.inf, -math.inf, -0.0, 0.0]
    assert outputs_of_asking(folder, specials) == ["nan", "inf", "-inf", "-0x0.0p+0", "0x0.0p+0"]
    (in_an_array,) = arguments_of_taking(folder, [np.array(specials)])
    assert "[nan,inf,-inf,-0x0.0p+0,0x0.0p+0]" in in_an_array


def test_none_bool_int_and_str_are_written_by_repr_and_a_numpy_float_as_the_float_it_is(folder):
    answers = [None, True, False, 7, -3, "ready", "it's", np.float64(0.1)]
    assert outputs_of_asking(folder, answers) == ["None", "True", "False", "7", "-3", "'ready'", repr("it's"), (0.1).hex()]


def test_a_mapping_is_written_with_sorted_keys_whichever_way_round_it_was_built(folder):
    built_one_way = {"zeta": 1.5, "alpha": 2.5, "mid": None}
    built_the_other = {"mid": None, "alpha": 2.5, "zeta": 1.5}
    one, other = outputs_of_asking(folder, [built_one_way, built_the_other])
    assert one == other
    assert one.index("alpha") < one.index("mid") < one.index("zeta")
    assert (2.5).hex() in one and (1.5).hex() in one and "None" in one
    as_inputs = arguments_of_taking(folder, [built_one_way, built_the_other])
    assert as_inputs[0] == as_inputs[1] and (2.5).hex() in as_inputs[0]


@dataclass(frozen=True)
class GripperReading:
    """A message the call log has never heard of. Its declared order is not the alphabetical one."""

    width_m: float
    force_n: float
    label: str = "left"


def test_a_message_is_written_by_its_fields_in_declared_order(folder):
    reading = GripperReading(width_m=0.0125, force_n=7.5)
    (output,) = outputs_of_asking(folder, [reading])
    assert output.index((0.0125).hex()) < output.index((7.5).hex()) < output.index("'left'")
    (arguments,) = arguments_of_taking(folder, [reading])
    assert arguments.index((0.0125).hex()) < arguments.index((7.5).hex()) < arguments.index("'left'")


def test_a_one_dimensional_array_is_a_list_of_hex_and_a_two_dimensional_one_carries_its_shape(folder):
    flat = np.array([0.5, -1.25, 3.0, 0.1, 2.0, 7.0])
    wide, tall = flat.reshape(2, 3), flat.reshape(3, 2)
    as_outputs = outputs_of_asking(folder, [flat, wide, tall])
    assert as_outputs[0] == array_text(flat)
    assert len(set(as_outputs)) == 3  # the same six numbers in three shapes are three different texts
    as_inputs = arguments_of_taking(folder, [flat, wide, tall])
    assert array_text(flat) in as_inputs[0] and len(set(as_inputs)) == 3
    for text in (*as_outputs, *as_inputs):
        for number in flat:
            assert float(number).hex() in text


def test_a_trajectory_is_written_as_its_size_end_and_digest_with_its_numbers_once_per_digest_in_the_sidecar(folder):
    proxy, _, log = stand_in_log(folder)
    first, the_same_numbers, other = cruise(), cruise(), cruise(start=0.25)
    for trajectory in (first, the_same_numbers, other, first):
        proxy.take(trajectory)
    proxy.close()
    found = [TRAJECTORY_TEXT.search(arguments_of(line)) for line in call_lines(log)]
    assert all(found), call_lines(log)
    assert {text["samples"] for text in found} == {str(len(first.t))}
    assert {text["end"] for text in found} == {float(first.t[-1]).hex()}
    digests = [text["sha"] for text in found]
    assert digests[0] == digests[1] == digests[3] != digests[2]
    for line in call_lines(log):
        assert float(first.positions[7][0]).hex() not in line  # the numbers are in the sidecar, not on the line
    numbers = files_in(sidecar_of(log))
    for digest, trajectory in ((digests[0], first), (digests[2], other)):
        (name,) = [name for name in numbers if digest in name]  # written once, under its digest
        text = numbers[name].decode()
        for number in (*trajectory.t, *trajectory.positions.ravel(), *trajectory.velocities.ravel()):
            assert float(number).hex() in text


def test_the_sidecar_folder_can_be_put_somewhere_else(folder):
    elsewhere = folder / "numbers"
    proxy, _, log = stand_in_log(folder, sidecar=elsewhere)
    proxy.take(cruise())
    proxy.close()
    (line,) = call_lines(log)
    digest = TRAJECTORY_TEXT.search(arguments_of(line))["sha"]
    assert [name for name in files_in(elsewhere) if digest in name]
    assert not sidecar_of(log).exists()


def test_every_trajectory_a_real_run_hands_over_is_a_digest_on_its_line_and_once_in_the_sidecar(run_folder):
    for logged_one in (jtc_logged(run_folder), branching_logged(run_folder)):
        handed_over = [
            line
            for line in call_lines(logged_one.log)
            if method_of(line) in ("submit", "replace_input", "load", "splice", "arm_branch")
        ]
        assert len(handed_over) >= 6
        digests = set()
        for line in handed_over:
            found = TRAJECTORY_TEXT.search(arguments_of(line))
            assert found, line[:300]
            digests.add(found["sha"])
        names = list(files_in(sidecar_of(logged_one.log)))
        for digest in digests:
            assert sum(digest in name for name in names) == 1, f"{digest} is in {names}"
    # A plan's sidecar entry can be read down to its branch: the regrasp's own numbers and the trigger's name.
    plan = pick_plan()
    everything = b"\n".join(files_in(sidecar_of(branching_logged(run_folder).log)).values()).decode()
    regrasp = plan.branches[0].then.trajectory
    assert float(regrasp.positions[40][0]).hex() in everything and "camera" in everything


def test_the_trajectory_digest_changes_with_any_array_trigger_or_branch_condition_however_deep(folder):
    plan = pick_plan()
    nominal, branch = plan.trajectory, plan.branches[0]
    regrasp = branch.then.trajectory
    camera, release = plan.triggers

    def one_ulp_up(number: float) -> float:
        return math.nextafter(number, math.inf)

    def with_one_number_moved(array: np.ndarray) -> np.ndarray:
        moved = np.array(array, dtype=float)
        moved[(3, 0) if moved.ndim == 2 else 3] = one_ulp_up(float(moved[(3, 0) if moved.ndim == 2 else 3]))
        return moved

    def with_condition(signal: str, comparison: str, threshold: float) -> ConditionalJointTrajectory:
        return plan.replace(branches=(branch.replace(condition=SignalCondition(signal, comparison, threshold)),))

    changed = {
        "one position, one ULP": plan.replace(trajectory=nominal.replace(positions=with_one_number_moved(nominal.positions))),
        "one velocity, one ULP": plan.replace(trajectory=nominal.replace(velocities=with_one_number_moved(nominal.velocities))),
        "one sample time, one ULP": plan.replace(trajectory=nominal.replace(t=with_one_number_moved(nominal.t))),
        "accelerations where there were none": plan.replace(
            trajectory=nominal.replace(accelerations=np.zeros_like(nominal.positions))
        ),
        "effort where there was none": plan.replace(trajectory=nominal.replace(effort=np.zeros_like(nominal.positions))),
        "a trigger's time": plan.replace(
            triggers=(TrajectoryTrigger(one_ulp_up(camera.at_s), camera.name, dict(camera.payload)), release)
        ),
        "a trigger's name": plan.replace(triggers=(TrajectoryTrigger(camera.at_s, "camera_2", dict(camera.payload)), release)),
        "a trigger's payload": plan.replace(
            triggers=(TrajectoryTrigger(camera.at_s, camera.name, {"exposure_s": one_ulp_up(0.004), "frames": 2}), release)
        ),
        "one trigger fewer": plan.replace(triggers=(camera,)),
        "a branch's name": plan.replace(branches=(branch.replace(name="regrasp@low"),)),
        "a branch's time": plan.replace(branches=(branch.replace(at_s=one_ulp_up(branch.at_s)),)),
        "a branch condition's threshold": with_condition("gripper_width_m", "<", one_ulp_up(0.004)),
        "a branch condition's comparison": with_condition("gripper_width_m", ">", 0.004),
        "a branch condition's signal": with_condition("vacuum_kpa", "<", 0.004),
        "one position of the branch's own trajectory": plan.replace(
            branches=(
                branch.replace(
                    then=ConditionalJointTrajectory.plain(regrasp.replace(positions=with_one_number_moved(regrasp.positions)))
                ),
            )
        ),
    }
    proxy, _, log = stand_in_log(folder)
    for message in (plan, pick_plan(), *changed.values()):
        proxy.take(message)
    proxy.close()
    digests = [TRAJECTORY_TEXT.search(arguments_of(line))["sha"] for line in call_lines(log)]
    assert digests[0] == digests[1]  # the same plan built twice is the same plan
    for what, digest in zip(changed, digests[2:], strict=True):
        assert digest != digests[0], f"{what} left the digest unchanged"
    assert len(set(digests[2:])) == len(changed)


def test_a_drain_that_returns_nothing_leaves_no_line_and_one_that_returns_events_writes_every_field_of_each(
    run_folder,
):
    for logged_one in (branching_logged(run_folder), jtc_logged(run_folder)):
        drain_lines = lines_calling(logged_one.log, "drain_events")
        # The run drains after every one of its 2000 ticks; only these came back with anything.
        assert 0 < len(drain_lines) == len(logged_one.run.drained) < TICKS
        for line, events in zip(drain_lines, logged_one.run.drained, strict=True):
            output = output_of(line)
            for event in events:
                assert event.kind in output
                for item in dataclasses.fields(event):
                    if item.name != "kind":
                        for piece in pieces_of(getattr(event, item.name)):
                            assert piece in output, f"{item.name}: {piece} is not in {output[:400]!r}"
    # A payload's floats are hex too: the camera trigger's exposure and how late the tick was.
    branching = branching_logged(run_folder)
    camera = next(event for events in branching.run.drained for event in events if event.name == "camera")
    camera_line = next(line for line in lines_calling(branching.log, "drain_events") if "'camera'" in line)
    assert (0.004).hex() in camera_line and float(camera.payload["late_s"]).hex() in camera_line


def test_a_raised_exception_is_written_as_the_output_and_reaches_the_caller_as_the_same_object(run_folder, folder):
    proxy, stand_in, log = stand_in_log(folder)
    with pytest.raises(ValueError) as caught:
        proxy.refuse()
    assert caught.value is stand_in.error
    assert proxy.nudge(1.0) == 3.0  # and the proxy goes on working
    proxy.close()
    refusal, after = call_lines(log)
    assert inputs_of(refusal) == "refuse#0()"
    assert output_of(refusal) == "raise ValueError('too far')"
    assert_state_says(refusal, {"status": "running", "clock_s": 0.0})  # the state is written after a refusal too
    assert after.startswith("nudge#0(")
    # Real refusals: the branching controller's SpliceError, and the JTC's ValueError for a NaN dt.
    branching = branching_logged(run_folder)
    (refused,) = [answer for answer in branching.run.answers("splice") if isinstance(answer, SpliceError)]
    (splice_line,) = [line for line in lines_calling(branching.log, "splice") if " -> raise " in line]
    assert output_of(splice_line) == f"raise SpliceError({str(refused)!r})"
    (tick_line,) = [line for line in lines_calling(tick_only_logs(run_folder)["plain"].log, "tick") if " -> raise " in line]
    assert output_of(tick_line) == "raise ValueError('dt must be finite and >= 0 s, got nan')"
    assert "nan" in inputs_of(tick_line)


# === 6. any method, without a table ======================================================================


def test_a_method_the_module_has_never_heard_of_is_logged_by_name_with_its_argument_and_result(folder):
    proxy, _, log = stand_in_log(folder)
    assert proxy.nudge(0.75) == 2.25
    assert proxy.nudge(amount=-1.5) == -4.5
    assert proxy.ask() is None
    proxy.close()
    first, second, asked = call_lines(log)
    assert first.startswith("nudge#0(") and second.startswith("nudge#1(") and inputs_of(asked) == "ask#0()"
    assert (0.75).hex() in arguments_of(first) and output_of(first) == (2.25).hex()
    assert "amount" in arguments_of(second) and (-1.5).hex() in arguments_of(second)
    assert output_of(second) == (-4.5).hex()
    assert_state_says(first, {"status": "running", "clock_s": 0.25})
    assert_state_says(second, {"status": "running", "clock_s": 0.5})


# === 7. still the controller, to whoever asks ============================================================


@pytest.mark.parametrize(
    "build", [jtc_controller, branching_controller, StandIn], ids=["plain jtc", "branching jtc", "stand-in"]
)
def test_the_proxy_is_an_instance_of_the_class_of_the_controller_inside(build, folder):
    controller = build()
    proxy = call_log().logged(controller, folder / "isinstance.log")
    assert proxy is not controller
    assert isinstance(proxy, type(controller))
    for protocol in (Controller, Replannable, SelfReport):
        assert isinstance(proxy, protocol) == isinstance(controller, protocol)
    proxy.close()


def test_attribute_reads_and_writes_reach_the_real_controller_and_leave_no_line(folder):
    controller = branching_controller()
    log = folder / "attributes.log"
    proxy = call_log().logged(controller, log)
    assert (proxy.status, proxy.clock_s, proxy.active) == ("idle", 0.0, "")
    assert proxy.config is controller.config
    assert not hasattr(proxy, "pending") and not hasattr(proxy, "no_such_attribute")
    proxy.continuity_tol_rad = 0.125
    assert controller.continuity_tol_rad == 0.125
    proxy.note = "set through the proxy"
    assert controller.note == "set through the proxy"
    controller.time_s = 4.5
    assert proxy.time_s == 4.5
    proxy.close()
    assert call_lines(log) == []


# === 8. the lines reach the disk =========================================================================


def test_the_lines_are_on_disk_after_close_and_closing_twice_does_no_harm(folder):
    proxy, _, log = stand_in_log(folder)
    for amount in (1.0, 2.0, 3.0):
        proxy.nudge(amount)
    proxy.close()
    assert len(call_lines(log)) == 3 and log.read_text().endswith("\n")
    proxy.close()
    assert len(call_lines(log)) == 3


def test_the_lines_are_on_disk_after_leaving_a_with_block_also_when_an_exception_ends_it(folder):
    logged = call_log().logged
    log = folder / "with_block.log"
    with logged(StandIn(), log) as proxy:
        assert proxy.nudge(1.0) == 3.0
        proxy.nudge(2.0)
    assert len(call_lines(log)) == 2 and log.read_text().endswith("\n")
    interrupted = folder / "interrupted.log"
    with pytest.raises(KeyboardInterrupt), logged(StandIn(), interrupted) as proxy:
        proxy.nudge(1.0)
        raise KeyboardInterrupt
    assert len(call_lines(interrupted)) == 1


NEVER_CLOSES_ITS_LOG = """\
import sys
from robot_controllers.controllers.call_log import logged

class Counter:
    status = "running"
    clock_s = 0.0
    def step(self, amount):
        self.clock_s += amount
        return self.clock_s

proxy = logged(Counter(), sys.argv[1])
for _ in range(5):
    proxy.step(0.25)
"""


@pytest.mark.parametrize(
    ("last_statement", "exit_code"),
    [("", 0), ("sys.exit(3)\n", 3), ("raise RuntimeError('the run died')\n", 1)],
    ids=["falls off the end", "calls sys.exit", "dies of an unhandled exception"],
)
def test_the_lines_are_on_disk_after_a_process_that_never_closed_its_log_exits(last_statement, exit_code, folder):
    call_log()
    log = folder / "never_closed.log"
    result = run_python(["-c", NEVER_CLOSES_ITS_LOG + last_statement, str(log)])
    assert result.returncode == exit_code, result.stderr
    lines = call_lines(log)
    assert [method_of(line) for line in lines] == ["step"] * 5
    assert output_of(lines[-1]) == (1.25).hex() and log.read_text().endswith("\n")
    assert lines_of(log)[0].startswith("# implementation: ") and lines_of(log)[0].endswith(":Counter")


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full, the device every write to which fails")
def test_a_write_that_fails_is_raised_to_the_caller_not_swallowed(folder):
    proxy = call_log().logged(StandIn(), Path("/dev/full"), sidecar=folder / "sidecar")
    with pytest.raises(OSError):
        for _ in range(5):
            proxy.nudge(1.0)
        proxy.close()  # buffered lines may only fail here: then here is where it must be said


# === 9. the command line =================================================================================


def test_the_command_line_compare_exits_0_on_the_same_logs_and_1_with_the_line_and_the_verdict_on_others(
    run_folder, folder
):
    logs = tick_only_logs(run_folder)
    plain = logs["plain"].log
    same = run_cli("compare", plain, logs["again"].log)
    assert same.returncode == 0, same.stdout + same.stderr
    assert str(len(call_lines(plain))) in same.stdout  # how many calls were compared: "the same" of nothing shows
    answered = run_cli("compare", plain, logs["one_ulp_command"].log)
    assert answered.returncode == 1, answered.stdout + answered.stderr
    assert str(ULP_TICK + 2) in answered.stdout and ANSWERED_DIFFERENTLY in answered.stdout
    entered_earlier = run_cli("compare", plain, logs["one_ulp_measured"].log)
    assert entered_earlier.returncode == 1
    assert str(ULP_TICK + 2) in entered_earlier.stdout and INPUTS_ALREADY_DIFFER in entered_earlier.stdout
    assert run_cli("compare", plain, folder / "never_written.log").returncode != 0
    # Two logs without a single call are not a proof of anything: never exit 0 on them.
    hollow_a, hollow_b = folder / "hollow_a.log", folder / "hollow_b.log"
    for hollow in (hollow_a, hollow_b):
        hollow.write_text(lines_of(plain)[0] + "\n")
    assert run_cli("compare", hollow_a, hollow_b).returncode != 0


def test_the_command_line_summary_prints_the_calls_per_method_and_the_number_of_lines(run_folder):
    log = jtc_logged(run_folder).log
    result = run_cli("summary", log)
    assert result.returncode == 0, result.stderr
    calls = Counter(method_of(line) for line in call_lines(log))
    assert calls["tick"] == TICKS and calls["submit"] == 5 and calls["cancel_pending"] == 2
    for method, count in calls.items():
        on_one_line = rf"(?m)^(?=.*\b{method}\b)(?=.*\b{count}\b).*$"
        assert re.search(on_one_line, result.stdout), f"no line with {method} and {count} in:\n{result.stdout}"
    total = sum(calls.values())
    assert re.search(rf"\b({total}|{total + 1})\b", result.stdout)  # the call lines, or those and the comment line


# === 10. what logging costs ==============================================================================


def percentile_95(durations_ms: list[float]) -> float:
    return sorted(durations_ms)[math.ceil(0.95 * len(durations_ms)) - 1]


def tick_durations_ms(controller: Any, inputs: list[tuple[JointState, float]]) -> list[float]:
    durations = []
    for measured, dt in inputs:
        started = time.perf_counter_ns()
        controller.tick(measured, dt)
        durations.append((time.perf_counter_ns() - started) / 1e6)
    return durations


def test_logging_a_2000_tick_run_costs_under_20_ms_a_call_at_the_95th_percentile(folder, capsys):
    """A measurement more than a test: it prints what a logged tick costs next to a bare one. On a quiet machine
    the 95th percentile should be under 2 ms; it FAILS only above 20 ms, because this box is often loaded and the
    point is to catch a pathological implementation (a flush or a hash per call), not to benchmark."""
    logged = call_log().logged
    rng = np.random.default_rng(SEED)
    start = np.array(jtc_controller().trajectory.positions[0], dtype=float)
    inputs = []
    for tick_number in range(TICKS):
        dt = seeded_dt(rng, tick_number)
        inputs.append((JointState(name=JOINTS, position=measured_near(start, rng), velocity=np.zeros(2)), dt))
    bare_ms = percentile_95(tick_durations_ms(jtc_controller(), inputs))
    attempts: list[tuple[float, float]] = []  # (95th percentile of a logged tick, mean per call with close())
    for attempt in range(3):  # a loaded machine gets three goes; the quietest one counts
        proxy = logged(jtc_controller(), folder / f"cost_{attempt}.log")
        durations = tick_durations_ms(proxy, inputs)
        started = time.perf_counter_ns()
        proxy.close()
        close_ms = (time.perf_counter_ns() - started) / 1e6
        attempts.append((percentile_95(durations), (sum(durations) + close_ms) / len(durations)))
        if attempts[-1][0] <= QUIET_COST_MS:
            break
    logged_ms, mean_ms = min(attempts)
    report = (
        f"call log cost over {TICKS} ticks: 95th percentile {logged_ms:.3f} ms per logged tick "
        f"(bare tick {bare_ms:.3f} ms), mean {mean_ms:.3f} ms per call with close(); "
        f"quiet-machine target {QUIET_COST_MS:.0f} ms, fails above {LOADED_COST_LIMIT_MS:.0f} ms"
    )
    (folder / "cost.txt").write_text(report + "\n")
    with capsys.disabled():
        print("\n" + report)
    assert logged_ms <= LOADED_COST_LIMIT_MS, report
    assert mean_ms <= LOADED_COST_LIMIT_MS, report


# === 11. the four follow-ups of the independent check ====================================================


def test_keyword_arguments_are_written_in_sorted_order_whatever_order_the_caller_wrote_them_in(folder):
    """WHY sorted: Python's caller and a C++ adapter's caller may spell the same call with its keywords in another
    order, and the same call must be the same line."""
    proxy, _, log = stand_in_log(folder)
    proxy.weigh(mass_kg=2.0, scale=3.0)
    proxy.weigh(scale=3.0, mass_kg=2.0)
    proxy.close()
    first, second = call_lines(log)
    assert first.replace("weigh#0(", "weigh#(", 1) == second.replace("weigh#1(", "weigh#(", 1)
    assert arguments_of(first) == f"mass_kg={(2.0).hex()}, scale={(3.0).hex()}"


def test_a_difference_names_the_line_of_each_log_side_by_side_and_the_command_line_prints_both(folder):
    call_log_module = call_log()
    names = [field.name for field in dataclasses.fields(call_log_module.Difference)]
    assert names[:2] == ["line_number_a", "line_number_b"], names
    proxy, _, log_a = stand_in_log(folder, "a")
    proxy.nudge(1.0)
    proxy.nudge(2.0)
    proxy.close()
    lines = lines_of(log_a)
    log_b = folder / "b.log"  # one comment more before the calls, and the second call answered differently
    log_b.write_text("\n".join([lines[0], "# a note", lines[1], lines[2].replace(" -> ", " -> 0x0p+0 ~", 1)]) + "\n")
    difference = call_log_module.compare(log_a, log_b)
    assert difference is not None
    assert (difference.line_number_a, difference.line_number_b) == (3, 4)
    printed = run_cli("compare", log_a, log_b)
    assert printed.returncode == 1, printed.stdout + printed.stderr
    assert "line 3 of A" in printed.stdout and "line 4 of B" in printed.stdout, printed.stdout


@pytest.mark.parametrize(
    "question",
    ["a -> b", "(a -> b", "a ) -> b", "it's a -> b"],
    ids=["arrow", "arrow_after_an_open_bracket", "arrow_after_a_close_bracket", "arrow_after_a_quote"],
)
def test_an_input_that_itself_holds_an_arrow_still_gets_the_right_verdict(folder, question):
    """The arrow that parts inputs from output is the one after the call's closing bracket, not the first one."""
    compare = call_log().compare

    def asked(name: str, question_asked: str, answer: Any) -> Path:
        proxy, stand_in, log = stand_in_log(folder, name)
        stand_in.answer = answer
        proxy.ask_about(question_asked)
        proxy.close()
        return log

    same_question = compare(asked("yes", question, "yes"), asked("no", question, "no"))
    assert same_question is not None and ANSWERED_DIFFERENTLY in same_question.verdict, same_question
    other_question = compare(asked("b", question, "yes"), asked("c", question[:-1] + "c", "yes"))
    assert other_question is not None and INPUTS_ALREADY_DIFFER in other_question.verdict, other_question


def test_the_command_line_runs_under_python_dash_OO_where_docstrings_are_gone(folder):
    proxy, _, log = stand_in_log(folder)
    proxy.nudge(1.0)
    proxy.close()
    result = run_python(["-OO", "-m", "robot_controllers.controllers.call_log", "summary", str(log)])
    assert result.returncode == 0, result.stderr
    assert re.search(r"(?m)^nudge\s+1$", result.stdout), result.stdout
    help_text = run_python(["-OO", "-m", "robot_controllers.controllers.call_log", "--help"])
    assert help_text.returncode == 0, help_text.stderr


def test_the_trajectory_digest_is_over_the_values_as_float64_so_the_dtype_they_came_in_does_not_count(folder):
    """What the module docstring of trajectory_digest says: the laws compute in float64, so an int or float32
    array with the same values is the same trajectory to them, and has the same digest."""
    digest = call_log().trajectory_digest
    nominal = pick_plan().trajectory
    whole = np.round(np.array(nominal.positions, dtype=float))
    as_float64, as_int, as_float32 = (
        nominal.replace(positions=whole.astype(kind)) for kind in (np.float64, np.int64, np.float32)
    )
    assert digest(as_float64) == digest(as_int) == digest(as_float32)
