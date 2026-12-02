"""The ruler of robot_controllers' part of the language line (robot_msgs.language, contract sections 3 and 4).

WHY (Zach, 2026-11-25: "Switching between python and cpp should be a single line change in your robotics stack";
2026-12-02: "for the same inputs we get the same outputs, and its faster"): a stack asks for the joint trajectory
controllers by their Python reference, and the line decides which side runs. For that this package declares two
rows in its own robot-sdk.toml, one per controller:

    [[implementations]]
    python        = "robot_controllers.controllers.joint_trajectory:JointTrajectoryController"
    cpp           = "robot_controllers.controllers.joint_trajectory_cpp:JointTrajectoryControllerCpp"
    cpp_available = "robot_controllers.controllers.joint_trajectory_cpp:cpp_available"
    parity        = "tests/test_cpp_parity*.py"

and the same for BranchingJointTrajectoryController / BranchingJointTrajectoryControllerCpp. Each adapter module
has a `cpp_available(*args, **kwargs)` that answers "" or one plain sentence (no C++ compiler found, the compile
failed: <first line>, more than 64 joints, ...) and never raises for those cases.

What is held here:
  a. every row counts (robot_msgs.language.problems is empty AND both rows are there to count);
  b. asked "cpp" (mixed and strict), the twin is chosen and what build() returns is the twin, and it ticks;
  c. asked "python", the reference runs and nothing of the C++ side is imported or loaded (own process);
  d. with no compiler (own process: CXX at a missing file, an empty PATH, an empty cache), cpp_available says why
     in one sentence, choose falls back to Python with that sentence, strict raises NoImplementation, and nothing
     raises anything else; the same with a compiler that fails, and for more than 64 joints;
  e. the call log of one seeded scenario per controller is byte-identical across the two languages, and its first
     comment line names the implementation that ran: the per-package form of the whole-run proof (contract 7);
  f. the twin's command nudged one ULP on one tick is reported as "the controller answered differently to
     identical inputs".

robot_msgs.language is imported inside each test. A test is skipped only when robot_msgs has no language module at
all (robot_msgs main before the language line lands), never when the module is there.

Read-only to whoever adds the rows and cpp_available: a test that cannot be passed is reported FAIL, never edited.
Run with ROBOT_CONTROLLERS_CACHE set and, so pytest's own scratch stays off /tmp, --basetemp.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from call_log_scenarios import (
    BRANCHING_STATE,
    JOINTS,
    JTC_STATE,
    OneUlpOnOneCommand,
    branching_run,
    jtc_run,
    swing,
)
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

import robot_controllers
import robot_msgs
from robot_controllers.controllers.branching_jtc import BranchingJointTrajectoryController
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

REPOSITORY = Path(__file__).resolve().parents[1]
JTC = "robot_controllers.controllers.joint_trajectory:JointTrajectoryController"
JTC_TWIN = "robot_controllers.controllers.joint_trajectory_cpp:JointTrajectoryControllerCpp"
BRANCHING = "robot_controllers.controllers.branching_jtc:BranchingJointTrajectoryController"
BRANCHING_TWIN = "robot_controllers.controllers.branching_jtc_cpp:BranchingJointTrajectoryControllerCpp"
CPP_MODULES = ("robot_controllers.controllers.joint_trajectory_cpp", "robot_controllers.controllers.branching_jtc_cpp")
LIBRARY_STEM = "librobot_controllers_"  # librobot_controllers_jtc-<digest>.so, librobot_controllers_bjtc-<digest>.so
ANSWERED_DIFFERENTLY = "the controller answered differently to identical inputs"
SEED = 20261202
ULP_TICK = {"jtc": 500, "branching": 300}  # both well inside a moving stretch of their scenario


def language_module():
    """robot_msgs.language, or a skip when robot_msgs has no such module (never when it is there but broken)."""
    try:
        return importlib.import_module("robot_msgs.language")
    except ModuleNotFoundError as error:
        if error.name == "robot_msgs.language":
            pytest.skip(f"robot_msgs at {Path(robot_msgs.__file__).parent} has no language module yet")
        raise


def jtc_config() -> JointTrajectoryConfig:
    """call_log_scenarios.jtc_controller's config, so the scenario runs as the call log's own tests run it."""
    return JointTrajectoryConfig(
        max_effort_nm=(3.0, 2.0),
        continuity_tol_rad=0.05,
        continuity_tol_rad_s=0.5,
        start_tolerance_rad=0.2,
        blend_s=0.05,
    )


def branching_config() -> JointTrajectoryConfig:
    return JointTrajectoryConfig(max_effort_nm=2.5)


def at_rest(trajectory: JointTrajectory) -> JointState:
    return JointState(name=tuple(trajectory.joint_names), position=np.array(trajectory.positions[0], dtype=float))


def wide_trajectory(joints: int) -> JointTrajectory:
    names = tuple(f"joint_{index}" for index in range(joints))
    return JointTrajectory(t=[0.0, 1.0], joint_names=names, positions=np.zeros((2, joints)))


def import_paths() -> str:
    """PYTHONPATH for a child process: the very robot_controllers and robot_msgs this process imported, and tests/."""
    folders = [Path(robot_controllers.__file__).parents[1], Path(robot_msgs.__file__).parents[1], Path(__file__).parent]
    return os.pathsep.join(str(folder) for folder in folders)


def run_child(script: str, environment: dict[str, str]) -> dict:
    """Run `script` in a fresh interpreter and return the JSON it prints last. The child prints a traceback and
    exits non-zero on any exception, which fails the test with that traceback."""
    child = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert child.returncode == 0, f"the child process failed:\n{child.stdout}\n{child.stderr}"
    return json.loads(child.stdout.strip().splitlines()[-1])


def child_environment(cache: Path, **extra: str) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in ("ROBOT_CONTROLLERS_JTC_LIB", "ROBOT_CONTROLLERS_BJTC_LIB", "CXX", "PYTHONPATH")
    }
    environment.update(PYTHONPATH=import_paths(), ROBOT_CONTROLLERS_CACHE=str(cache), **extra)
    return environment


# --- a. every row counts --------------------------------------------------------------------------------------


def test_every_row_of_robot_controllers_counts():
    language = language_module()
    assert language.problems("robot_controllers") == []
    # WHY also asked by name: problems() is [] for a package with no rows at all, so on its own it cannot tell
    # "both rows count" from "nothing was declared".
    for python, cpp in ((JTC, JTC_TWIN), (BRANCHING, BRANCHING_TWIN)):
        row = language.find(python, "cpp")
        assert row is not None, f"robot-sdk.toml at {REPOSITORY} has no [[implementations]] row for {python}"
        assert row["target"] == cpp, f"the row for {python} does not count: {row['why']}"
        assert row["parity"], f"the row for {python} counts with no parity file: {row}"


# --- b. asked cpp: the twin is chosen, built and ticks ------------------------------------------------------


@pytest.mark.parametrize("strict", [False, True], ids=["mixed", "strict"])
@pytest.mark.parametrize(
    "part, reference, twin",
    [("jtc", JointTrajectoryController, JTC_TWIN), ("branching", BranchingJointTrajectoryController, BRANCHING_TWIN)],
)
def test_asked_cpp_chooses_the_twin(part, reference, twin, strict):
    language = language_module()
    choice = language.Language("cpp", strict=strict).choose(part, reference)
    assert (choice.language, choice.target) == ("cpp", twin), choice.why
    assert choice.parity, choice
    assert all(Path(file).name.startswith("test_cpp_parity") for file in choice.parity), choice.parity


@pytest.mark.parametrize("strict", [False, True], ids=["mixed", "strict"])
def test_asked_cpp_builds_the_jtc_twin_and_it_ticks(strict):
    language = language_module().Language("cpp", strict=strict)
    trajectory = swing()
    controller = language.build("jtc", JointTrajectoryController, trajectory, jtc_config())
    assert f"{type(controller).__module__}:{type(controller).__qualname__}" == JTC_TWIN
    command, _ = controller.tick(at_rest(trajectory), 0.01)
    assert np.all(np.isfinite(command.position)) and len(command.position) == len(JOINTS)
    row = language.rows()[0]
    assert (row["part"], row["asked"], row["ran"], row["target"]) == ("jtc", "cpp", "cpp", JTC_TWIN)


@pytest.mark.parametrize("strict", [False, True], ids=["mixed", "strict"])
def test_asked_cpp_builds_the_branching_twin_and_it_ticks(strict):
    language = language_module().Language("cpp", strict=strict)
    trajectory = swing()
    controller = language.build("branching", BranchingJointTrajectoryController, trajectory, branching_config())
    assert f"{type(controller).__module__}:{type(controller).__qualname__}" == BRANCHING_TWIN
    command, _ = controller.tick(at_rest(trajectory), 0.01, {})
    assert np.all(np.isfinite(command.position)) and len(command.position) == len(JOINTS)
    assert controller.status == "running"
    row = language.rows()[0]
    assert (row["part"], row["asked"], row["ran"], row["target"]) == ("branching", "cpp", "cpp", BRANCHING_TWIN)


# --- c. asked python: the reference, and nothing of C++ is loaded -------------------------------------------

CHILD_ASKED_PYTHON = """
    import json, sys
    import numpy as np
    from pathlib import Path
    from robot_msgs.language import Language
    from robot_msgs.sensor import JointState
    from call_log_scenarios import swing
    from robot_controllers.controllers.branching_jtc import BranchingJointTrajectoryController
    from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

    language = Language("python")
    trajectory = swing()
    rest = JointState(name=tuple(trajectory.joint_names), position=np.array(trajectory.positions[0], dtype=float))
    jtc = language.build("jtc", JointTrajectoryController, trajectory, JointTrajectoryConfig())
    branching = language.build("branching", BranchingJointTrajectoryController, trajectory, JointTrajectoryConfig())
    jtc.tick(rest, 0.01)
    branching.tick(rest, 0.01, {})
    maps = Path("/proc/self/maps").read_text() if Path("/proc/self/maps").exists() else ""
    print(json.dumps({
        "classes": [type(jtc).__module__ + ":" + type(jtc).__qualname__,
                    type(branching).__module__ + ":" + type(branching).__qualname__],
        "rows": [(row["ran"], row["why"]) for row in language.rows()],
        "cpp_modules": sorted(name for name in sys.modules if name.endswith(("joint_trajectory_cpp", "branching_jtc_cpp"))),
        "libraries": sorted({line.split()[-1] for line in maps.splitlines() if "librobot_controllers_" in line}),
    }))
"""


def test_asked_python_runs_the_reference_and_never_loads_cpp(tmp_path):
    language_module()
    cache = tmp_path / "empty_cache"
    cache.mkdir()
    seen = run_child(CHILD_ASKED_PYTHON, child_environment(cache))
    assert seen["classes"] == [JTC, BRANCHING]
    assert seen["rows"] == [["python", "the line says python"]] * 2
    assert seen["cpp_modules"] == [], "asked python, a C++ adapter module was imported"
    assert seen["libraries"] == [], "asked python, a compiled controller library was loaded"
    assert list(cache.iterdir()) == [], "asked python, something was compiled into the cache"


# --- d. no compiler, a failing compiler, too many joints -----------------------------------------------------

CHILD_WITHOUT_CPP = """
    import json
    import numpy as np
    from robot_msgs.language import Language, NoImplementation
    from robot_msgs.sensor import JointState
    from call_log_scenarios import swing
    from robot_controllers.controllers.branching_jtc import BranchingJointTrajectoryController
    from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController
    from robot_controllers.controllers import joint_trajectory_cpp, branching_jtc_cpp

    trajectory = swing()
    rest = JointState(name=tuple(trajectory.joint_names), position=np.array(trajectory.positions[0], dtype=float))
    seen = {}
    for part, reference, adapter, extra in (
        ("jtc", JointTrajectoryController, joint_trajectory_cpp, ()),
        ("branching", BranchingJointTrajectoryController, branching_jtc_cpp, ({},)),
    ):
        config = JointTrajectoryConfig()
        bare = adapter.cpp_available()
        with_arguments = adapter.cpp_available(trajectory, config)
        choice = Language("cpp").choose(part, reference)
        mixed = Language("cpp")
        built = mixed.build(part, reference, trajectory, config)
        built.tick(rest, 0.01, *extra)
        try:
            Language("cpp", strict=True).choose(part, reference)
            strict = "no exception"
        except NoImplementation as refusal:
            strict = "NoImplementation: " + str(refusal)
        try:
            Language("cpp", strict=True).build(part, reference, trajectory, config)
            strict_build = "no exception"
        except NoImplementation as refusal:
            strict_build = "NoImplementation"
        seen[part] = {
            "bare": bare,
            "with_arguments": with_arguments,
            "choice": [choice.language, choice.target, choice.why],
            "built": type(built).__module__ + ":" + type(built).__qualname__,
            "row": [mixed.rows()[0]["ran"], mixed.rows()[0]["why"]],
            "strict": strict,
            "strict_build": strict_build,
        }
    print(json.dumps(seen))
"""


def one_sentence(text: object) -> bool:
    """One plain sentence: a non-empty string on one line, not a traceback."""
    return (
        isinstance(text, str)
        and text.strip() != ""
        and "\n" not in text
        and "Traceback" not in text
        and len(text) < 400
    )


def check_python_fallback(seen: dict, word: str) -> None:
    for part, reference in (("jtc", JTC), ("branching", BRANCHING)):
        answers = seen[part]
        sentence = answers["bare"]
        assert one_sentence(sentence), f"{part}: cpp_available() answered {sentence!r}"
        assert word in sentence.lower(), f"{part}: {sentence!r} does not say {word!r}"
        assert answers["with_arguments"] == sentence, answers
        assert answers["choice"] == ["python", reference, sentence], answers["choice"]
        assert answers["built"] == reference
        assert answers["row"] == ["python", sentence]
        assert answers["strict"].startswith("NoImplementation: "), answers["strict"]
        assert part in answers["strict"] and sentence in answers["strict"], answers["strict"]
        assert answers["strict_build"] == "NoImplementation"


def test_with_no_compiler_the_line_falls_back_to_python_with_why(tmp_path):
    language_module()
    cache, empty_path = tmp_path / "empty_cache", tmp_path / "empty_path"
    cache.mkdir()
    empty_path.mkdir()
    # WHY these three: the adapter looks for $CXX, then c++, g++ and clang++ on PATH, and needs no compiler at all
    # when the cache already holds a library built from the current sources.
    environment = child_environment(cache, CXX=str(tmp_path / "no_such_compiler"), PATH=str(empty_path))
    seen = run_child(CHILD_WITHOUT_CPP, environment)
    check_python_fallback(seen, "compiler")
    assert list(cache.iterdir()) == []


def test_with_a_compiler_that_fails_the_line_falls_back_to_python_with_why(tmp_path):
    language_module()
    cache, compiler = tmp_path / "empty_cache", tmp_path / "broken_compiler"
    cache.mkdir()
    compiler.write_text("#!/bin/sh\necho 'error: this compiler is broken on purpose' >&2\nexit 1\n")
    compiler.chmod(0o755)
    seen = run_child(CHILD_WITHOUT_CPP, child_environment(cache, CXX=str(compiler)))
    check_python_fallback(seen, "fail")
    for part in ("jtc", "branching"):
        assert "this compiler is broken on purpose" in seen[part]["bare"], seen[part]["bare"]


@pytest.mark.parametrize(
    "part, reference, module",
    [
        ("jtc", JointTrajectoryController, "robot_controllers.controllers.joint_trajectory_cpp"),
        ("branching", BranchingJointTrajectoryController, "robot_controllers.controllers.branching_jtc_cpp"),
    ],
)
def test_more_than_64_joints_falls_back_to_python_with_why(part, reference, module):
    language = language_module()
    adapter = importlib.import_module(module)
    trajectory = wide_trajectory(65)
    sentence = adapter.cpp_available(trajectory, JointTrajectoryConfig())
    assert one_sentence(sentence) and "64" in sentence, sentence
    assert adapter.cpp_available(wide_trajectory(64), JointTrajectoryConfig()) == ""
    line = language.Language("cpp")
    controller = line.build(part, reference, trajectory, JointTrajectoryConfig())
    assert type(controller) is reference
    assert line.rows()[0]["why"] == sentence
    with pytest.raises(language.NoImplementation):
        language.Language("cpp", strict=True).build(part, reference, trajectory, JointTrajectoryConfig())


# --- e, f. the call log across languages ---------------------------------------------------------------------

SCENARIOS = {
    # part: (reference, its twin, its config, the seeded run, what both sides can be asked between calls)
    "jtc": (JointTrajectoryController, JTC_TWIN, jtc_config, jtc_run, JTC_STATE),
    "branching": (BranchingJointTrajectoryController, BRANCHING_TWIN, branching_config, branching_run, BRANCHING_STATE),
}


def logged_run(part: str, word: str, log: Path, *, nudge_at: int | None = None):
    """Build `part` through the line asked `word`, log every call of the seeded scenario, and return the Run."""
    from robot_controllers.controllers.call_log import logged

    reference, _, config, run, state = SCENARIOS[part]
    language = language_module().Language(word, strict=True)
    trajectory = swing() if part == "jtc" else None
    controller = language.build(part, reference, trajectory, config())
    if nudge_at is not None:
        controller = OneUlpOnOneCommand(controller, nudge_at)
    proxy = logged(controller, log, readable_state=state)
    try:
        return run(proxy, SEED)
    finally:
        proxy.close()


def comment_lines(log: Path) -> list[str]:
    return [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("#")]


def call_counts(log: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            name = line.split("#", 1)[0]
            counts[name] = counts.get(name, 0) + 1
    return counts


@pytest.mark.parametrize("part", ["jtc", "branching"])
def test_the_call_log_is_the_same_in_both_languages(part, tmp_path):
    from robot_controllers.controllers.call_log import compare

    reference, twin, *_ = SCENARIOS[part]
    python_log, cpp_log = tmp_path / f"{part}.python.log", tmp_path / f"{part}.cpp.log"
    logged_run(part, "python", python_log)
    logged_run(part, "cpp", cpp_log)
    assert comment_lines(python_log)[0] == f"# implementation: {reference.__module__}:{reference.__qualname__}"
    assert comment_lines(cpp_log)[0] == f"# implementation: {twin}"
    counts = call_counts(python_log)
    # The scenario exercises what the language line has to keep the same, not only tick.
    if part == "jtc":
        assert counts.get("submit", 0) >= 2 and counts.get("cancel_pending", 0) >= 1, counts
        assert counts.get("predicted_state", 0) >= 1 and counts.get("drain_events", 0) >= 1, counts
    else:
        assert counts.get("load", 0) >= 1 and counts.get("splice", 0) >= 1, counts
        events = python_log.read_text(encoding="utf-8")
        assert "'trigger'" in events and "'branch_taken'" in events, "the branching run fired no trigger or took no branch"
    assert counts.get("tick", 0) >= 1000, counts
    difference = compare(python_log, cpp_log)
    assert difference is None, (
        f"{part}: line {difference.line_number_a} of python, {difference.line_number_b} of cpp: {difference.verdict}\n"
        f"python: {difference.line_a}\ncpp:    {difference.line_b}"
    )


@pytest.mark.parametrize("part", ["jtc", "branching"])
def test_the_call_log_reports_a_one_ulp_command_from_the_twin(part, tmp_path):
    from robot_controllers.controllers.call_log import compare

    python_log, nudged_log = tmp_path / f"{part}.python.log", tmp_path / f"{part}.nudged.log"
    logged_run(part, "python", python_log)
    logged_run(part, "cpp", nudged_log, nudge_at=ULP_TICK[part])
    difference = compare(python_log, nudged_log)
    assert difference is not None, "a command one ULP off was not seen"
    assert difference.verdict == ANSWERED_DIFFERENTLY, difference
    assert difference.line_a.startswith(f"tick#{ULP_TICK[part]}("), difference.line_a
