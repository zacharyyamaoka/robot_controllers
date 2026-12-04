"""The joint_trajectory_controller law, compiled: a second implementation of the same black box (CONTRACT
amendments 2 and 9).

`JointTrajectoryControllerCpp(trajectory, JointTrajectoryConfig)` is the Python `JointTrajectoryController`
with its law in C++ (`cpp/include/robot_controllers/joint_trajectory_controller.hpp` and the switching helpers
in `switching.hpp`, header-only, no allocation in a tick), contract v2 included: `submit` at a future time on
the active clock with refusals as data, `cancel_pending`, `predicted_state`, `time_remaining_s`, `pending`,
`drain_events` and the opt-in blend, and amendment 14: `prediction()`, per-trajectory path-tolerance windows
(`path_tolerance=` of the constructor, `replace_input` and `submit`) and dwell exits (`submit(..., dwell_exits=)`,
`tick(state, dt, signals)`). The same header runs inside the bam_ws moteus controller node's real-time
thread; this adapter puts it on the ladder so both implementations are ranked on the same rungs.
tests/test_cpp_parity.py, tests/test_cpp_parity_submit.py and tests/test_cpp_parity_windows.py pin it to the
Python law bit for bit, after every call.

What lives where. The C++ law owns every piece of tick-path state: the clock, the active trajectory, the hold,
the pending submission, the fades and the event backlog. This adapter owns what is words or Python objects:
it runs the stateless argument checks with the Python helpers themselves (`TrajectorySampler`, `per_joint`,
`JointSelector`, `check_dt`), so every refusal raises the very same exception or reads the very same text; it
keeps the trajectory objects (and the arrays the C++ reads in place) alive while the law references them, by
tag; and it spells names, messages and event details from the numbers and integer references the law keeps.

WHY ctypes and a compile on first use: no new Python dependency and no build backend change. The C++ sources
ship inside the package; the first build writes `librobot_controllers_jtc-<hash>.so` to the cache
(`$ROBOT_CONTROLLERS_CACHE`, else `$XDG_CACHE_HOME/robot_controllers`, else `~/.cache/robot_controllers`),
keyed by the sources and flags so an edit rebuilds. `$ROBOT_CONTROLLERS_JTC_LIB` points at a library built
elsewhere (the CMake build in `cpp/CMakeLists.txt`).

What the Python law does beside its numbers is the twin's too (CONTRACT amendments 11 and 12): the law reports
where the Python would raise (an IndexError out of the sampler at a NaN time, the float power of a very short or
very long blend), and every numpy operation that raises a floating-point flag goes, as it happens, to a sink
this adapter installs (`numpy_effect`), which does what numpy does under the caller's `numpy.errstate` and
warning filters: warn from the Python law's own line, print, call, log, or raise. When that raises, the law stops
right there, as the Python law stops at the ufunc, so the state left behind is the Python's. The measured state
is read where the Python law reads it: a state that cannot be read raises after the clock, the switch and the
sample, as the Python tick does.

Amendment 14, the same split: the windows and dwell exits are checked by the Python law's own resolvers
(`_resolve_windows`, `_resolve_exits`) here and handed to the law as rows of numbers (kept alive with their
trajectory, by tag); the law applies a refusal or a raise in the Python's order, and owns which window and which
dwell holds the clock. A dwell exit's condition is a Python object, so the law asks it through a callback, as
often and in the order the Python law asks it; the event's words (its repr) are taken as it holds. A prediction is
the law's frozen copy of what `predicted_state` reads, in a buffer of its own, asked from any thread.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import itertools
import math
import os
import shutil
import subprocess
import tempfile
import threading
import warnings
import weakref
from pathlib import Path

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers._sampling import JointSelector, TrajectorySampler, check_dt, per_joint
from robot_controllers.controllers._switching import StartMismatch
from robot_controllers.controllers.joint_trajectory import (
    SUBMIT_TOLERANCES,
    JointTrajectoryConfig,
    PredictedState,
    Submission,
    TrajectoryEvent,
    _path_of,
    _resolve_exits,
    _resolve_windows,
)
from robot_controllers.core import Status

CPP_DIR = Path(__file__).resolve().parent / "cpp"
INCLUDE_DIR = CPP_DIR / "include" / "robot_controllers"
HEADER = INCLUDE_DIR / "joint_trajectory_controller.hpp"
SHIM = CPP_DIR / "jtc_capi.cpp"
ABI_VERSION = 1
FEATURES = 5  # rc_jtc_features(): contract v2, the Python law's effects (11), numpy's errors as they happen (12),
# windows, dwell exits and the frozen prediction (14)
# WHY these flags: -ffp-contract=off keeps (1 - w) * a + w * b free of fused multiply-adds, so the samples
# round exactly as numpy's; -O2 without -ffast-math keeps IEEE semantics (NaN measurements must stay NaN).
COMPILE_FLAGS = ("-std=c++17", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-fno-fast-math")
_STATUS: tuple[Status, ...] = ("running", "done", "aborted")
_LOAD_ERRORS = {
    1: "empty trajectory",
    2: "no joints",
    3: "more joints than the C++ law holds",
    4: "missing array",
}
_REASONS = (
    "",
    "in_the_past",
    "discontinuous_position",
    "discontinuous_velocity",
    "start_far_from_measured",
    "aborted",
    "bad_trajectory",
    "",  # 7: kDeferredError, never a refusal
    "",  # 8: kFault, never a refusal
    "bad_tolerance",
    "bad_dwell_exit",
)
_DEFERRED_ERROR = 7
_FAULT = 8
_TICK_STATE_CHECK, _TICK_STATE_POSITIONS, _TICK_FAULT, _TICK_HOLD_RAISES, _TICK_CONDITION = -3, -4, -5, -6, -7
_EFFECTS = 16  # rc_jtc_tick4: the effects block was written
_STATE_CHECK_OK, _STATE_POSITIONS_OK, _STATE_HOLD_RAISES = 1, 2, 4
_STATUS_CODES = {"running": 0, "done": 1, "aborted": 2}  # anything else written: 3
_EFFECTS_CAPACITY = 512  # PythonEffects::kCapacity
_EVENT_KINDS = ("activated", "replaced", "refused", "done", "aborted", "dwell_ended")
_EXTRA_NONE, _EXTRA_RESOLVED, _EXTRA_REFUSED, _EXTRA_RAISES = range(4)  # robot_controllers::ExtraMode
_QUANTITIES = ("position", "velocity")
_MEASURED_NONE, _MEASURED_POSITIONS, _MEASURED_UNREADABLE, _MEASURED_RAISES = range(4)
_EVENT_BACKLOG = 1024
_LIVE_TAGS = 8  # active + pending + at most 4 fades, with room
_LIVE_REFS = 3 + 2 * _EVENT_BACKLOG


class _Event(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("reason", ctypes.c_int),
        ("detail", ctypes.c_int),
        ("joint", ctypes.c_int),
        ("name", ctypes.c_longlong),
        ("ref", ctypes.c_longlong),
        ("clock_s", ctypes.c_double),
        ("value", ctypes.c_double),
        ("limit", ctypes.c_double),
        ("window", ctypes.c_int),
        ("pad", ctypes.c_int),
    ]


class _SubmitResult(ctypes.Structure):
    _fields_ = [
        ("accepted", ctypes.c_int),
        ("reason", ctypes.c_int),
        ("quantity", ctypes.c_int),
        ("joint", ctypes.c_int),
        ("replaced", ctypes.c_longlong),
        ("error", ctypes.c_double),
        ("tolerance", ctypes.c_double),
        ("clock_s", ctypes.c_double),
        ("deferred", ctypes.c_int),
        ("pad", ctypes.c_int),
    ]


class _Effects(ctypes.Structure):
    """robot_controllers::EffectsOut: where the Python law raises, and the numpy calls that warn, of one call."""

    _fields_ = [
        ("fault", ctypes.c_int),
        ("fault_at", ctypes.c_int),
        ("fault_value", ctypes.c_double),
        ("count", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("entries", ctypes.c_ushort * _EFFECTS_CAPACITY),
    ]


_NUMPY_OPS = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "scalar add",
    "scalar subtract",
    "scalar multiply",
    "scalar divide",
)
# numpy's order for one ufunc call: divide by zero, overflow, underflow, invalid (numpy's _error_handler).
_NUMPY_FLAGS = ((1, "divide", "divide by zero"), (2, "over", "overflow"), (4, "under", "underflow"), (8, "invalid", "invalid value"))


# The Python law's lines numpy warns from (robot_controllers::NumpySite, in order): (module, a piece of the line).
_NUMPY_SITES = (
    ("robot_controllers.controllers._sampling", "position = keep * positions[lower] + weight * positions[upper]"),
    ("robot_controllers.controllers._sampling", "velocity = (positions[upper] - positions[lower]) / span"),
    ("robot_controllers.controllers._sampling", "velocity = keep * velocities[lower] + weight * velocities[upper]"),
    ("robot_controllers.controllers._sampling", "keep * effort[lower] + weight * effort[upper]"),
    ("robot_controllers.controllers._switching", "weight = (time - times[lower]) / (times[lower + 1] - times[lower])"),
    ("robot_controllers.controllers._switching", "return (1.0 - weight) * accelerations[lower]"),
    ("robot_controllers.controllers._switching", "span = times[lower + 1] - times[lower]"),
    ("robot_controllers.controllers._switching", "return (trajectory.velocities[lower + 1] - trajectory.velocities[lower])"),
    ("robot_controllers.controllers._switching", "position, effort = position + self.shift[0], effort + self.shift[1]"),
    ("robot_controllers.controllers._switching", "keep * old_position + weight * position,"),
    ("robot_controllers.controllers._switching", "keep * old_velocity + weight * velocity +"),
    ("robot_controllers.controllers._switching", "keep * old_effort + weight * effort,"),
    ("robot_controllers.controllers._switching", "error = np.abs(start - expected)"),
    ("robot_controllers.controllers._switching", "shift=(position - kept_position, effort - kept_effort)"),
    ("robot_controllers.controllers._switching", "(1.0 - weight) * old_acceleration"),
    ("robot_controllers.controllers._switching", "+ weight * acceleration"),
    ("robot_controllers.controllers._switching", "+ 2.0 * (slope / fade.duration_s) * (velocity - old_velocity)"),
    ("robot_controllers.controllers._switching", "+ (curvature / fade.duration_s**2) * (position - old_position)"),
    ("robot_controllers.controllers.joint_trajectory", "error = np.abs(position - measured)"),
)
_site_locations: list[tuple[str, int, str, dict]] = []


def _site(site: int) -> tuple[str, int, str, dict]:
    """(filename, line, module name, module globals) of the Python law's line for NumpySite `site`. WHY the law's
    own line: numpy warns from the frame running the ufunc, and the warning filters ("default", "module", "once",
    a `module=` filter) decide by that place."""
    if not _site_locations:
        for module_name, piece in _NUMPY_SITES:
            module = importlib.import_module(module_name)
            filename = module.__file__ or module_name
            line = 0
            try:
                lines = Path(filename).read_text().splitlines()
            except OSError:
                lines = []
            # A line that begins with the piece first (a continuation line), then one that holds it.
            for test in (lambda text: text.strip().startswith(piece), lambda text: piece in text):
                line = next((number for number, text in enumerate(lines, start=1) if test(text)), 0)
                if line:
                    break
            _site_locations.append((filename, line, module_name, vars(module)))
    return _site_locations[site]


def numpy_effect(site: int, op: int, flags: int) -> None:
    """What numpy does after one ufunc call that raised `flags` (NumpyFlag bits), under the caller's
    `numpy.geterr()`: for each kind in numpy's order (divide by zero, overflow, underflow, invalid value) ignore,
    warn (a RuntimeWarning from the Python law's line), print to the C stderr, call or log the errcall, or raise
    FloatingPointError. A warning filter that makes the warning an error raises it here, as in numpy."""
    modes = np.geterr()
    operation = _NUMPY_OPS[op]
    for bit, key, words in _NUMPY_FLAGS:
        if not flags & bit:
            continue
        mode = modes[key]
        if mode == "ignore":
            continue
        message = f"{words} encountered in {operation}"
        if mode == "raise":
            raise FloatingPointError(message)
        if mode == "call":
            np.geterrcall()(words, bit)  # type: ignore[misc]
        elif mode == "log":
            np.geterrcall().write(f"Warning: {message}\n")  # type: ignore[union-attr]
        elif mode == "print":
            os.write(2, f"Warning: {message}\n".encode())  # numpy's fprintf(stderr, ...)
        else:
            filename, line, module_name, module_globals = _site(site)
            registry = module_globals.setdefault("__warningregistry__", {})
            warnings.warn_explicit(message, RuntimeWarning, filename, line, module_name, registry, module_globals)


_raised = threading.local()  # the exception the sink caught, per thread, until the C++ call returns


def _numpy_sink(site: int, op: int, flags: int) -> int:
    try:
        numpy_effect(site, op, flags)
        return 0
    except BaseException as error:  # raised by the adapter once the law has stopped where Python's raised
        _raised.error = error
        return 1


NUMPY_SINK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
# robot_controllers::ConditionFn: (context, the trajectory's tag, the exit's index, the words' reference out).
CONDITION = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong)
)
_SINK = NUMPY_SINK(_numpy_sink)  # kept alive for the process: both libraries call it


def replay_effects(effects: _Effects) -> None:
    """Raise where the Python law raised in the call that wrote `effects` (its numpy warnings were already
    given, as they happened, by the sink)."""
    if effects.fault:
        raise_fault(effects.fault, effects.fault_value)


def raise_fault(fault: int, value: float) -> None:
    """Raise what the Python law raises there, by doing what it does (so the class and message are its own)."""
    if fault == 4:  # a numpy call the caller's error state made raise: the sink kept the exception
        error = getattr(_raised, "error", None)
        _raised.error = None
        if error is not None:
            raise error
    elif fault == 1:
        [value][1]  # noqa: B018  # bisect_right(times, nan) runs off the end: IndexError
    elif fault == 2:
        0.0 / value**2  # noqa: B018  # the square underflowed to 0: ZeroDivisionError
    elif fault == 3:
        value**2  # noqa: B018  # the float power overflows: OverflowError
    raise RuntimeError(f"the C++ law reported fault {fault} ({value!r}) where the Python law raises")


def hold_error(raw: object, names, rest: np.ndarray, max_effort) -> Exception | None:
    """What building the Python law's hold from the measured position `raw` raises, if anything (its _abort:
    ServoCommand(position=np.array(measured, dtype=np.float64), ...)). Only a position that is not one value per
    joint can fail, so only that is tried."""
    values = raw if isinstance(raw, np.ndarray) else None
    if values is not None and values.shape == (len(names),):
        return None
    try:
        ServoCommand(
            name=names,
            position=np.array(raw, dtype=np.float64),
            velocity=rest,
            feedforward_effort=rest,
            max_effort=max_effort,
        )
    except Exception as error:
        return error
    return None


def joint_vector(raw: object, count: int) -> np.ndarray:
    """A measured position vector as the C++ law reads it: `count` float64s. WHY not just a conversion: the
    Python law subtracts it from a (count,) array, so numpy broadcasts one value over every joint, or raises
    its own ValueError for a length it cannot broadcast; the law must never read past the end of a short one."""
    values = raw if isinstance(raw, np.ndarray) else np.asarray(raw)
    if values.shape == (count,):
        return np.ascontiguousarray(values, dtype=np.float64)
    shape = np.subtract(np.zeros(count), values).shape  # raises exactly as the Python law's arithmetic would
    flat = np.ascontiguousarray(np.broadcast_to(values, shape), dtype=np.float64).reshape(-1)
    return np.ascontiguousarray(flat[:count])


_library: ctypes.CDLL | None = None
_library_lock = threading.Lock()


def cache_dir() -> Path:
    if os.environ.get("ROBOT_CONTROLLERS_CACHE"):
        return Path(os.environ["ROBOT_CONTROLLERS_CACHE"])
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "robot_controllers"


class NoCompiler(RuntimeError):
    """No C++ compiler on this machine ($CXX, c++, g++, clang++) and no prebuilt library named."""


class CompileFailed(RuntimeError):
    """The compiler ran and refused the sources; `first_line` is the first line it wrote to stderr."""

    def __init__(self, message: str, first_line: str) -> None:
        super().__init__(message)
        self.first_line = first_line


def _compiler() -> str:
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)  # type: ignore[return-value]
    raise NoCompiler(
        "joint_trajectory_controller_cpp needs a C++17 compiler (c++, g++ or clang++) to build its law on "
        "first use, or ROBOT_CONTROLLERS_JTC_LIB pointing at a built librobot_controllers_jtc.so"
    )


def _sources() -> list[Path]:
    return [*sorted(INCLUDE_DIR.glob("*.hpp")), SHIM]


def build_library() -> Path:
    """The shared library for the current sources, compiled into the cache when it is not there yet."""
    compiler = _compiler()
    digest = hashlib.sha1()
    for source in _sources():
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    for part in (" ".join(COMPILE_FLAGS).encode(), compiler.encode()):
        digest.update(part)
    target = cache_dir() / f"librobot_controllers_jtc-{digest.hexdigest()[:16]}.so"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # WHY a temporary name and a rename: two processes compiling at once each finish their own file and the
    # second rename wins; a reader never loads half a library.
    handle, temporary = tempfile.mkstemp(prefix=target.stem + ".", suffix=".tmp.so", dir=target.parent)
    os.close(handle)
    try:
        command = [compiler, *COMPILE_FLAGS, f"-I{CPP_DIR / 'include'}", str(SHIM), "-o", temporary]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise CompileFailed(
                f"building {SHIM.name} failed ({' '.join(command)}):\n{result.stderr}",
                first_line(result.stderr),
            )
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def first_line(text: str) -> str:
    """The first non-blank line of `text`, cut to 200 characters: what a one-sentence why can carry."""
    for line in text.splitlines():
        if line.strip():
            line = line.strip()
            return line if len(line) <= 200 else line[:199] + "\u2026"
    return "(it wrote nothing)"


def trajectory_joints(args: tuple, kwargs: dict) -> int | None:
    """How many joints the trajectory among a controller's build arguments has, or None when there is none to
    read (no trajectory, or one the constructor itself will refuse with the same error on either side)."""
    trajectory = args[0] if args else kwargs.get("trajectory")
    names = getattr(trajectory, "joint_names", None)
    if names is None:
        # a ConditionalJointTrajectory carries its joints on the trajectory it wraps
        names = getattr(getattr(trajectory, "trajectory", None), "joint_names", None)
    try:
        return None if names is None else len(names)
    except TypeError:
        return None


def why_cpp_cannot_run(what: str, load, max_joints: str, args: tuple, kwargs: dict) -> str:
    """The language line's cpp_available for one twin: "" when `load()` gives a library and the build
    arguments fit it, else one plain sentence saying why not. Never raises for no compiler, a failed compile,
    a library that cannot be loaded or too many joints.

    WHY no trailing period: robot_msgs.language puts the sentence inside its own ("...does not count here:
    <why>. Either ..."), and a period here would print as "..".
    WHY the library check comes first: called with no arguments (choose() with none) and with the build
    arguments it must give the same sentence when C++ cannot run at all, so joints are counted after."""
    try:
        library = load()
    except NoCompiler:
        return (
            "no C++ compiler found (looked for $CXX, c++, g++ and clang++), "
            f"so the C++ {what} cannot be built here"
        )
    except CompileFailed as error:
        return f"the C++ {what} failed to compile: {error.first_line}"
    except (OSError, RuntimeError) as error:
        return f"the C++ {what} library could not be loaded: {first_line(str(error))}"
    joints, limit = trajectory_joints(args, kwargs), int(getattr(library, max_joints)())
    if joints is not None and joints > limit:
        return f"the trajectory has {joints} joints, more than the {limit} the C++ {what} holds"
    return ""


def cpp_available(*args, **kwargs) -> str:
    """robot_msgs.language's check 5 for JointTrajectoryControllerCpp (robot-sdk.toml [[implementations]]):
    called with the controller's build arguments, or none; "" or one sentence (see why_cpp_cannot_run)."""
    return why_cpp_cannot_run("joint trajectory controller", load_library, "rc_jtc_max_joints", args, kwargs)


def load_library() -> ctypes.CDLL:
    """The C ABI, loaded once per process (`$ROBOT_CONTROLLERS_JTC_LIB`, else built into the cache)."""
    global _library
    with _library_lock:
        if _library is not None:
            return _library
        path = os.environ.get("ROBOT_CONTROLLERS_JTC_LIB") or str(build_library())
        library = ctypes.CDLL(path)
        if library.rc_jtc_abi_version() != ABI_VERSION:
            version = library.rc_jtc_abi_version()
            raise RuntimeError(f"{path} speaks ABI {version}, this adapter {ABI_VERSION}")
        if not hasattr(library, "rc_jtc_features") or library.rc_jtc_features() < FEATURES:
            raise RuntimeError(f"{path} predates contract v2 (no rc_jtc_features() >= {FEATURES}); rebuild it")
        _declare(library)
        library.rc_jtc_set_numpy_sink(_SINK)
        if (
            library.rc_jtc_event_size() != ctypes.sizeof(_Event)
            or library.rc_jtc_submit_result_size() != ctypes.sizeof(_SubmitResult)
            or library.rc_jtc_effects_size() != ctypes.sizeof(_Effects)
        or library.rc_jtc_prediction_size() <= 0
        ):
            raise RuntimeError(f"{path}: the event or submit-result layout differs from this adapter's")
        _library = library
        return library


def _declare(library: ctypes.CDLL) -> None:
    pointer, size, longlong, double, integer = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_longlong,
        ctypes.c_double,
        ctypes.c_int,
    )
    signatures = {
        "rc_jtc_create": ([], pointer),
        "rc_jtc_destroy": ([pointer], None),
        "rc_jtc_load": ([pointer, integer, size, size] + [pointer] * 6, integer),
        "rc_jtc_tick": ([pointer, pointer, double, pointer, pointer, pointer], integer),
        "rc_jtc_status": ([pointer], integer),
        "rc_jtc_clock": ([pointer], double),
        "rc_jtc_end_time": ([pointer], double),
        "rc_jtc_active_input": ([pointer], integer),
        "rc_jtc_worst_joint": ([pointer], integer),
        "rc_jtc_worst_error": ([pointer], double),
        "rc_jtc_law_cpu_ns": ([pointer], longlong),
        "rc_jtc_max_joints": ([], integer),
        "rc_jtc_load2": (
            [pointer, integer, size, size, pointer, pointer, pointer, pointer, pointer, longlong, pointer, pointer,
             longlong],
            integer,
        ),
        "rc_jtc_set_blend": ([pointer, double], None),
        "rc_jtc_tick2": ([pointer, pointer, double, pointer, pointer, pointer], integer),
        "rc_jtc_tick3": ([pointer, pointer, double, pointer], integer),
        "rc_jtc_submit": (
            [pointer, longlong, size, size, pointer, pointer, pointer, pointer, pointer, longlong, integer, double,
             longlong, pointer, pointer, pointer, integer, pointer, longlong, longlong,
             ctypes.POINTER(_SubmitResult)],
            integer,
        ),
        "rc_jtc_cancel_pending": ([pointer], integer),
        "rc_jtc_predict": ([pointer, double, pointer, pointer, pointer], None),
        "rc_jtc_time_remaining": ([pointer], double),
        "rc_jtc_pending": (
            [pointer, ctypes.POINTER(longlong), ctypes.POINTER(integer), ctypes.POINTER(double)],
            integer,
        ),
        "rc_jtc_active_name": ([pointer], longlong),
        "rc_jtc_active_tag": ([pointer], longlong),
        "rc_jtc_hold_latched": ([pointer], integer),
        "rc_jtc_event_size": ([], size),
        "rc_jtc_submit_result_size": ([], size),
        "rc_jtc_drain": ([pointer, ctypes.POINTER(_Event), size], size),
        "rc_jtc_live_refs": ([pointer, ctypes.POINTER(longlong), size], size),
        "rc_jtc_live_tags": ([pointer, ctypes.POINTER(longlong), size], size),
        "rc_jtc_effects_size": ([], size),
        "rc_jtc_tick4": ([pointer, pointer, integer, double, pointer, pointer], integer),
        "rc_jtc_predict2": ([pointer, double, pointer, pointer, pointer, pointer], integer),
        "rc_jtc_submit2": (
            [pointer, longlong, size, size, pointer, pointer, pointer, pointer, pointer, longlong, integer, double,
             longlong, pointer, pointer, pointer, integer, pointer, longlong, longlong,
             ctypes.POINTER(_SubmitResult), ctypes.POINTER(_Effects)],
            integer,
        ),
        "rc_jtc_set_numpy_sink": ([NUMPY_SINK], None),
        "rc_jtc_set_active_name": ([pointer, longlong], None),
        "rc_jtc_set_status": ([pointer, integer], None),
        "rc_jtc_state_size": ([], size),
        "rc_jtc_save": ([pointer, pointer], None),
        "rc_jtc_restore": ([pointer, pointer], None),
        "rc_jtc_rebind": ([pointer, longlong, pointer, pointer, pointer, pointer, pointer], None),
        "rc_jtc_set_windows": ([pointer, pointer, size, size], None),
        "rc_jtc_tick5": ([pointer, pointer, integer, double, pointer, pointer, integer, CONDITION, pointer], integer),
        "rc_jtc_submit3": (
            [pointer, longlong, size, size, pointer, pointer, pointer, pointer, pointer, longlong, integer, double,
             longlong, pointer, pointer, pointer, integer, pointer, longlong, longlong,
             integer, pointer, size, size, longlong, integer, pointer, size, longlong,
             ctypes.POINTER(_SubmitResult), ctypes.POINTER(_Effects)],
            integer,
        ),
        "rc_jtc_worst_limit": ([pointer], double),
        "rc_jtc_abort_window": ([pointer], integer),
        "rc_jtc_rebind_extras": ([pointer, longlong, pointer, pointer], None),
        "rc_jtc_prediction_size": ([], size),
        "rc_jtc_take_prediction": ([pointer, pointer], None),
        "rc_jtc_prediction_predict": ([pointer, double, pointer, pointer, pointer, pointer], integer),
        "rc_jtc_prediction_rebind": ([pointer, longlong, pointer, pointer, pointer, pointer, pointer], None),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = restype


def _contiguous(values: np.ndarray | None) -> np.ndarray | None:
    return None if values is None else np.ascontiguousarray(values, dtype=np.float64)


def _address(values: np.ndarray | None) -> int | None:
    return None if values is None else values.ctypes.data


class _Extras:
    """A trajectory's tolerance windows and dwell exits as the law reads them (amendment 14): rows of numbers it
    reads in place (kept alive here, with the trajectory, by tag) and the exits' conditions it asks by index."""

    __slots__ = ("windows", "window_count", "stride", "checked", "exits", "exit_count", "conditions")

    def __init__(self, windows: tuple = (), exits: tuple = (), joints: int = 0) -> None:
        self.window_count, self.stride = len(windows), 3 + joints
        self.windows = None
        self.checked = False  # a window checks the path: the tick reads the measured positions
        if windows:
            self.windows = np.zeros((len(windows), self.stride))
            for row, window in zip(self.windows, windows, strict=True):
                row[0], row[1] = window.start_s, window.end_s
                if window.tolerance is not None:
                    row[2] = 1.0
                    row[3:] = window.tolerance
                    self.checked = True
        self.exit_count = len(exits)
        self.exits = np.array([[exit_.start_s, exit_.end_s] for exit_ in exits], dtype=np.float64) if exits else None
        self.conditions = tuple(exit_.condition for exit_ in exits)

    def __reduce__(self):
        return (_rebuild_extras, (tuple(getattr(self, name) for name in _Extras.__slots__),))


def _rebuild_extras(values: tuple) -> _Extras:
    extras = _Extras.__new__(_Extras)
    for name, value in zip(_Extras.__slots__, values, strict=True):
        setattr(extras, name, value)
    return extras


_NO_EXTRAS = _Extras()


def _trajectory_arrays(trajectory: JointTrajectory) -> tuple[np.ndarray | None, ...]:
    """What the C++ law reads of a trajectory, in place: t, positions, velocities, accelerations, effort."""
    return (
        _contiguous(trajectory.t),
        _contiguous(trajectory.positions),
        _contiguous(trajectory.velocities),
        _contiguous(trajectory.accelerations),
        _contiguous(trajectory.effort),
    )


class JointTrajectoryControllerCpp:
    """`JointTrajectoryController` with the law in C++ (same config, same calls, same answers, same
    diagnostics plus `implementation` and `law_cpu_ns`: the thread CPU time of the last tick's law inside C++,
    without the ctypes and ServoCommand overhead the bench's compute_s includes)."""

    _mode = "time_driven"
    implementation = "cpp"

    def __init__(
        self,
        trajectory: JointTrajectory,
        config: JointTrajectoryConfig | None = None,
        *,
        path_tolerance=None,
    ) -> None:
        self.config = config if config is not None else JointTrajectoryConfig()
        # WHY captured once: the Python law reads these two at the build (`_TrajectoryStreamer.__init__`), so a
        # config written later changes only what it reads on each call (the submit checks and the blend).
        self._max_effort_setting = self.config.max_effort_nm
        self._path_tolerance_setting = self.config.path_tolerance_rad
        self._library = load_library()
        self._handle = self._library.rc_jtc_create()
        if not self._handle:
            raise MemoryError("rc_jtc_create returned null")
        weakref.finalize(self, self._library.rc_jtc_destroy, self._handle)
        self._ids = itertools.count(1)
        # The words and objects the law refers to by number: names, texts and joint-name tuples (0 = "").
        self._refs: dict[int, object] = {0: ""}
        # The trajectories the law reads in place, by tag: (trajectory, its arrays), kept alive while read.
        self._trajectories: dict[int, tuple[JointTrajectory, tuple[np.ndarray | None, ...]]] = {}
        self._events = (_Event * _EVENT_BACKLOG)()
        self._result = _SubmitResult()
        self._pending_name = ctypes.c_longlong()
        self._pending_has_at = ctypes.c_int()
        self._pending_at_s = ctypes.c_double()
        self._tick = self._library.rc_jtc_tick5
        self._effects = _Effects()
        self._effects_address = ctypes.addressof(self._effects)
        self._condition = CONDITION(_condition_callback(weakref.ref(self)))
        self._tick_signals = None  # the signals of the tick in progress (what the conditions are asked on)
        self._condition_error: BaseException | None = None
        self._checked_tags: set[int] = set()  # trajectories with a window that checks the path
        self._status: Status = "running"
        self.message = ""
        # WHY plain attributes the adapter counts on: the Python law's are, and it adds 1 at every switch to
        # whatever was written; `_law_input` is the law's own count the last time it was read.
        self.active_input = 0
        self._law_input = 0
        self._active_name: object = ""
        self._blend = None
        self._sync_blend()
        tag = self._load(trajectory, replace=False)
        self._submit_tolerances(self._names)  # a per-joint tuple of the wrong length fails here, at build
        self._set_windows(tag, _resolve_windows(path_tolerance, self._names))  # ValueError: a bad window fails the build

    # --- the law of §2 -------------------------------------------------------------------------------------

    def _load(self, trajectory: JointTrajectory, *, replace: bool) -> int:
        """Load `trajectory` into the law (Python `_load`); its tag."""
        # Everything that can fail is checked before anything is assigned: a refused input changes nothing.
        sampler = TrajectorySampler(trajectory)
        names = sampler.joint_names
        max_effort = per_joint(self._max_effort_setting, names, "max_effort_nm")
        tolerance = per_joint(self._path_tolerance_setting, names, "path_tolerance_rad")
        if len(names) > self._library.rc_jtc_max_joints():
            limit = self._library.rc_jtc_max_joints()
            raise ValueError(f"{len(names)} joints; the C++ law holds at most {limit}")
        template = ServoCommand(
            name=names, position=np.zeros(len(names)), velocity=np.zeros(len(names)), max_effort=max_effort
        )
        arrays = _trajectory_arrays(trajectory)
        settings = (_contiguous(tolerance), _contiguous(max_effort))
        tag, names_ref = next(self._ids), next(self._ids)
        self._refs[names_ref] = template.name
        code = self._library.rc_jtc_load2(
            self._handle,
            int(replace),
            len(trajectory),
            len(names),
            *(_address(a) for a in arrays),
            tag,
            *(_address(s) for s in settings),
            names_ref,
        )
        if code != 0:
            del self._refs[names_ref]
            raise ValueError(f"the C++ law refused the trajectory: {_LOAD_ERRORS.get(code, code)}")
        self._trajectories[tag] = (trajectory, arrays, _NO_EXTRAS)
        self._settings = settings  # the C++ law copied them; kept for symmetry with the arrays
        self.trajectory = trajectory
        self._names = template.name
        self._count = len(names)
        self._selector = JointSelector(names)
        self._tolerance = tolerance
        self._max_effort = template.max_effort
        self._rest = template.velocity
        # WHY one block reused tick after tick: ServoCommand copies every array it is given (robot_msgs'
        # frozen_array copies a writeable array), so no command ever aliases it; one pointer is marshalled.
        self._block = np.empty((3, len(names)))
        self._block_address = self._block.ctypes.data
        self._hold: ServoCommand | None = None
        self._status = "running"
        self.message = ""
        self._forget_trajectories()
        return tag

    def _set_windows(self, tag: int, windows: tuple) -> None:
        """The active trajectory's windows (`tag`, just loaded), as the Python's `self._windows = windows`."""
        if not windows:
            return
        extras = _Extras(windows, (), self._count)
        trajectory, arrays, _ = self._trajectories[tag]
        self._trajectories[tag] = (trajectory, arrays, extras)
        if extras.checked:
            self._checked_tags.add(tag)
        self._library.rc_jtc_set_windows(self._handle, _address(extras.windows), extras.window_count, extras.stride)

    # --- attributes the Python law keeps as plain attributes and its law reads -----------------------------

    @property
    def status(self) -> Status:
        return self._status

    @status.setter
    def status(self, value: Status) -> None:
        """Written by the layer above (e.g. "running" to arm it again): the law compares it as the Python's does."""
        self._status = value
        try:
            code = _STATUS_CODES.get(value, 3)  # type: ignore[call-overload]
        except TypeError:
            code = 3
        self._library.rc_jtc_set_status(self._handle, code)

    @property
    def active_name(self) -> object:
        return self._active_name

    @active_name.setter
    def active_name(self, value: object) -> None:
        """Written by the layer above: the done and aborted events name the active trajectory by it."""
        self._active_name = value
        ref = next(self._ids)
        self._refs[ref] = value
        self._library.rc_jtc_set_active_name(self._handle, ref)

    def tick(self, state: JointState, dt: float, signals=None) -> tuple[ServoCommand, dict[str, float]]:
        """One control period; `signals` are what the active trajectory's dwell exits are asked on (None: none is)."""
        dt = check_dt(dt)
        if self.config.blend_s is not self._blend:
            self._sync_blend()
        # The state is read here but its failures are raised where the law says the Python's raise: after the
        # clock, the switch and the sample (the Python law reads it in _command_at).
        address, read, check_error, positions_error = None, _STATE_CHECK_OK | _STATE_POSITIONS_OK, None, None
        unbuildable = None
        if self._tolerance is not None or self._checked_tags:
            try:
                raw = self._selector.positions(state)
                measured = joint_vector(raw, self._count)
                address = measured.ctypes.data
                unbuildable = hold_error(raw, self._names, self._rest, self._max_effort)
                if unbuildable is not None:
                    read |= _STATE_HOLD_RAISES
            except Exception as error:
                positions_error, read = error, _STATE_CHECK_OK
                try:
                    self._selector.check(state)
                except Exception as checked:
                    check_error, read = checked, 0
        else:
            try:
                self._selector.check(state)
            except Exception as error:
                check_error, read = error, _STATE_POSITIONS_OK
        block = self._block  # WHY a local: the command is built from the very block the law wrote
        self._tick_signals = signals
        try:
            code = self._tick(
                self._handle,
                address,
                read,
                dt,
                self._block_address,
                self._effects_address,
                int(signals is not None),
                self._condition,
                None,
            )
        finally:
            self._tick_signals = None
        if code < 0:
            self._show_after_raise()
            if code == _TICK_CONDITION:  # a dwell exit's condition raised where the Python law asks it
                error, self._condition_error = self._condition_error, None
                raise error  # type: ignore[misc]
            if code == _TICK_STATE_CHECK:
                replay_effects(self._effects)
                raise check_error  # type: ignore[misc]
            if code == _TICK_STATE_POSITIONS:
                replay_effects(self._effects)
                raise positions_error  # type: ignore[misc]
            if code == _TICK_HOLD_RAISES:  # aborted; the Python's hold of that position raised
                raise unbuildable  # type: ignore[misc]
            if code == _TICK_FAULT:
                replay_effects(self._effects)
            raise ValueError(f"dt must be finite and >= 0 s, got {dt!r}")
        if code & 4:  # switched to the pending trajectory
            self._adopt_active()
        self._show_status(code & 3, bool(code & 4))
        position, velocity, effort = block
        if code & 8:  # the hold latched at the abort: the very same command object every tick
            if self._hold is None:
                self._hold = ServoCommand(
                    name=self._names,
                    position=position,
                    velocity=self._rest,
                    feedforward_effort=self._rest,
                    max_effort=self._max_effort,
                )
            command = self._hold
        else:
            command = ServoCommand(
                name=self._names,
                position=position,
                velocity=velocity,
                feedforward_effort=effort,
                max_effort=self._max_effort,
            )
        if code & _EFFECTS:
            replay_effects(self._effects)
        return command, {}

    def replace_input(self, message: JointTrajectory, *, path_tolerance=None) -> None:
        """Run `message` from now: its t = 0 is the next tick. Accepted in any status. A hard switch, never
        blended; a pending submit is dropped (a `replaced` event). `path_tolerance` as `submit`'s; a bad window
        raises ValueError before anything changes."""
        windows = ()
        if path_tolerance is not None:  # checked before anything changes; the names as `_load` will see them
            windows = _resolve_windows(path_tolerance, TrajectorySampler(_path_of(message)).joint_names)
        tag = self._load(message, replace=True)
        self._set_windows(tag, windows)
        self._law_input = self._library.rc_jtc_active_input(self._handle)
        self.active_input += 1
        self._active_name = ""  # the law's too

    # --- the next trajectory, handed over ahead of time (CONTRACT amendment 8) -----------------------------

    def submit(
        self,
        trajectory: JointTrajectory,
        *,
        at_s: float | None = None,
        name: str = "",
        measured: JointState | None = None,
        path_tolerance=None,
        dwell_exits=None,
    ) -> Submission:
        """Hand over the trajectory to run next; the answer is data, and a refusal changes nothing (see
        `JointTrajectoryController.submit`)."""
        name = str(name)
        if at_s is not None:
            try:
                at_s = float(at_s)
            except (TypeError, ValueError):
                at_s = math.nan
        what = f"trajectory {name!r}"
        # The checks that need no controller state, with the Python helpers themselves; the law orders them.
        bad, sampler, tolerances = None, None, (None, None, None)
        try:
            sampler = TrajectorySampler(trajectory)
        except (TypeError, ValueError) as error:
            bad = f"{what} cannot be run: {error}"
        if bad is None and sampler.joint_names != self._names:
            bad = f"{what} has joints {sampler.joint_names}, the active trajectory {self._names}"
        if bad is None:
            try:
                tolerances = self._submit_tolerances(self._names)
            except ValueError as error:  # a per-joint tuple sized for the joints of an earlier replace_input
                bad = f"{what} cannot be checked: {error}"
        mode, measured_positions, text, deferred = _MEASURED_NONE, None, None, None
        if bad is None and measured is not None and tolerances[2] is not None:
            try:
                raw = JointSelector(self._names).positions(measured)
                mode = _MEASURED_POSITIONS
                try:
                    measured_positions = joint_vector(raw, self._count)
                except Exception as error:  # numpy's own refusal of the subtraction, raised where Python's is
                    mode, deferred = _MEASURED_RAISES, error
            except (KeyError, AttributeError, TypeError) as error:
                mode, text = _MEASURED_UNREADABLE, f"{what}: the measured state cannot be read ({error})"
            except Exception as error:  # raised only if the law gets as far as reading it, as Python's
                mode, deferred = _MEASURED_RAISES, error
        # Amendment 14: the windows, then the dwell exits, resolved by the Python law's own resolvers. The law
        # applies them only once every other check passed, as the Python resolves them only then.
        extras, windows_mode, windows_text, exits_mode, exits_text = _NO_EXTRAS, _EXTRA_NONE, None, _EXTRA_NONE, None
        raised: list[BaseException | None] = [deferred, None, None]
        windows: tuple = ()
        exits: tuple = ()
        if bad is None and path_tolerance is not None:
            try:
                windows, windows_mode = _resolve_windows(path_tolerance, self._names), _EXTRA_RESOLVED
            except ValueError as error:
                windows_mode, windows_text = _EXTRA_REFUSED, f"{what}: {error}"
            except Exception as error:  # raised by the Python's submit, once the law gets that far
                windows_mode, raised[1] = _EXTRA_RAISES, error
        if bad is None and dwell_exits is not None and windows_mode in (_EXTRA_NONE, _EXTRA_RESOLVED):
            try:
                exits, exits_mode = _resolve_exits(dwell_exits, trajectory), _EXTRA_RESOLVED
            except ValueError as error:
                exits_mode, exits_text = _EXTRA_REFUSED, f"{what}: {error}"
            except Exception as error:
                exits_mode, raised[2] = _EXTRA_RAISES, error
        if windows or exits:
            extras = _Extras(windows, exits, self._count)
        name_ref, text_ref, detail_ref, tag, windows_ref, exits_ref = (next(self._ids) for _ in range(6))
        if windows_text is not None:
            self._refs[windows_ref] = windows_text
        if exits_text is not None:
            self._refs[exits_ref] = exits_text
        self._refs[name_ref] = name
        if bad is not None:
            self._refs[text_ref] = bad
        elif text is not None:
            self._refs[text_ref] = text
        arrays: tuple[np.ndarray | None, ...] = (None,) * 5
        if bad is None:
            arrays = _trajectory_arrays(trajectory)
        tolerance_arrays = tuple(_contiguous(t) for t in tolerances)
        result = self._result
        effects = self._effects
        accepted = self._library.rc_jtc_submit3(
            self._handle,
            text_ref if bad is not None else 0,
            0 if bad is not None else len(trajectory),
            self._count,
            *(_address(a) for a in arrays),
            tag,
            int(at_s is not None),
            0.0 if at_s is None else at_s,
            name_ref,
            *(_address(t) for t in tolerance_arrays),
            mode,
            _address(measured_positions),
            text_ref,
            detail_ref,
            windows_mode,
            _address(extras.windows),
            extras.window_count,
            extras.stride,
            windows_ref,
            exits_mode,
            _address(extras.exits),
            extras.exit_count,
            exits_ref,
            ctypes.byref(result),
            ctypes.byref(effects),
        )
        if effects.fault or result.reason == _DEFERRED_ERROR:
            for ref in (name_ref, text_ref, windows_ref, exits_ref):
                self._refs.pop(ref, None)
        if effects.fault:  # the Python law raised in its checks: nothing changed
            replay_effects(effects)
        if result.reason == _DEFERRED_ERROR:
            raise raised[result.deferred]  # type: ignore[misc]
        if not accepted:
            reason = _REASONS[result.reason]
            if reason == "bad_tolerance":
                detail = windows_text
            elif reason == "bad_dwell_exit":
                detail = exits_text
            else:
                detail = self._refusal_detail(reason, what, at_s, result, bad, text)
            self._refs[detail_ref] = detail
            self._forget_refs()
            return Submission(False, reason, detail, at_s, "")
        for ref in (text_ref, windows_ref, exits_ref):
            self._refs.pop(ref, None)
        self._trajectories[tag] = (trajectory, arrays, extras)
        if extras.checked:
            self._checked_tags.add(tag)
        replaced = "" if result.replaced < 0 else self._refs[result.replaced]
        if at_s is None:
            detail = "starts on the next tick"
        else:
            detail = f"starts at {at_s:.4f} s on the active clock, {at_s - result.clock_s:.4f} s from now"
        self._forget_trajectories()
        self._forget_refs()
        return Submission(True, "", detail, at_s, replaced)

    def cancel_pending(self) -> bool:
        """Drop the pending trajectory: the active one runs on as if it was never submitted. True when
        there was one."""
        return bool(self._library.rc_jtc_cancel_pending(self._handle))

    def predicted_state(self, at_s: float) -> PredictedState:
        """What the controller will command at `at_s` on the active clock, as things stand (a query)."""
        at_s = float(at_s)
        count = self._count
        if self.config.blend_s is not self._blend:
            self._sync_blend()
        position, velocity, acceleration = np.empty(count), np.empty(count), np.empty(count)
        if self._library.rc_jtc_predict2(
            self._handle,
            at_s,
            position.ctypes.data,
            velocity.ctypes.data,
            acceleration.ctypes.data,
            self._effects_address,
        ):
            replay_effects(self._effects)
        return PredictedState(position, velocity, acceleration)

    def prediction(self) -> PredictionCpp:
        """`predicted_state` frozen at this instant: a value another thread may ask at any time, which later ticks
        and submits never change (Python `Prediction`, amendment 14)."""
        if self.config.blend_s is not self._blend:
            self._sync_blend()
        return PredictionCpp._take(self)

    # --- status for the layer above ------------------------------------------------------------------------

    @property
    def clock_s(self) -> float:
        return self._library.rc_jtc_clock(self._handle)

    @property
    def time_remaining_s(self) -> float:
        """Seconds until the active trajectory is done (a blend still fading in included); 0 once it is done
        or aborted. A pending trajectory is not counted."""
        return self._library.rc_jtc_time_remaining(self._handle)

    @property
    def pending(self) -> tuple[str, float | None] | None:
        """(name, at_s) of the trajectory waiting for its switch time (at_s None = the next tick), or None."""
        if not self._library.rc_jtc_pending(
            self._handle,
            ctypes.byref(self._pending_name),
            ctypes.byref(self._pending_has_at),
            ctypes.byref(self._pending_at_s),
        ):
            return None
        at_s = self._pending_at_s.value if self._pending_has_at.value else None
        return (self._refs[self._pending_name.value], at_s)

    def drain_events(self) -> list[TrajectoryEvent]:
        """The events since the last call, oldest first."""
        count = self._library.rc_jtc_drain(self._handle, self._events, _EVENT_BACKLOG)
        events = [self._event(self._events[index]) for index in range(count)]
        self._forget_refs(force=True)
        return events

    def diagnostics(self) -> dict[str, float | str]:
        return {
            "mode": self._mode,
            "status": self._status,
            "clock_s": self.clock_s,
            "active_trajectory": self.active_input,
            "trajectory_end_s": self._library.rc_jtc_end_time(self._handle),
            "message": self.message,
            "implementation": self.implementation,
            "law_cpu_ns": int(self._library.rc_jtc_law_cpu_ns(self._handle)),
        }

    # --- copies: copy.deepcopy and pickle, as the Python law's ----------------------------------------------

    def __reduce__(self):
        """A copy runs on from this state, on its own: the law's state as bytes, the trajectories it reads and the
        adapter's own attributes (copy.deepcopy copies them, pickle carries them)."""
        library = self._library
        blob = ctypes.create_string_buffer(library.rc_jtc_state_size())
        library.rc_jtc_save(self._handle, blob)
        state = {key: value for key, value in self.__dict__.items() if key not in _NOT_COPIED}
        next_id = next(self._ids)
        self._ids = itertools.count(next_id + 1)
        state["_ids"] = next_id
        state["_trajectories"] = {tag: (kept[0], kept[2]) for tag, kept in self._trajectories.items()}
        return (_restore, (type(self), blob.raw, state))

    def _attach(self, blob: bytes | None) -> None:
        """A C++ law of its own (with `blob`'s state), the buffers the calls use, and the trajectories' arrays."""
        library = self._library = load_library()
        self._handle = library.rc_jtc_create()
        if not self._handle:
            raise MemoryError("rc_jtc_create returned null")
        weakref.finalize(self, library.rc_jtc_destroy, self._handle)
        self._events = (_Event * _EVENT_BACKLOG)()
        self._result = _SubmitResult()
        self._pending_name = ctypes.c_longlong()
        self._pending_has_at = ctypes.c_int()
        self._pending_at_s = ctypes.c_double()
        self._tick = library.rc_jtc_tick5
        self._effects = _Effects()
        self._effects_address = ctypes.addressof(self._effects)
        self._condition = CONDITION(_condition_callback(weakref.ref(self)))
        self._tick_signals = None
        self._condition_error = None
        if blob is None:
            return
        library.rc_jtc_restore(self._handle, blob)
        for tag, (_, arrays, extras) in self._trajectories.items():
            library.rc_jtc_rebind(self._handle, tag, *(_address(array) for array in arrays[:5]))
            library.rc_jtc_rebind_extras(self._handle, tag, _address(extras.windows), _address(extras.exits))
        self._block = np.empty((3, self._count))
        self._block_address = self._block.ctypes.data

    # --- internals -----------------------------------------------------------------------------------------

    def _submit_tolerances(self, joint_names: tuple[str, ...]) -> tuple[np.ndarray | None, ...]:
        """The submit checks' tolerances, one value per joint (None = that check is off)."""
        return tuple(per_joint(getattr(self.config, name), joint_names, name) for name in SUBMIT_TOLERANCES)

    def _sync_blend(self) -> None:
        """The blend the next switch begins: the Python law reads `self.config.blend_s` at every switch, so a
        config written after the build counts from then on."""
        self._blend = self.config.blend_s
        self._library.rc_jtc_set_blend(self._handle, self._blend)

    def _show_after_raise(self) -> None:
        """A tick raised part way: show what the Python law shows at that point (a switch it made, done)."""
        switched = self._library.rc_jtc_active_input(self._handle) != self._law_input
        if switched:
            self._adopt_active()
        self._show_status(self._library.rc_jtc_status(self._handle), switched)

    def _show_status(self, law_status: int, switched: bool) -> None:
        """`status` and `message` from the law's status (3: what the caller wrote, untouched by the law)."""
        if law_status == 3:
            return
        status = _STATUS[law_status]
        if status != self._status or switched:
            self._status = status
            self.message = self._message()

    def _adopt_active(self) -> None:
        """The law switched to the pending trajectory: show it (the Python law adds 1 to `active_input`)."""
        self.trajectory = self._trajectories[self._library.rc_jtc_active_tag(self._handle)][0]
        count = self._library.rc_jtc_active_input(self._handle)
        for _ in range(count - self._law_input):
            self.active_input += 1
        self._law_input = count
        self._active_name = self._refs[self._library.rc_jtc_active_name(self._handle)]
        self._hold = None
        self._forget_trajectories()

    def _message(self) -> str:
        """`message` as the Python law sets it, from the status the C++ law reports."""
        if self._status == "done":
            end = self._library.rc_jtc_end_time(self._handle)
            return f"trajectory ended at {end:.3f} s; holding its last sample"
        if self._status == "aborted":
            worst = self._library.rc_jtc_worst_joint(self._handle)
            error = self._library.rc_jtc_worst_error(self._handle)
            limit = self._library.rc_jtc_worst_limit(self._handle)
            return _path_abort(self._names, worst, error, limit, self._library.rc_jtc_abort_window(self._handle))
        return ""

    def _refusal_detail(
        self,
        reason: str,
        what: str,
        at_s: float | None,
        result: _SubmitResult,
        bad: str | None,
        text: str | None,
    ) -> str:
        if reason == "aborted":
            return (
                f"the controller aborted and holds where the arm was measured, so there is no running clock "
                f"to time {what} on; submit it with at_s=None to start it on the next tick"
            )
        if reason == "bad_trajectory":
            return bad  # type: ignore[return-value]
        if reason == "in_the_past":
            return (
                f"{what} is to start at {at_s!r} s, which is not a finite time at or after the active "
                f"clock ({result.clock_s:.4f} s)"
            )
        if reason == "start_far_from_measured" and text is not None:
            return text
        mismatch = StartMismatch(
            _QUANTITIES[result.quantity], self._names[result.joint], result.error, result.tolerance
        )
        if reason == "start_far_from_measured":
            return f"{what} {mismatch.off('measured')}"
        return f"{what} {mismatch.off('predicted')} at {at_s:.4f} s on the active clock"

    def _event(self, event: _Event) -> TrajectoryEvent:
        kind = _EVENT_KINDS[event.kind]
        detail_kind = event.detail
        if detail_kind == 0:
            detail = self._refs[event.ref]
        elif detail_kind == 1:
            detail = f"{event.value:.4f} s in on the tick that switched"
        elif detail_kind == 2:
            detail = f"trajectory ended at {event.value:.3f} s; holding its last sample"
        elif detail_kind == 3:
            detail = _path_abort(self._refs[event.ref], event.joint, event.value, event.limit, event.window)
        elif detail_kind == 4:
            detail = "the controller aborted before its switch time"
        elif detail_kind == 5:
            detail = "dropped by replace_input"
        elif detail_kind == 7:  # the condition's words were taken as it held (the Python's f-string)
            detail = f"at {event.value:.4f} s, {event.limit - event.value:.4f} s early ({self._refs[event.ref]})"
        else:
            detail = f"replaced by {self._refs[event.ref]!r}"
        reason = _REASONS[event.reason] if kind == "refused" else ""
        return TrajectoryEvent(kind, self._refs[event.name], event.clock_s, reason, detail)

    def _forget_trajectories(self) -> None:
        """Let go of the trajectories the law no longer reads."""
        if len(self._trajectories) <= _LIVE_TAGS:
            return
        tags = (ctypes.c_longlong * _LIVE_TAGS)()
        count = self._library.rc_jtc_live_tags(self._handle, tags, _LIVE_TAGS)
        live = set(tags[:count])
        self._trajectories = {tag: kept for tag, kept in self._trajectories.items() if tag in live}
        self._checked_tags &= live

    def _forget_refs(self, *, force: bool = False) -> None:
        """Let go of the words the law no longer refers to (after a drain, or once there are many)."""
        if not force and len(self._refs) <= 4 * _LIVE_REFS:
            return
        refs = (ctypes.c_longlong * _LIVE_REFS)()
        count = self._library.rc_jtc_live_refs(self._handle, refs, _LIVE_REFS)
        live = {0, *refs[:count]}
        self._refs = {ref: value for ref, value in self._refs.items() if ref in live}


_NOT_COPIED = frozenset(
    {
        "_library", "_handle", "_events", "_result", "_pending_name", "_pending_has_at", "_pending_at_s", "_tick",
        "_effects", "_effects_address", "_block", "_block_address", "_ids", "_trajectories", "_condition",
        "_tick_signals", "_condition_error",
    }
)


def _restore(cls: type, blob: bytes, state: dict) -> JointTrajectoryControllerCpp:
    """The copy `__reduce__` describes (also how pickle rebuilds it in another process of the same build)."""
    controller = cls.__new__(cls)
    trajectories = state.pop("_trajectories")
    controller._ids = itertools.count(state.pop("_ids"))
    controller.__dict__.update(state)
    controller._trajectories = {
        tag: (trajectory, _trajectory_arrays(trajectory), extras) for tag, (trajectory, extras) in trajectories.items()
    }
    controller._attach(blob)
    return controller


def _path_abort(names: tuple[str, ...], worst: int, error: float, tolerance: float, window: int = -1) -> str:
    which = "" if window < 0 else f", window {window}"
    return (
        f"{names[worst]} was {math.degrees(error):.2f} deg off the path "
        f"(tolerance {math.degrees(tolerance):.2f} deg{which}); holding where it was measured"
    )


def _condition_callback(owner: weakref.ref):
    """The function the law calls to ask a dwell exit's condition (Python `_exit_dwell`: `holds(signals)`, then,
    when it holds, the event's words with its repr). WHY through a weak reference: the controller holds the ctypes
    callback, so a strong one would keep the controller (and its C++ handle) alive forever."""

    def ask(context: int | None, tag: int, index: int, text) -> int:
        controller = owner()
        if controller is None:
            return 0
        try:
            condition = controller._trajectories[tag][2].conditions[index]
            if not condition.holds(controller._tick_signals):
                return 0
            ref = next(controller._ids)
            controller._refs[ref] = repr(condition)
            text[0] = ref
            return 1
        except BaseException as error:  # re-raised by tick(), after the law stopped where Python's raised
            controller._condition_error = error
            return -1

    return ask


class PredictionCpp:
    """`JointTrajectoryController.prediction()`'s answer, for the C++ law (Python `Prediction`): what
    `predicted_state` reads, frozen at one instant in a buffer of its own; `predicted_state(at_s)` answers bit for bit
    what the controller's own answered then, however the controller moves on, from any thread."""

    __slots__ = ("_library", "_buffer", "_joints", "_trajectories", "__weakref__")

    @classmethod
    def _take(cls, controller: JointTrajectoryControllerCpp) -> PredictionCpp:
        library = controller._library
        prediction = cls.__new__(cls)
        prediction._library = library
        # WHY doubles: the law's struct holds doubles, so the buffer is aligned for them.
        prediction._buffer = (ctypes.c_double * -(-library.rc_jtc_prediction_size() // 8))()
        library.rc_jtc_take_prediction(controller._handle, prediction._buffer)
        prediction._joints = controller._count
        # The trajectories it reads in place, kept alive while it lives (the controller lets go of them).
        prediction._trajectories = {tag: kept[:2] for tag, kept in controller._trajectories.items()}
        return prediction

    def predicted_state(self, at_s: float) -> PredictedState:
        """`JointTrajectoryController.predicted_state` as it stood when this was taken (same code, same values)."""
        at_s = float(at_s)
        count = self._joints
        position, velocity, acceleration = np.empty(count), np.empty(count), np.empty(count)
        effects = _Effects()  # its own: another thread may ask at the same time
        if self._library.rc_jtc_prediction_predict(
            self._buffer,
            at_s,
            position.ctypes.data,
            velocity.ctypes.data,
            acceleration.ctypes.data,
            ctypes.addressof(effects),
        ):
            replay_effects(effects)
        return PredictedState(position, velocity, acceleration)

    def __reduce__(self):
        """A copy (copy.deepcopy, pickle in a process of the same build) answers as this one does."""
        trajectories = {tag: kept[0] for tag, kept in self._trajectories.items()}
        return (_restore_prediction, (bytes(self._buffer), self._joints, trajectories))


def _restore_prediction(blob: bytes, joints: int, trajectories: dict) -> PredictionCpp:
    library = load_library()
    prediction = PredictionCpp.__new__(PredictionCpp)
    prediction._library = library
    prediction._buffer = (ctypes.c_double * (len(blob) // 8)).from_buffer_copy(blob)
    prediction._joints = joints
    prediction._trajectories = {}
    for tag, trajectory in trajectories.items():
        arrays = _trajectory_arrays(trajectory)
        prediction._trajectories[tag] = (trajectory, arrays)
        library.rc_jtc_prediction_rebind(prediction._buffer, tag, *(_address(array) for array in arrays))
    return prediction
