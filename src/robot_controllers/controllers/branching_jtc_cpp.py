"""The branching joint trajectory controller law, compiled: a second implementation of the same black box
(pick loop v1 contract C1; CONTRACT amendment 10).

`BranchingJointTrajectoryControllerCpp` is the Python `BranchingJointTrajectoryController` with its law in C++
(`cpp/include/robot_controllers/branching_joint_trajectory_controller.hpp`, header-only, no allocation in a
tick, on the same `sampling.hpp` and `switching.hpp` as the C++ JTC): the clock, the active segment, its
triggers and branches, the pending splice, the hold and the events. tests/test_cpp_parity_branching.py pins it
to the Python law bit for bit, after every call.

What lives where. The C++ law owns every piece of tick-path state and makes every decision a tick makes,
including which guard is asked when. This adapter owns what is words or Python objects: it unpacks
`ConditionalJointTrajectory` / `TrajectoryBranch` messages with the Python law's own helpers, runs the stateless
argument checks (`TrajectorySampler`, `per_joint`, `check_dt`, `JointSelector`) so a refusal raises the very
same exception, hands the plan to the law as data (each trajectory by tag, each name, trigger and branch as an
integer reference, each joint-name tuple as an interned id), runs a guard when the law asks for it (a ctypes
callback, with the tick's own state and signals), and spells messages, `SpliceError` texts and
`ControllerEvent`s from the numbers and references the law reports.

WHY its own library (`librobot_controllers_bjtc-<hash>.so`, built from `cpp/branching_jtc_capi.cpp` on first
use into the same cache as the JTC's): the JTC's C ABI stays exactly as the bam_ws moteus node links it.
`$ROBOT_CONTROLLERS_BJTC_LIB` points at a library built elsewhere.

Where the Python law reads a Python object, so does the twin, at the same point (CONTRACT amendment 11): the
measured state after the events of the tick (a guard that raises wins over a state that cannot be read), a
trigger's payload as it fires (a callback, so a later change to the caller's dict does not show), a plan
member's attributes where the Python's checks read them (a member that raises is staged as a deferred error),
numpy's floating-point errors as they happen (the JTC twin's sink: a numpy error made to raise stops the law right
there, as it stops the Python law), and the IndexError of a NaN time where the law reports it. A guard may
call this controller's inputs mid-tick: the law keeps what the tick holds alive, and a load pauses the tick so
the state is read again for the joints loaded. Events wait in an unbounded queue, as the Python's list.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
import os
import subprocess
import tempfile
import threading
import weakref
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import ConditionalJointTrajectory, JointTrajectory, TrajectoryBranch

from robot_controllers.controllers._sampling import JointSelector, TrajectorySampler, check_dt, per_joint
from robot_controllers.controllers._switching import StartMismatch
from robot_controllers.controllers.branching_jtc import (
    _EMPTY,
    Branch,
    ControllerEvent,
    SpliceError,
    Trigger,
    _unpack,
    branch_from_message,
)
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig
from robot_controllers.controllers.joint_trajectory_cpp import (
    _SINK,
    _STATUS_CODES,
    COMPILE_FLAGS,
    CPP_DIR,
    INCLUDE_DIR,
    NUMPY_SINK,
    CompileFailed,
    _compiler,
    _contiguous,
    _Effects,
    _path_abort,
    _trajectory_arrays,
    cache_dir,
    first_line,
    hold_error,
    joint_vector,
    replay_effects,
    why_cpp_cannot_run,
)

SHIM = CPP_DIR / "branching_jtc_capi.cpp"
ABI_VERSION = 1
_STATUS = ("running", "done", "aborted")
_EVENT_KINDS = ("trigger", "branch_taken", "branch_declined", "splice", "load", "done")
_QUANTITIES = ("position", "velocity")
_SWITCHED, _HOLD, _IDLE, _BACKLOG, _EFFECTS = 4, 8, 16, 32, 64
_BAD_DT, _GUARD_RAISED, _STATE_CHECK, _STATE_POSITIONS, _FAULT_RAISED, _NEED_STATE, _REENTRANT, _PLAN_RAISED = (
    -1, -2, -3, -4, -5, -6, -7, -8
)
_HOLD_RAISES = -9
_STATE_CHECK_OK, _STATE_POSITIONS_OK, _STATE_HOLD_RAISES = 1, 2, 4
_UNBROADCASTABLE = 1 << 40  # a tolerance count no joint count equals: the law asks numpy's own error
_BRANCH_FINE, _BRANCH_BAD_AT, _BRANCH_BAD_NAME, _BRANCH_BAD_NESTED = range(4)
(
    _NONE,
    _BAD_TRAJECTORY,
    _OTHER_JOINTS,
    _OFF_START,
    _IDLE_REFUSAL,
    _ABORTED,
    _BAD_TIME,
    _PAST,
    _SETTINGS,
    _NOT_PENDING,
    _BAD_PLAN,
    _BAD_TRIGGERS,
    _FAULT,
    _TOLERANCE,
) = range(14)
_TAKEN_REASON, _DROPPED_SPLICE = 1, 2

GUARD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong)
"""The law asks the guard of a branch: (context, branch reference) -> 1 switch, 0 not, -1 it raised."""

TRIGGER = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_double, ctypes.POINTER(ctypes.c_longlong)
)
"""The law asks for a trigger's payload as it fires: (context, trigger reference, late_s, out reference) -> 0,
or -1 it raised."""


class _Event(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("flags", ctypes.c_int),
        ("dropped_triggers", ctypes.c_int),
        ("dropped_branches", ctypes.c_int),
        ("replaced", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("name", ctypes.c_longlong),
        ("segment", ctypes.c_longlong),
        ("aux", ctypes.c_longlong),
        ("list_begin", ctypes.c_longlong),
        ("time_s", ctypes.c_double),
        ("clock_s", ctypes.c_double),
        ("late_s", ctypes.c_double),
    ]


class _Check(ctypes.Structure):
    _fields_ = [
        ("error", ctypes.c_int),
        ("quantity", ctypes.c_int),
        ("joint", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("branch", ctypes.c_longlong),
        ("bad_ref", ctypes.c_longlong),
        ("names", ctypes.c_longlong),
        ("expected_names", ctypes.c_longlong),
        ("error_value", ctypes.c_double),
        ("tolerance", ctypes.c_double),
        ("clock_s", ctypes.c_double),
    ]


class _Report(ctypes.Structure):
    _fields_ = [
        ("loaded", ctypes.c_int),
        ("status", ctypes.c_int),
        ("active_input", ctypes.c_int),
        ("hold", ctypes.c_int),
        ("has_splice", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("active", ctypes.c_longlong),
        ("pending_splice", ctypes.c_longlong),
        ("pending_triggers", ctypes.c_longlong),
        ("pending_branches", ctypes.c_longlong),
        ("time_s", ctypes.c_double),
        ("clock_s", ctypes.c_double),
        ("end_time", ctypes.c_double),
    ]


_library: ctypes.CDLL | None = None
_library_lock = threading.Lock()


def _sources() -> list[Path]:
    return [*sorted(INCLUDE_DIR.glob("*.hpp")), SHIM]


def build_library() -> Path:
    """The branching law's shared library for the current sources, compiled into the cache when missing."""
    compiler = _compiler()
    digest = hashlib.sha1()
    for source in _sources():
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    for part in (" ".join(COMPILE_FLAGS).encode(), compiler.encode()):
        digest.update(part)
    target = cache_dir() / f"librobot_controllers_bjtc-{digest.hexdigest()[:16]}.so"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # WHY a temporary name and a rename: two processes compiling at once never load half a library.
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


def cpp_available(*args, **kwargs) -> str:
    """robot_msgs.language's check 5 for BranchingJointTrajectoryControllerCpp (robot-sdk.toml
    [[implementations]]): called with the controller's build arguments (the trajectory may be None), or none;
    "" or one sentence (joint_trajectory_cpp.why_cpp_cannot_run)."""
    return why_cpp_cannot_run(
        "branching joint trajectory controller", load_library, "rc_bjtc_max_joints", args, kwargs
    )


def load_library() -> ctypes.CDLL:
    """The C ABI, loaded once per process (`$ROBOT_CONTROLLERS_BJTC_LIB`, else built into the cache)."""
    global _library
    with _library_lock:
        if _library is not None:
            return _library
        path = os.environ.get("ROBOT_CONTROLLERS_BJTC_LIB") or str(build_library())
        library = ctypes.CDLL(path)
        if library.rc_bjtc_abi_version() != ABI_VERSION:
            raise RuntimeError(f"{path} speaks ABI {library.rc_bjtc_abi_version()}, this adapter {ABI_VERSION}")
        _declare(library)
        library.rc_bjtc_set_numpy_sink(_SINK)
        layouts = (
            (library.rc_bjtc_event_size(), _Event),
            (library.rc_bjtc_check_size(), _Check),
            (library.rc_bjtc_report_size(), _Report),
        )
        layouts += ((library.rc_bjtc_effects_size(), _Effects),)
        if any(size != ctypes.sizeof(structure) for size, structure in layouts):
            raise RuntimeError(f"{path}: a struct layout differs from this adapter's")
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
    longlongs = ctypes.POINTER(longlong)
    signatures = {
        "rc_bjtc_max_joints": ([], integer),
        "rc_bjtc_event_size": ([], size),
        "rc_bjtc_check_size": ([], size),
        "rc_bjtc_report_size": ([], size),
        "rc_bjtc_create": ([double, double], pointer),
        "rc_bjtc_destroy": ([pointer], None),
        "rc_bjtc_stage_clear": ([pointer], None),
        "rc_bjtc_stage_node": (
            [pointer, size, size, pointer, pointer, pointer, pointer, pointer, longlong, longlong, longlong],
            integer,
        ),
        "rc_bjtc_stage_holder": ([pointer], integer),
        "rc_bjtc_stage_trigger": ([pointer, integer, double, longlong, longlong], integer),
        "rc_bjtc_stage_branch": ([pointer, integer, double, longlong, longlong, integer], integer),
        "rc_bjtc_load": ([pointer, integer, longlong, pointer, pointer, integer, ctypes.POINTER(_Check)], integer),
        "rc_bjtc_splice": ([pointer, integer, integer, double, longlong, ctypes.POINTER(_Check)], integer),
        "rc_bjtc_arm": ([pointer, integer, ctypes.POINTER(_Check)], integer),
        "rc_bjtc_branch_names": ([pointer, longlongs, size], size),
        "rc_bjtc_disarm": ([pointer, pointer, size], integer),
        "rc_bjtc_predict": ([pointer, double, pointer, pointer], integer),
        "rc_bjtc_predict_accel": ([pointer, double, pointer], integer),
        "rc_bjtc_tick": ([pointer, pointer, double, pointer, GUARD, pointer], integer),
        "rc_bjtc_report": ([pointer, ctypes.POINTER(_Report)], None),
        "rc_bjtc_active_tag": ([pointer], longlong),
        "rc_bjtc_active_name": ([pointer], longlong),
        "rc_bjtc_active_input": ([pointer], integer),
        "rc_bjtc_time": ([pointer], double),
        "rc_bjtc_clock": ([pointer], double),
        "rc_bjtc_end_time": ([pointer], double),
        "rc_bjtc_worst_joint": ([pointer], integer),
        "rc_bjtc_worst_error": ([pointer], double),
        "rc_bjtc_law_cpu_ns": ([pointer], longlong),
        "rc_bjtc_event_count": ([pointer], size),
        "rc_bjtc_drain": ([pointer, ctypes.POINTER(_Event), size, longlongs, size], size),
        "rc_bjtc_live_refs": ([pointer, longlongs, size], size),
        "rc_bjtc_live_tags": ([pointer, longlongs, size], size),
        "rc_bjtc_effects_size": ([], size),
        "rc_bjtc_set_tolerances": ([pointer, double, double], None),
        "rc_bjtc_set_time": ([pointer, double], None),
        "rc_bjtc_set_active_input": ([pointer, integer], None),
        "rc_bjtc_stage_bad_triggers": ([pointer, integer, longlong], integer),
        "rc_bjtc_stage_branch2": ([pointer, integer, double, longlong, longlong, integer, integer, longlong], integer),
        "rc_bjtc_splice_check": ([pointer, integer, double, ctypes.POINTER(_Check)], integer),
        "rc_bjtc_arm_check": ([pointer, double, ctypes.POINTER(_Check)], integer),
        "rc_bjtc_load2": (
            [pointer, integer, longlong, pointer, pointer, integer, ctypes.POINTER(_Check), pointer], integer
        ),
        "rc_bjtc_splice2": ([pointer, integer, integer, double, longlong, ctypes.POINTER(_Check), pointer], integer),
        "rc_bjtc_arm2": ([pointer, integer, ctypes.POINTER(_Check), pointer], integer),
        "rc_bjtc_predict2": ([pointer, double, pointer, pointer, pointer], integer),
        "rc_bjtc_predict_accel2": ([pointer, double, pointer, pointer], integer),
        "rc_bjtc_tick2": ([pointer, pointer, integer, double, pointer, GUARD, TRIGGER, pointer, pointer], integer),
        "rc_bjtc_tick_finish": ([pointer, pointer, integer, pointer, pointer], integer),
        "rc_bjtc_raised_ref": ([pointer], longlong),
        "rc_bjtc_backlog": ([pointer, ctypes.POINTER(size), ctypes.POINTER(size)], None),
        "rc_bjtc_set_numpy_sink": ([NUMPY_SINK], None),
        "rc_bjtc_set_tolerance": ([pointer, integer, integer, size, pointer], None),
        "rc_bjtc_set_time2": ([pointer, double, integer], None),
        "rc_bjtc_time_mark": ([pointer], integer),
        "rc_bjtc_set_status": ([pointer, integer], None),
        "rc_bjtc_starts": ([pointer], longlong),
        "rc_bjtc_save": ([pointer, pointer, size], size),
        "rc_bjtc_restore": ([pointer, pointer, size], integer),
        "rc_bjtc_rebind": ([pointer, longlong, pointer, pointer, pointer, pointer, pointer], None),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = restype


def _address(values: np.ndarray | None) -> int | None:
    return None if values is None else values.ctypes.data


class BranchingJointTrajectoryControllerCpp:
    """`BranchingJointTrajectoryController` with the law in C++ (same calls, same answers, same events, same
    diagnostics plus `implementation` and `law_cpu_ns`: the thread CPU time of the last tick inside C++, guards
    it asked included)."""

    _mode = "branching_time_driven"
    implementation = "cpp"

    def __init__(
        self,
        trajectory: JointTrajectory | None = None,
        config: JointTrajectoryConfig | None = None,
        *,
        continuity_tol_rad: float = 2e-3,
        continuity_tol_rad_s: float = 2e-2,
    ) -> None:
        self.config = config if config is not None else JointTrajectoryConfig()
        self._max_effort_setting = self.config.max_effort_nm
        self._path_tolerance_setting = self.config.path_tolerance_rad
        self.continuity_tol_rad = float(continuity_tol_rad)
        self.continuity_tol_rad_s = float(continuity_tol_rad_s)
        self._status = "idle"
        self.message = "no trajectory loaded"
        # WHY counted here: the Python law's `active_input` is a plain attribute it adds 1 to at every segment it
        # starts, whatever was written (an int of any size, a float); the law counts the starts.
        self._active_input: object = -1
        self._starts_seen = 0
        # time_s written as something other than a float: shown (and carried by events) until a tick adds dt.
        self._time_marks: dict[int, object] = {}
        self._next_mark = 1
        self.trajectory: JointTrajectory | None = None
        self._library = load_library()
        self._handle = self._library.rc_bjtc_create(self.continuity_tol_rad, self.continuity_tol_rad_s)
        if not self._handle:
            raise MemoryError("rc_bjtc_create returned null")
        weakref.finalize(self, self._library.rc_bjtc_destroy, self._handle)
        self._ids = itertools.count(1)
        # The words and objects the law refers to by number: names, Trigger and Branch objects, payloads, errors.
        self._refs: dict[int, object] = {0: ""}
        self._ref_limit = 4096
        # The trajectories the law reads in place, by tag: (trajectory, its arrays), kept alive while read.
        self._trajectories: dict[int, tuple[JointTrajectory, tuple[np.ndarray | None, ...]]] = {}
        self._tag_limit = 256
        # Joint-name tuples, interned: the law compares joint names by id.
        self._name_ids: dict[tuple[str, ...], int] = {}
        self._names_by_id: dict[int, tuple[str, ...]] = {}
        self._events = (_Event * 64)()
        self._event_lists = (ctypes.c_longlong * 64)()
        self._waiting_events, self._waiting_entries = ctypes.c_size_t(), ctypes.c_size_t()
        self._check = _Check()
        self._report = _Report()
        self._effects = _Effects()
        self._effects_address = ctypes.addressof(self._effects)
        self._segment_loaded = False  # the Python law's `_segment is not None`
        self._selector: JointSelector | None = None  # set by the first load that reached the law's _load
        self._hold: ServoCommand | None = None
        self._count = 0
        self._names: tuple[str, ...] = ()
        # WHY one block of the largest size, reused tick after tick: a guard may load another trajectory (other
        # joints) while the law writes the command, and ServoCommand copies every writeable array it is given, so
        # no command ever aliases it (the earlier-commands rule of tests/parity_kit.py).
        self._block = np.empty(3 * self._library.rc_bjtc_max_joints())
        self._block_address = self._block.ctypes.data
        self._tick_state: JointState | None = None
        self._tick_signals: Mapping[str, float] = _EMPTY
        self._guard_error: BaseException | None = None
        self._guard = GUARD(_guard_callback(weakref.ref(self)))
        self._trigger = TRIGGER(_trigger_callback(weakref.ref(self)))
        self._tick = self._library.rc_bjtc_tick2
        if trajectory is not None:
            self.load(trajectory)

    # --- public state ---------------------------------------------------------------------------------------

    @property
    def clock_s(self) -> float:
        return self._library.rc_bjtc_clock(self._handle)

    @property
    def active(self) -> str:
        return self._refs[self._library.rc_bjtc_active_name(self._handle)]  # type: ignore[return-value]

    @property
    def time_s(self) -> float:
        """Controller time: the sum of every accepted tick's dt since construction (a plain attribute on the
        Python law, so it may be written: the next tick adds to what was written)."""
        mark = self._library.rc_bjtc_time_mark(self._handle)
        if mark:
            return self._time_marks[mark]  # type: ignore[return-value]
        return self._library.rc_bjtc_time(self._handle)

    @time_s.setter
    def time_s(self, value: float) -> None:
        if type(value) is float:
            self._library.rc_bjtc_set_time2(self._handle, value, 0)
            return
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            number = math.nan
        mark = self._next_mark
        self._next_mark = mark + 1 if mark < 2**31 - 2 else 1
        self._time_marks[mark] = value
        if len(self._time_marks) > 4096:
            self._time_marks.pop(next(iter(self._time_marks)))
        self._library.rc_bjtc_set_time2(self._handle, number, mark)

    @property
    def active_input(self) -> int:
        """-1 until the first load, then +1 per segment started (a load, a splice or a branch taken)."""
        starts = self._library.rc_bjtc_starts(self._handle)
        if starts != self._starts_seen:
            value, delta = self._active_input, starts - self._starts_seen
            if type(value) is int:
                value += delta
            else:
                for _ in range(delta):
                    value += 1  # type: ignore[operator]
            self._active_input, self._starts_seen = value, starts
        return self._active_input  # type: ignore[return-value]

    @active_input.setter
    def active_input(self, value: int) -> None:
        self._starts_seen = self._library.rc_bjtc_starts(self._handle)
        self._active_input = value

    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        """Written by the layer above (e.g. "aborted" to stop it): the law compares it as the Python's does."""
        self._status = value
        try:
            code = _STATUS_CODES.get(value, 3)  # type: ignore[call-overload]
        except TypeError:
            code = 3
        self._library.rc_bjtc_set_status(self._handle, code)

    # --- inputs ---------------------------------------------------------------------------------------------

    def load(
        self,
        trajectory: JointTrajectory | ConditionalJointTrajectory,
        *,
        name: str = "primary",
        triggers: tuple[Trigger, ...] = (),
        branches: tuple[Branch, ...] = (),
    ) -> None:
        """Hard replace: `trajectory` runs from the next tick (its t = 0), dropping any pending splice and the
        old segment's events (see `BranchingJointTrajectoryController.load`)."""
        trajectory, triggers, branches = _unpack(trajectory, triggers, branches)
        sampler = TrajectorySampler(trajectory)
        names = sampler.joint_names
        settings_error: Exception | None = None
        max_effort = tolerance = None
        try:
            max_effort = per_joint(self._max_effort_setting, names, "max_effort_nm")
            tolerance = per_joint(self._path_tolerance_setting, names, "path_tolerance_rad")
        except ValueError as error:
            settings_error = error
        if settings_error is None and len(names) > self._library.rc_bjtc_max_joints():
            limit = self._library.rc_bjtc_max_joints()
            settings_error = ValueError(f"{len(names)} joints; the C++ law holds at most {limit}")
        staged: list[int] = []
        root = self._stage_plan(trajectory, sampler, None, triggers, branches, staged)
        name_ref = self._ref(name, staged)
        settings = (_contiguous(tolerance), _contiguous(max_effort))
        self._push_tolerances()
        code = self._library.rc_bjtc_load2(
            self._handle,
            root,
            name_ref,
            *(_address(setting) for setting in settings),
            int(settings_error is not None),
            ctypes.byref(self._check),
            self._effects_address,
        )
        self._replay(staged, code)
        if code not in (_NONE, _BAD_TRIGGERS):
            self._refused(code, staged, what="", settings_error=settings_error)
        # The Python's _load: the trajectory, the command template, the guard, status running.
        template = ServoCommand(
            name=names, position=np.zeros(len(names)), velocity=np.zeros(len(names)), max_effort=max_effort
        )
        self.trajectory = trajectory
        self._names = template.name
        self._count = len(names)
        self._selector = JointSelector(names)
        self._tolerance = tolerance
        self._max_effort = template.max_effort
        self._rest = template.velocity
        self._hold = None
        self._status = "running"
        self.message = ""
        if code == _BAD_TRIGGERS:  # WHY after the load: the Python's _start_segment loads, then sorts and raises
            error = self._refs[self._check.bad_ref]
            self._tidy()
            raise error  # type: ignore[misc]
        self._segment_loaded = True
        self._tidy()

    def replace_input(self, message: JointTrajectory | ConditionalJointTrajectory) -> None:
        self.load(message)

    def splice(
        self,
        trajectory: JointTrajectory | ConditionalJointTrajectory,
        *,
        at_s: float,
        name: str,
        triggers: tuple[Trigger, ...] = (),
        branches: tuple[Branch, ...] = (),
    ) -> None:
        """Switch to `trajectory` when the active clock crosses `at_s` (its t = 0 maps there); raises
        SpliceError, changing nothing, as `BranchingJointTrajectoryController.splice` does."""
        trajectory, triggers, branches = _unpack(trajectory, triggers, branches)
        library, handle, check = self._library, self._handle, self._check
        # The law's checks before the plan is read, in the Python's order: idle, aborted, at_s, in the past.
        code = library.rc_bjtc_splice_check(handle, 1, math.nan, ctypes.byref(check))
        if code == _IDLE_REFUSAL:
            raise SpliceError("cannot splice: no trajectory loaded (load() one first)")
        if code == _ABORTED:
            raise SpliceError("the controller aborted and holds where the arm was; load() a new trajectory")
        time = float(at_s)
        if library.rc_bjtc_splice_check(handle, 0, time, ctypes.byref(check)) == _PAST:
            raise SpliceError(
                f"splice {name!r} at {time!r} s is in the past: the active clock is at {check.clock_s:.4f} s"
            )
        sampler = TrajectorySampler(trajectory)
        staged: list[int] = []
        root = self._stage_plan(trajectory, sampler, None, triggers, branches, staged)
        name_ref = self._ref(name, staged)
        self._push_tolerances()
        code = library.rc_bjtc_splice2(handle, root, 0, time, name_ref, ctypes.byref(check), self._effects_address)
        self._replay(staged, code)
        if code == _NONE:
            self._tidy()
            return
        self._refused(code, staged, what=f"splice {name!r}")

    def arm_branch(self, branch: Branch | TrajectoryBranch) -> None:
        """Attach `branch` to the active segment; SpliceError for a decision point already passed or a branch
        that does not start at the predicted state there."""
        if isinstance(branch, TrajectoryBranch):
            branch = branch_from_message(branch)
        library, handle, check = self._library, self._handle, self._check
        if not self._segment_loaded:
            raise SpliceError("cannot arm a branch: no trajectory loaded (load() one first)")
        if library.rc_bjtc_arm_check(handle, branch.at_s, ctypes.byref(check)) == _NOT_PENDING:
            raise SpliceError(
                f"branch {branch.name!r} at {branch.at_s} s is in the past: the clock is at {check.clock_s:.4f} s"
            )
        staged: list[int] = []
        holder = library.rc_bjtc_stage_holder(handle)
        self._stage_branches(holder, (branch,), staged)
        self._push_tolerances()
        code = library.rc_bjtc_arm2(handle, holder, ctypes.byref(check), self._effects_address)
        self._replay(staged, code)
        if code == _NONE:
            self._tidy()
            return
        self._refused(code, staged, what="arm a branch")

    def disarm(self, name: str) -> bool:
        """Remove the active segment's pending branches named `name`; False when there was none."""
        if not self._segment_loaded:
            return False
        count = self._library.rc_bjtc_branch_names(self._handle, None, 0)
        if count == 0:
            return False
        names = (ctypes.c_longlong * count)()
        self._library.rc_bjtc_branch_names(self._handle, names, count)
        # WHY the comparison here: names are the caller's words; `!=` is the Python law's own test.
        drop = (ctypes.c_ubyte * count)(*(not (self._refs[ref] != name) for ref in names))
        return bool(self._library.rc_bjtc_disarm(self._handle, drop, count))

    # --- prediction -----------------------------------------------------------------------------------------

    def predicted_state(self, at_s: float) -> JointState:
        """What the active segment commands at `at_s` on its clock: position and velocity (at rest from its end
        on, as the hold)."""
        if not self._segment_loaded:
            raise SpliceError("cannot predict: no trajectory loaded (load() one first)")
        at_s = float(at_s)
        position, velocity = np.empty(self._count), np.empty(self._count)
        found = self._library.rc_bjtc_predict2(
            self._handle, at_s, position.ctypes.data, velocity.ctypes.data, self._effects_address
        )
        if found & 2:
            replay_effects(self._effects)
        return JointState(name=self._names, position=position, velocity=velocity)

    def predicted_accel(self, at_s: float) -> np.ndarray:
        """The active segment's acceleration at `at_s` (see `BranchingJointTrajectoryController`)."""
        if not self._segment_loaded:
            raise SpliceError("cannot predict: no trajectory loaded (load() one first)")
        at_s = float(at_s)
        acceleration = np.empty(self._count)
        found = self._library.rc_bjtc_predict_accel2(
            self._handle, at_s, acceleration.ctypes.data, self._effects_address
        )
        if found & 2:
            replay_effects(self._effects)
        return acceleration

    # --- the tick -------------------------------------------------------------------------------------------

    def tick(
        self, state: JointState, dt: float, signals: Mapping[str, float] | None = None
    ) -> tuple[ServoCommand, dict[str, float]]:
        dt = check_dt(dt)
        if not self._segment_loaded:
            code = self._tick(self._handle, None, 0, dt, None, self._guard, self._trigger, None, self._effects_address)
            if code == _REENTRANT:
                raise RuntimeError("tick() was called from inside this controller's own tick (a guard)")
            rest = np.zeros(len(state.name))  # idle: hold where the arm is measured, at rest, feed-forward 0
            return ServoCommand(name=state.name, position=np.array(state.position), velocity=rest), {}
        address, read, errors = self._read_state(state)
        self._tick_state, self._tick_signals = state, (_EMPTY if signals is None else signals)
        try:
            code = self._tick(
                self._handle,
                address,
                read,
                dt,
                self._block_address,
                self._guard,
                self._trigger,
                None,
                self._effects_address,
            )
            while code == _NEED_STATE:
                # A guard loaded a trajectory: the Python law reads the state for the joints it holds now.
                replay_effects(self._effects)
                self._show_live()
                address, read, errors = self._read_state(state)
                code = self._library.rc_bjtc_tick_finish(
                    self._handle, address, read, self._block_address, self._effects_address
                )
        finally:
            self._tick_state, self._tick_signals = None, _EMPTY
        if code < 0:
            self._raise_from_tick(code, dt, errors)
        if code & _SWITCHED:
            self._adopt_active()
        if code & 3 != 3:  # 3: a status the caller wrote, which the law left as it was
            status = _STATUS[code & 3]
            if status != self._status or code & _SWITCHED:
                self._status = status
                self.message = self._message()
        count = self._count
        block = self._block
        position, velocity, effort = block[:count], block[count : 2 * count], block[2 * count : 3 * count]
        if code & _HOLD:  # the hold latched at the abort: the very same command object every tick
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

    def drain_events(self) -> list[ControllerEvent]:
        events = self._pull()
        self._tidy(force=True)
        return events

    def diagnostics(self) -> dict:
        report = self._report
        self._library.rc_bjtc_report(self._handle, ctypes.byref(report))
        if not report.loaded:
            result: dict = {"mode": self._mode, "status": self._status, "clock_s": 0.0, "message": self.message}
        else:
            result = {
                "mode": self._mode,
                "status": self._status,
                "clock_s": report.clock_s,
                "active_trajectory": self.active_input,
                "trajectory_end_s": report.end_time,
                "message": self.message,
            }
        result["time_s"] = self.time_s
        result["active"] = self._refs[report.active] if report.loaded else ""
        result["pending_triggers"] = int(report.pending_triggers)
        result["pending_branches"] = int(report.pending_branches)
        result["pending_splice"] = self._refs[report.pending_splice] if report.has_splice else ""
        result["implementation"] = self.implementation
        result["law_cpu_ns"] = int(self._library.rc_bjtc_law_cpu_ns(self._handle))
        return result

    # --- copies: copy.deepcopy and pickle, as the Python law's ----------------------------------------------

    def __reduce__(self):
        """A copy runs on from this state, on its own: the law's state as bytes (plans by index, trajectories by
        tag), the trajectories and the adapter's own attributes (copy.deepcopy copies them, pickle carries them;
        a guard that cannot be pickled refuses as on the Python law)."""
        library = self._library
        size = library.rc_bjtc_save(self._handle, None, 0)
        blob = ctypes.create_string_buffer(max(size, 1))
        library.rc_bjtc_save(self._handle, blob, size)
        state = {key: value for key, value in self.__dict__.items() if key not in _NOT_COPIED}
        next_id = next(self._ids)
        self._ids = itertools.count(next_id + 1)
        state["_ids"] = next_id
        state["_trajectories"] = {tag: kept[0] for tag, kept in self._trajectories.items()}
        return (_restore, (type(self), blob.raw[:size], state))

    def _attach(self, blob: bytes) -> None:
        """A C++ law of its own with `blob`'s state, the buffers and callbacks the calls use, and the
        trajectories' arrays."""
        library = self._library = load_library()
        self._handle = library.rc_bjtc_create(2e-3, 2e-2)
        if not self._handle:
            raise MemoryError("rc_bjtc_create returned null")
        weakref.finalize(self, library.rc_bjtc_destroy, self._handle)
        self._events = (_Event * 64)()
        self._event_lists = (ctypes.c_longlong * 64)()
        self._waiting_events, self._waiting_entries = ctypes.c_size_t(), ctypes.c_size_t()
        self._check = _Check()
        self._report = _Report()
        self._effects = _Effects()
        self._effects_address = ctypes.addressof(self._effects)
        self._block = np.empty(3 * library.rc_bjtc_max_joints())
        self._block_address = self._block.ctypes.data
        self._tick_state, self._tick_signals, self._guard_error = None, _EMPTY, None
        self._guard = GUARD(_guard_callback(weakref.ref(self)))
        self._trigger = TRIGGER(_trigger_callback(weakref.ref(self)))
        self._tick = library.rc_bjtc_tick2
        if library.rc_bjtc_restore(self._handle, blob, len(blob)) != 0:
            raise ValueError("this state was saved by another build of the C++ branching law")
        for tag, (_, arrays) in self._trajectories.items():
            library.rc_bjtc_rebind(self._handle, tag, *(_address(array) for array in arrays[:5]))

    # --- internals: the tick --------------------------------------------------------------------------------

    def _read_state(self, state: JointState) -> tuple[int | None, int, tuple[BaseException | None, ...]]:
        """The measured positions the law may need, read now; a failure is raised where the law says the
        Python's _command_at reads the state (after the tick's events). Third: what building the Python's hold
        of that position would raise (only a position that is not one value per joint can)."""
        check_error = positions_error = None
        if self._tolerance is not None:
            try:
                raw = self._selector.positions(state)  # type: ignore[union-attr]
                self._measured = joint_vector(raw, self._count)
                unbuildable = hold_error(raw, self._names, self._rest, self._max_effort)
                read = _STATE_CHECK_OK | _STATE_POSITIONS_OK | (_STATE_HOLD_RAISES if unbuildable is not None else 0)
                return self._measured.ctypes.data, read, (None, None, unbuildable)
            except Exception as error:
                positions_error = error
            try:
                self._selector.check(state)  # type: ignore[union-attr]
                return None, _STATE_CHECK_OK, (None, positions_error, None)
            except Exception as error:
                return None, 0, (error, positions_error, None)
        try:
            self._selector.check(state)  # type: ignore[union-attr]
            return None, _STATE_CHECK_OK | _STATE_POSITIONS_OK, (None, None, None)
        except Exception as error:
            check_error = error
        return None, _STATE_POSITIONS_OK, (check_error, None, None)

    def _raise_from_tick(self, code: int, dt: float, errors: tuple[BaseException | None, ...]) -> None:
        """The tick stopped where the Python law raised: show what the Python shows there, then raise it."""
        if code == _BAD_DT:
            raise ValueError(f"dt must be finite and >= 0 s, got {dt!r}")
        if code == _REENTRANT:
            raise RuntimeError("tick() was called from inside this controller's own tick (a guard)")
        self._show_live()
        replay_effects(self._effects)  # the warnings before the raise, and a fault's own exception
        if code == _GUARD_RAISED:
            error, self._guard_error = self._guard_error, None
            raise error  # type: ignore[misc]
        if code == _STATE_CHECK:
            raise errors[0]  # type: ignore[misc]
        if code == _STATE_POSITIONS:
            raise errors[1] if errors[1] is not None else errors[0]  # type: ignore[misc]
        if code == _PLAN_RAISED:
            raise self._refs[self._library.rc_bjtc_raised_ref(self._handle)]  # type: ignore[misc]
        if code == _HOLD_RAISES:  # aborted; the Python's hold of that position raised
            raise errors[2]  # type: ignore[misc]
        raise RuntimeError(f"the C++ branching law stopped a tick with code {code}")

    def _show_live(self) -> None:
        """Bring status, message and trajectory up to the law's state mid-tick (what a guard closing over this
        controller reads, as on the Python law) or after a tick that raised."""
        report = self._report
        self._library.rc_bjtc_report(self._handle, ctypes.byref(report))
        tag = self._library.rc_bjtc_active_tag(self._handle)
        if tag in self._trajectories and self._trajectories[tag][0] is not self.trajectory:
            self._adopt_active()
        if self._selector is None or report.status == 3:
            return
        self._status = _STATUS[report.status]
        self.message = self._message()

    # --- internals: the plan as data ------------------------------------------------------------------------

    def _ref(self, value: object, staged: list[int]) -> int:
        ref = next(self._ids)
        self._refs[ref] = value
        staged.append(ref)
        return ref

    def _names_id(self, names: tuple[str, ...]) -> int:
        found = self._name_ids.get(names)
        if found is None:
            found = self._name_ids[names] = len(self._name_ids) + 1
            self._names_by_id[found] = names
        return found

    def _push_tolerances(self) -> None:
        """The continuity tolerances the law checks with: the Python law reads its attributes at every check,
        and its start_mismatch takes None (that check off), one value or one per joint (numpy broadcasting)."""
        for quantity, tolerance in enumerate((self.continuity_tol_rad, self.continuity_tol_rad_s)):
            mode, values = 2, None
            if tolerance is None:
                mode = 0
            else:
                try:
                    values = np.ascontiguousarray(tolerance, dtype=np.float64)
                    if values.ndim == 0:
                        mode, values = 1, values.reshape(1)
                    elif values.ndim > 1:
                        values = None
                except (TypeError, ValueError):
                    values = None
            if mode != 0 and values is None:  # numpy decides what comparing with it raises, when a check does
                self._library.rc_bjtc_set_tolerance(self._handle, quantity, 2, _UNBROADCASTABLE, None)
                continue
            count = 0 if mode == 0 else len(values)
            address = None if mode == 0 else values.ctypes.data
            self._library.rc_bjtc_set_tolerance(self._handle, quantity, mode, count, address)

    def _stage_node(self, trajectory, sampler, bad, staged: list[int]) -> int:
        """One trajectory in the law's staging area (`sampler` None: `bad` is why it cannot be run)."""
        library, handle = self._library, self._handle
        if sampler is None:
            return library.rc_bjtc_stage_node(handle, 0, 0, None, None, None, None, None, 0, 0, self._ref(bad, staged))
        arrays = _trajectory_arrays(trajectory)
        tag = next(self._ids)
        self._trajectories[tag] = (trajectory, arrays)
        staged.append(-tag)
        return library.rc_bjtc_stage_node(
            handle,
            len(trajectory),
            len(sampler.joint_names),
            *(_address(array) for array in arrays),
            tag,
            self._names_id(sampler.joint_names),
            0,
        )

    def _stage_triggers(self, node: int, triggers, staged: list[int]) -> None:
        """A segment's triggers. WHY a failure is staged, not raised: the Python law reads a trigger's at_s only
        when a segment starts on it (`_Segment` sorts them), and raises there; its name and payload only as it
        fires (the trigger callback reads them then)."""
        library, handle = self._library, self._handle
        try:
            for trigger in tuple(triggers):
                at_s = float(trigger.at_s)
                try:
                    name = trigger.name
                except Exception:
                    name = _Unnamed(trigger)  # read again if a switch drops it (its name lists the drop)
                library.rc_bjtc_stage_trigger(handle, node, at_s, self._ref(trigger, staged), self._ref(name, staged))
        except Exception as error:
            library.rc_bjtc_stage_bad_triggers(handle, node, self._ref(error, staged))

    def _stage_plan(self, trajectory, sampler, bad, triggers, branches, staged: list[int]) -> int:
        """Hand one trajectory and its plan to the law's staging area (the triggers and branches as given; the
        law sorts them as _Segment does). Returns its node."""
        node = self._stage_node(trajectory, sampler, bad, staged)
        self._stage_triggers(node, triggers, staged)
        self._stage_branches(node, branches, staged)
        return node

    def _stage_branches(self, root: int, branches, staged: list[int]) -> None:
        """The branches of `root` and every nested one, each member read as the Python's _check_branches reads
        it; what raises is staged as that branch's deferred error. WHY a work list and not recursion: the Python
        law takes plans nested about a thousand deep, which two Python frames a level would not."""
        library, handle = self._library, self._handle
        work = [(root, tuple(branches))]
        while work:
            node, members = work.pop()
            for branch in members:
                branch_ref = self._ref(branch, staged)
                try:
                    at_s = float(branch.at_s)
                except Exception as error:
                    library.rc_bjtc_stage_branch2(
                        handle, node, 0.0, branch_ref, 0, -1, _BRANCH_BAD_AT, self._ref(error, staged)
                    )
                    continue
                sampler, bad = None, None
                try:
                    trajectory = branch.trajectory
                    sampler = TrajectorySampler(trajectory)
                except Exception as error:  # raised only if the law's check reaches this branch, as Python's
                    trajectory, bad = None, error
                then = self._stage_node(trajectory, sampler, bad, staged)
                error_kind, error_ref, name_ref, nested = _BRANCH_FINE, 0, 0, ()
                try:
                    name_ref = self._ref(branch.name, staged)
                except Exception as error:
                    error_kind, error_ref = _BRANCH_BAD_NAME, self._ref(error, staged)
                if sampler is not None and error_kind == _BRANCH_FINE:
                    try:
                        nested = tuple(branch.branches)
                    except Exception as error:
                        error_kind, error_ref = _BRANCH_BAD_NESTED, self._ref(error, staged)
                    try:
                        own_triggers = branch.triggers
                    except Exception as error:
                        library.rc_bjtc_stage_bad_triggers(handle, then, self._ref(error, staged))
                    else:
                        self._stage_triggers(then, own_triggers, staged)
                library.rc_bjtc_stage_branch2(handle, node, at_s, branch_ref, name_ref, then, error_kind, error_ref)
                if nested:
                    work.append((then, nested))

    def _replay(self, staged: list[int], code: int) -> None:
        """The numpy warnings of a load, splice or arm, and the exception of a fault (the law changed nothing)."""
        effects = self._effects
        if effects.count or effects.fault:
            if code == _FAULT:
                self._discard(staged)
            replay_effects(effects)

    def _discard(self, staged: list[int]) -> None:
        """A refused call: forget what it staged (the law has already)."""
        for item in staged:
            if item < 0:
                self._trajectories.pop(-item, None)
            else:
                self._refs.pop(item, None)

    def _refused(self, code: int, staged: list[int], *, what: str, settings_error: Exception | None = None):
        """Raise what the Python law raises for the refusal `code` (the law's check says where)."""
        check, refs = self._check, self._refs
        if code == _SETTINGS:
            self._discard(staged)
            raise settings_error  # type: ignore[misc]
        if code == _IDLE_REFUSAL:
            self._discard(staged)
            raise SpliceError(f"cannot {what}: no trajectory loaded (load() one first)")
        if code == _BAD_TRAJECTORY:
            error = refs[check.bad_ref]
            self._discard(staged)
            raise error  # type: ignore[misc]
        if check.branch:
            what = f"branch {refs[check.branch]!r}"
        if code == _TOLERANCE:  # numpy's own error comparing the joints' errors with that tolerance
            tolerance = self.continuity_tol_rad if check.joint == 1 else self.continuity_tol_rad_s
            self._discard(staged)
            np.zeros(int(check.names)) <= tolerance  # noqa: B015  # raises as the Python's `error <= tolerance`
            raise RuntimeError(f"the C++ branching law could not compare with the tolerance {tolerance!r}")
        if code == _OTHER_JOINTS:
            candidate, expected = self._names_by_id[check.names], self._names_by_id[check.expected_names]
            self._discard(staged)
            raise SpliceError(f"{what} has joints {candidate}, the running trajectory {expected}")
        if code == _OFF_START:
            mismatch = StartMismatch(
                _QUANTITIES[check.quantity],
                self._names_by_id[check.names][check.joint],
                check.error_value,
                check.tolerance,
            )
            self._discard(staged)
            raise SpliceError(f"{what} {mismatch.off('predicted')}")
        self._discard(staged)
        raise RuntimeError(f"the C++ branching law refused a call with code {code}")

    # --- internals: reading the law back --------------------------------------------------------------------

    def _adopt_active(self) -> None:
        """The law started a segment in a tick: show its trajectory (and, as the Python's _load, its joints)."""
        trajectory = self._trajectories[self._library.rc_bjtc_active_tag(self._handle)][0]
        self.trajectory = trajectory
        self._hold = None
        names = trajectory.joint_names
        if names != self._names:  # a guard's load replaced the segment this switch joined
            self._set_joints(names)

    def _set_joints(self, names: tuple[str, ...]) -> None:
        """The command template, the state selector and the path tolerance for `names` (the Python's _load)."""
        max_effort = per_joint(self._max_effort_setting, names, "max_effort_nm")
        template = ServoCommand(
            name=names, position=np.zeros(len(names)), velocity=np.zeros(len(names)), max_effort=max_effort
        )
        self._names = template.name
        self._count = len(names)
        self._selector = JointSelector(names)
        self._tolerance = per_joint(self._path_tolerance_setting, names, "path_tolerance_rad")
        self._max_effort = template.max_effort
        self._rest = template.velocity

    def _message(self) -> str:
        """`message` as the Python law sets it, from the status the C++ law reports."""
        if self._status == "done":
            end = self._library.rc_bjtc_end_time(self._handle)
            return f"trajectory ended at {end:.3f} s; holding its last sample"
        if self._status == "aborted":
            worst = self._library.rc_bjtc_worst_joint(self._handle)
            error = self._library.rc_bjtc_worst_error(self._handle)
            return _path_abort(self._names, worst, error, float(self._tolerance[worst]))
        return ""

    def _pull(self) -> list[ControllerEvent]:
        """Every event the law holds, oldest first, as the Python law's ControllerEvents."""
        library, handle = self._library, self._handle
        library.rc_bjtc_backlog(handle, ctypes.byref(self._waiting_events), ctypes.byref(self._waiting_entries))
        count, entries = self._waiting_events.value, self._waiting_entries.value
        if count == 0:
            return []
        if len(self._events) < count:
            self._events = (_Event * max(count, 2 * len(self._events)))()
        if len(self._event_lists) < entries:
            self._event_lists = (ctypes.c_longlong * max(entries, 2 * len(self._event_lists)))()
        buffer, lists = self._events, self._event_lists
        moved = library.rc_bjtc_drain(handle, buffer, count, lists, len(lists))
        return [self._event(buffer[index], lists) for index in range(moved)]

    def _event(self, event: _Event, lists) -> ControllerEvent:
        refs = self._refs
        kind = _EVENT_KINDS[event.kind]
        begin, triggers, branches = event.list_begin, event.dropped_triggers, event.dropped_branches
        late_s = event.late_s
        name, clock_s = refs[event.name], event.clock_s
        if kind == "trigger":
            fired = refs[event.aux]  # read as the trigger fired (the trigger callback)
            name, payload = fired.name, fired.payload
            if fired.at_s is not None:
                clock_s = fired.at_s
        elif kind == "branch_declined":
            reason = f"{refs[event.aux]} taken" if event.flags & _TAKEN_REASON else "guard false"
            payload = {"reason": reason}
        elif kind in ("branch_taken", "splice"):
            payload = {
                "dropped_triggers": tuple(_name_of(refs[lists[begin + index]]) for index in range(triggers)),
                "dropped_branches": tuple(refs[lists[begin + triggers + index]] for index in range(branches)),
            }
            if kind == "splice":
                first = begin + triggers + branches
                payload["replaced"] = tuple(refs[lists[first + index]] for index in range(event.replaced))
            payload["late_s"] = late_s
            if event.flags & _DROPPED_SPLICE:
                payload["dropped_splice"] = refs[event.aux]
        else:
            payload = {}
        time_s = self._time_marks.get(event.pad, event.time_s) if event.pad else event.time_s
        return ControllerEvent(
            kind=kind,  # type: ignore[arg-type]
            name=name,  # type: ignore[arg-type]
            time_s=time_s,  # type: ignore[arg-type]
            clock_s=clock_s,
            segment=refs[event.segment],  # type: ignore[arg-type]
            payload=payload,  # type: ignore[arg-type]
        )

    def _tidy(self, *, force: bool = False) -> None:
        """Let go of the trajectories and words the law no longer refers to (once there are many)."""
        library, handle = self._library, self._handle
        if len(self._trajectories) > self._tag_limit:
            count = library.rc_bjtc_live_tags(handle, None, 0)
            tags = (ctypes.c_longlong * max(count, 1))()
            library.rc_bjtc_live_tags(handle, tags, count)
            live = set(tags[:count])
            self._trajectories = {tag: kept for tag, kept in self._trajectories.items() if tag in live}
            self._tag_limit = max(256, 2 * len(self._trajectories))
        if len(self._refs) > self._ref_limit or (force and len(self._refs) > 64):
            count = library.rc_bjtc_live_refs(handle, None, 0)
            refs = (ctypes.c_longlong * max(count, 1))()
            library.rc_bjtc_live_refs(handle, refs, count)
            live = {0, *refs[:count]}
            self._refs = {ref: value for ref, value in self._refs.items() if ref in live}
            self._ref_limit = max(4096, 2 * len(self._refs))


_NOT_COPIED = frozenset(
    {
        "_library", "_handle", "_events", "_event_lists", "_waiting_events", "_waiting_entries", "_check",
        "_report", "_effects", "_effects_address", "_block", "_block_address", "_tick_state", "_tick_signals",
        "_guard_error", "_guard", "_trigger", "_tick", "_ids", "_trajectories",
    }
)


def _restore(cls: type, blob: bytes, state: dict) -> BranchingJointTrajectoryControllerCpp:
    """The copy `__reduce__` describes (also how pickle rebuilds it in another process of the same build)."""
    controller = cls.__new__(cls)
    trajectories = state.pop("_trajectories")
    controller._ids = itertools.count(state.pop("_ids"))
    controller.__dict__.update(state)
    controller._trajectories = {tag: (trajectory, _trajectory_arrays(trajectory)) for tag, trajectory in trajectories.items()}
    controller._attach(blob)
    return controller


def _guard_callback(owner: weakref.ref):
    """The function the law calls to ask a guard. WHY through a weak reference: the controller holds the ctypes
    callback, so a strong one would keep the controller (and its C++ handle) alive forever."""

    def ask(context: int | None, branch: int) -> int:
        controller = owner()
        if controller is None:
            return 0
        try:
            controller._show_live()  # a guard closing over the controller sees what the Python's would
            guard = controller._refs[branch].guard
            return 1 if guard(controller._tick_state, controller._tick_signals) else 0
        except BaseException as error:  # re-raised by tick(), after the law stopped where Python's raised
            controller._guard_error = error
            return -1

    return ask


def _trigger_callback(owner: weakref.ref):
    """The function the law calls as a trigger fires: the event's payload, copied now as the Python law copies
    it (`{**trigger.payload, "late_s": late_s}`), so a later change to the caller's dict does not show."""

    def fire(context: int | None, trigger: int, late_s: float, payload_ref) -> int:
        controller = owner()
        if controller is None:
            return 0
        try:
            fired = controller._refs[trigger]
            name = fired.name  # read as the Python's _emit reads it: name, then the payload
            payload = {**fired.payload, "late_s": late_s}
            at_s = getattr(fired, "at_s", None)
            ref = next(controller._ids)
            # WHY the trigger's own at_s when it is not a float: the Python event carries it as given (an int 0).
            controller._refs[ref] = _Fired(name, None if type(at_s) is float else at_s, payload)
            payload_ref[0] = ref
            return 0
        except BaseException as error:  # re-raised by tick(), after the law stopped where Python's raised
            controller._guard_error = error
            return -1

    return fire


class _Fired:
    """What a trigger was as it fired: its name, its at_s when that is not a float (else None: the law's), and
    the event's payload."""

    __slots__ = ("name", "at_s", "payload")

    def __init__(self, name: object, at_s: object, payload: object) -> None:
        self.name, self.at_s, self.payload = name, at_s, payload

    def __reduce__(self):
        return (_Fired, (self.name, self.at_s, self.payload))


class _Unnamed:
    """A trigger whose name could not be read when it was staged: read again where a switch lists it."""

    __slots__ = ("trigger",)

    def __init__(self, trigger: object) -> None:
        self.trigger = trigger

    def __reduce__(self):
        return (_Unnamed, (self.trigger,))


def _name_of(value: object) -> object:
    return value.trigger.name if isinstance(value, _Unnamed) else value  # type: ignore[attr-defined]
