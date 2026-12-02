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

One difference, deliberate (CONTRACT amendment 2 item 5, as the C++ JTC): a state missing one of the
trajectory's joints raises its KeyError before the clock advances (the Python law advances first).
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
    COMPILE_FLAGS,
    CPP_DIR,
    INCLUDE_DIR,
    _compiler,
    _contiguous,
    _path_abort,
    _trajectory_arrays,
    cache_dir,
)

SHIM = CPP_DIR / "branching_jtc_capi.cpp"
ABI_VERSION = 1
_STATUS = ("running", "done", "aborted")
_EVENT_KINDS = ("trigger", "branch_taken", "branch_declined", "splice", "load", "done")
_QUANTITIES = ("position", "velocity")
_SWITCHED, _HOLD, _IDLE, _BACKLOG = 4, 8, 16, 32
_GUARD_RAISED = -2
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
) = range(11)
_DRAIN_EVENTS = 1024
_DRAIN_LIST = 16384
_TAKEN_REASON, _DROPPED_SPLICE = 1, 2

GUARD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong)
"""The law asks the guard of a branch: (context, branch reference) -> 1 switch, 0 not, -1 it raised."""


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
            raise RuntimeError(f"building {SHIM.name} failed ({' '.join(command)}):\n{result.stderr}")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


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
        layouts = (
            (library.rc_bjtc_event_size(), _Event),
            (library.rc_bjtc_check_size(), _Check),
            (library.rc_bjtc_report_size(), _Report),
        )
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
        self.status = "idle"
        self.message = "no trajectory loaded"
        self.trajectory: JointTrajectory | None = None
        self._library = load_library()
        self._handle = self._library.rc_bjtc_create(self.continuity_tol_rad, self.continuity_tol_rad_s)
        if not self._handle:
            raise MemoryError("rc_bjtc_create returned null")
        weakref.finalize(self, self._library.rc_bjtc_destroy, self._handle)
        self._ids = itertools.count(1)
        # The words and objects the law refers to by number: names, Trigger and Branch objects, exceptions.
        self._refs: dict[int, object] = {0: ""}
        self._ref_limit = 4096
        # The trajectories the law reads in place, by tag: (trajectory, its arrays), kept alive while read.
        self._trajectories: dict[int, tuple[JointTrajectory, tuple[np.ndarray | None, ...]]] = {}
        self._tag_limit = 256
        # Joint-name tuples, interned: the law compares joint names by id.
        self._name_ids: dict[tuple[str, ...], int] = {}
        self._names_by_id: dict[int, tuple[str, ...]] = {}
        self._backlog: list[ControllerEvent] = []
        self._events = (_Event * _DRAIN_EVENTS)()
        self._event_lists = (ctypes.c_longlong * _DRAIN_LIST)()
        self._check = _Check()
        self._report = _Report()
        self._selector: JointSelector | None = None  # set by the first accepted load: idle until then
        self._hold: ServoCommand | None = None
        self._tick_state: JointState | None = None
        self._tick_signals: Mapping[str, float] = _EMPTY
        self._guard_error: BaseException | None = None
        self._guard = GUARD(_guard_callback(weakref.ref(self)))
        self._tick = self._library.rc_bjtc_tick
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
        """Controller time: the sum of every accepted tick's dt since construction."""
        return self._library.rc_bjtc_time(self._handle)

    @property
    def active_input(self) -> int:
        """-1 until the first load, then +1 per segment started (a load, a splice or a branch taken)."""
        return self._library.rc_bjtc_active_input(self._handle)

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
        root = self._stage(trajectory, triggers, branches, sampler, None, staged)
        name_ref = self._ref(name, staged)
        settings = (_contiguous(tolerance), _contiguous(max_effort))
        code = self._library.rc_bjtc_load(
            self._handle,
            root,
            name_ref,
            *(_address(setting) for setting in settings),
            int(settings_error is not None),
            ctypes.byref(self._check),
        )
        if code != _NONE:
            self._refused(code, staged, what="", settings_error=settings_error)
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
        # WHY one block reused tick after tick: ServoCommand copies every writeable array it is given, so no
        # command ever aliases it (the earlier-commands rule of tests/parity_kit.py).
        self._block = np.empty((3, len(names)))
        self._block_address = self._block.ctypes.data
        self._hold = None
        self.status = "running"
        self.message = ""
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
        bad_time: Exception | None = None
        try:
            time = float(at_s)
        except Exception as error:  # re-raised only if the law gets as far as reading at_s, as Python's
            bad_time, time = error, math.nan
        sampler: TrajectorySampler | None = None
        bad: Exception | None = None
        try:
            sampler = TrajectorySampler(trajectory)
        except Exception as error:
            bad = error
        staged: list[int] = []
        root = self._stage(trajectory, triggers, branches, sampler, bad, staged)
        name_ref = self._ref(name, staged)
        code = self._library.rc_bjtc_splice(
            self._handle, root, int(bad_time is not None), time, name_ref, ctypes.byref(self._check)
        )
        if code == _NONE:
            self._tidy()
            return
        if code == _IDLE_REFUSAL:
            self._refused(code, staged, what="splice")
        if code == _ABORTED:
            self._discard(staged)
            raise SpliceError("the controller aborted and holds where the arm was; load() a new trajectory")
        if code == _BAD_TIME:
            self._discard(staged)
            raise bad_time  # type: ignore[misc]
        if code == _PAST:
            self._discard(staged)
            raise SpliceError(
                f"splice {name!r} at {time!r} s is in the past: the active clock is at {self._check.clock_s:.4f} s"
            )
        self._refused(code, staged, what=f"splice {name!r}")

    def arm_branch(self, branch: Branch | TrajectoryBranch) -> None:
        """Attach `branch` to the active segment; SpliceError for a decision point already passed or a branch
        that does not start at the predicted state there."""
        if isinstance(branch, TrajectoryBranch):
            branch = branch_from_message(branch)
        staged: list[int] = []
        holder = self._library.rc_bjtc_stage_holder(self._handle)
        self._stage_branch(holder, branch, staged)
        code = self._library.rc_bjtc_arm(self._handle, holder, ctypes.byref(self._check))
        if code == _NONE:
            self._tidy()
            return
        if code == _NOT_PENDING:
            self._discard(staged)
            raise SpliceError(
                f"branch {branch.name!r} at {branch.at_s} s is in the past: the clock is at "
                f"{self._check.clock_s:.4f} s"
            )
        self._refused(code, staged, what="arm a branch")

    def disarm(self, name: str) -> bool:
        """Remove the active segment's pending branches named `name`; False when there was none."""
        if self._selector is None:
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
        if self._selector is None:
            raise SpliceError("cannot predict: no trajectory loaded (load() one first)")
        at_s = float(at_s)
        position, velocity = np.empty(self._count), np.empty(self._count)
        self._library.rc_bjtc_predict(self._handle, at_s, position.ctypes.data, velocity.ctypes.data)
        return JointState(name=self._names, position=position, velocity=velocity)

    def predicted_accel(self, at_s: float) -> np.ndarray:
        """The active segment's acceleration at `at_s` (see `BranchingJointTrajectoryController`)."""
        if self._selector is None:
            raise SpliceError("cannot predict: no trajectory loaded (load() one first)")
        at_s = float(at_s)
        acceleration = np.empty(self._count)
        self._library.rc_bjtc_predict_accel(self._handle, at_s, acceleration.ctypes.data)
        return acceleration

    # --- the tick -------------------------------------------------------------------------------------------

    def tick(
        self, state: JointState, dt: float, signals: Mapping[str, float] | None = None
    ) -> tuple[ServoCommand, dict[str, float]]:
        dt = check_dt(dt)
        selector = self._selector
        if selector is None:
            self._tick(self._handle, None, dt, None, self._guard, None)  # idle: only time_s moves
            rest = np.zeros(len(state.name))
            return ServoCommand(name=state.name, position=np.array(state.position), velocity=rest), {}
        if self._tolerance is not None:
            measured = np.ascontiguousarray(selector.positions(state), dtype=np.float64)
            address = measured.ctypes.data
        else:
            selector.check(state)
            address = None
        self._tick_state, self._tick_signals = state, (_EMPTY if signals is None else signals)
        try:
            code = self._tick(self._handle, address, dt, self._block_address, self._guard, None)
        finally:
            self._tick_state, self._tick_signals = None, _EMPTY
        if code < 0:
            if code == _GUARD_RAISED:
                error, self._guard_error = self._guard_error, None
                self._adopt_active()
                self.status = _STATUS[self._library_status()]
                self.message = self._message()
                raise error  # type: ignore[misc]
            raise ValueError(f"dt must be finite and >= 0 s, got {dt!r}")
        if code & _SWITCHED:
            self._adopt_active()
        status = _STATUS[code & 3]
        if status != self.status or code & _SWITCHED:
            self.status = status
            self.message = self._message()
        if code & _BACKLOG:
            self._relieve()
        position, velocity, effort = self._block
        if code & _HOLD:  # the hold latched at the abort: the very same command object every tick
            if self._hold is None:
                self._hold = ServoCommand(
                    name=self._names,
                    position=position,
                    velocity=self._rest,
                    feedforward_effort=self._rest,
                    max_effort=self._max_effort,
                )
            return self._hold, {}
        return (
            ServoCommand(
                name=self._names,
                position=position,
                velocity=velocity,
                feedforward_effort=effort,
                max_effort=self._max_effort,
            ),
            {},
        )

    def drain_events(self) -> list[ControllerEvent]:
        events, self._backlog = self._backlog, []
        events.extend(self._pull())
        self._tidy(force=True)
        return events

    def diagnostics(self) -> dict:
        report = self._report
        self._library.rc_bjtc_report(self._handle, ctypes.byref(report))
        if not report.loaded:
            result: dict = {"mode": self._mode, "status": self.status, "clock_s": 0.0, "message": self.message}
        else:
            result = {
                "mode": self._mode,
                "status": self.status,
                "clock_s": report.clock_s,
                "active_trajectory": report.active_input,
                "trajectory_end_s": report.end_time,
                "message": self.message,
            }
        result["time_s"] = report.time_s
        result["active"] = self._refs[report.active] if report.loaded else ""
        result["pending_triggers"] = int(report.pending_triggers)
        result["pending_branches"] = int(report.pending_branches)
        result["pending_splice"] = self._refs[report.pending_splice] if report.has_splice else ""
        result["implementation"] = self.implementation
        result["law_cpu_ns"] = int(self._library.rc_bjtc_law_cpu_ns(self._handle))
        return result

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

    def _stage(self, trajectory, triggers, branches, sampler, bad, staged: list[int]) -> int:
        """Hand one trajectory and its plan to the law's staging area (the triggers and branches as given; the
        law sorts them as _Segment does). Returns its node."""
        library, handle = self._library, self._handle
        if sampler is None:
            node = library.rc_bjtc_stage_node(
                handle, 0, 0, None, None, None, None, None, 0, 0, self._ref(bad, staged)
            )
        else:
            arrays = _trajectory_arrays(trajectory)
            tag = next(self._ids)
            self._trajectories[tag] = (trajectory, arrays)
            staged.append(-tag)
            node = library.rc_bjtc_stage_node(
                handle,
                len(trajectory),
                len(sampler.joint_names),
                *(_address(array) for array in arrays),
                tag,
                self._names_id(sampler.joint_names),
                0,
            )
        for trigger in triggers:
            library.rc_bjtc_stage_trigger(
                handle, node, trigger.at_s, self._ref(trigger, staged), self._ref(trigger.name, staged)
            )
        for branch in branches:
            self._stage_branch(node, branch, staged)
        return node

    def _stage_branch(self, node: int, branch: Branch, staged: list[int]) -> None:
        sampler, bad = None, None
        try:
            sampler = TrajectorySampler(branch.trajectory)
        except Exception as error:  # raised only if the law's check reaches this branch, as Python's
            bad = error
        then = self._stage(branch.trajectory, branch.triggers, branch.branches, sampler, bad, staged)
        self._library.rc_bjtc_stage_branch(
            self._handle, node, branch.at_s, self._ref(branch, staged), self._ref(branch.name, staged), then
        )

    def _discard(self, staged: list[int]) -> None:
        """A refused call: forget what it staged (the law has already)."""
        for item in staged:
            if item < 0:
                self._trajectories.pop(-item, None)
            else:
                self._refs.pop(item, None)

    def _refused(self, code: int, staged: list[int], *, what: str, settings_error: Exception | None = None):
        """Raise what the Python law raises for the refusal `code` (the law's check says where)."""
        check = self._check
        if code == _SETTINGS:
            self._discard(staged)
            raise settings_error  # type: ignore[misc]
        if code == _IDLE_REFUSAL:
            self._discard(staged)
            raise SpliceError(f"cannot {what}: no trajectory loaded (load() one first)")
        if check.branch:
            what = f"branch {self._refs[check.branch].name!r}"  # type: ignore[attr-defined]
        if code == _BAD_TRAJECTORY:
            error = self._refs[check.bad_ref]
            self._discard(staged)
            raise error  # type: ignore[misc]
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

    def _library_status(self) -> int:
        self._library.rc_bjtc_report(self._handle, ctypes.byref(self._report))
        return self._report.status

    def _adopt_active(self) -> None:
        """The law started a segment in a tick: show its trajectory."""
        self.trajectory = self._trajectories[self._library.rc_bjtc_active_tag(self._handle)][0]
        self._hold = None

    def _message(self) -> str:
        """`message` as the Python law sets it, from the status the C++ law reports."""
        if self.status == "done":
            end = self._library.rc_bjtc_end_time(self._handle)
            return f"trajectory ended at {end:.3f} s; holding its last sample"
        if self.status == "aborted":
            worst = self._library.rc_bjtc_worst_joint(self._handle)
            error = self._library.rc_bjtc_worst_error(self._handle)
            return _path_abort(self._names, worst, error, float(self._tolerance[worst]))
        return ""

    def _pull(self) -> list[ControllerEvent]:
        """Every event the law holds, oldest first, as the Python law's ControllerEvents."""
        events: list[ControllerEvent] = []
        buffer, lists = self._events, self._event_lists
        while True:
            count = self._library.rc_bjtc_drain(self._handle, buffer, _DRAIN_EVENTS, lists, _DRAIN_LIST)
            events.extend(self._event(buffer[index], lists) for index in range(count))
            if count == 0 or self._library.rc_bjtc_event_count(self._handle) == 0:
                return events

    def _relieve(self) -> None:
        """The law's event rings are filling: move what they hold here (the Python law's list is unbounded)."""
        self._backlog.extend(self._pull())

    def _event(self, event: _Event, lists) -> ControllerEvent:
        refs = self._refs
        kind = _EVENT_KINDS[event.kind]
        begin, triggers, branches = event.list_begin, event.dropped_triggers, event.dropped_branches
        late_s = event.late_s
        if kind == "trigger":
            payload = {**refs[event.aux].payload, "late_s": late_s}  # type: ignore[attr-defined]
        elif kind == "branch_declined":
            reason = f"{refs[event.aux]} taken" if event.flags & _TAKEN_REASON else "guard false"
            payload = {"reason": reason}
        elif kind in ("branch_taken", "splice"):
            payload = {
                "dropped_triggers": tuple(refs[lists[begin + index]] for index in range(triggers)),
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
        return ControllerEvent(
            kind=kind,  # type: ignore[arg-type]
            name=refs[event.name],  # type: ignore[arg-type]
            time_s=event.time_s,
            clock_s=event.clock_s,
            segment=refs[event.segment],  # type: ignore[arg-type]
            payload=payload,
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


def _guard_callback(owner: weakref.ref):
    """The function the law calls to ask a guard. WHY through a weak reference: the controller holds the ctypes
    callback, so a strong one would keep the controller (and its C++ handle) alive forever."""

    def ask(context: int | None, branch: int) -> int:
        controller = owner()
        if controller is None:
            return 0
        try:
            guard = controller._refs[branch].guard
            return 1 if guard(controller._tick_state, controller._tick_signals) else 0
        except BaseException as error:  # re-raised by tick(), after the law stopped where Python's raised
            controller._guard_error = error
            return -1

    return ask
