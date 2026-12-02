"""The joint_trajectory_controller law, compiled: a second implementation of the same black box (CONTRACT
amendments 2 and 9).

`JointTrajectoryControllerCpp(trajectory, JointTrajectoryConfig)` is the Python `JointTrajectoryController`
with its law in C++ (`cpp/include/robot_controllers/joint_trajectory_controller.hpp` and the switching helpers
in `switching.hpp`, header-only, no allocation in a tick), contract v2 included: `submit` at a future time on
the active clock with refusals as data, `cancel_pending`, `predicted_state`, `time_remaining_s`, `pending`,
`drain_events` and the opt-in blend. The same header runs inside the bam_ws moteus controller node's real-time
thread; this adapter puts it on the ladder so both implementations are ranked on the same rungs.
tests/test_cpp_parity.py and tests/test_cpp_parity_submit.py pin it to the Python law bit for bit, after every
call.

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

One difference, deliberate (CONTRACT amendment 2 item 5): a state missing one of the trajectory's joints raises
its KeyError before the clock advances (the Python law advances first).
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
import os
import shutil
import subprocess
import tempfile
import threading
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
)
from robot_controllers.core import Status

CPP_DIR = Path(__file__).resolve().parent / "cpp"
INCLUDE_DIR = CPP_DIR / "include" / "robot_controllers"
HEADER = INCLUDE_DIR / "joint_trajectory_controller.hpp"
SHIM = CPP_DIR / "jtc_capi.cpp"
ABI_VERSION = 1
FEATURES = 2  # rc_jtc_features(): contract v2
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
)
_DEFERRED_ERROR = 7
_EVENT_KINDS = ("activated", "replaced", "refused", "done", "aborted")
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
    ]


_library: ctypes.CDLL | None = None
_library_lock = threading.Lock()


def cache_dir() -> Path:
    if os.environ.get("ROBOT_CONTROLLERS_CACHE"):
        return Path(os.environ["ROBOT_CONTROLLERS_CACHE"])
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "robot_controllers"


def _compiler() -> str:
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)  # type: ignore[return-value]
    raise RuntimeError(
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
            raise RuntimeError(f"building {SHIM.name} failed ({' '.join(command)}):\n{result.stderr}")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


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
        if library.rc_jtc_event_size() != ctypes.sizeof(_Event) or (
            library.rc_jtc_submit_result_size() != ctypes.sizeof(_SubmitResult)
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
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = restype


def _contiguous(values: np.ndarray | None) -> np.ndarray | None:
    return None if values is None else np.ascontiguousarray(values, dtype=np.float64)


def _address(values: np.ndarray | None) -> int | None:
    return None if values is None else values.ctypes.data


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

    def __init__(self, trajectory: JointTrajectory, config: JointTrajectoryConfig | None = None) -> None:
        self.config = config if config is not None else JointTrajectoryConfig()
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
        self._tick = self._library.rc_jtc_tick3
        self.status: Status = "running"
        self.message = ""
        self.active_input = 0
        self.active_name = ""
        self._library.rc_jtc_set_blend(self._handle, self.config.blend_s)
        self._load(trajectory, replace=False)
        self._submit_tolerances(self._names)  # a per-joint tuple of the wrong length fails here, at build

    # --- the law of §2 -------------------------------------------------------------------------------------

    def _load(self, trajectory: JointTrajectory, *, replace: bool) -> None:
        # Everything that can fail is checked before anything is assigned: a refused input changes nothing.
        sampler = TrajectorySampler(trajectory)
        names = sampler.joint_names
        max_effort = per_joint(self.config.max_effort_nm, names, "max_effort_nm")
        tolerance = per_joint(self.config.path_tolerance_rad, names, "path_tolerance_rad")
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
        self._trajectories[tag] = (trajectory, arrays)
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
        self.status = "running"
        self.message = ""
        self._forget_trajectories()

    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, dict[str, float]]:
        dt = check_dt(dt)
        if self._tolerance is not None:
            measured = np.ascontiguousarray(self._selector.positions(state), dtype=np.float64)
            address = measured.ctypes.data
        else:
            self._selector.check(state)
            address = None
        code = self._tick(self._handle, address, dt, self._block_address)
        if code < 0:
            raise ValueError(f"dt must be finite and >= 0 s, got {dt!r}")
        if code & 4:  # switched to the pending trajectory
            self._adopt_active()
        status = _STATUS[code & 3]
        if status != self.status or code & 4:
            self.status = status
            self.message = self._message()
        position, velocity, effort = self._block
        if code & 8:  # the hold latched at the abort: the very same command object every tick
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

    def replace_input(self, message: JointTrajectory) -> None:
        """Run `message` from now: its t = 0 is the next tick. Accepted in any status. A hard switch, never
        blended; a pending submit is dropped (a `replaced` event)."""
        self._load(message, replace=True)
        self.active_input += 1
        self.active_name = ""

    # --- the next trajectory, handed over ahead of time (CONTRACT amendment 8) -----------------------------

    def submit(
        self,
        trajectory: JointTrajectory,
        *,
        at_s: float | None = None,
        name: str = "",
        measured: JointState | None = None,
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
                measured_positions = _contiguous(JointSelector(self._names).positions(measured))
                mode = _MEASURED_POSITIONS
            except (KeyError, AttributeError, TypeError) as error:
                mode, text = _MEASURED_UNREADABLE, f"{what}: the measured state cannot be read ({error})"
            except Exception as error:  # raised only if the law gets as far as reading it, as Python's
                mode, deferred = _MEASURED_RAISES, error
        name_ref, text_ref, detail_ref, tag = (next(self._ids) for _ in range(4))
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
        accepted = self._library.rc_jtc_submit(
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
            ctypes.byref(result),
        )
        if result.reason == _DEFERRED_ERROR:
            self._refs.pop(name_ref, None)
            self._refs.pop(text_ref, None)
            raise deferred  # type: ignore[misc]
        if not accepted:
            reason = _REASONS[result.reason]
            detail = self._refusal_detail(reason, what, at_s, result, bad, text)
            self._refs[detail_ref] = detail
            self._forget_refs()
            return Submission(False, reason, detail, at_s, "")
        self._refs.pop(text_ref, None)
        self._trajectories[tag] = (trajectory, arrays)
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
        position, velocity, acceleration = np.empty(count), np.empty(count), np.empty(count)
        self._library.rc_jtc_predict(
            self._handle, at_s, position.ctypes.data, velocity.ctypes.data, acceleration.ctypes.data
        )
        return PredictedState(position, velocity, acceleration)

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
            "status": self.status,
            "clock_s": self.clock_s,
            "active_trajectory": self.active_input,
            "trajectory_end_s": self._library.rc_jtc_end_time(self._handle),
            "message": self.message,
            "implementation": self.implementation,
            "law_cpu_ns": int(self._library.rc_jtc_law_cpu_ns(self._handle)),
        }

    # --- internals -----------------------------------------------------------------------------------------

    def _submit_tolerances(self, joint_names: tuple[str, ...]) -> tuple[np.ndarray | None, ...]:
        """The submit checks' tolerances, one value per joint (None = that check is off)."""
        return tuple(per_joint(getattr(self.config, name), joint_names, name) for name in SUBMIT_TOLERANCES)

    def _adopt_active(self) -> None:
        """The law switched to the pending trajectory: show it."""
        self.trajectory = self._trajectories[self._library.rc_jtc_active_tag(self._handle)][0]
        self.active_input = self._library.rc_jtc_active_input(self._handle)
        self.active_name = self._refs[self._library.rc_jtc_active_name(self._handle)]
        self._hold = None
        self._forget_trajectories()

    def _message(self) -> str:
        """`message` as the Python law sets it, from the status the C++ law reports."""
        if self.status == "done":
            end = self._library.rc_jtc_end_time(self._handle)
            return f"trajectory ended at {end:.3f} s; holding its last sample"
        if self.status == "aborted":
            worst = self._library.rc_jtc_worst_joint(self._handle)
            error = self._library.rc_jtc_worst_error(self._handle)
            return _path_abort(self._names, worst, error, float(self._tolerance[worst]))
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
            detail = _path_abort(self._refs[event.ref], event.joint, event.value, event.limit)
        elif detail_kind == 4:
            detail = "the controller aborted before its switch time"
        elif detail_kind == 5:
            detail = "dropped by replace_input"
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

    def _forget_refs(self, *, force: bool = False) -> None:
        """Let go of the words the law no longer refers to (after a drain, or once there are many)."""
        if not force and len(self._refs) <= 4 * _LIVE_REFS:
            return
        refs = (ctypes.c_longlong * _LIVE_REFS)()
        count = self._library.rc_jtc_live_refs(self._handle, refs, _LIVE_REFS)
        live = {0, *refs[:count]}
        self._refs = {ref: value for ref, value in self._refs.items() if ref in live}


def _path_abort(names: tuple[str, ...], worst: int, error: float, tolerance: float) -> str:
    return (
        f"{names[worst]} was {math.degrees(error):.2f} deg off the path "
        f"(tolerance {math.degrees(tolerance):.2f} deg); holding where it was measured"
    )
