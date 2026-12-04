"""The ruler checked against itself: tests/parity_kit.py and the scenarios of
tests/test_cpp_parity_submit.py and tests/test_cpp_parity_branching.py. No C++ is involved, so all of this
passes before any twin exists.

A ruler is only worth trusting if it can fail and if it measures everything. So:

- it goes RED on a single ULP in one output, on one missing event, on one other word in an exception
  message, and on thirty other ways a twin can be nearly right (each a "mutant": the Python controller
  with one thing changed);
- it stays GREEN on the Python controller itself, a second fresh instance replaying every scenario, and
  recording a scenario twice gives the same transcript: the scenarios are deterministic;
- the proof files are written only when `PARITY_PROOF_DIR` is set, and a difference is reported by its
  line number;
- the scenarios, between them, run every line of the Python law (measured here against its source), and
  show every refusal, event and status the two controllers have.
"""

from __future__ import annotations

import contextlib
import linecache
import math
import re
import struct
import sys
import types
from collections import Counter

import numpy as np
import parity_kit as kit
import pytest
import test_cpp_parity_branching as branching_ruler
import test_cpp_parity_submit as submit_ruler
import test_cpp_parity_windows as windows_ruler
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers import _sampling, _switching, branching_jtc, joint_trajectory
from robot_controllers.controllers.branching_jtc import (
    Branch,
    BranchingJointTrajectoryController,
    SpliceError,
    Trigger,
)
from robot_controllers.controllers.joint_trajectory import (
    JointTrajectoryConfig,
    JointTrajectoryController,
    PredictedState,
)

PERIOD_S = kit.PERIOD_S
NAMES = ("shoulder", "elbow")


def one_ulp_up(value: float) -> float:
    return float(np.nextafter(value, np.inf))


# --- the spelling ---------------------------------------------------------------------------------------


def test_one_ulp_a_signed_zero_and_a_type_all_change_the_spelling():
    """Two values are spelled alike only when they are the same bytes and the same types."""
    value = 0.1 + 0.2
    array = np.array([value, 1.0])
    assert kit.render(value) != kit.render(one_ulp_up(value))
    assert kit.render(array) != kit.render(np.array([one_ulp_up(value), 1.0]))
    assert kit.render(np.array([0.0])) != kit.render(np.array([-0.0]))
    assert kit.render(5e-324) != kit.render(0.0)  # the smallest subnormal
    assert kit.render(array) != kit.render(array.astype(np.float32))  # another dtype
    assert kit.render(array) != kit.render(list(array.tolist()))  # a list is not an array
    assert kit.render(array) != kit.render(array.reshape(1, 2))  # another shape
    assert kit.render(array) != kit.render(None)
    assert kit.render(1.0) != kit.render(1)  # an int is not a float
    assert kit.render(1.0) != kit.render(np.float64(1.0))  # a numpy scalar is not a Python one
    assert kit.render(True) != kit.render(1) and kit.render(True) != kit.render(np.bool_(True))
    assert kit.render((1.0, 2.0)) != kit.render([1.0, 2.0])
    assert kit.render(math.inf) != kit.render(-math.inf)
    assert kit.render({"a": 1.0, "b": 2.0}) == kit.render({"b": 2.0, "a": 1.0})  # a mapping has no order
    assert kit.render(array) == kit.render(array.copy())


def test_any_nan_equals_any_nan_as_in_the_existing_parity_test():
    """tests/test_cpp_parity.py treats two NaNs as equal whatever their payload (`both_nan`); so does this."""
    other_payload = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000123))[0]
    negative = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0]
    assert math.isnan(other_payload) and math.isnan(negative)
    assert kit.render(np.array([math.nan])) == kit.render(np.array([other_payload]))
    assert kit.render(np.array([math.nan])) == kit.render(np.array([negative]))
    assert kit.render(np.array([math.nan])) != kit.render(np.array([math.inf]))
    assert kit.render(np.array([math.nan])) != kit.render(np.array([0.0]))


def test_a_class_with_the_right_name_from_another_module_is_spelled_differently():
    class PredictedState(tuple):  # a look-alike: same name, same fields
        _fields = ("position", "velocity", "acceleration")
        position = property(lambda self: self[0])
        velocity = property(lambda self: self[1])
        acceleration = property(lambda self: self[2])

    arrays = (np.zeros(2), np.zeros(2), np.zeros(2))
    real = kit.render(joint_trajectory.PredictedState(*arrays))
    assert real.startswith("PredictedState(position=array([0x0.0p+0, 0x0.0p+0])")
    assert kit.render(PredictedState(arrays)) != real
    assert kit.render_error(SpliceError("x")) != kit.render_error(ValueError("x"))
    assert kit.render_error(ValueError("x")) == "raise ValueError('x')"
    assert kit.render_error(KeyError("x")) != kit.render_error(KeyError("y"))
    assert kit.UNRENDERABLE in kit.render(object())


def test_the_first_difference_is_found_by_line_number():
    assert kit.first_difference(["a", "b", "c"], ["a", "b", "c"]) is None
    assert kit.first_difference(["a", "b", "c"], ["a", "x", "y"]) == 2
    assert kit.first_difference(["a", "b"], ["a", "b", "c"]) == 3  # a line too many
    assert kit.first_difference(["a", "b"], ["a"]) == 2  # a line missing
    message = kit.explain(
        "case", 7, 9, "tick(1) -> x | clock_s=0x1.0p+0", "tick(1) -> x | clock_s=0x1.1p+0", "cpp"
    )
    assert "line 7 of 9" in message and "a call to tick" in message and "after clock_s=" in message


# --- two small scenarios, written out call by call ------------------------------------------------------


def line_through(
    start: tuple[float, float], speed: tuple[float, float], duration_s: float = 0.4
) -> JointTrajectory:
    """Both joints at constant speed from `start`, sampled every 10 ms, with velocities and effort."""
    times = np.round(np.arange(0.0, duration_s + PERIOD_S / 2, PERIOD_S), 12)
    positions = np.array(start) + np.outer(times, speed)
    return JointTrajectory(
        t=times,
        joint_names=NAMES,
        positions=positions,
        velocities=np.tile(speed, (len(times), 1)),
        effort=np.full_like(positions, 0.25),
    )


def at_rest(position=(0.0, 0.2)) -> JointState:
    return JointState(name=NAMES, position=np.array(position, dtype=float))


def small_submit_script(reference: type = JointTrajectoryController) -> kit.Script:
    """A dozen kinds of call on the plain JTC: ticks, a bad dt, a refused and an accepted submit, the switch,
    a prediction during the blend, the hold at the end, and the events of all that."""
    recorder = kit.Recorder("small-submit", reference, submit_ruler.SURFACE)
    recorder.init(
        line_through((0.0, 0.2), (0.5, -0.1)), JointTrajectoryConfig(blend_s=0.05, max_effort_nm=2.0)
    )
    for _ in range(6):
        recorder.call("tick", at_rest(), PERIOD_S)
    recorder.call("tick", at_rest(), math.nan, may_raise=(ValueError,))
    recorder.call("submit", line_through((0.3, 0.1), (0.0, 0.0)), at_s=0.01, name="late")  # in the past
    recorder.call("submit", line_through((0.3, 0.1), (-0.2, 0.3), 0.1), at_s=0.085, name="next")
    recorder.call("predicted_state", 0.1)
    for _ in range(8):
        recorder.call("tick", at_rest(), PERIOD_S)
    recorder.drain()
    for _ in range(14):
        recorder.call("tick", at_rest(), PERIOD_S)
    recorder.call("cancel_pending")
    recorder.drain()
    return recorder.script()


def small_branching_script(reference: type = BranchingJointTrajectoryController) -> kit.Script:
    """A dozen kinds of call on the branching JTC: a load with a trigger and a declined and a taken branch,
    a refused and an accepted splice, predictions, the switch, the hold, and the events of all that."""
    recorder = kit.Recorder("small-branching", reference, branching_ruler.SURFACE)
    first = line_through((0.0, 0.2), (0.5, -0.1))
    position, velocity = kit.state_at(first, 0.1)
    detour = line_through(tuple(position), tuple(velocity), 0.3)
    position, velocity = kit.state_at(first, 0.2)
    regrasp = line_through(tuple(position), tuple(velocity), 0.3)
    recorder.init(None, JointTrajectoryConfig(max_effort_nm=2.0))
    recorder.call("tick", at_rest(), PERIOD_S)
    recorder.call(
        "load",
        first,
        name="reach",
        triggers=(Trigger(0.05, "clear_view", {"tag": "snapshot"}),),
        branches=(
            Branch("not_yet", 0.1, kit.never("not_yet"), detour),
            Branch(
                "regrasp", 0.2, kit.signal_below("regrasp", "gripper_width_m", 0.004, missing=1.0), regrasp
            ),
        ),
    )
    for _ in range(9):
        recorder.call("tick", at_rest(), PERIOD_S, {"gripper_width_m": 0.001})
    recorder.call("predicted_accel", 0.1)
    recorder.call(
        "splice", line_through((2.0, 2.0), (0.0, 0.0)), at_s=0.15, name="far", may_raise=(SpliceError,)
    )
    recorder.call("tick", at_rest(), 0.13, {"gripper_width_m": 0.001})  # late: crosses 0.1 and 0.2 at once
    recorder.drain()
    predicted = recorder.call("predicted_state", 0.1).value
    stop = line_through(tuple(predicted.position), tuple(predicted.velocity), 0.05)
    recorder.call("splice", stop, at_s=0.1, name="stop")
    for _ in range(14):
        recorder.call("tick", at_rest(), PERIOD_S)
    recorder.drain()
    return recorder.script()


# --- mutants: the Python controller with one thing changed ----------------------------------------------


class Counting:
    """Mixin for mutants: counts the calls a mutant wants to change the n-th of."""

    def nth(self, what: str) -> int:
        counts = self.__dict__.setdefault("_mutant_counts", Counter())
        counts[what] += 1
        return counts[what]


class OneUlpOff(Counting, JointTrajectoryController):
    """The fifth tick's first position is one ULP too high."""

    def tick(self, state, dt):
        command, defines = super().tick(state, dt)
        if self.nth("tick") == 5:
            position = np.array(command.position)
            position[0] = one_ulp_up(position[0])
            command = command.replace(position=position)
        return command, defines


class LosesAnEvent(Counting, JointTrajectoryController):
    """The first drain that has events to give leaves the first one out."""

    def drain_events(self):
        events = super().drain_events()
        return events[1:] if events and self.nth("drain with events") == 1 else events


class OtherWords(JointTrajectoryController):
    """The exception for a bad dt says the same thing in other words."""

    def tick(self, state, dt):
        try:
            return super().tick(state, dt)
        except ValueError as error:
            raise ValueError(str(error).replace("finite", "a finite number")) from None


class OtherExceptionType(JointTrajectoryController):
    def tick(self, state, dt):
        try:
            return super().tick(state, dt)
        except ValueError as error:
            raise RuntimeError(str(error)) from None


class NegativeZeroAtRest(JointTrajectoryController):
    """The hold's zero velocity comes back as -0.0."""

    def tick(self, state, dt):
        command, defines = super().tick(state, dt)
        if self.status == "done":
            command = command.replace(velocity=-np.zeros(len(command.name)))
        return command, defines


class Float32Command(JointTrajectoryController):
    def tick(self, state, dt):
        command, defines = super().tick(state, dt)
        return (command.position.astype(np.float32), defines)  # not even a ServoCommand any more


class SelfReportLags(Counting, JointTrajectoryController):
    """`diagnostics()` still says running on the first call after the trajectory went done."""

    def diagnostics(self):
        report = super().diagnostics()
        if report["status"] == "done" and self.nth("done report") == 1:
            report["status"] = "running"
        return report


class NumpyClock(JointTrajectoryController):
    @property
    def clock_s(self):
        return np.float64(super().clock_s)


class PendingAsAList(JointTrajectoryController):
    @property
    def pending(self):
        pending = super().pending
        return None if pending is None else list(pending)


class TimeRemainingOneUlpOff(JointTrajectoryController):
    @property
    def time_remaining_s(self):
        remaining = super().time_remaining_s
        return one_ulp_up(remaining) if 0.0 < remaining < 0.36 else remaining


class RoundsTheDetail(JointTrajectoryController):
    """An accepted submit's detail gives the time to three decimals, not four."""

    def submit(self, trajectory, **options):
        answer = super().submit(trajectory, **options)
        if not answer.accepted:
            return answer
        return type(answer)(True, "", answer.detail.replace("0.0850", "0.085"), answer.at_s, answer.replaced)


class AcceptsThePast(JointTrajectoryController):
    def _check_submit(self, trajectory, at_s, name, measured):
        return super()._check_submit(
            trajectory, None if at_s is not None and at_s < self.clock_s else at_s, name, measured
        )


class AccelerationOneUlpOff(JointTrajectoryController):
    def predicted_state(self, at_s):
        position, velocity, acceleration = super().predicted_state(at_s)
        acceleration = np.array(acceleration)
        acceleration[1] = one_ulp_up(acceleration[1])
        return PredictedState(position, velocity, acceleration)


class PredictionAsAPlainTuple(JointTrajectoryController):
    def predicted_state(self, at_s):
        return tuple(super().predicted_state(at_s))


class WritesOverItsLastCommand(JointTrajectoryController):
    """Hands out commands that share one output buffer: the next tick writes over the one before."""

    def tick(self, state, dt):
        earlier = self.__dict__.get("_handed_out")
        command, defines = super().tick(state, dt)
        if earlier is not None and earlier is not command and earlier.position.flags.owndata:
            earlier.position.setflags(write=True)
            earlier.position[:] = command.position
            earlier.position.setflags(write=False)
        self.__dict__["_handed_out"] = command
        return command, defines


class OneMoreDiagnostic(JointTrajectoryController):
    def diagnostics(self):
        return {**super().diagnostics(), "ticks": 0}


class ForgetsTheBlend(JointTrajectoryController):
    def _fade_from(self, switch_s):
        return None


class SwitchesATickLate(JointTrajectoryController):
    """Samples the new trajectory from 0 on the tick that notices, instead of carrying the overshoot."""

    def _switch_if_due(self, time):
        switched = self._pending is not None
        late = super()._switch_if_due(time)
        if switched and self._pending is None:
            self._clock.time = 0.0
            return 0.0
        return late


class KeepsTheWrongTrajectory(JointTrajectoryController):
    """Runs an equal copy of what it was given: `trajectory` is then not the object the caller handed over."""

    def __init__(self, trajectory, config=None):
        super().__init__(trajectory.replace(), config)


SUBMIT_MUTANTS = [
    OneUlpOff,
    LosesAnEvent,
    OtherWords,
    OtherExceptionType,
    NegativeZeroAtRest,
    Float32Command,
    SelfReportLags,
    NumpyClock,
    PendingAsAList,
    TimeRemainingOneUlpOff,
    RoundsTheDetail,
    AcceptsThePast,
    AccelerationOneUlpOff,
    PredictionAsAPlainTuple,
    WritesOverItsLastCommand,
    OneMoreDiagnostic,
    ForgetsTheBlend,
    SwitchesATickLate,
    KeepsTheWrongTrajectory,
]


class AccelOneUlpOff(BranchingJointTrajectoryController):
    def predicted_accel(self, at_s):
        acceleration = np.array(super().predicted_accel(at_s))
        acceleration[0] = one_ulp_up(acceleration[0])
        return acceleration


class LosesATrigger(BranchingJointTrajectoryController):
    def drain_events(self):
        return [event for event in super().drain_events() if event.kind != "trigger"]


class SwapsTwoEvents(BranchingJointTrajectoryController):
    def drain_events(self):
        events = super().drain_events()
        return [*events[:-2], events[-1], events[-2]] if len(events) >= 2 else events


class LookAlikeSpliceError(BranchingJointTrajectoryController):
    """Raises a SpliceError of its own: the right name and message, but not the class callers catch."""

    def splice(self, trajectory, **options):
        try:
            return super().splice(trajectory, **options)
        except SpliceError as error:
            look_alike = type("SpliceError", (ValueError,), {"__module__": "somewhere.else"})
            raise look_alike(str(error)) from None


class SpliceSaysLess(BranchingJointTrajectoryController):
    def splice(self, trajectory, **options):
        try:
            return super().splice(trajectory, **options)
        except SpliceError as error:
            raise SpliceError(str(error).split(" (tolerance")[0]) from None


class AsksEveryGuardTwice(BranchingJointTrajectoryController):
    def _decide_branches(self, at_s, late_s, state, signals):
        for branch in self._segment.branches:
            if branch.at_s == at_s:
                branch.guard(state, signals)
        return super()._decide_branches(at_s, late_s, state, signals)


class ShowsTheGuardACopy(BranchingJointTrajectoryController):
    def _decide_branches(self, at_s, late_s, state, signals):
        return super()._decide_branches(at_s, late_s, state.replace(), signals)


class LateOneUlpOff(BranchingJointTrajectoryController):
    """A trigger's payload reports its lateness one ULP off."""

    def _emit(self, kind, name, clock_s, payload):
        if kind == "trigger":
            payload = {**payload, "late_s": one_ulp_up(payload["late_s"])}
        super()._emit(kind, name, clock_s, payload)


class TimeStopsWhileIdle(BranchingJointTrajectoryController):
    def tick(self, state, dt, signals=None):
        idle = self._segment is None
        result = super().tick(state, dt, signals)
        if idle:
            self.time_s -= dt
        return result


class TakesTheBranchATickLate(BranchingJointTrajectoryController):
    """Starts a taken branch at its t = 0 on the tick that noticed, instead of carrying the overshoot."""

    def _decide_branches(self, at_s, late_s, state, signals):
        return super()._decide_branches(at_s, 0.0, state, signals)


class DeclinesInSilence(BranchingJointTrajectoryController):
    def _emit(self, kind, name, clock_s, payload):
        if kind != "branch_declined":
            super()._emit(kind, name, clock_s, payload)


BRANCHING_MUTANTS = [
    AccelOneUlpOff,
    LosesATrigger,
    SwapsTwoEvents,
    LookAlikeSpliceError,
    SpliceSaysLess,
    AsksEveryGuardTwice,
    ShowsTheGuardACopy,
    LateOneUlpOff,
    TimeStopsWhileIdle,
    TakesTheBranchATickLate,
    DeclinesInSilence,
]


class CppLikeSelfReport(JointTrajectoryController):
    """A faithful twin: the same law, plus the two diagnostics keys CONTRACT amendment 2 lets a C++ twin
    add."""

    def diagnostics(self):
        return {**super().diagnostics(), "implementation": "cpp", "law_cpu_ns": id(self) % 9973}


def is_red(script: kit.Script, candidate: type) -> str | None:
    """The ruler's failure message for `candidate`, or None when it passes."""
    try:
        kit.assert_parity(script, candidate, proof=False)
    except AssertionError as failure:
        return str(failure)
    return None


def test_the_ruler_goes_red_on_one_ulp_one_missing_event_and_one_other_message():
    """The three ways a twin is most likely to be nearly right, on both controllers, and green on the
    reference itself: the comparison can fail, and fails for the call that differs."""
    submit, branching = small_submit_script(), small_branching_script()
    assert is_red(submit, JointTrajectoryController) is None
    assert is_red(branching, BranchingJointTrajectoryController) is None

    one_ulp = is_red(submit, OneUlpOff)
    assert one_ulp is not None and "line 6 of" in one_ulp and "a call to tick" in one_ulp  # init, then tick 5
    assert "after position=" in one_ulp
    missing_event = is_red(submit, LosesAnEvent)
    assert missing_event is not None and "a call to drain_events" in missing_event
    other_message = is_red(submit, OtherWords)
    assert other_message is not None and "line 8 of" in other_message and "a finite number" in other_message

    assert "a call to predicted_accel" in is_red(branching, AccelOneUlpOff)
    assert "a call to drain_events" in is_red(branching, LosesATrigger)
    assert "a call to splice" in is_red(branching, SpliceSaysLess)


@pytest.mark.parametrize("mutant", SUBMIT_MUTANTS, ids=lambda mutant: mutant.__name__)
def test_every_nearly_right_plain_jtc_is_caught(mutant):
    assert is_red(small_submit_script(), mutant) is not None


@pytest.mark.parametrize("mutant", BRANCHING_MUTANTS, ids=lambda mutant: mutant.__name__)
def test_every_nearly_right_branching_jtc_is_caught(mutant):
    assert is_red(small_branching_script(), mutant) is not None


def test_a_twin_may_add_the_two_cpp_diagnostics_and_nothing_else():
    assert is_red(small_submit_script(), CppLikeSelfReport) is None
    assert is_red(small_submit_script(), OneMoreDiagnostic) is not None


def test_the_recorder_refuses_to_record_a_mistake_as_the_reference():
    """An exception the scenario did not expect of the reference stops the recording: a typo in a scenario
    is never written down as the behaviour to match."""
    recorder = kit.Recorder("mistake", JointTrajectoryController, submit_ruler.SURFACE)
    recorder.init(line_through((0.0, 0.2), (0.5, -0.1)))
    with pytest.raises(AssertionError, match="did not expect"):
        recorder.call("tick", at_rest(), math.nan)
    with pytest.raises(AssertionError, match="did not expect"):
        recorder.call("no_such_method")
    recorder.call_last("tick", JointState(name=("elbow",), position=[0.0]), PERIOD_S, may_raise=(KeyError,))
    with pytest.raises(AssertionError, match="after call_last"):
        recorder.call("tick", at_rest(), PERIOD_S)


def test_a_twin_missing_the_api_fails_on_the_first_call_that_needs_it():
    """What the two parity files do today: the class has no v2 surface, and the failure says which name."""

    class OnlyTheOldSurface:
        def __init__(self, trajectory, config=None):
            self._law = JointTrajectoryController(trajectory, config)
            self.status, self.message, self.active_input = "running", "", 0
            self.trajectory = trajectory

        def tick(self, state, dt):
            return self._law.tick(state, dt)

        clock_s = property(lambda self: self._law.clock_s)

        def diagnostics(self):
            return self._law.diagnostics()

    failure = is_red(small_submit_script(), OnlyTheOldSurface)
    assert failure is not None and "line 1 of" in failure
    assert "has no attribute 'time_remaining_s'" in failure
    differences = kit.surface_differences(JointTrajectoryController, OnlyTheOldSurface)
    assert "submit: missing" in differences and "drain_events: missing" in differences
    assert kit.surface_differences(JointTrajectoryController, CppLikeSelfReport) == []


# --- the proof files ------------------------------------------------------------------------------------


def test_proof_files_are_written_only_when_asked_and_compared_byte_for_byte(tmp_path, monkeypatch):
    script = small_submit_script()
    monkeypatch.delenv(kit.PROOF_ENV, raising=False)
    kit.assert_parity(script, JointTrajectoryController)
    assert list(tmp_path.iterdir()) == []  # without the variable nothing is written anywhere

    monkeypatch.setenv(kit.PROOF_ENV, str(tmp_path / "proof"))
    kit.assert_parity(script, JointTrajectoryController)
    python_file, cpp_file = (
        tmp_path / "proof" / "small-submit.python.txt",
        tmp_path / "proof" / "small-submit.cpp.txt",
    )
    assert sorted(path.name for path in (tmp_path / "proof").iterdir()) == [cpp_file.name, python_file.name]
    assert python_file.read_bytes() == cpp_file.read_bytes()
    lines = python_file.read_text().splitlines()
    assert len(lines) == len(script.steps)  # one line per call
    assert lines[1].startswith(
        "tick(JointState(name=('shoulder', 'elbow'), position=array([0x0.0p+0, 0x1.999999999999ap-3])"
    )
    assert " -> (ServoCommand(name=('shoulder', 'elbow'), position=array([" in lines[1]
    floats = re.findall(r"-?0x[0-9a-f]\.[0-9a-f]+p[+-]\d+|\bnan\b|-?\binf\b", python_file.read_text())
    assert len(floats) > 500 and not re.search(
        r"\d\.\d+e[+-]\d|[\[ (]\d+\.\d+[,)\]]", python_file.read_text()
    )

    with pytest.raises(AssertionError) as failure:
        kit.assert_parity(script, OneUlpOff)
    message = str(failure.value)
    assert "small-submit.python.txt and small-submit.cpp.txt are not byte-identical" in message
    assert "line 6 of" in message  # the first line that differs, by its number
    # Both files are whole, so the difference can be read in them: same number of lines, line 6 differs.
    theirs, ours = cpp_file.read_text().splitlines(), python_file.read_text().splitlines()
    assert len(theirs) == len(ours) and theirs[:5] == ours[:5] and theirs[5] != ours[5]


# --- the scenarios: green on a fresh Python instance, deterministic, and complete ------------------------

RULERS = {
    "submit": (submit_ruler, JointTrajectoryController),
    "branching": (branching_ruler, BranchingJointTrajectoryController),
}
LAW = (joint_trajectory, _switching, _sampling, branching_jtc)


def law_functions() -> dict[types.CodeType, str]:
    """Every function, method and property of the law's four modules (inner functions too), by its code."""
    found: dict[types.CodeType, str] = {}

    def add(code: types.CodeType, module: types.ModuleType) -> None:
        if code.co_filename != module.__file__:
            return  # a method dataclasses generated
        found[code] = module.__name__.rsplit(".", 1)[-1]
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                add(constant, module)

    for module in LAW:
        for value in vars(module).values():
            if getattr(value, "__module__", None) != module.__name__:
                continue
            members = vars(value).values() if isinstance(value, type) else [value]
            for member in members:
                member = getattr(member, "__func__", member)  # a staticmethod
                for function in (member.fget, member.fset) if isinstance(member, property) else (member,):
                    if isinstance(function, types.FunctionType):
                        add(function.__code__, module)
    return found


@contextlib.contextmanager
def lines_run(functions):
    """Collects (code, line) for every line of `functions` that runs inside the block."""
    ran: set[tuple[types.CodeType, int]] = set()
    monitoring = getattr(sys, "monitoring", None)
    tool = None
    if monitoring is not None:
        tool = next((number for number in (4, 3, 2) if monitoring.get_tool(number) is None), None)
    if tool is None:  # Python 3.11, or every tool slot taken: the slower tracer

        def local(frame, event, argument):
            if event == "line":
                ran.add((frame.f_code, frame.f_lineno))
            return local

        def trace(frame, event, argument):
            return local if frame.f_code in functions else None

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            yield ran
        finally:
            sys.settrace(before)
        return

    def on_line(code, line):
        ran.add((code, line))
        return monitoring.DISABLE  # each line reports once, so the scenarios run at full speed

    monitoring.use_tool_id(tool, "parity-kit")
    monitoring.register_callback(tool, monitoring.events.LINE, on_line)
    for code in functions:
        monitoring.set_local_events(tool, code, monitoring.events.LINE)
    monitoring.restart_events()
    try:
        yield ran
    finally:
        for code in functions:
            monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.free_tool_id(tool)


class Witnessed:
    """What only the inside of the Python law can tell about the scenarios, noted while they are recorded."""

    def __init__(self) -> None:
        self.crossings = {name: Counter() for name in RULERS}  # how each clock met a switch or event time
        self.deepest_fade = 0  # blends still running under the blend of a switch, counting itself
        self.let_go = Counter()  # what a blended switch past MAX_FADES dropped

    def overshoot_s(self, ruler: str):
        """`_switching.overshoot_s`, unchanged, noting how the clock stood to the time it was asked about."""

        def overshoot_s(clock_s: float, at_s: float) -> float | None:
            late_s = _switching.overshoot_s(clock_s, at_s)
            if late_s is None:
                how = "still ahead"
            elif clock_s == at_s:
                how = "exactly on the tick"
            else:
                how = "a round-off short of the tick" if clock_s < at_s else "past the tick"
            self.crossings[ruler][how] += 1
            return late_s

        return overshoot_s

    def switch_if_due(self):
        """`JointTrajectoryController._switch_if_due`, unchanged, noting the chain of fades it leaves."""
        switch_if_due = JointTrajectoryController._switch_if_due

        def _switch_if_due(controller, time):
            late_s = switch_if_due(controller, time)
            depth, fade = 0, controller._fade
            while fade is not None:
                depth, fade = depth + 1, fade.under
            self.deepest_fade = max(self.deepest_fade, depth)
            return late_s

        return _switch_if_due

    def fade_from(self):
        """`_switching.fade_from`, unchanged, noting which side of the interrupted fade a capped one drops."""

        def fade_from(sampler, fade, switch_s, duration_s):
            made = _switching.fade_from(sampler, fade, switch_s, duration_s)
            if made.shift is not None:  # MAX_FADES were still running: one was let go, the rest shifted
                dropped = (
                    "everything under the newest trajectory"
                    if made.sampler is sampler
                    else "the newest trajectory"
                )
                self.let_go[dropped] += 1
            return made

        return fade_from


@pytest.fixture(scope="module")
def recorded():
    """Every scenario of both rulers, recorded once on the Python controllers, with the law's lines that ran
    and what was witnessed inside it."""
    functions = law_functions()
    scripts, ran, witnessed = {}, {}, Witnessed()
    for name, (ruler, _) in RULERS.items():
        with pytest.MonkeyPatch.context() as patch, lines_run(functions) as lines:
            for module in (joint_trajectory, branching_jtc):
                patch.setattr(module, "overshoot_s", witnessed.overshoot_s(name))
            patch.setattr(JointTrajectoryController, "_switch_if_due", witnessed.switch_if_due())
            patch.setattr(joint_trajectory, "fade_from", witnessed.fade_from())
            scripts[name] = [ruler.record(case) for case in ruler.CASES]
            if name == "submit":
                # WHY (2026-12-04): the windows, dwell exits and prediction() main added to the JTC law after
                # this ruler was written are run by tests/test_cpp_parity_windows.py, which drives the same Walk.
                for case in windows_ruler.CASES:
                    windows_ruler.record(case)
                for seed in range(windows_ruler.CONSTRUCTIONS):
                    windows_ruler.record_constructions(windows_ruler.Case("windows-construct", seed))
        ran[name] = set(lines)
    return scripts, ran, functions, witnessed


def test_each_ruler_has_at_least_200_scenarios():
    for ruler, _ in RULERS.values():
        assert len(ruler.CASES) >= 200
        assert len({str(case) for case in ruler.CASES}) == len(ruler.CASES)  # one proof file name each


@pytest.mark.parametrize("ruler", sorted(RULERS))
def test_every_scenario_is_green_on_a_second_python_instance(recorded, ruler):
    """Python against Python: a fresh instance given the recorded calls answers every one identically, so a
    red line against the C++ is the C++ and not a scenario that depends on something it does not record."""
    scripts, *_ = recorded
    for script in scripts[ruler]:
        kit.assert_parity(script, RULERS[ruler][1], label="python again", proof=False)


@pytest.mark.parametrize("ruler", sorted(RULERS))
def test_recording_a_scenario_again_gives_the_same_transcript(recorded, ruler):
    """Deterministic: the same case is the same calls and the same lines (every 4th case, recorded again)."""
    scripts, *_ = recorded
    module = RULERS[ruler][0]
    for case, script in list(zip(module.CASES, scripts[ruler], strict=True))[::4]:
        again = module.record(case)
        assert again.calls == script.calls and again.lines == script.lines, str(case)


# The lines of the law's four modules that no scenario has to run, by function. Everything else must run.
NOT_THE_CONTROLLERS = ("TapeFeeder", "param", "JointSelector.velocities")
"""The tape feeder (another controller), a config field's metadata (runs at import) and the impedance
controllers' velocity selector."""
VALIDATES_AN_INPUT = ("JointTrajectoryConfig.__post_init__", "normalize_per_joint", "_check_at_s")
"""Their `raise` lines refuse a config, a Trigger or a Branch as the CALLER builds it in Python, before either
implementation is handed anything; a twin takes the same built objects."""
NEVER_CALLED_BY = {
    # What the other controller is made of. The branching JTC has no blend and keeps its own clock.
    "submit": ("branching_jtc.",),
    "branching": (
        "joint_trajectory.JointTrajectoryController",
        "joint_trajectory._predicted",
        "joint_trajectory._TrajectoryStreamer.__init__",
        "_sampling.TrajectoryClock",
        "_switching.smoothstep",
        "_switching.Fade",
        "_switching.fade_from",
        "_switching.commanded_at",
        "_switching.acceleration_commanded_at",
        # The plain JTC's per-submit windows and dwell exits, and its prediction() (2026-12-04).
        "joint_trajectory._resolve_windows",
        "joint_trajectory._resolve_exits",
        "joint_trajectory.Prediction",
        "joint_trajectory._path_of",
    ),
}
NEVER_REACHED_BY = {
    # Lines of functions both controllers share that only the plain JTC reaches: its blend, and a
    # continuity check switched off (the branching JTC's two tolerances are always numbers).
    # submit() resolves dwell exits only when it was given some, so the resolver's `None` answer never runs.
    "submit": (("_resolve_exits", "return ()"),),
    "branching": (
        # Its tolerance windows: only the plain JTC sets any (2026-12-04).
        ("_TrajectoryStreamer._command_at", "for index, candidate in enumerate(self._windows)"),
        ("_TrajectoryStreamer._command_at", "if candidate.start_s <= time < candidate.end_s"),
        ("_TrajectoryStreamer._command_at", "tolerance, window = candidate.tolerance, index"),
        ("_TrajectoryStreamer._command_at", "break"),
        ("_TrajectoryStreamer._command_at", "fade = self._fade = None"),
        ("_TrajectoryStreamer._command_at", "position, velocity, effort = fade.mix("),
        ("start_mismatch", "continue"),
    ),
}


def lines_never_run(ruler: str, ran, functions) -> list[str]:
    """The lines of the law that `ruler`'s scenarios had to run and did not."""
    missing = []
    for code, module in functions.items():
        name = code.co_qualname
        if name.startswith(NOT_THE_CONTROLLERS) or f"{module}.{name}".startswith(NEVER_CALLED_BY[ruler]):
            continue
        for line in sorted({line for _, _, line in code.co_lines() if line is not None}):
            if line == code.co_firstlineno or (code, line) in ran:
                continue
            source = linecache.getline(code.co_filename, line).strip()
            if name.startswith(VALIDATES_AN_INPUT) and source.startswith("raise ValueError("):
                continue
            if any(name == where and source.startswith(what) for where, what in NEVER_REACHED_BY[ruler]):
                continue
            missing.append(f"{module}.py:{line} [{name}] {source}")
    return missing


def test_the_submit_scenarios_run_every_line_of_the_python_jtc(recorded):
    """joint_trajectory.py (the streamer and the JTC), _switching.py and _sampling.py, measured: a line of
    the law no scenario runs is a line a twin could get wrong unseen."""
    _, ran, functions, _ = recorded
    assert lines_never_run("submit", ran["submit"], functions) == []


def test_the_branching_scenarios_run_every_line_of_the_python_branching_jtc(recorded):
    """branching_jtc.py, the streamer it inherits (load, sample, hold, abort), and the switch and sampling
    helpers it calls."""
    _, ran, functions, _ = recorded
    assert lines_never_run("branching", ran["branching"], functions) == []


def test_the_line_check_itself_can_fail(recorded):
    """With one family left out the same check names the lines only that family reaches."""
    _, _, functions, _ = recorded
    with lines_run(functions) as lines:
        for case in submit_ruler.CASES:
            if case.family in ("plain", "timed", "boundary", "checked", "refused", "measured", "inclusive"):
                submit_ruler.record(case)
    missing = lines_never_run("submit", set(lines), functions)
    assert any("[Fade.mix]" in line for line in missing) and any("[smoothstep]" in line for line in missing)


def joints(count: int) -> str:
    """A trajectory of exactly `count` joints, as a line spells it."""
    return rf"JointTrajectory\(joint_names=\((?:'joint_\d+',? ?){{{count}}}\)"


BAD_TRAJECTORY = r"reason='bad_trajectory', detail=\"trajectory .* "
ACTIVATED = r"TrajectoryEvent\(kind='activated'.*detail='"
SPLICE_ERROR = r" -> raise robot_controllers\.controllers\.branching_jtc\.SpliceError\([\"'].*"

# What a transcript line looks like when a scenario shows each outcome: a name for it, and a pattern.
WITNESSES = {
    "submit": {
        "an accepted submit": r"^submit\(.* -> Submission\(accepted=True",
        "a submit replacing a pending one": r"^submit\(.* -> Submission\(accepted=True.*replaced='[^']",
        **{
            f"a submit refused {reason}": rf"^submit\(.* -> Submission\(accepted=False, reason='{reason}'"
            for reason in (
                "in_the_past",
                "discontinuous_position",
                "discontinuous_velocity",
                "start_far_from_measured",
                "aborted",
                "bad_trajectory",
            )
        },
        "bad_trajectory: not a trajectory": BAD_TRAJECTORY + "cannot be run: expected",
        "bad_trajectory: empty": BAD_TRAJECTORY + "cannot be run: an empty",
        "bad_trajectory: other joints": BAD_TRAJECTORY + "has joints",
        "bad_trajectory: tolerances for other joints": BAD_TRAJECTORY + "cannot be checked",
        "a measured state that cannot be read": r"reason='start_far_from_measured', detail=.*cannot be read",
        **{
            f"an event {kind}": rf"^drain_events\(\) -> \[.*TrajectoryEvent\(kind='{kind}'"
            for kind in ("activated", "replaced", "refused", "done", "aborted")
        },
        "a pending one dropped by an abort": r"kind='refused', name='[^']*', clock_s=\S+ reason='aborted'",
        "a pending one dropped by replace_input": r"detail='dropped by replace_input'",
        "a switch exactly on its tick": ACTIVATED + r"0\.0000 s in on the tick",
        "a switch that carries an overshoot": ACTIVATED + r"0\.0[1-9]\d\d s in on the tick",
        "cancel_pending with one pending": r"^cancel_pending\(\) -> True",
        "cancel_pending with none": r"^cancel_pending\(\) -> False",
        "a bad dt": r"^tick\(.* -> raise ValueError\('dt must be finite",
        "a state missing a joint": r"^tick\(.* -> raise KeyError\(",
        "replace_input refused": r"^replace_input\(.* -> raise (TypeError|ValueError)\(",
        "one pending while running": r"\| status='running',.* pending=\('",
        "one pending past the end, done": r"\| status='done',.* pending=\('",
        "aborted on a NaN measurement": r"\| status='aborted', message='\S+ was nan deg off the path",
        "aborted on a far measurement": r"\| status='aborted', message='\S+ was \d+\.\d\d deg off the path",
        "a NaN commanded": r"^tick\(.* -> \(ServoCommand\(name=\([^)]*\), position=array\(\[[^\]]*\bnan\b",
        **{f"{count} joint(s)": r"^__init__\(T0=" + joints(count) for count in (1, 2, 6, 7, 64)},
        "no velocities": r"JointTrajectory\([^=]*=[^=]*=[^=]*=[^=]*velocities=None",
        "no effort": r"effort=None\)",
        "accelerations": r"accelerations=array\(",
        "a single sample": r"JointTrajectory\(joint_names=\([^)]*\), t=array\(\[[^,\]]*\]\)",
        "a state with another joint": r"^tick\(JointState\(name=\([^)]*'gripper'",
        "a prediction": r"^predicted_state\(.* -> PredictedState\(",
    },
    "branching": {
        **{
            f"an event {kind}": rf"^drain_events\(\) -> \[.*ControllerEvent\(kind='{kind}'"
            for kind in ("trigger", "branch_taken", "branch_declined", "splice", "load", "done")
        },
        "a guard that says yes": r"guards=\[.*\) -> True",
        "a guard that says no": r"guards=\[.*\) -> False",
        "a guard reading the measured state": r"guards=\[.*measured\[joint_\d+\]",
        "a guard asked without its signal": (
            r"gripper_width_m<[^:]*:\w+\(state=the state given, "
            r"signals=\{(?![^}]*gripper_width_m)[^}]*\}\) -> False"
        ),
        "a guard shown a NaN signal": r"signals=\{'gripper_width_m': nan[^}]*\}\) -> False",
        "a tick without signals": r"^tick\(JointState\([^|]*\)\), \S+\) -> ",
        "a tick with signals by keyword": r"^tick\(.*, signals=(\{|None)",
        "two guards asked at one instant": r"guards=\[[^\]]*\) -> (True|False), ",
        "a branch declined because another was taken": r"'reason': '\w+ taken'",
        "a splice replacing a pending one": r"ControllerEvent\(kind='splice'.*'replaced': \('",
        "a pending splice dropped by a taken branch": r"'dropped_splice': '",
        "a switch that drops later triggers": r"'dropped_triggers': \('",
        "a switch that drops later branches": r"'dropped_branches': \('",
        "an event exactly on its tick": r"'late_s': 0x0\.0p\+0",
        "an event crossed late": r"'late_s': 0x1\.",
        "a trigger payload": r"ControllerEvent\(kind='trigger'.*'tag': 'snapshot'",
        "idle": r"\| status='idle', message='no trajectory loaded'",
        "an idle hold of whatever is measured": r"^tick\(.* -> \(ServoCommand\(name=\([^)]*'gripper'",
        "aborted": r"\| status='aborted'",
        "done": r"\| status='done'",
        **{
            f"a refusal: {words}": SPLICE_ERROR + words
            for words in (
                "is in the past: the active clock",
                "off the predicted position",
                "off the predicted velocity",
                "has joints",
                "the controller aborted",
                "cannot splice: no trajectory loaded",
                "cannot arm a branch: no trajectory loaded",
                "cannot predict: no trajectory loaded",
                "is in the past: the clock is at",
                r"branch '\w+' starts",
            )
        },
        "not a trajectory": r"^(load|splice|replace_input)\(.* -> raise TypeError\(",
        "an empty trajectory": r"^(load|splice)\(.* -> raise ValueError\('an empty",
        "a splice time that is no number": r"^splice\(.* -> raise ValueError\(\"could not convert",
        "an accepted splice": r"^splice\(.* -> None",
        "an armed branch": r"^arm_branch\(Branch\(.* -> None",
        "an armed message branch": r"^arm_branch\(TrajectoryBranch\(.* -> None",
        "a disarmed branch": r"^disarm\(.* -> True",
        "nothing to disarm": r"^disarm\(.* -> False",
        "a message loaded": r"^(load|replace_input)\(ConditionalJointTrajectory\(.* -> None",
        "a predicted acceleration": r"^predicted_accel\(.* -> array\(",
        "a predicted state": r"^predicted_state\(.* -> JointState\(",
        "a state missing a joint": r"^tick\(.* -> raise KeyError\(",
        **{f"{count} joint(s)": joints(count) for count in (1, 2, 6, 7, 64)},
    },
}


@pytest.mark.parametrize("ruler", sorted(RULERS))
def test_the_scenarios_show_every_refusal_event_and_status(recorded, ruler):
    """Line coverage says the law's code ran; this says the transcripts hold each outcome a twin must
    reproduce, in at least three scenarios each (so no outcome hangs on one seed)."""
    scripts, *_ = recorded
    seen = Counter()
    for script in scripts[ruler]:
        text = "\n".join(script.lines)
        for witness, pattern in WITNESSES[ruler].items():
            if re.search(pattern, text, flags=re.MULTILINE):
                seen[witness] += 1
    rare = {witness: seen[witness] for witness in WITNESSES[ruler] if seen[witness] < 3}
    assert rare == {}


def start_mismatch_with_tolerances_nudged(toward: float):
    """The law's start check with every tolerance moved one float `toward` -inf (which is `<` where the law
    has `<=`) or +inf (a check one float too forgiving)."""

    def start_mismatch(*start_and_expected, tol_rad, tol_rad_s):
        def nudged(tolerance):
            return None if tolerance is None else np.nextafter(np.asarray(tolerance, dtype=float), toward)

        return _switching.start_mismatch(
            *start_and_expected, tol_rad=nudged(tol_rad), tol_rad_s=nudged(tol_rad_s)
        )

    return start_mismatch


@pytest.mark.parametrize("ruler", sorted(RULERS))
def test_the_tolerances_are_pinned_from_both_sides_to_one_float(recorded, ruler, monkeypatch):
    """The `inclusive` scenarios sit on the boundary bit for bit: a twin whose checks are `<` refuses every
    start that is exactly on its tolerance, one whose checks are a float too forgiving accepts every start
    that is a float past it, and both are caught."""
    scripts, *_ = recorded
    module, reference = RULERS[ruler]
    inclusive = [
        script
        for case, script in zip(module.CASES, scripts[ruler], strict=True)
        if case.family == "inclusive"
    ]
    on_it = [script for script in inclusive if any("'on the tolerance'" in call for call in script.calls)]
    past_it = [script for script in inclusive if any("'one float past it'" in call for call in script.calls)]
    assert len(on_it) >= 8 and len(past_it) >= 8 and len(on_it) + len(past_it) == len(inclusive)
    for toward, caught in ((-math.inf, on_it), (math.inf, past_it)):
        for module_using_it in (joint_trajectory, branching_jtc):
            monkeypatch.setattr(
                module_using_it, "start_mismatch", start_mismatch_with_tolerances_nudged(toward)
            )
        for script in caught:
            assert is_red(script, reference) is not None, script.case
    monkeypatch.undo()
    for script in inclusive:
        assert is_red(script, reference) is None, script.case


def test_a_late_tick_follows_more_than_one_switch(recorded):
    """Several segments in a row inside one tick: `active_input` rises by two or more across a single call."""
    scripts, *_ = recorded
    jumps = 0
    for script in scripts["branching"]:
        counts = [int(found) for found in re.findall(r"\| .*?active_input=(-?\d+),", "\n".join(script.lines))]
        jumps += sum(1 for before, after in zip(counts, counts[1:], strict=False) if after - before >= 2)
    assert jumps >= 3


@pytest.mark.parametrize("ruler", sorted(RULERS))
def test_switch_and_event_times_fall_on_a_tick_just_short_of_one_and_between_ticks(recorded, ruler):
    """Counted inside the Python law (`overshoot_s`) while the scenarios were recorded: the clock met a
    switch or event time bit for bit, came 1e-9 s or less short of it (and still crossed), and went past."""
    *_, witnessed = recorded
    crossings = witnessed.crossings[ruler]
    for how in ("still ahead", "exactly on the tick", "a round-off short of the tick", "past the tick"):
        assert crossings[how] >= 25, dict(crossings)


def test_submits_arrive_during_a_fade_up_to_the_cap_and_past_it(recorded):
    """Blends under blends: switches leave `MAX_FADES` fades running, never more, and a blended switch past
    that lets go of each side of the fade it interrupts (CONTRACT amendment 8, "Fades are bounded")."""
    *_, witnessed = recorded
    assert witnessed.deepest_fade == _switching.MAX_FADES
    assert witnessed.let_go["the newest trajectory"] >= 20, dict(witnessed.let_go)
    assert witnessed.let_go["everything under the newest trajectory"] >= 20, dict(witnessed.let_go)
