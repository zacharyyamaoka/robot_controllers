"""`JointTrajectoryController.prediction()`: a frozen copy of what `predicted_state` reads, bit for bit.

WHY (Zach, 2026-12-02, the two-loop split: "the planning thing should actually be in ... the planning loop ... higher
up on the stack, and it may not be running at 100 hertz"; dispatcher ruling R21: "robot_controllers gets one additive
method, `prediction()`"): the planning loop plans its next start from what the controller will command, but
`predicted_state` reads `_pending`, `_hold`, `_sampler` and `_fade`, which the control loop's `tick` and `submit`
replace. The control loop calls `prediction()` ONCE per period and hands the value up; the planning loop asks it as
often as it likes, from another thread, and gets the same answer the controller gave at that instant.

Pinned here:
- bit-equal to `predicted_state` over 200 times, in every state the controller can be in: running, a timed pending
  switch, a pending start on the next tick, aborted (the hold), and a blended switch in progress;
- unchanged after the controller moves on: later ticks and submits change the controller, never a prediction taken
  before them; nor do a cancel of the pending switch or an abort (each step checked on its own);
- it is a value: frozen, and it changes nothing when asked.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from test_acceptance_submit_common import cruise, jtc, measured, run

TIMES = 200


def probe_times(clock_s: float) -> np.ndarray:
    """200 times on the active clock around `clock_s`: before it, at it, ahead of it and past every trajectory's end."""
    return np.concatenate([np.linspace(clock_s - 0.5, clock_s + 3.0, TIMES - 4),
                           [clock_s, clock_s + 1e-12, 0.0, 50.0]])


def answers(query, times) -> list[tuple[bytes, bytes, bytes]]:
    """Each answer as raw bytes per array, so equality is bit equality (NaN and -0.0 included)."""
    rows = []
    for at_s in times:
        position, velocity, acceleration = query(float(at_s))
        rows.append(tuple(np.ascontiguousarray(np.asarray(value, dtype=np.float64)).tobytes()
                          for value in (position, velocity, acceleration)))
    return rows


def running():
    controller = jtc(cruise(speed=0.4))
    run(controller, 17)
    return controller


def timed_pending():
    controller = running()
    assert controller.submit(cruise(speed=-0.2, start=0.3), at_s=0.6, name="next").accepted
    return controller


def next_tick_pending():
    controller = jtc(cruise(speed=0.4, duration_s=0.3))
    run(controller, 40)  # done: holding the end
    assert controller.submit(cruise(speed=0.1, start=0.12), name="from-rest").accepted
    return controller


def aborted():
    controller = jtc(cruise(speed=0.4), path_tolerance_rad=0.01)
    run(controller, 5)
    run(controller, 1, state=measured((0.4, 0.2)))  # far off the path: the controller holds where the arm was
    assert controller.status == "aborted"
    return controller


def blending():
    controller = jtc(cruise(speed=0.4), blend_s=0.2)
    run(controller, 10)
    assert controller.submit(cruise(speed=-0.1, start=0.2), at_s=0.15, name="blended").accepted
    run(controller, 8)  # switched at 0.15, the cross-fade is still in progress
    assert controller.submit(cruise(speed=0.3, start=0.25), at_s=0.12, name="again").accepted
    return controller


def just_built():
    return jtc(cruise(speed=0.4))


def done():
    controller = jtc(cruise(speed=0.4, duration_s=0.3))
    run(controller, 40)
    assert controller.status == "done"
    return controller


def aborted_with_a_start_pending():
    controller = aborted()
    assert controller.submit(cruise(speed=0.1, start=0.05), name="recover").accepted  # the one form after an abort
    return controller


STATES = {"just_built": just_built, "running": running, "done": done, "timed_pending": timed_pending,
          "next_tick_pending": next_tick_pending, "aborted": aborted,
          "aborted_with_a_start_pending": aborted_with_a_start_pending, "blending": blending}


@pytest.mark.parametrize("state", sorted(STATES))
def test_a_prediction_answers_bit_for_bit_what_predicted_state_answers(state):
    controller = STATES[state]()
    prediction = controller.prediction()
    times = probe_times(controller.clock_s)
    assert answers(prediction.predicted_state, times) == answers(controller.predicted_state, times)


@pytest.mark.parametrize("state", sorted(STATES))
def test_a_prediction_does_not_change_when_the_controller_moves_on(state):
    controller = STATES[state]()
    prediction = controller.prediction()
    times = probe_times(controller.clock_s)
    before = answers(prediction.predicted_state, times)
    later = cruise(speed=-0.3, start=float(controller.predicted_state(controller.clock_s)[0][0]))
    controller.submit(later, at_s=None if controller.status == "aborted" else controller.clock_s + 0.05, name="later")
    run(controller, 30)
    controller.submit(cruise(speed=0.2), name="from-rest-later")
    run(controller, 3)
    assert answers(controller.predicted_state, times) != before, "the controller moved on: the check can fail"
    assert answers(prediction.predicted_state, times) == before


def test_a_prediction_does_not_change_when_the_controller_is_ticked_submitted_to_cancelled_and_aborted():
    """The dispatcher's condition for holding the live controller's pending, sampler and fade objects (STAGE_1_SPLIT
    addendum, 2026-12-02 14:00): they are never changed after they are built. So take a prediction, then put the
    controller through every call that replaces what `predicted_state` reads, and ask the prediction after EACH one:
    a tick, a submit that replaces the pending switch, a cancel of it, an abort (the hold), and the from-rest submit
    after the abort. Every answer is the one taken before, bit for bit."""
    controller = jtc(cruise(speed=0.4), path_tolerance_rad=1.0)
    run(controller, 17)
    assert controller.submit(cruise(speed=-0.2, start=0.3), at_s=0.6, name="next").accepted  # a timed pending switch
    prediction = controller.prediction()
    times = probe_times(controller.clock_s)
    before = answers(prediction.predicted_state, times)
    after_each = {}
    run(controller, 3)
    after_each["tick"] = answers(prediction.predicted_state, times)
    replacing = controller.submit(cruise(speed=0.1, start=0.2), at_s=controller.clock_s + 0.3, name="replacing")
    assert replacing.accepted and replacing.replaced == "next"
    after_each["submit"] = answers(prediction.predicted_state, times)
    assert controller.cancel_pending() and controller.pending is None
    after_each["cancel"] = answers(prediction.predicted_state, times)
    run(controller, 1, state=measured((5.0, 0.2)))  # far off the path: the controller holds where the arm was
    assert controller.status == "aborted"
    after_each["abort"] = answers(prediction.predicted_state, times)
    held = float(controller.predicted_state(controller.clock_s)[0][0])
    assert controller.submit(cruise(speed=0.1, start=held), name="recover").accepted  # the one form after an abort
    run(controller, 2)
    after_each["submit_after_abort"] = answers(prediction.predicted_state, times)
    assert answers(controller.predicted_state, times) != before, "the controller moved on: the check can fail"
    for step, answered in after_each.items():
        assert answered == before, f"the prediction changed after the {step}"


def test_a_prediction_is_a_frozen_value_whose_one_public_name_is_predicted_state_and_asking_changes_nothing():
    """One public name, so the C++ twin of the controller (dispatcher ruling R21: told before this lands) has exactly
    one method to match bit for bit."""
    controller = timed_pending()
    prediction = controller.prediction()
    assert dataclasses.is_dataclass(prediction)
    with pytest.raises(dataclasses.FrozenInstanceError):
        prediction.anything = 0.0
    assert [name for name in dir(prediction) if not name.startswith("_")] == ["predicted_state"]
    clock, pending, status = controller.clock_s, controller.pending, controller.status
    first = answers(prediction.predicted_state, probe_times(clock))
    assert answers(prediction.predicted_state, probe_times(clock)) == first
    assert (controller.clock_s, controller.pending, controller.status) == (clock, pending, status)
