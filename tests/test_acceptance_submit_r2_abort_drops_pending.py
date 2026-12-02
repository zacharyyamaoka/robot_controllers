"""Acceptance B3 (JTC round 2): an abort drops a timed pending trajectory, reported as a `refused` event with reason
"aborted", so it can never pull the arm off the hold later.

The round-1 implementer's decision 3, confirmed by the dispatcher. Round 1's checker removed the drop (mutant M9) and
the acceptance ruler stayed green; only the implementer's own test caught it. This pins it in the ruler.

Source: CONTRACT amendment 8, item 7 ("a pending trajectory is dropped (a `refused` event, reason `aborted`)"). Stock
ros2_control's JTC holds position after a path-tolerance abort and has no separate pending slot (a future trajectory is
merged into the one goal that aborts), so there is no stock behaviour to diverge from; checked against
https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html as quoted in round
1's README (not re-fetched: no network).
"""

from __future__ import annotations

import numpy as np

from test_acceptance_submit_common import cruise, jtc, kinds, measured, run, tick

OFF_PATH = (0.4, 0.2)  # 0.4 rad off the cruise's start, beyond path_tolerance_rad = 0.05


def aborted_with_a_timed_pending():
    controller = jtc(path_tolerance_rad=0.05)
    tick(controller)
    accepted = controller.submit(cruise(start=0.25), at_s=0.5, name="later")
    assert accepted.accepted is True, accepted
    controller.drain_events()
    tick(controller, state=measured(OFF_PATH))
    assert controller.status == "aborted"
    return controller


def test_an_abort_drops_the_timed_pending_trajectory_with_a_refused_aborted_event():
    """B3: on the abort the pending slot empties and a `refused` event names the dropped trajectory with reason
    "aborted"."""
    controller = aborted_with_a_timed_pending()
    assert controller.pending is None
    events = controller.drain_events()
    refused = [event for event in events if event.kind == "refused" and event.name == "later"]
    assert len(refused) == 1, kinds(events)
    assert refused[0].reason == "aborted"


def test_the_dropped_trajectory_never_pulls_the_arm_off_the_hold():
    """B3: ticks well past the dropped trajectory's at_s keep commanding the abort hold (where the arm was measured,
    at rest); nothing activates and the status stays aborted."""
    controller = aborted_with_a_timed_pending()
    controller.drain_events()
    commands = run(controller, 150, state=measured(OFF_PATH))  # 1.5 s: far past at_s = 0.5 on any clock reading
    for command in commands:
        np.testing.assert_array_equal(command.position, OFF_PATH)
        np.testing.assert_array_equal(command.velocity, [0.0, 0.0])
    assert controller.status == "aborted"
    assert "activated" not in [kind for kind, _ in kinds(controller.drain_events())]
    assert controller.active_name != "later"
