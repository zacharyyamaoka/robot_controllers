"""Acceptance B1 (JTC round 2): blended switches that arrive faster than `blend_s` stay bounded and continuous.

Round 1's checker found that every switch during a fade chains a new `Fade` on top of the one still running
(`JointTrajectoryController._fade_from`), and that `Fade.mix` / `commanded_at` recurse once per link and
`acceleration_commanded_at` twice: `jtc(cruise(duration_s=30), blend_s=5.0)` with one submit plus one 10 ms tick,
repeated, raised RecursionError out of `tick()` at submit 497. A tree that re-submits every tick (ARCHITECTURE D11's
keep-fresh loop) with a long blend reaches this.

Required here, for blend_s = 5.0 and 2,000 rounds of (submit a slightly different trajectory, tick once):

- `tick()` and `predicted_state()` never raise;
- the per-tick cost does not grow with the number of submits: the median of the last 200 ticks is under 10x the
  median of the first 20 (and that holds at a 10 ms and at a 2 ms tick, so the depth of whatever is kept cannot
  depend on the submit rate: at 2 ms all 2,000 fades overlap);
- the commanded position is continuous across every switch and the commanded velocity is bounded.

The bounds, decided here (the ruler's own choice, stated so the fix can be judged against it):

- Every submitted trajectory is the same curving reference (shoulder 0.5 sin(T) on the absolute time T, so at most
  0.5 rad/s; elbow still at 0.2) offset by at most DELTA_RAD = 1e-3 rad on both joints, started on the tick it
  activates (`at_s=None`). The reference curves on purpose: a fix that keeps extrapolating the old command at its
  last velocity, instead of running the old trajectories underneath (J5), walks off it within a second.
- The commanded position stays within BAND_RAD = 2e-3 rad of the reference on every tick. A cross-fade of in-band
  trajectories stays within DELTA_RAD (plus the sampler's interpolation error, ~1e-5 rad); the slack admits a fix
  that collapses old fades into a fixed-weight mix of the trajectories under them, and refuses one that collapses them
  into a frozen hold or a straight-line extrapolation.
- The gap a fade can mix across is then at most GAP_RAD = BAND_RAD + DELTA_RAD, so the fade term of the velocity,
  dw/dtau (q_new - q_old), is at most max(dw/ds) / blend_s * GAP_RAD = 1.875 / 5.0 * 3e-3 rad/s.
- |commanded velocity| <= the trajectories' bound (0.5 rad/s shoulder, 0 elbow) + that fade term (+1e-9), and the
  consecutive-tick position step <= that same speed * dt (+1e-9). Dropping an old fade outright would step by up to
  2 * DELTA_RAD and fail the step check.
- After the last submit, once blend_s has passed with no further switch, the command is exactly the last trajectory
  (J5's "exactly the new trajectory after blend_s", now after a storm of overlapping fades).

Stock semantics checked: ros2_control's JTC has no blend (it replaces the trajectory at its start time,
https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html); the blend is this
contract's J5, so the bounds above are derived from J5's formula, not from stock.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from robot_msgs.trajectory import JointTrajectory

from test_acceptance_submit_common import JOINTS, PERIOD_S, jtc, measured, oracle, pva

BLEND_S = 5.0
ELBOW = 0.2
DELTA_RAD = 1e-3
BAND_RAD = 2e-3
GAP_RAD = BAND_RAD + DELTA_RAD
FADE_TERM = 1.875 / BLEND_S * GAP_RAD  # max dw/ds of the smoothstep is 30/16 = 1.875
SUBMITS = 2000
EPS = 1e-9


def offset(i: int) -> float:
    """A deterministic offset in [-DELTA_RAD, DELTA_RAD] that changes on every submit."""
    return DELTA_RAD * (((3 * i) % 7) - 3) / 3.0


AMPLITUDE = 0.5  # rad; shoulder = AMPLITUDE * sin(T), so |velocity| <= AMPLITUDE rad/s
NUDGE_DURATION_S = 8.0  # longer than blend_s, so no trajectory ends (and holds) while a fade can still use it


def reference(time_s: float) -> np.ndarray:
    return np.array([AMPLITUDE * np.sin(time_s), ELBOW])


def nudged(offset_rad: float, activation_s: float, duration_s: float = NUDGE_DURATION_S) -> JointTrajectory:
    """The reference from `activation_s` on, offset by `offset_rad` on both joints: its t = 0 is the tick it
    activates on (at_s=None runs it from the next tick at t = 0). Sampled on the common 10 ms grid."""
    t = np.round(np.arange(0.0, duration_s + PERIOD_S / 2, PERIOD_S), 12)
    absolute = activation_s + t
    positions = np.column_stack([AMPLITUDE * np.sin(absolute) + offset_rad, np.full_like(t, ELBOW + offset_rad)])
    velocities = np.column_stack([AMPLITUDE * np.cos(absolute), np.zeros_like(t)])
    return JointTrajectory(t=t, joint_names=JOINTS, positions=positions, velocities=velocities)


@pytest.mark.parametrize("dt", [0.01, 0.002], ids=["10ms", "2ms"])
def test_a_storm_of_overlapping_blended_submits_stays_bounded_and_continuous(dt):
    """B1: 2,000 x (submit a slightly different trajectory, one tick) with blend_s = 5.0: no exception from tick() or
    predicted_state(), flat per-tick cost, a continuous commanded position and a bounded commanded velocity."""
    controller = jtc(nudged(0.0, 0.0, duration_s=30.0), blend_s=BLEND_S)
    state = measured((0.0, ELBOW))
    speed_bound = np.array([AMPLITUDE, 0.0]) + FADE_TERM + EPS
    step_bound = (np.array([AMPLITUDE, 0.0]) + FADE_TERM) * dt + EPS

    command, _ = controller.tick(state, dt)  # the first tick samples t = 0 (TrajectoryClock): tick k is at (k - 1) dt
    previous = np.asarray(command.position, dtype=float)
    tick_ns: list[int] = []
    last = None
    for i in range(1, SUBMITS + 1):
        activation_s = i * dt  # the absolute time of tick i + 1, the one this submit activates on
        last = nudged(offset(i), activation_s)
        result = controller.submit(last, name=f"nudge{i}")
        assert result.accepted, (i, result)
        try:
            started = time.perf_counter_ns()
            command, _ = controller.tick(state, dt)
            tick_ns.append(time.perf_counter_ns() - started)
            if i % 50 == 0:
                predicted = pva(controller.predicted_state(controller.clock_s + 0.05))
                assert all(np.isfinite(part).all() for part in predicted), (i, predicted)
        except Exception as error:  # noqa: BLE001 - the requirement is that nothing escapes
            pytest.fail(f"submit {i}: {type(error).__name__} escaped tick()/predicted_state(): {str(error)[:200]}")
        position = np.asarray(command.position, dtype=float)
        velocity = np.asarray(command.velocity, dtype=float)
        step = np.abs(position - previous)
        assert (step <= step_bound).all(), f"submit {i}: position stepped {step} > {step_bound}"
        assert (np.abs(velocity) <= speed_bound).all(), f"submit {i}: velocity {velocity} > {speed_bound}"
        off = np.abs(position - reference(activation_s))
        assert (off <= BAND_RAD + EPS).all(), f"submit {i}: commanded {off} rad off the reference (band {BAND_RAD})"
        previous = position

    first = float(np.median(tick_ns[:20]))
    recent = float(np.median(tick_ns[-200:]))
    assert recent < 10.0 * first, (
        f"tick cost grew with the number of submits: median {recent / 1e3:.1f} us over the last 200 ticks vs "
        f"{first / 1e3:.1f} us over the first 20"
    )

    # No more submits: once blend_s has passed since the last switch the command is exactly the last trajectory.
    settle = int(np.ceil(BLEND_S / dt)) + 2
    for _ in range(settle):
        command, _ = controller.tick(state, dt)
    local_s = controller.clock_s
    expected_position, expected_velocity = oracle(last, local_s)
    np.testing.assert_allclose(command.position, expected_position, rtol=0, atol=1e-9)
    np.testing.assert_allclose(command.velocity, expected_velocity, rtol=0, atol=1e-9)
