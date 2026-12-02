"""Acceptance B2 (JTC round 2): every submit tolerance is inclusive: an error exactly equal to the tolerance is
accepted, and one a single float step larger is refused.

Round 1's mutation probe flipped `error <= tolerance` to `error < tolerance` in the shared check and nothing went red.
These tests sit on the boundary bit for bit: the tolerance is built as the exact float difference between the new
trajectory's first sample and what it is compared with (an exact subtraction, Sterbenz), so `error == tol` holds in
floating point; the one-ulp-smaller tolerance next to it proves the test really is on the boundary.

Covered: continuity_tol_rad (one value and one per joint), continuity_tol_rad_s, start_tolerance_rad.

Stock semantics: ros2_control's JTC treats its state tolerances the same way, a violation being
`abs(error) > tolerance` (joint_trajectory_controller tolerances.hpp, check_state_tolerance_per_joint; recalled, not
re-fetched: these tests run with no network). Round 1's README already fixed "accept when error <= tol"
(branching_jtc `_check_starts_at`); this file only pins it.
"""

from __future__ import annotations

import math

import numpy as np

from test_acceptance_submit_common import cruise, jtc, measured, pva, run

AT_S = 0.5
LEAD_TICKS = 10


def exact_offset(reference: float, wanted: float) -> tuple[float, float]:
    """(start, tolerance) with start - reference == tolerance exactly in floating point, tolerance ~ wanted > 0."""
    start = reference + wanted
    tolerance = start - reference  # exact: start and reference are within a factor of two (Sterbenz)
    assert tolerance > 0 and (start - reference) == tolerance and abs(reference - start) == tolerance
    return start, tolerance


def predicted_at(at_s: float = AT_S, **config) -> tuple[np.ndarray, np.ndarray]:
    """What the controller will command at `at_s` after LEAD_TICKS ticks, read from an identical controller (the
    tolerance has to be known before the one under test is built)."""
    probe = jtc(**config)
    run(probe, LEAD_TICKS)
    position, velocity, _ = pva(probe.predicted_state(at_s))
    return position, velocity


def submit_after_lead(controller, trajectory, **kwargs):
    run(controller, LEAD_TICKS)
    return controller.submit(trajectory, at_s=AT_S, name="boundary", **kwargs)


def test_continuity_tol_rad_accepts_an_error_exactly_equal_to_it():
    """B2: |new.q(0) - predicted.q(at_s)| == continuity_tol_rad -> accepted; one ulp tighter -> discontinuous_position."""
    position, _ = predicted_at()
    start, tolerance = exact_offset(float(position[0]), 2e-3)
    trajectory = cruise(start=start, elbow=float(position[1]))

    exact = submit_after_lead(jtc(continuity_tol_rad=tolerance), trajectory)
    assert exact.accepted is True, exact

    tighter = submit_after_lead(jtc(continuity_tol_rad=math.nextafter(tolerance, 0.0)), trajectory)
    assert tighter.accepted is False
    assert tighter.reason == "discontinuous_position"


def test_a_per_joint_continuity_tol_rad_is_inclusive_too():
    """B2: the same boundary with one tolerance per joint (elbow exactly on its tolerance, shoulder well inside)."""
    position, _ = predicted_at()
    elbow_start, elbow_tolerance = exact_offset(float(position[1]), 1e-3)
    trajectory = cruise(start=float(position[0]), elbow=elbow_start)

    exact = submit_after_lead(jtc(continuity_tol_rad=(1e-2, elbow_tolerance)), trajectory)
    assert exact.accepted is True, exact

    tighter = submit_after_lead(jtc(continuity_tol_rad=(1e-2, math.nextafter(elbow_tolerance, 0.0))), trajectory)
    assert tighter.accepted is False
    assert tighter.reason == "discontinuous_position"
    assert "elbow" in tighter.detail


def test_continuity_tol_rad_s_accepts_an_error_exactly_equal_to_it():
    """B2: |new.v(0) - predicted.v(at_s)| == continuity_tol_rad_s -> accepted; one ulp tighter -> discontinuous_velocity
    (the position check is off, so only the velocity boundary is in play)."""
    position, velocity = predicted_at()
    speed, tolerance = exact_offset(float(velocity[0]), 2**-6)
    assert float(velocity[1]) == 0.0
    trajectory = cruise(speed=speed, start=float(position[0]), elbow=float(position[1]))

    exact = submit_after_lead(jtc(continuity_tol_rad_s=tolerance), trajectory)
    assert exact.accepted is True, exact

    tighter = submit_after_lead(jtc(continuity_tol_rad_s=math.nextafter(tolerance, 0.0)), trajectory)
    assert tighter.accepted is False
    assert tighter.reason == "discontinuous_velocity"


def test_start_tolerance_rad_accepts_an_error_exactly_equal_to_it():
    """B2: |new.q(0) - measured.q| == start_tolerance_rad -> accepted; one ulp tighter -> start_far_from_measured.
    Submitted for the next tick (at_s=None), where only the measured= check applies."""
    arm = measured((0.3, 0.2))
    start, tolerance = exact_offset(0.3, 2e-3)
    trajectory = cruise(start=start, elbow=0.2)

    controller = jtc(start_tolerance_rad=tolerance)
    run(controller, LEAD_TICKS)
    exact = controller.submit(trajectory, name="boundary", measured=arm)
    assert exact.accepted is True, exact

    controller = jtc(start_tolerance_rad=math.nextafter(tolerance, 0.0))
    run(controller, LEAD_TICKS)
    tighter = controller.submit(trajectory, name="boundary", measured=arm)
    assert tighter.accepted is False
    assert tighter.reason == "start_far_from_measured"
