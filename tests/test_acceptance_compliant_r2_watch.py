"""Acceptance 9.11.3 (round 2): the contact watch as bam_ws-armhold's `first_grasp.ContactWatch` computes it (measured
torque less the previous tick's feed-forward, less a 10-tick baseline; judged only while the reference moves; three
ticks running) and the `watch_lift` reaction (hold 0.2 s where the arm is, then 30 mm up at 10 mm/s). A mutation that
freezes and never lifts (round 1's `watch`) must fail the same checks. Ruler round 2, written 2026-12-02 before the
round-2 build; read-only to the builder.
"""

from __future__ import annotations

import numpy as np
import pytest

MARGINS = {"j2": 2.5, "c1": 2.5, "w1": 0.3, "w2": 0.3, "w3": 0.3}
JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")


def watch():
    from robot_controllers.bench.touch import RealContactWatch

    return RealContactWatch(margins_nm=MARGINS, baseline_ticks=10, debounce=3)


def residual(**over):
    base = {"j1": 0.0, "j2": 1.0, "c1": -0.5, "w1": 0.1, "w2": 0.0, "w3": -0.05}  # a resting offset the baseline eats
    return {j: base[j] + over.get(j, 0.0) for j in JOINTS}


def feed(w, rows, start_tick=1):
    trips = []
    for k, (values, judged) in enumerate(rows, start=start_tick):
        trips.append(w.observe(0.02 * k, values, judged))
    return trips


# ── the watch itself ──────────────────────────────────────────────────────────────────────────────────────────


def test_the_constants_are_the_real_codes():
    from robot_controllers.bench import touch

    assert dict(touch.WATCH_MARGINS_NM) == MARGINS
    assert "j1" not in touch.WATCH_MARGINS_NM  # J1 is not watched (first_grasp.ContactWatch: J2, C1, W1-W3)


def test_the_baseline_is_the_median_of_the_first_ten_ticks_and_is_never_judged():
    w = watch()
    # ten baseline ticks far over every margin: never a trip, and they become the zero
    trips = feed(w, [(residual(j2=8.0), True)] * 10)
    assert all(t is None for t in trips)
    # the same 8 N·m from then on is the baseline, not a contact
    assert all(t is None for t in feed(w, [(residual(j2=8.0), True)] * 20, start_tick=11))


def test_it_trips_on_the_third_judged_tick_running_over_a_margin():
    w = watch()
    feed(w, [(residual(), True)] * 10)
    two = feed(w, [(residual(c1=2.6), True)] * 2, start_tick=11)
    assert two == [None, None]
    third = w.observe(0.02 * 13, residual(c1=2.6), True)
    assert third is not None and third["t"] == pytest.approx(0.26) and "c1" in third["joints"]
    assert third["residual_nm"]["c1"] == pytest.approx(2.6, abs=1e-9)  # less its baseline
    assert w.observe(0.02 * 14, residual(c1=9.0), True) is None  # it trips once


def test_a_tick_not_judged_or_under_the_margin_resets_the_count():
    w = watch()
    feed(w, [(residual(), True)] * 10)
    rows = [(residual(j2=3.0), True), (residual(j2=3.0), True), (residual(j2=3.0), False),
            (residual(j2=3.0), True), (residual(j2=3.0), True), (residual(j2=2.4), True),
            (residual(j2=3.0), True), (residual(j2=3.0), True)]
    assert all(t is None for t in feed(w, rows, start_tick=11))
    assert w.observe(0.02 * 19, residual(j2=3.0), True) is not None


def test_the_wrist_margin_is_0_3_and_j1_is_ignored():
    w = watch()
    feed(w, [(residual(), True)] * 10)
    assert all(t is None for t in feed(w, [(residual(j1=50.0, w3=0.29), True)] * 6, start_tick=11))
    assert feed(w, [(residual(w3=-0.31), True)] * 3, start_tick=17)[-1] is not None  # |residual|, either sign


def test_judged_only_while_the_reference_moves():
    pytest.importorskip("mujoco")
    from robot_controllers.bench import touch

    descent = touch.touch_trajectory(touch.TouchEpisode("jtc_deployed", "belt", 100.0, 20.0, "R1", "none"))
    band = 0.2 + 2 * 0.025 / 0.1
    surface = band + 0.025 / 0.1
    end = float(descent.t[-1])
    assert not touch.watch_judged(descent, 0.1)  # the hover hold
    assert touch.watch_judged(descent, band + 0.1)  # the cruise
    assert not touch.watch_judged(descent, end - 0.1)  # the end hold
    assert not touch.watch_judged(descent, end + 1.0)  # after the end
    # the stopping blend: judged while |ż| ≥ 25 % of the cruise speed (a quintic blend, so most of it)
    assert touch.watch_judged(descent, surface + 0.02)
    transfer = touch.touch_trajectory(touch.TouchEpisode("jtc_deployed", "post", 340.0, 100.0, "R1", "none"))
    assert touch.watch_judged(transfer, 0.1) and touch.watch_judged(transfer, 0.4)  # horizontal: every tick
    assert not touch.watch_judged(transfer, float(transfer.t[-1]) + 0.1)


# ── watch_lift on the twin ────────────────────────────────────────────────────────────────────────────────────

LIFT_S = 1.875 * 0.030 / 0.010


def nominal_of(message):
    return message.nominal() if hasattr(message, "nominal") else message


def expected_trip(log, nominal) -> float | None:
    """The oracle: the real watch's rules recomputed from the log (independent of the builder's watch)."""
    from robot_controllers.bench.fivebar import FIVEBAR_JOINTS, tool_position

    z = tool_position(np.asarray(nominal.positions))[:, 2]
    speed = np.abs(np.gradient(z, np.asarray(nominal.t)))
    top = float(speed.max())
    rows = np.searchsorted(log.t, log.state_stamp - 1e-12)
    watched = [FIVEBAR_JOINTS.index(j) for j in MARGINS]
    margins = np.array([MARGINS[j] for j in MARGINS])
    raw = [log.tau[rows[k], watched] - log.cmd_feedforward[k - 1, watched] for k in range(1, len(log.tick_t))]
    baseline = np.median(np.array(raw[:10]), axis=0)
    over = 0
    for k in range(11, len(log.tick_t)):
        s = float(log.tick_t[k] - log.tick_t[0])
        if s > float(nominal.t[-1]) + 1e-9:
            judged = False
        elif top < 1e-3:
            judged = True
        else:
            judged = float(np.interp(s, nominal.t, speed)) >= 0.25 * top
        if not judged:
            over = 0
            continue
        over = over + 1 if np.any(np.abs(raw[k - 1] - baseline) > margins) else 0
        if over >= 3:
            return float(log.tick_t[k])
    return None


def lift_failures(log) -> list[str]:
    """What `watch_lift` must have done after a trip; empty when it did."""
    trips, stops = log.event_times("watch_trip"), log.event_times("watch_stop")
    if len(trips) != 1 or len(stops) != 1:
        return [f"trips {trips}, stops {stops}"]
    out = []
    trip, stop = trips[0], stops[0]
    if abs(stop - (trip + 0.02)) > 1e-6:
        out.append(f"the hold went out at {stop}, not the tick after the trip {trip}")
    k0 = int(np.searchsorted(log.sent_t, stop - 1e-9))
    hold = (log.tick_t >= stop - 1e-9) & (log.tick_t < stop + 0.2 - 1e-6)
    if hold.sum() < 9 or np.ptp(log.cmd_position[hold], axis=0).max() > 1e-9:
        out.append("no 0.2 s hold at one position after the stop")
    read = int(np.searchsorted(log.t, log.state_stamp[k0] - 1e-12))
    if np.abs(log.cmd_position[k0] - log.q[read]).max() > 2e-3:
        out.append("the hold is not where the arm was measured")
    z = log.ref_tool_pos[:, 2]
    rise = float(z[-1] - z[k0])
    if rise < 0.030 - 1e-4:
        out.append(f"the reference rose {1000 * rise:.1f} mm, not 30")
    lifting = (log.sent_t > stop + 0.2) & (log.sent_t < stop + 0.2 + LIFT_S)
    rate = np.abs(np.diff(z[lifting])) / np.diff(log.sent_t[lifting]) if lifting.sum() > 2 else np.array([np.inf])
    if rate.max() > 0.0105:
        out.append(f"the lift ran at up to {1000 * rate.max():.1f} mm/s, over 10")
    after = log.t >= stop + 0.2 + LIFT_S
    if not after.any() or np.linalg.norm(log.contact_force[after], axis=1).max() >= 5.0:
        out.append("the tool force is not under 5 N after the lift")
    return out


@pytest.fixture(scope="module")
def lifted():
    pytest.importorskip("mujoco")
    from robot_controllers.bench import touch

    e = touch.TouchEpisode("jtc_deployed", "item_early", 50.0, 20.0, "R1", "watch_lift")
    return e, touch.run_touch_episode(e)


def test_the_watch_lift_episode_runs_long_enough_for_the_lift(lifted):
    from robot_controllers.bench import touch

    e, _ = lifted
    nominal = nominal_of(touch.touch_trajectory(e))
    assert touch.touch_rung(e).duration_s == pytest.approx(float(nominal.t[-1]) + 0.5 + 0.2 + LIFT_S + 0.3)


def test_an_early_item_trips_the_real_watch_where_the_log_says_it_should(lifted):
    from robot_controllers.bench import touch

    e, log = lifted
    trips = log.event_times("watch_trip")
    assert len(trips) == 1, "an item 20 mm early at 50 mm/s must trip the watch (it did in round 1)"
    assert trips[0] == pytest.approx(expected_trip(log, nominal_of(touch.touch_trajectory(e))), abs=1e-9)


def test_after_the_trip_it_holds_lifts_30_mm_slowly_and_lets_go(lifted):
    from robot_controllers.bench import touch

    e, log = lifted
    assert lift_failures(log) == []
    assert log.event_times("watch_lift"), "the lift's start is an event"
    row = touch.touch_row(e, log)
    assert row["metrics"]["force_release_s"] is not None


def test_a_reaction_that_freezes_and_never_lifts_fails_the_same_checks():
    pytest.importorskip("mujoco")
    from robot_controllers.bench import touch

    mutant = touch.TouchEpisode("jtc_deployed", "item_early", 50.0, 20.0, "R1", "watch", lookahead="none")
    assert lift_failures(touch.run_touch_episode(mutant)) != []
