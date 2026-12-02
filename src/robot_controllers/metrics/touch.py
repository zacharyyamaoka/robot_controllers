"""The touch ladder's metrics (CONTRACT amendment 9, §9.5): how hard the first hit, how hard the press after it,
what the gears carried, how long a drive sat at its cap and how soon the force let go after the watch stopped.

    from robot_controllers.metrics.touch import touch_metrics
    values = touch_metrics(log, ratings=FIVEBAR_GEAR_RATINGS, stop_t=watch_stop_time)

Touch = the first plant sample with `in_contact`; F = |contact_force| (the magnitude: a post is struck sideways,
its normal is horizontal). Every value is None ("not measured") when its input is missing, never 0. Pure on the
log's arrays.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from robot_controllers.metrics.contact import first_touch_index
from robot_controllers.metrics.gear import GearRating

FIRST_HIT_WINDOW_S = 0.030  # [touch, touch + 30 ms]: the transient (amendment 1's contact_peak_n window)
PRESS_WINDOW_END_S = 0.5  # (touch + 30 ms, touch + 0.5 s]: the press
RELEASE_FORCE_N = 5.0  # force_release_s: |F| stays under this
TIME_TOLERANCE_S = 1e-9
REACH_WINDOW_S = 0.1  # reach_error_mm: the mean over the trajectory's last 100 ms (§9.11.2)
NAMES: tuple[str, ...] = (
    "first_hit_peak_n",
    "press_peak_n",
    "touch_speed_mm_s",
    "overtravel_mm",
    "gear_load_ratio_max",
    "gear_momentary_ratio_max",
    "cap_hold_max_s",
    "force_release_s",
)


def touch_metrics(
    log: Any, *, ratings: Mapping[str, GearRating] | None, stop_t: float | None = None
) -> dict[str, float | None]:
    """Every §9.5 metric of one episode, plus `gear_peak_nm.<joint>` and `gear_load_ratio.<joint>` per drive.
    `ratings`: each drive's `GearRating` by joint name (None: no gear ratio is measured). `stop_t`: the contact
    watch's stop time (None: reaction "none", or the watch never tripped)."""
    t = np.asarray(log.t, dtype=float).reshape(-1)
    force = np.linalg.norm(np.asarray(log.contact_force, dtype=float).reshape(-1, 3), axis=1)
    touch = first_touch_index(log.in_contact) if t.size else None
    out: dict[str, float | None] = {name: None for name in NAMES}
    out.update(_hit_and_press(t, force, touch))
    out["touch_speed_mm_s"] = _touch_speed_mm_s(t, np.asarray(log.tool_pos, dtype=float), touch)
    out["overtravel_mm"] = _overtravel_mm(log, t, force, touch)
    out.update(_gear(log, ratings))
    out["cap_hold_max_s"] = cap_hold_max_s(t, log.at_cap)
    out.update(cap_hold_per_drive_s(t, log.at_cap, tuple(log.joint_names)))
    out["force_release_s"] = force_release_s(t, force, stop_t)
    return out


def _hit_and_press(t: np.ndarray, force: np.ndarray, touch: int | None) -> dict[str, float | None]:
    if touch is None:
        return {"first_hit_peak_n": None, "press_peak_n": None}
    touch_t = t[touch]
    hit = (t >= touch_t - TIME_TOLERANCE_S) & (t <= touch_t + FIRST_HIT_WINDOW_S + TIME_TOLERANCE_S)
    press = (t > touch_t + FIRST_HIT_WINDOW_S + TIME_TOLERANCE_S) & (
        t <= touch_t + PRESS_WINDOW_END_S + TIME_TOLERANCE_S
    )
    return {
        "first_hit_peak_n": float(force[hit].max()),
        "press_peak_n": float(force[press].max()) if press.any() else None,
    }


def _touch_speed_mm_s(t: np.ndarray, tool: np.ndarray, touch: int | None) -> float | None:
    if touch is None or touch == 0:
        return None
    step = t[touch] - t[touch - 1]
    if not step > 0.0:
        return None
    return float(1000.0 * np.linalg.norm(tool[touch] - tool[touch - 1]) / step)


def _overtravel_mm(log: Any, t: np.ndarray, force_magnitude: np.ndarray, touch: int | None) -> float | None:
    """How far the reference ran past the point of touch into the obstacle: n = the unit vector opposite the
    contact force at the hardest sample of [touch, touch + 0.5 s]; 1000 · max over host ticks from the touch on of
    (ref_tool_pos − tool_pos[touch]) · n, floored at 0."""
    if touch is None or log.ref_tool_pos is None:
        return None
    touch_t = t[touch]
    window = np.nonzero(
        (t >= touch_t - TIME_TOLERANCE_S) & (t <= touch_t + PRESS_WINDOW_END_S + TIME_TOLERANCE_S)
    )[0]
    hardest = int(window[np.argmax(force_magnitude[window])])
    contact = np.asarray(log.contact_force, dtype=float).reshape(-1, 3)[hardest]
    size = float(np.linalg.norm(contact))
    if not size > 0.0:
        return None
    into = -contact / size
    sent = np.asarray(log.sent_t, dtype=float).reshape(-1)
    ticks = sent >= touch_t - TIME_TOLERANCE_S
    reference = np.asarray(log.ref_tool_pos, dtype=float).reshape(-1, 3)[ticks]
    reference = reference[np.all(np.isfinite(reference), axis=1)]
    if not reference.size:
        return None
    start = np.asarray(log.tool_pos, dtype=float)[touch]
    return float(max(0.0, 1000.0 * float(((reference - start) @ into).max())))


def _gear(log: Any, ratings: Mapping[str, GearRating] | None) -> dict[str, float | None]:
    joints = tuple(log.joint_names)
    out: dict[str, float | None] = {}
    gear = getattr(log, "gear_torque", None)
    if gear is None or ratings is None:
        for joint in joints:
            out[f"gear_peak_nm.{joint}"] = None
            out[f"gear_load_ratio.{joint}"] = None
        out["gear_load_ratio_max"] = None
        out["gear_momentary_ratio_max"] = None
        return out
    gear = np.asarray(gear, dtype=float).reshape(-1, len(joints))
    load, momentary = [], []
    for j, joint in enumerate(joints):
        peak = float(np.abs(gear[:, j]).max()) if gear.shape[0] else None
        rating = ratings.get(joint)
        out[f"gear_peak_nm.{joint}"] = peak
        if peak is None or rating is None:
            out[f"gear_load_ratio.{joint}"] = None
            continue
        ratio = peak / float(rating.rated_nm)
        out[f"gear_load_ratio.{joint}"] = ratio
        load.append(ratio)
        momentary.append(peak / float(rating.momentary_nm))
    out["gear_load_ratio_max"] = max(load) if load else None
    out["gear_momentary_ratio_max"] = max(momentary) if momentary else None
    return out


def cap_hold_max_s(t: np.ndarray, at_cap: Any) -> float | None:
    """The longest unbroken run of plant samples with one drive at its cap × the physics dt, max over drives;
    0.0 when none reached its cap; None without samples."""
    flags = np.asarray(at_cap, dtype=bool)
    if flags.size == 0 or np.asarray(t).size < 2:
        return None
    flags = flags.reshape(flags.shape[0], -1)
    dt = float(np.median(np.diff(np.asarray(t, dtype=float))))
    longest = 0
    for column in flags.T:
        if not column.any():
            continue
        padded = np.concatenate(([False], column, [False])).astype(np.int8)
        edges = np.diff(padded)
        starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
        longest = max(longest, int((ends - starts).max()))
    return longest * dt


def cap_hold_per_drive_s(t: np.ndarray, at_cap: Any, joints: tuple[str, ...]) -> dict[str, float | None]:
    """`cap_hold_s.<joint>` (round 2, §9.11.2): each drive's longest unbroken run of plant samples at its cap × the
    physics dt (0.0 when it never reached it); None for every drive without samples. `cap_hold_max_s` is their max."""
    flags = np.asarray(at_cap, dtype=bool)
    if flags.size == 0 or np.asarray(t).size < 2:
        return {f"cap_hold_s.{joint}": None for joint in joints}
    flags = flags.reshape(flags.shape[0], -1)
    dt = float(np.median(np.diff(np.asarray(t, dtype=float))))
    out: dict[str, float | None] = {}
    for j, joint in enumerate(joints):
        column = flags[:, j]
        longest = 0
        if column.any():
            edges = np.diff(np.concatenate(([False], column, [False])).astype(np.int8))
            longest = int((np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0]).max())
        out[f"cap_hold_s.{joint}"] = longest * dt
    return out


def reach_error_mm(t: Any, tool_z_m: Any, *, planned_z_m: float, end_s: float) -> float | None:
    """1000 · (z̄ − planned_z_m), z̄ = the mean of `tool_z_m` over the samples with end_s − 0.1 ≤ t ≤ end_s (round 2,
    §9.11.2): how far above its planned end the tool rests (signed, + = above). None with no sample in that window."""
    t = np.asarray(t, dtype=float).reshape(-1)
    z = np.asarray(tool_z_m, dtype=float).reshape(-1)
    window = (t >= float(end_s) - REACH_WINDOW_S - TIME_TOLERANCE_S) & (t <= float(end_s) + TIME_TOLERANCE_S)
    if not window.any():
        return None
    return float(1000.0 * (float(np.mean(z[window])) - float(planned_z_m)))


def belt_gap_mm(t: Any, tip_z_m: Any, *, surface_z_m: float, start_s: float, end_s: float) -> float | None:
    """1000 · (min over start_s ≤ t ≤ end_s of `tip_z_m` − surface_z_m) (round 2, §9.11.2): ≤ 0 means the tip reached
    the belt; positive is how far short it stopped. None with no sample in that window."""
    t = np.asarray(t, dtype=float).reshape(-1)
    tip = np.asarray(tip_z_m, dtype=float).reshape(-1)
    window = (t >= float(start_s) - TIME_TOLERANCE_S) & (t <= float(end_s) + TIME_TOLERANCE_S)
    if not window.any():
        return None
    return float(1000.0 * (float(tip[window].min()) - float(surface_z_m)))


def force_release_s(t: np.ndarray, force_magnitude: np.ndarray, stop_t: float | None) -> float | None:
    """Given the watch's stop time: the first sample time t* >= stop after which |F| < 5 N on every later sample,
    minus stop. None without a stop, or when |F| never stays under 5 N."""
    if stop_t is None:
        return None
    t = np.asarray(t, dtype=float).reshape(-1)
    after = np.nonzero(t >= float(stop_t) - TIME_TOLERANCE_S)[0]
    if not after.size:
        return None
    above = np.nonzero(np.asarray(force_magnitude)[after] >= RELEASE_FORCE_N)[0]
    if not above.size:
        return float(t[after[0]] - float(stop_t))
    last = int(above[-1])
    if last + 1 >= after.size:
        return None  # still pressing at the last sample
    return float(t[after[last + 1]] - float(stop_t))


def ratings_from_meta(meta: Mapping[str, Any]) -> dict[str, GearRating] | None:
    """The plant's gear ratings as `FivebarPlant.meta()` records them (`gear_ratings`), or None."""
    recorded = meta.get("gear_ratings") if isinstance(meta, Mapping) else None
    if not recorded:
        return None
    return {str(joint): GearRating(**dict(value)) for joint, value in recorded.items()}


def watch_stop_t(events: Any) -> float | None:
    """The contact watch's stop time from a log's events (`watch_stop`), or None."""
    for event in events or ():
        if event.get("kind") == "watch_stop":
            return float(event["t"])
    return None
