"""The trajectory-speed sweep for the compliant controllers (CONTRACT amendment 9, round 2, §9.11.6): gate 2 of this
controller. Its names are re-exported from `bench.touch`, where the tests import them.

Zach, 2026-12-02: "make sure that we also are able to do like our speed sweeps on it and it tracks with low error",
"from 0.1 to 1".

    from robot_controllers.bench.touch import sweep_episodes, run_sweep_episode
    log = run_sweep_episode(sweep_episodes()[0])

- **Legs** (`SWEEP_LEGS`): `path` = the trajectory `bam_fivebar/path@nominal` plays; `Ra-Rb` = a 1 s rest-to-rest
  quintic per joint between the real poses' hovers (`touch.touch_pose(...).hover_q`).
- **Speed**: a leg at fraction p of rated is the base time-scaled by ONE factor k = max_j (max |q̇_j| / (p · rated_j))
  (the path kept; `targets.TimeScaledScript`'s rule), so its binding joint peaks at exactly p × rated.
- **Runs** (`SWEEP_RUNS`): the plain leg, the leg wrapped with no column (`plain`, the parity check S1), and three
  controllers' columns over a touch band at the leg's end (its last 25 mm of tool travel; S2 tracks outside it).
  Every run is the §9.11.5 layout with the calibrated lookahead, free space, the ladder's bus, seed 0.

The three-gates lane's real tapes replace these legs when they land (same fractions, same gates): today its folder
holds per-leg statistics only (`/archive/datasets/three_gates/pick_leg_tracking_1202/`).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from robot_msgs.trajectory import CompliantJointTrajectory, JointTrajectory

from robot_controllers.bench.fivebar import FIVEBAR_HOME_Q, FIVEBAR_JOINTS, FivebarFeedforward, tool_position
from robot_controllers.bench.rungs import SAMPLE_PERIOD_S
from robot_controllers.bench.types import EpisodeLog, Gate, GateResult, Rung, Scene, judge
from robot_controllers.registry import JOINT_TRAJECTORY

SWEEP_LEGS: tuple[str, ...] = ("path", "R1-R2", "R2-R3", "R3-R1")
SWEEP_FRACTIONS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
SWEEP_RUNS: tuple[str, ...] = ("jtc_deployed", "plain", "soft_z_05", "soft_z_07", "cap_only")
BANDED_RUNS: tuple[str, ...] = ("soft_z_05", "soft_z_07", "cap_only")
# bam_ws-armhold src/dev/bam_rack_twin/bam_rack_twin/hardware/speed_envelope.py:58 RATED_VELOCITY_RAD_S (j1, j2, c1
# 1920 deg/s; w1-w3 1896 deg/s): the three-gates lane's definition of rated (§9.11.10 question 3)
RATED_SPEED_RAD_S: tuple[float, ...] = (
    33.510321638291124, 33.510321638291124, 33.510321638291124, 33.09144261781249, 33.09144261781249,
    33.09144261781249,
)
RATED_SOURCE = "bam_ws-armhold src/dev/bam_rack_twin/bam_rack_twin/hardware/speed_envelope.py:58"
POSE_LEG_S = 1.0  # a pose leg's base duration
SWEEP_BAND_M = 0.025  # the touch band at a leg's end: its last 25 mm of tool travel (3-D)
SWEEP_TAIL_S = 0.5
S2_FACTOR = 1.10
PATH_TARGET = "bam_fivebar/path@nominal"


@dataclass(frozen=True)
class SweepEpisode:
    leg: str
    fraction: float
    run: str

    @property
    def key(self) -> str:
        return f"{self.leg}|{100 * self.fraction:g}%|{self.run}"


def sweep_episodes() -> list[SweepEpisode]:
    """The 80 sweep episodes, leg → fraction → run."""
    return [SweepEpisode(leg, float(fraction), run) for leg in SWEEP_LEGS for fraction in SWEEP_FRACTIONS
            for run in SWEEP_RUNS]


# ── the legs ───────────────────────────────────────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=8)
def sweep_leg(name: str) -> JointTrajectory:
    """A leg at its base speed: `path` = `bam_fivebar/path@nominal`'s input at its rung's start q; `Ra-Rb` = a
    rest-to-rest quintic per joint from Ra's hover to Rb's, 1.0 s, every 4 ms with the end, velocities and
    accelerations analytic, the rigid-body effort."""
    if name == "path":
        from robot_controllers.bench.fivebar import fivebar_targets

        target = {t.id: t for t in fivebar_targets()}[PATH_TARGET]
        rung = target.rung()
        start = rung.scene.start_q if getattr(rung.scene, "start_q", None) is not None else FIVEBAR_HOME_Q
        return rung.inputs(np.asarray(start, dtype=float))[0][1]
    if name not in SWEEP_LEGS:
        raise KeyError(f"no sweep leg {name!r}; known: {SWEEP_LEGS}")
    from robot_controllers.bench.touch import touch_pose

    first, second = name.split("-")
    start = np.asarray(touch_pose(first).hover_q, dtype=float)
    end = np.asarray(touch_pose(second).hover_q, dtype=float)
    count = int(round(POSE_LEG_S / SAMPLE_PERIOD_S))
    t = np.arange(count + 1) * SAMPLE_PERIOD_S
    t[-1] = POSE_LEG_S
    s = t / POSE_LEG_S
    shape = 10 * s**3 - 15 * s**4 + 6 * s**5
    rate = (30 * s**2 - 60 * s**3 + 30 * s**4) / POSE_LEG_S
    curve = (60 * s - 180 * s**2 + 120 * s**3) / POSE_LEG_S**2
    delta = end - start
    q = start + np.outer(shape, delta)
    qd = np.outer(rate, delta)
    qdd = np.outer(curve, delta)
    effort = FivebarFeedforward("rigid_body")(q, qd, qdd)
    return JointTrajectory(t=t, joint_names=FIVEBAR_JOINTS, positions=q, velocities=qd, accelerations=qdd,
                           effort=effort)


def sweep_time_scale(leg: str, fraction: float) -> float:
    """k = max_j (max |q̇_j| / (fraction · rated_j)): the one factor every time is multiplied by."""
    base = sweep_leg(leg)
    peaks = np.abs(np.asarray(base.velocities, dtype=float)).max(axis=0)
    return float(np.max(peaks / (float(fraction) * np.asarray(RATED_SPEED_RAD_S))))


@functools.lru_cache(maxsize=32)
def sweep_trajectory(leg: str, fraction: float) -> JointTrajectory:
    """The leg at `fraction` of rated: t × k, q̇ / k, q̈ / k² (the leg's own, else np.gradient of q̇ on the scaled
    grid for the effort), the effort refilled by the nominal rigid-body model (`targets.TimeScaledScript`'s rule)."""
    base = sweep_leg(leg)
    k = sweep_time_scale(leg, fraction)
    t = np.asarray(base.t, dtype=float) * k
    q = np.asarray(base.positions, dtype=float)
    qd = np.asarray(base.velocities, dtype=float) / k
    qdd = (np.asarray(base.accelerations, dtype=float) / k**2 if base.accelerations is not None
           else np.gradient(qd, t, axis=0))
    effort = FivebarFeedforward("rigid_body")(q, qd, qdd)
    return JointTrajectory(t=t, joint_names=base.joint_names, positions=q, velocities=qd,
                           accelerations=None if base.accelerations is None else qdd, effort=effort)


def binding_joint(leg: str) -> str:
    """The joint whose peak speed sets the time scale (the same at every fraction)."""
    base = sweep_leg(leg)
    peaks = np.abs(np.asarray(base.velocities, dtype=float)).max(axis=0) / np.asarray(RATED_SPEED_RAD_S)
    return FIVEBAR_JOINTS[int(np.argmax(peaks))]


# ── the touch band at a leg's end and the runs' messages ──────────────────────────────────────────────────


def sweep_band_s(leg: str, fraction: float) -> float:
    """t_B: the first sample time after which the reference tool site stays within 25 mm (3-D) of the leg's final
    tool position."""
    trajectory = sweep_trajectory(leg, fraction)
    tool = tool_position(np.asarray(trajectory.positions, dtype=float))
    distance = np.linalg.norm(tool - tool[-1], axis=1)
    outside = np.flatnonzero(distance > SWEEP_BAND_M)
    t = np.asarray(trajectory.t, dtype=float)
    return float(t[0] if outside.size == 0 else t[min(outside[-1] + 1, len(t) - 1)])


def z_joints_at(q: Any) -> tuple[str, ...]:
    from robot_controllers.bench.touch import z_joints_at as lever_rule

    return lever_rule(q)


def sweep_message(episode: SweepEpisode) -> JointTrajectory | CompliantJointTrajectory:
    """The run's input: `jtc_deployed` the leg; `plain` the leg with no column; the others the leg with that
    controller's columns over the band at its end (z joints by the lever rule at the leg's final q)."""
    from robot_controllers.bench.touch import banded_message

    leg = sweep_trajectory(episode.leg, episode.fraction)
    if episode.run in ("jtc_deployed", "plain"):
        return banded_message(leg, episode.run, None, ())
    z = z_joints_at(np.asarray(leg.positions[-1], dtype=float))
    return banded_message(leg, episode.run, sweep_band_s(episode.leg, episode.fraction), z)


class _OneMessage:
    def __init__(self, message: Any) -> None:
        self.message = message

    def __call__(self, start_q: np.ndarray) -> list[tuple[float, Any]]:
        return [(0.0, self.message)]


def sweep_rung(episode: SweepEpisode, message: Any = None) -> Rung:
    from robot_controllers.bench.touch import TOUCH_TIMING

    message = sweep_message(episode) if message is None else message
    leg = sweep_trajectory(episode.leg, episode.fraction)
    return Rung(
        id=f"touch_sweep/{episode.key}",
        title=f"Speed sweep: {episode.leg} at {100 * episode.fraction:g} % of rated, {episode.run}",
        box=JOINT_TRAJECTORY,
        family="tracking",
        description="A five-bar leg time-scaled to a fraction of rated joint speed, with and without a compliant "
        "controller's columns over a touch band at its end (amendment 9, round 2, §9.11.6).",
        duration_s=float(leg.t[-1]) + SWEEP_TAIL_S,
        inputs=_OneMessage(message),
        scene=Scene(start_q=tuple(float(v) for v in leg.positions[0])),
        timing=TOUCH_TIMING,
        objective="tool_p95_mm",
        params={"leg": episode.leg, "fraction": episode.fraction, "run": episode.run},
        plant="bam_fivebar",
    )


def run_sweep_episode(episode: SweepEpisode, message: Any = None) -> EpisodeLog:
    """One sweep run on the five-bar twin: the §9.11.5 layout (the board's gains, the calibrated lookahead, the
    secant), free space, the ladder's bus, seed 0, the leg's duration + 0.5 s."""
    from robot_controllers.bench.loop import run_episode
    from robot_controllers.bench.touch import SEED, _calibrated_spec

    message = sweep_message(episode) if message is None else message
    return run_episode(_calibrated_spec(), sweep_rung(episode, message), seed=SEED)


# ── metrics and gates ─────────────────────────────────────────────────────────────────────────────────────

COMMAND_FIELDS = ("cmd_position", "cmd_velocity", "cmd_feedforward", "cmd_stiffness", "cmd_damping", "cmd_max_effort")


def command_mismatch_ticks(log: EpisodeLog, jtc_log: EpisodeLog) -> int:
    """Host ticks at which any ServoCommand field differs from the JTC run's (NaN = NaN); logs of different lengths
    count every tick as differing."""
    count = len(np.asarray(log.tick_t))
    if count != len(np.asarray(jtc_log.tick_t)):
        return max(count, len(np.asarray(jtc_log.tick_t)))
    differs = np.zeros(count, dtype=bool)
    for name in COMMAND_FIELDS:
        a, b = getattr(log, name), getattr(jtc_log, name)
        if a is None and b is None:
            continue
        if a is None or b is None:
            return count
        a, b = np.asarray(a, dtype=float).reshape(count, -1), np.asarray(b, dtype=float).reshape(count, -1)
        if a.shape != b.shape:
            return count
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        differs |= ~same.all(axis=1)
    return int(differs.sum())


def tool_p95_outside_band_mm(log: EpisodeLog, band_s: float) -> float | None:
    """p95 of |ref_tool_pos − tool_pos| (3-D, mm) over host ticks whose trajectory time (the sent time: the input
    starts at 0) is before t_B − 0.06 s, the band's ramp start. None without such a tick."""
    from robot_controllers.bench.touch import RAMP_S
    from robot_controllers.metrics.tracking import interpolate_columns

    if log.ref_tool_pos is None:
        return None
    sent = np.asarray(log.sent_t, dtype=float)
    keep = sent < float(band_s) - RAMP_S
    if not keep.any():
        return None
    measured = interpolate_columns(np.asarray(log.t), np.asarray(log.tool_pos), sent[keep])
    distance = np.linalg.norm(np.asarray(log.ref_tool_pos, dtype=float)[keep] - measured, axis=1)
    distance = distance[np.isfinite(distance)]
    return float(np.percentile(distance, 95) * 1000.0) if distance.size else None


def sweep_row(episode: SweepEpisode, log: EpisodeLog, jtc_log: EpisodeLog | None = None) -> dict[str, Any]:
    """One sweep row: its fields, key, metrics (tool_p95_mm, tool_p95_outside_band_mm, command_mismatch_ticks on a
    `plain` row, and the leg's context: duration, binding joint, host ticks in the leg, the share of the leg any
    drive sat at its torque cap); `gates` and `passed` are filled once the JTC row is in."""
    from robot_controllers.metrics import tracking

    leg = sweep_trajectory(episode.leg, episode.fraction)
    end = float(leg.t[-1])
    metrics: dict[str, Any] = {}
    metrics["tool_p95_mm"] = tracking.tool_tracking_metrics(log.sent_t, log.ref_tool_pos, log.t, log.tool_pos)[
        "tool_p95_mm"]
    metrics["tool_p95_outside_band_mm"] = tool_p95_outside_band_mm(log, sweep_band_s(episode.leg, episode.fraction))
    metrics["command_mismatch_ticks"] = (command_mismatch_ticks(log, jtc_log) if episode.run == "plain"
                                         and jtc_log is not None else None)
    t = np.asarray(log.t, dtype=float)
    inside = t <= end + 1e-9
    at_cap = np.asarray(log.at_cap, dtype=bool).reshape(len(t), -1)
    metrics["cap_share"] = float(at_cap[inside].any(axis=1).mean()) if inside.any() else None
    sent = np.asarray(log.sent_t, dtype=float)
    metrics["leg_ticks"] = int((sent <= end + 1e-9).sum())
    metrics["leg_s"] = end
    metrics["time_scale"] = sweep_time_scale(episode.leg, episode.fraction)
    metrics["band_s"] = sweep_band_s(episode.leg, episode.fraction)
    if log.ref_tool_pos is not None:
        from robot_controllers.metrics.tracking import interpolate_columns

        final = np.asarray(tool_position(np.asarray(leg.positions[-1], dtype=float)))
        rest = interpolate_columns(t, np.asarray(log.tool_pos), np.array([float(t[-1])]))[0]
        metrics["end_error_mm"] = float(1000.0 * np.linalg.norm(rest - final))
    metrics = {k: (None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v)
               for k, v in metrics.items()}
    return {"leg": episode.leg, "fraction": episode.fraction, "run": episode.run, "key": episode.key,
            "binding_joint": binding_joint(episode.leg), "metrics": metrics, "gates": [], "passed": None,
            "events": [e for e in log.events if e.get("kind") in ("abort", "diverged", "refused")],
            "wall_s": float(log.meta.get("wall_s", 0.0))}


def s1_gate() -> Gate:
    return Gate("command_mismatch_ticks", "<=", 0.0,
                "S1: with no column the layout controller's commands are not the plain trajectory's, tick for tick")


def s2_gate(jtc_value: float | None) -> Gate:
    value = math.nan if jtc_value is None else S2_FACTOR * float(jtc_value)
    return Gate("tool_p95_outside_band_mm", "<=", value,
                "S2: outside its touch band the controller tracks more than 10 % worse than the JTC")


def sweep_gates(row: Mapping[str, Any], *, jtc_row: Mapping[str, Any] | None = None) -> tuple[GateResult, ...]:
    """S1 on a `plain` row (exact command parity), S2 on a banded row (tool p95 outside the band ≤ 1.10 × the JTC's
    at the same leg and fraction; no JTC value: not passed). The JTC row itself has none."""
    from robot_controllers.bench.touch import TouchGateResult

    metrics = row.get("metrics") or {}
    run = row["run"]
    if run == "plain":
        return (TouchGateResult.of(judge(s1_gate(), metrics.get("command_mismatch_ticks"))),)
    if run in BANDED_RUNS:
        jtc = None if jtc_row is None else (jtc_row.get("metrics") or {}).get("tool_p95_outside_band_mm")
        gate = s2_gate(jtc)
        if jtc is None:
            return (TouchGateResult(gate, metrics.get("tool_p95_outside_band_mm"), False,
                                    "not measured: no jtc_deployed tool_p95_outside_band_mm at this leg and speed"),)
        return (TouchGateResult.of(judge(gate, metrics.get("tool_p95_outside_band_mm"))),)
    return ()


def judge_sweep_rows(rows: Sequence[dict[str, Any]]) -> None:
    from robot_controllers.bench.touch import _json_safe
    from robot_controllers.bench.types import gate_rows

    jtc = {(r["leg"], float(r["fraction"])): r for r in rows if r["run"] == "jtc_deployed"}
    for row in rows:
        results = sweep_gates(row, jtc_row=jtc.get((row["leg"], float(row["fraction"]))))
        row["gates"] = _json_safe(gate_rows(results))
        row["passed"] = all(r.passed for r in results) if results else None


def run_sweep_group(leg: str, fraction: float) -> list[dict[str, Any]]:
    """Every run of one leg and fraction, the JTC first (the plain run's parity is counted against its log)."""
    rows = []
    jtc_log = None
    for run in SWEEP_RUNS:
        episode = SweepEpisode(leg, float(fraction), run)
        log = run_sweep_episode(episode)
        if run == "jtc_deployed":
            jtc_log = log
        row = sweep_row(episode, log, jtc_log)
        row["diverged"] = bool(log.event_times("diverged"))
        rows.append(row)
    return rows


def sweep_definition() -> dict[str, Any]:
    return {
        "legs": list(SWEEP_LEGS),
        "path_target": PATH_TARGET,
        "pose_leg": "rest-to-rest quintic per joint between touch_pose(Ra).hover_q and touch_pose(Rb).hover_q, "
        f"{POSE_LEG_S:g} s, every {SAMPLE_PERIOD_S * 1000:g} ms",
        "fractions": list(SWEEP_FRACTIONS),
        "runs": list(SWEEP_RUNS),
        "rated_speed_rad_s": list(RATED_SPEED_RAD_S),
        "rated_speed_deg_s": [math.degrees(v) for v in RATED_SPEED_RAD_S],
        "rated_source": RATED_SOURCE,
        "time_scales": {leg: {f"{100 * f:g}%": sweep_time_scale(leg, f) for f in SWEEP_FRACTIONS} for leg in SWEEP_LEGS},
        "durations_s": {leg: {f"{100 * f:g}%": float(sweep_trajectory(leg, f).t[-1]) for f in SWEEP_FRACTIONS}
                        for leg in SWEEP_LEGS},
        "binding_joint": {leg: binding_joint(leg) for leg in SWEEP_LEGS},
        "band_m": SWEEP_BAND_M,
        "tail_s": SWEEP_TAIL_S,
        "gates": {"S1": {"run": "plain", "metric": "command_mismatch_ticks", "op": "<=", "value": 0},
                  "S2": {"runs": list(BANDED_RUNS), "metric": "tool_p95_outside_band_mm", "op": "<=",
                         "value": f"{S2_FACTOR:g} x the jtc_deployed row's at the same leg and fraction"}},
    }
