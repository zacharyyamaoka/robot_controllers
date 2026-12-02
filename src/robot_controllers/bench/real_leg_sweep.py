"""The real-leg speed sweep (sim only): how the five-bar's trajectory controllers track the legs the real pick loop
flies, across the speed they are flown at. Definition (frozen before any result): `docs/real_leg_sweep.md`.

Zach, 2026-12-02: "we'll have to make sure that we also are able to do like our speed sweeps on it and it tracks
with low error", "make sure we're going from 0.1 to 1".

WHY fractions of the flown speed and not of rated (§9.11.6's sweep): the real legs peak at 2-6 % of rated, so 25-100 %
of rated re-times a 1.4 s leg to a few 20 ms ticks and measures the tick, not the controller.

    from robot_controllers.bench.real_leg_sweep import load_real_legs, run_group
    legs, dropped = load_real_legs()
    rows = run_group(legs[0], 1.0)

Reads run folders read-only; never touches hardware (the MuJoCo `bam_fivebar` twin only).
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.trajectory import CompliantJointTrajectory, JointTrajectory

from robot_controllers.bench.fivebar import FIVEBAR_JOINTS, FivebarFeedforward, tool_position
from robot_controllers.bench.touch_sweep import RATED_SPEED_RAD_S, SWEEP_BAND_M, command_mismatch_ticks
from robot_controllers.bench.types import EpisodeLog, Rung, Scene
from robot_controllers.registry import JOINT_TRAJECTORY

SCHEMA = "robot-controllers/real-leg-sweep-1"
DATASET = Path("/archive/datasets/three_gates/pick_leg_tracking_1202")
RUNS_ROOT = Path("/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real")
TRACES_ROOT = Path("/archive/datasets/robot_controllers/real_leg_sweep")  # optional sidecar; off by default
REPO_ROOT = Path(__file__).resolve().parents[3]
# WHY a leg file in the repo: the study runs off this machine (cloud lanes; dispatcher 2026-12-02: the workstation is
# out of memory). The run folders under /archive are read once by `export_leg_file`; everything else reads this.
LEG_FILE = REPO_ROOT / "data" / "real_leg_sweep" / "real_legs_1202.npz"
RESULTS_DIR = REPO_ROOT / "results" / "real_leg_sweep"
NAMED_RUNS: tuple[str, ...] = ("094656", "103814", "175245", "182130")
GROUPS: tuple[str, ...] = ("park_to_hover", "descent", "lift", "retreat", "to_park", "drop_turn", "ready_transfer")
FRACTIONS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
MIDDLE_FRACTIONS: tuple[float, ...] = (0.1, 1.0, 2.0)
RUNS: tuple[str, ...] = ("jtc_deployed", "plain", "soft_z_07")
BANDED_RUN = "soft_z_07"
BANDED_KIND = "descent"

# CONTRACT §9.11.4: j2 = Craig J2 − 90°, c1 = Craig C1 − 137.45861811322055° (bam_cad_descriptions
# descriptions/bam_fb_v2.py:25), plus the turn that lands c1 in the model's range
C1_OFFSET_RAD = math.radians(137.45861811322055)
J2_OFFSET_RAD = math.pi / 2
J1_MATCH_S = 0.015  # part1_real_legs.py: a j1.npz sample counts for a tick only within 15 ms
DUPLICATE_TICK_S = 1e-4

# WHY a claw point and not only the tool site: the real arm's TCP numbers (4.46 mm RMS, 1.49 mm end) are the claw's
# grasp centre through bam_rack_twin full_arm_pan.fk, 86.7 mm from the bench's tool site. Fitted on 224 samples of
# two real legs of run 175245 (grasp->lift, park->hover; command and measured): bench site + R_site · d, after one
# rigid frame change, reproduces fk's TCP to 0.19 mm RMS, 0.41 mm max (tests/fixtures/real_leg_tcp_175245.json,
# tests/test_real_leg_sweep.py re-fits it).
CLAW_OFFSET_IN_SITE_M: tuple[float, float, float] = (-0.0145357, 0.0807475, 0.0279437)

TAIL_S = 0.5
STOP_AFTER_S = 0.3
REST_WINDOW_S = 0.1
SATURATED_SHARE = 0.05
TOO_SHORT_TICKS = 10
G_BAND_FACTOR = 1.10
REAL_TCP_RMS_MEDIAN_MM = 4.46  # the dataset's README, all 129 legs
REAL_TCP_END_MEDIAN_MM = 1.49


# ── the legs ───────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RealLeg:
    """One real leg's command, converted to the bench (rad, `FIVEBAR_JOINTS` order), time from its first tick."""

    run: str
    move_key: str
    name: str
    kind: str
    t: np.ndarray = field(repr=False, compare=False)
    q: np.ndarray = field(repr=False, compare=False)
    real: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def leg_id(self) -> str:
        return f"{self.run}/{self.move_key}"


def wrap_c1(c1: np.ndarray, low: float, high: float) -> np.ndarray:
    """c1 plus the multiple of 2π that puts it in [low, low + 2π) (the model's range is shorter than a turn, so a
    value that then lies above `high` is out of range)."""
    del high
    return low + np.mod(np.asarray(c1, dtype=float) - low, 2.0 * math.pi)


@functools.lru_cache(maxsize=1)
def joint_ranges() -> np.ndarray:
    """(6, 2) the model's drive ranges, `FIVEBAR_JOINTS` order."""
    from robot_controllers.bench.fivebar import MJCF_JOINTS, load_model

    model = load_model(nominal=True)
    return np.array([model.jnt_range[model.joint(name).id] for name in MJCF_JOINTS], dtype=float)


def arm_to_bench(j1: Any, j2_craig: Any, c1_craig: Any, wrist: Any) -> np.ndarray:
    """(N,) arrays in the arm's convention (J1, Craig J2, Craig C1, wrist joints (N, 3)) -> (N, 6) bench q."""
    ranges = joint_ranges()
    j1 = np.asarray(j1, dtype=float).reshape(-1)
    j2 = np.asarray(j2_craig, dtype=float).reshape(-1) - J2_OFFSET_RAD
    c1 = wrap_c1(np.asarray(c1_craig, dtype=float).reshape(-1) - C1_OFFSET_RAD, *ranges[2])
    wrist = np.asarray(wrist, dtype=float).reshape(len(j1), 3)
    return np.column_stack([j1, j2, c1, wrist])


def wrist_to_joint(board: np.ndarray, maps: Sequence[Mapping[str, float]]) -> np.ndarray:
    """Wrist boards (N, 3) -> joints through the run's homed map: sign·(board − zero) + joint_at_zero."""
    return np.column_stack([float(m["sign"]) * (board[:, k] - float(m["zero_board_rad"])) + float(m["joint_at_zero_rad"])
                            for k, m in enumerate(maps)])


class _Folder:
    """One run folder's arrays, loaded once."""

    def __init__(self, run: str, root: Path = RUNS_ROOT) -> None:
        folder = root / f"pick_loop_full_arm_repick_real_{run}"
        self.folder = folder
        loop = json.loads((folder / "pick_loop.json").read_text())
        self.maps = loop["maps"]["wrist"]
        self.cmd = dict(np.load(folder / "timeline_command.npz"))
        j1 = np.load(folder / "j1.npz")
        self.j1_t, self.j1_target = np.asarray(j1["t"], float), np.asarray(j1["target_rad"], float)
        wrist = np.load(folder / "wrist_timeline.npz")
        columns = {str(c): i for i, c in enumerate(wrist["columns"])}
        trace = np.asarray(wrist["trace"], float)
        self.w_t = trace[:, columns["t_s"]]
        self.w_cmd = np.column_stack([trace[:, columns[f"W{k}_cmd_board_rad"]] for k in (1, 2, 3)])

    def command(self, move_key: str) -> tuple[np.ndarray, np.ndarray, str | None]:
        """(t from the first tick, bench q) of one move, or the reason it cannot be used."""
        if move_key not in self.cmd:
            return np.empty(0), np.empty((0, 6)), "move key missing from timeline_command.npz"
        c = np.asarray(self.cmd[move_key], dtype=float)
        if c.ndim != 2 or c.shape[0] < 3:
            return np.empty(0), np.empty((0, 6)), "fewer than 3 ticks"
        keep = np.concatenate([[True], np.diff(c[:, 0]) > DUPLICATE_TICK_S])
        c = c[keep]
        t = c[:, 0]
        # J1: the nearest j1.npz sample within 15 ms (part1_real_legs.py's rule)
        index = np.clip(np.searchsorted(self.j1_t, t), 0, self.j1_t.size - 1)
        previous = np.clip(index - 1, 0, self.j1_t.size - 1)
        pick = np.where(np.abs(self.j1_t[previous] - t) < np.abs(self.j1_t[index] - t), previous, index)
        j1 = np.where(np.abs(self.j1_t[pick] - t) < J1_MATCH_S, self.j1_target[pick], np.nan)
        # WHY: j1.npz is logged from each move's second tick, so a leg's leading ticks have no J1 sample; they take
        # the leg's first matched target (J1 is still there). A gap anywhere else drops the leg.
        matched = np.flatnonzero(np.isfinite(j1))
        if matched.size:
            j1[: matched[0]] = j1[matched[0]]
        # the wrist: linear in time, only inside the wrist trace's span
        covered = (t >= self.w_t[0] - 1e-6) & (t <= self.w_t[-1] + 1e-6)
        board = np.column_stack([np.where(covered, np.interp(t, self.w_t, self.w_cmd[:, k]), np.nan) for k in range(3)])
        q = arm_to_bench(j1, c[:, 1], c[:, 2], wrist_to_joint(board, self.maps))
        if c.shape[0] < 3:
            return np.empty(0), np.empty((0, 6)), "fewer than 3 ticks"
        if not np.isfinite(q).all():
            missing = [FIVEBAR_JOINTS[j] for j in range(6) if not np.isfinite(q[:, j]).all()]
            return t - t[0], q, f"command samples missing for {', '.join(missing)}"
        ranges = joint_ranges()
        outside = [FIVEBAR_JOINTS[j] for j in range(6)
                   if (q[:, j] < ranges[j, 0]).any() or (q[:, j] > ranges[j, 1]).any()]
        if outside:
            return t - t[0], q, f"outside the model's joint range: {', '.join(outside)}"
        if not np.isfinite(tool_position(q)).all():
            return t - t[0], q, "the loop does not close"
        return t - t[0], q, None


def dataset_legs(dataset: Path = DATASET) -> list[dict[str, Any]]:
    """The dataset's 129 named-run legs (holds excluded), in its order."""
    document = json.loads((dataset / "part1_real_legs.json").read_text())
    return [leg for run in document["runs"] for leg in run["legs"] if leg.get("named_run") and leg["kind"] != "hold"]


def load_real_legs(dataset: Path = DATASET, root: Path = RUNS_ROOT) -> tuple[list[RealLeg], list[dict[str, Any]]]:
    """(the legs that convert and replay, the dropped ones with their reasons)."""
    legs, dropped = [], []
    folders: dict[str, _Folder] = {}
    for entry in dataset_legs(dataset):
        run = entry["run"]
        if run not in folders:
            folders[run] = _Folder(run, root)
        t, q, reason = folders[run].command(entry["move_key"])
        tcp = (entry.get("tool") or {}).get("tcp_mm") or {}
        real = {"tcp_rms_mm": tcp.get("rms"), "tcp_end_mm": tcp.get("end"), "tcp_max_mm": tcp.get("max"),
                "duration_s": entry.get("duration_s"), "ticks": entry.get("ticks"),
                "peak_pct_rated": {j.lower(): (entry["joints"].get(j) or {}).get("peak_pct_rated")
                                   for j in ("J1", "J2", "C1", "W1", "W2", "W3")}}
        if reason is not None:
            dropped.append({"run": run, "move_key": entry["move_key"], "kind": entry["kind"], "reason": reason})
            continue
        legs.append(RealLeg(run, entry["move_key"], entry["name"], entry["kind"], t, q, real))
    return legs, dropped


def export_leg_file(path: Path = LEG_FILE, dataset: Path = DATASET, root: Path = RUNS_ROOT) -> dict[str, Any]:
    """Write every replayable leg's command (float32 time and the six bench joints; no measured traces) plus the
    dataset's per-leg real-arm scalars G-track needs, and the dropped legs, to ONE compressed npz."""
    legs, dropped = load_real_legs(dataset, root)
    counts = np.array([len(leg.t) for leg in legs], dtype=np.int32)
    meta = {"schema": "robot-controllers/real-legs-1", "source": str(dataset / "part1_real_legs.json"),
            "runs_root": str(root), "dataset_total": len(dataset_legs(dataset)), "dropped": dropped,
            "conversion": "j1 = J1 target; j2 = Craig J2 - 90 deg; c1 = Craig C1 - 137.45861811322055 deg wrapped "
                          "into the model range; w = the run's homed map (docs/real_leg_sweep.md)",
            "legs": [{"run": leg.run, "move_key": leg.move_key, "name": leg.name, "kind": leg.kind, "real": leg.real}
                     for leg in legs]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, counts=counts,
                        t=np.concatenate([leg.t for leg in legs]).astype(np.float32),
                        q=np.concatenate([leg.q for leg in legs]).astype(np.float32),
                        meta=np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), dtype=np.uint8))
    return {"path": str(path), "bytes": path.stat().st_size, "legs": len(legs), "dropped": len(dropped)}


def read_leg_file(path: Path = LEG_FILE) -> tuple[list[RealLeg], list[dict[str, Any]], int]:
    """(legs, dropped, the dataset's leg total) from the leg file; time and joints come back as float64."""
    with np.load(path) as data:
        counts, t, q = data["counts"], data["t"].astype(np.float64), data["q"].astype(np.float64)
        meta = json.loads(data["meta"].tobytes().decode())
    edges = np.concatenate([[0], np.cumsum(counts)])
    legs = [RealLeg(m["run"], m["move_key"], m["name"], m["kind"], t[a:b], q[a:b], m["real"])
            for m, a, b in zip(meta["legs"], edges[:-1], edges[1:], strict=True)]
    return legs, meta["dropped"], int(meta["dataset_total"])


# ── the trajectory at a fraction of the flown speed ───────────────────────────────────────────────────────


def leg_trajectory(leg: RealLeg, fraction: float = 1.0) -> JointTrajectory:
    """The leg at `fraction` of its flown speed: t / p, positions kept, q̇ = np.gradient(q, t), q̈ = np.gradient(q̇,
    t) on the scaled clock (so q̇ · p, q̈ · p²), effort = the nominal rigid-body feed-forward."""
    p = float(fraction)
    t = np.asarray(leg.t, dtype=float) / p
    q = np.asarray(leg.q, dtype=float)
    qd = np.gradient(q, t, axis=0)
    qdd = np.gradient(qd, t, axis=0)
    effort = FivebarFeedforward("rigid_body")(q, qd, qdd)
    return JointTrajectory(t=t, joint_names=FIVEBAR_JOINTS, positions=q, velocities=qd, accelerations=qdd,
                           effort=effort)


def peak_pct_rated(leg: RealLeg, fraction: float = 1.0) -> dict[str, float]:
    """Each joint's peak |Δq / Δt| over consecutive samples (the dataset's rule) at `fraction`, as % of rated."""
    dt = np.diff(np.asarray(leg.t, dtype=float)) / float(fraction)
    rate = np.abs(np.diff(np.asarray(leg.q, dtype=float), axis=0)) / dt[:, None]
    peaks = rate.max(axis=0)
    return {joint: float(100.0 * peaks[j] / RATED_SPEED_RAD_S[j]) for j, joint in enumerate(FIVEBAR_JOINTS)}


def band_s(trajectory: JointTrajectory) -> float:
    """t_B: the first sample time after which the reference tool site stays within 25 mm (3-D) of its final
    position (`touch_sweep.sweep_band_s`'s rule)."""
    tool = tool_position(np.asarray(trajectory.positions, dtype=float))
    distance = np.linalg.norm(tool - tool[-1], axis=1)
    outside = np.flatnonzero(distance > SWEEP_BAND_M)
    t = np.asarray(trajectory.t, dtype=float)
    return float(t[0] if outside.size == 0 else t[min(outside[-1] + 1, len(t) - 1)])


def band_verticality(trajectory: JointTrajectory) -> float | None:
    """Horizontal / vertical tool travel over the band (t ≥ t_B); None when it does not move vertically."""
    t = np.asarray(trajectory.t, dtype=float)
    tool = tool_position(np.asarray(trajectory.positions, dtype=float))[t >= band_s(trajectory)]
    rise = abs(float(tool[-1, 2] - tool[0, 2]))
    return None if rise < 1e-6 else float(np.linalg.norm(tool[-1, :2] - tool[0, :2]) / rise)


def message(leg: RealLeg, fraction: float, run: str) -> JointTrajectory | CompliantJointTrajectory:
    """(a) the plain leg; (b) it wrapped with no column; (c) `soft_z_07`'s columns over the last 25 mm."""
    from robot_controllers.bench.touch import banded_message, z_joints_at

    trajectory = leg_trajectory(leg, fraction)
    if run in ("jtc_deployed", "plain"):
        return banded_message(trajectory, run, None, ())
    if run == BANDED_RUN:
        final = np.asarray(trajectory.positions[-1], dtype=float)
        return banded_message(trajectory, run, band_s(trajectory), z_joints_at(final))
    raise KeyError(f"unknown run {run!r}; known: {RUNS}")


class _OneMessage:
    def __init__(self, message: Any) -> None:
        self.message = message

    def __call__(self, start_q: np.ndarray) -> list[tuple[float, Any]]:
        return [(0.0, self.message)]


def rung(leg: RealLeg, fraction: float, run: str, input_message: Any) -> Rung:
    from robot_controllers.bench.touch import TOUCH_TIMING

    trajectory = leg_trajectory(leg, fraction)
    return Rung(
        id=f"real_leg_sweep/{leg.leg_id}|{fraction:g}x|{run}",
        title=f"Real leg {leg.name} ({leg.run}) at {fraction:g}x its flown speed, {run}",
        box=JOINT_TRAJECTORY,
        family="tracking",
        description="A real pick leg's commanded joint trajectory, time-scaled around the speed it was flown at, "
        "replayed on the five-bar twin through the layout controller (docs/real_leg_sweep.md).",
        duration_s=float(trajectory.t[-1]) + TAIL_S,
        inputs=_OneMessage(input_message),
        scene=Scene(start_q=tuple(float(v) for v in trajectory.positions[0])),
        timing=TOUCH_TIMING,
        objective="tool_p95_mm",
        params={"leg": leg.leg_id, "fraction": float(fraction), "run": run},
        plant="bam_fivebar",
    )


def run_episode(leg: RealLeg, fraction: float, run: str, input_message: Any = None) -> EpisodeLog:
    """One episode: §9.11.5's layout with the calibrated lookahead, free space, the ladder's bus, seed 0."""
    from robot_controllers.bench.loop import run_episode as run_bench_episode
    from robot_controllers.bench.touch import SEED, _calibrated_spec

    input_message = message(leg, fraction, run) if input_message is None else input_message
    return run_bench_episode(_calibrated_spec(), rung(leg, fraction, run, input_message), seed=SEED)


# ── metrics ───────────────────────────────────────────────────────────────────────────────────────────────


def claw_points(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tool site (N, 3), claw centre (N, 3)) for drive angles (N, 6)."""
    from robot_controllers.bench.touch import site_pose

    offset = np.asarray(CLAW_OFFSET_IN_SITE_M, dtype=float)
    sites, claws = np.empty((len(q), 3)), np.empty((len(q), 3))
    for i, row in enumerate(np.asarray(q, dtype=float)):
        position, rotation = site_pose(row)
        sites[i] = position
        claws[i] = position + rotation @ offset
    return sites, claws


def _p95(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 95)) if values.size else None


def _rms(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if values.size else None


def episode_metrics(log: EpisodeLog, trajectory: JointTrajectory, *, banded: bool) -> dict[str, Any]:
    """The definition's per-episode metrics (mm, degrees, shares)."""
    end = float(trajectory.t[-1])
    sent = np.asarray(log.sent_t, dtype=float)
    plant_t = np.asarray(log.t, dtype=float)
    in_motion = sent <= end + 1e-9
    reference = np.asarray(log.ref_position, dtype=float)[in_motion]
    measured = np.empty_like(reference)
    plant_q = np.asarray(log.q, dtype=float)
    for j in range(reference.shape[1]):
        measured[:, j] = np.interp(sent[in_motion], plant_t, plant_q[:, j])
    ref_site, ref_claw = claw_points(reference)
    meas_site, meas_claw = claw_points(measured)
    site_error = 1000.0 * np.linalg.norm(ref_site - meas_site, axis=1)
    claw_error = 1000.0 * np.linalg.norm(ref_claw - meas_claw, axis=1)
    joint_error = np.degrees(np.abs(reference - measured))
    metrics: dict[str, Any] = {
        "tool_p95_mm": _p95(site_error), "tool_rms_mm": _rms(site_error),
        "claw_p95_mm": _p95(claw_error), "claw_rms_mm": _rms(claw_error),
    }
    per_joint = {joint: _p95(joint_error[:, j]) for j, joint in enumerate(FIVEBAR_JOINTS)}
    metrics["joint_p95_deg"] = per_joint
    finite = [v for v in per_joint.values() if v is not None]
    metrics["joint_p95_deg_max"] = max(finite) if finite else None
    # the stop: 0.3 s after the leg's end, against the final reference
    final = np.asarray(trajectory.positions[-1], dtype=float)[None, :]
    stop_index = int(np.argmin(np.abs(plant_t - (end + STOP_AFTER_S))))
    final_site, final_claw = claw_points(final)
    stop_site, stop_claw = claw_points(plant_q[stop_index][None, :])
    metrics["stop_mm"] = float(1000.0 * np.linalg.norm(stop_site[0] - final_site[0]))
    metrics["claw_stop_mm"] = float(1000.0 * np.linalg.norm(stop_claw[0] - final_claw[0]))
    at_cap = np.asarray(log.at_cap, dtype=bool).reshape(len(plant_t), -1)
    inside = plant_t <= end + 1e-9
    metrics["cap_share"] = float(at_cap[inside].any(axis=1).mean()) if inside.any() else None
    metrics["cap_share_by_joint"] = ({joint: float(at_cap[inside, j].mean()) for j, joint in enumerate(FIVEBAR_JOINTS)}
                                     if inside.any() else None)
    metrics["leg_ticks"] = int(in_motion.sum())
    metrics["leg_s"] = end
    if banded:
        from robot_controllers.bench.touch import RAMP_S
        from robot_controllers.bench.touch_sweep import tool_p95_outside_band_mm

        t_band = band_s(trajectory)
        metrics["band_s"] = t_band
        metrics["outside_band_p95_mm"] = tool_p95_outside_band_mm(log, t_band)
        band_ticks = sent[in_motion] >= t_band - RAMP_S
        metrics["inside_band_p95_mm"] = _p95(site_error[band_ticks]) if band_ticks.any() else None
        rest = plant_t >= plant_t[-1] - REST_WINDOW_S
        rest_z = float(np.mean(np.asarray(log.tool_pos, dtype=float)[rest, 2]))
        metrics["rest_above_plan_mm"] = float(1000.0 * (rest_z - final_site[0, 2]))
    return metrics


def flags(metrics: Mapping[str, Any], diverged: bool) -> dict[str, bool]:
    share = metrics.get("cap_share")
    return {"saturated": bool(share is not None and share > SATURATED_SHARE),
            "too_short": bool(metrics.get("leg_ticks", 0) < TOO_SHORT_TICKS),
            "diverged": bool(diverged)}


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return None if not math.isfinite(value) else float(f"{value:.6g}")
    if isinstance(value, np.integer):
        return int(value)
    return value


def runs_for(leg: RealLeg) -> tuple[str, ...]:
    return RUNS if leg.kind == BANDED_KIND else RUNS[:2]


def run_group(leg: RealLeg, fraction: float) -> list[dict[str, Any]]:
    """Every run of one leg at one fraction, (a) first: (b)'s parity is counted against (a)'s log."""
    trajectory = leg_trajectory(leg, fraction)
    peaks = peak_pct_rated(leg, fraction)
    banded = leg.kind == BANDED_KIND
    rows, jtc_log = [], None
    for run in runs_for(leg):
        started = time.perf_counter()
        log = run_episode(leg, fraction, run)
        metrics = episode_metrics(log, trajectory, banded=banded)
        if run == "jtc_deployed":
            jtc_log = log
        if run == "plain":
            metrics["command_mismatch_ticks"] = command_mismatch_ticks(log, jtc_log)
        diverged = bool(log.event_times("diverged"))
        metrics["peak_pct_rated"] = peaks
        row = {"leg": leg.leg_id, "run_folder": leg.run, "move_key": leg.move_key, "name": leg.name,
               "kind": leg.kind, "fraction": float(fraction), "controller": run,
               "key": f"{leg.leg_id}|{fraction:g}x|{run}", "metrics": metrics, "flags": flags(metrics, diverged),
               "events": [e for e in log.events if e.get("kind") in ("abort", "diverged", "refused")],
               "wall_s": time.perf_counter() - started}
        if banded:
            row["band_verticality"] = band_verticality(trajectory)
        rows.append(_clean(row))
    return rows


# ── the study: tasks, streaming, the ledger ───────────────────────────────────────────────────────────────


def middle_legs(legs: Sequence[RealLeg]) -> list[RealLeg]:
    """The middle rung's 5 legs: the first leg of each of the five largest groups."""
    counts = {kind: sum(1 for leg in legs if leg.kind == kind) for kind in GROUPS}
    largest = sorted((k for k in GROUPS if counts[k]), key=lambda k: -counts[k])[:5]
    return [next(leg for leg in legs if leg.kind == kind) for kind in largest]


_WORKER_LEGS: dict[str, RealLeg] = {}


def _worker_init(leg_file: str | None = None) -> None:
    global _WORKER_LEGS
    legs, _, _ = read_leg_file(Path(leg_file) if leg_file else LEG_FILE)
    _WORKER_LEGS = {leg.leg_id: leg for leg in legs}


def _task(task: tuple[str, float]) -> list[dict[str, Any]]:
    leg_id, fraction = task
    try:
        return run_group(_WORKER_LEGS[leg_id], fraction)
    except Exception as error:  # a failed group is a row, not a crashed study
        return [{"leg": leg_id, "fraction": fraction, "error": f"{type(error).__name__}: {error}"}]


def run_study(tasks: Sequence[tuple[str, float]], stream: Path, *, workers: int = 1,
              leg_file: Path = LEG_FILE) -> None:
    """Run (leg_id, fraction) groups, appending each group's rows to `stream` (JSONL) as it finishes; groups already
    in `stream` are skipped (resumable)."""
    done = set()
    if stream.exists():
        for line in stream.read_text().splitlines():
            row = json.loads(line)
            done.add((row["leg"], float(row["fraction"])))
    todo = [task for task in tasks if (task[0], float(task[1])) not in done]
    stream.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with stream.open("a") as out:
        if workers <= 1:
            _worker_init(str(leg_file))
            results: Iterable[list[dict[str, Any]]] = map(_task, todo)
            pool = None
        else:
            import multiprocessing

            pool = multiprocessing.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(str(leg_file),),
                                                                 maxtasksperchild=50)
            results = pool.imap_unordered(_task, todo)
        try:
            for count, rows in enumerate(results, 1):
                for row in rows:
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                out.flush()
                if count % 10 == 0 or count == len(todo):
                    print(f"{count}/{len(todo)} groups, {time.time() - started:.0f} s", flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


AGG_METRICS = ("tool_p95_mm", "tool_rms_mm", "claw_p95_mm", "claw_rms_mm", "stop_mm", "claw_stop_mm",
               "joint_p95_deg_max", "cap_share", "leg_ticks", "outside_band_p95_mm", "inside_band_p95_mm",
               "rest_above_plan_mm")


def aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """n, flagged counts, and per metric the median and p95 over the unflagged rows."""
    clean = [r for r in rows if not any(r["flags"].values())]
    out: dict[str, Any] = {"n": len(rows), "n_clean": len(clean),
                           "saturated": sum(r["flags"]["saturated"] for r in rows),
                           "too_short": sum(r["flags"]["too_short"] for r in rows),
                           "diverged": sum(r["flags"]["diverged"] for r in rows)}
    for name in AGG_METRICS:
        values = [r["metrics"][name] for r in clean if r["metrics"].get(name) is not None]
        if values:
            out[name] = {"median": _median(values), "p95": _pct(values, 95)}
    return out


def summarize(rows: Sequence[Mapping[str, Any]], legs: Sequence[RealLeg]) -> dict[str, Any]:
    """Per fraction × controller (and × group) aggregates, the three gates, peak % of rated per fraction."""
    good = [r for r in rows if "error" not in r]
    fractions = sorted({float(r["fraction"]) for r in good})
    by: dict[str, Any] = {}
    by_group: dict[str, Any] = {}
    for fraction in fractions:
        key = f"{fraction:g}"
        by[key], by_group[key] = {}, {}
        for run in RUNS:
            subset = [r for r in good if r["fraction"] == fraction and r["controller"] == run]
            if subset:
                by[key][run] = aggregate(subset)
                by_group[key][run] = {kind: aggregate([r for r in subset if r["kind"] == kind])
                                      for kind in GROUPS if any(r["kind"] == kind for r in subset)}
    # G-parity
    plain = [r for r in good if r["controller"] == "plain"]
    parity = {f"{f:g}": {"passed": sum(r["metrics"].get("command_mismatch_ticks") == 0 for r in plain
                                       if r["fraction"] == f),
                         "total": sum(1 for r in plain if r["fraction"] == f)} for f in fractions}
    parity["all"] = {"passed": sum(v["passed"] for v in parity.values()), "total": sum(v["total"] for v in parity.values())}
    # G-track: (a) at 1.0 beside the real arm on the same legs
    a1 = {r["leg"]: r for r in good if r["controller"] == "jtc_deployed" and r["fraction"] == 1.0}
    real = {leg.leg_id: leg.real for leg in legs}
    same = [leg_id for leg_id in a1 if real.get(leg_id, {}).get("tcp_rms_mm") is not None]
    clean_same = [leg_id for leg_id in same if not any(a1[leg_id]["flags"].values())]
    track = {
        "legs": len(same), "legs_clean": len(clean_same),
        "bench_claw_rms_mm_median": _median([a1[i]["metrics"]["claw_rms_mm"] for i in clean_same]),
        "bench_claw_stop_mm_median": _median([a1[i]["metrics"]["claw_stop_mm"] for i in clean_same]),
        "bench_tool_rms_mm_median": _median([a1[i]["metrics"]["tool_rms_mm"] for i in clean_same]),
        "bench_tool_p95_mm_median": _median([a1[i]["metrics"]["tool_p95_mm"] for i in clean_same]),
        "real_tcp_rms_mm_median": _median([real[i]["tcp_rms_mm"] for i in clean_same]),
        "real_tcp_end_mm_median": _median([real[i]["tcp_end_mm"] for i in clean_same]),
        "real_tcp_rms_mm_median_all_129": REAL_TCP_RMS_MEDIAN_MM,
        "real_tcp_end_mm_median_all_129": REAL_TCP_END_MEDIAN_MM,
        "per_group": {},
    }
    for kind in GROUPS:
        ids = [i for i in clean_same if a1[i]["kind"] == kind]
        if ids:
            track["per_group"][kind] = {
                "legs": len(ids),
                "bench_claw_rms_mm_median": _median([a1[i]["metrics"]["claw_rms_mm"] for i in ids]),
                "bench_claw_stop_mm_median": _median([a1[i]["metrics"]["claw_stop_mm"] for i in ids]),
                "real_tcp_rms_mm_median": _median([real[i]["tcp_rms_mm"] for i in ids]),
                "real_tcp_end_mm_median": _median([real[i]["tcp_end_mm"] for i in ids])}
    # G-band: (c) outside the band within 10 % of (a)'s, same leg and fraction
    jtc = {(r["leg"], r["fraction"]): r for r in good if r["controller"] == "jtc_deployed"}
    band: dict[str, Any] = {}
    for fraction in fractions:
        banded = [r for r in good if r["controller"] == BANDED_RUN and r["fraction"] == fraction]
        passed, total, inside_c, inside_a, rest_c, rest_a, worst = 0, 0, [], [], [], [], None
        for r in banded:
            a = jtc.get((r["leg"], fraction))
            mine = r["metrics"].get("outside_band_p95_mm")
            theirs = None if a is None else a["metrics"].get("outside_band_p95_mm")
            total += 1
            if mine is not None and theirs is not None and mine <= G_BAND_FACTOR * theirs:
                passed += 1
            if mine is not None and theirs is not None and theirs > 0:
                ratio = mine / theirs
                worst = ratio if worst is None or ratio > worst else worst
            if any(r["flags"].values()) or (a is not None and any(a["flags"].values())):
                continue
            for target, source, name in ((inside_c, r, "inside_band_p95_mm"), (inside_a, a, "inside_band_p95_mm"),
                                         (rest_c, r, "rest_above_plan_mm"), (rest_a, a, "rest_above_plan_mm")):
                if source is not None and source["metrics"].get(name) is not None:
                    target.append(source["metrics"][name])
        band[f"{fraction:g}"] = {"passed": passed, "total": total, "worst_ratio": worst,
                                 "inside_band_p95_mm_median": {"soft_z_07": _median(inside_c), "jtc_deployed": _median(inside_a)},
                                 "rest_above_plan_mm_median": {"soft_z_07": _median(rest_c), "jtc_deployed": _median(rest_a)}}
    # peak joint speed as % of rated, per fraction (over the replayed legs)
    peaks: dict[str, Any] = {}
    for fraction in fractions:
        table = [peak_pct_rated(leg, fraction) for leg in legs]
        peaks[f"{fraction:g}"] = {joint: {"median": _median([p[joint] for p in table]),
                                          "max": float(max(p[joint] for p in table))} for joint in FIVEBAR_JOINTS}
    return {"by_fraction": by, "by_fraction_group": by_group, "g_parity": parity, "g_track": track, "g_band": band,
            "peak_pct_rated": peaks, "errors": [r for r in rows if "error" in r]}


def definition() -> dict[str, Any]:
    return {
        "doc": "docs/real_leg_sweep.md",
        "dataset": str(DATASET / "part1_real_legs.json"),
        "runs_root": str(RUNS_ROOT),
        "named_runs": list(NAMED_RUNS),
        "groups": list(GROUPS),
        "fractions": list(FRACTIONS),
        "controllers": {"jtc_deployed": "plain JointTrajectory, deployed board gains",
                        "plain": "CompliantJointTrajectory.plain(leg), no column",
                        "soft_z_07": "descent legs only: stiffness x0.7, damping x sqrt(0.7) on the lever-rule joints "
                                     "over the last 25 mm (60 ms ramp), free space"},
        "layout": "bench.touch._calibrated_spec(): layout_spec(trajectory, trajectory, board_gains, board, "
                  "TOUCH_LOOKAHEAD_MS, secant_mid_ff, arm=bam_fivebar)",
        "conversion": {"j2": "Craig J2 - 90 deg", "c1": "Craig C1 - 137.45861811322055 deg, wrapped into the model range",
                       "wrist": "run's own maps.wrist: sign*(board-zero)+joint_at_zero", "j1": "j1.npz target_rad within 15 ms"},
        "claw_offset_in_site_m": list(CLAW_OFFSET_IN_SITE_M),
        "rated_speed_rad_s": list(RATED_SPEED_RAD_S),
        "tail_s": TAIL_S, "stop_after_s": STOP_AFTER_S, "rest_window_s": REST_WINDOW_S,
        "flags": {"saturated": f"cap_share > {SATURATED_SHARE}", "too_short": f"leg_ticks < {TOO_SHORT_TICKS}",
                  "diverged": "a diverged event"},
        "gates": {"G-parity": "plain's command_mismatch_ticks == 0 vs jtc_deployed, every leg and fraction",
                  "G-track": "at 1.0, jtc_deployed median claw_rms_mm / claw_stop_mm beside the real arm's TCP RMS / end "
                             "on the same legs (comparison)",
                  "G-band": f"soft_z_07 outside_band_p95_mm <= {G_BAND_FACTOR} x jtc_deployed's, same leg and fraction"},
    }


def build_ledger(stream: Path, *, run_id: str, wall_s: float | None, dropped: Sequence[Mapping[str, Any]],
                 legs: Sequence[RealLeg], total: int, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rows = [json.loads(line) for line in stream.read_text().splitlines()]
    order = {(leg.leg_id): i for i, leg in enumerate(legs)}
    rows.sort(key=lambda r: (order.get(r["leg"], 10**6), float(r["fraction"]), RUNS.index(r["controller"])
                             if r.get("controller") in RUNS else 9))
    return _clean({
        "schema": SCHEMA,
        "generated": {"run_id": run_id, "wall_s": wall_s, "episodes": sum(1 for r in rows if "error" not in r),
                      "groups_failed": sum(1 for r in rows if "error" in r), **(extra or {})},
        "definition": definition(),
        # WHY counted from the rows (Codex audit, 2026-12-02): a stage that replays 5 legs was labelled with the whole
        # file's 129, because `legs` is the inventory the CLI passes in, not what this ledger's rows cover
        "legs": {"dataset_total": total, "in_file": len(legs),
                 "replayed": len({row["leg"] for row in rows if "error" not in row}), "dropped": list(dropped),
                 "by_group": {kind: len({row["leg"] for row in rows if "error" not in row and row.get("kind") == kind})
                              for kind in GROUPS}},
        "rows": rows,
        "summary": summarize(rows, legs),
    })


def provenance() -> dict[str, Any]:
    import platform
    import subprocess

    root = Path(__file__).resolve().parents[3]

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return ""

    return {"commit": git("rev-parse", "--short=12", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "src")),
            "host": platform.node(), "python": platform.python_version(), "date": time.strftime("%Y-%m-%d"),
            "load_average_1m": os.getloadavg()[0]}
