"""Force-limited Z: an exploration beside the frozen touch ladder (docs/force_limited_z.md, written before it ran).

    python -m robot_controllers.bench.touch_explore run --stage middle --out <dir> [--workers 3]
    python -m robot_controllers.bench.touch_explore run --stage full --out <dir> --workers 3 [--traces]
    python -m robot_controllers.bench.touch_explore ledger --out <dir>      # -> results/force_limited_z/results.json
    python -m robot_controllers.bench.touch_explore traces --out <dir>      # -> results/force_limited_z/traces_compare.npz

Zach, 2026-12-02: "you'd be a spring almost going down, and then at a certain point, if it doesn't move, then I would
just stop pushing ... position slip ... maximum force basically on the spring"; "I would start to decelerate slightly
as I go in"; "if you just drop and the gearbox is limp, then what happens"; "if you're going slow, shouldn't you have
feed forward that should basically run for a lot of that stuff?"

Everything the frozen study defines (poses, scenes, band, contact law, host and bus, the real watch and its lift,
the lookahead layout, IK, metrics, gates) is imported from `bench.touch` and not changed; this module adds controllers,
a friction feed-forward, a decelerating approach, a host-side position-slip filter and its own ledger.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import functools
import json
import math
import os
import platform
import socket
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.trajectory import CompliantJointTrajectory, JointTrajectory

from robot_controllers.bench import touch
from robot_controllers.bench.fivebar import (
    FIVEBAR_GEAR_RATINGS,
    FIVEBAR_JOINTS,
    FIVEBAR_TRUTH,
    FivebarFeedforward,
    fivebar_board_config,
    tool_position,
)
from robot_controllers.bench.types import EpisodeLog, judge

SCHEMA = "robot-controllers/force-limited-z-1"
DEFINITION_DOC = "docs/force_limited_z.md"

# ── what the exploration is ────────────────────────────────────────────────────────────────────────────────

CONTROLLERS: tuple[str, ...] = (
    "stiff_today", "soft_z_07", "soft_z_05", "limp_z",
    "torque_limit_z_5", "torque_limit_z_10", "position_slip_z_5", "position_slip_z_10",
)
DISPLAY_NAMES: dict[str, str] = {
    "stiff_today": "Stiff (today's gains)",
    "soft_z_07": "Soft Z x0.7 near contact",
    "soft_z_05": "Soft Z x0.5 near contact",
    "limp_z": "Limp Z near contact (damping and feed-forward only)",
    "torque_limit_z_5": "Force-limited Z, 5 N (torque limit on the boards)",
    "torque_limit_z_10": "Force-limited Z, 10 N (torque limit on the boards)",
    "position_slip_z_5": "Position slip, 5 N (the host pulls the target back)",
    "position_slip_z_10": "Position slip, 10 N (the host pulls the target back)",
}
SOFT_FACTORS: dict[str, float] = {"soft_z_07": 0.7, "soft_z_05": 0.5, "limp_z": 0.0}
FORCE_LIMIT_N: dict[str, float] = {"torque_limit_z_5": 5.0, "torque_limit_z_10": 10.0,
                                   "position_slip_z_5": 5.0, "position_slip_z_10": 10.0}
FEEDFORWARDS: tuple[str, ...] = ("rigid_body", "rigid_body_coulomb")
PROFILES: tuple[str, ...] = ("cruise", "decel")
# the 17 variants (controller, feed-forward, profile), in this order
VARIANTS: tuple[tuple[str, str, str], ...] = (
    *((c, "rigid_body", "cruise") for c in CONTROLLERS),
    *((c, "rigid_body_coulomb", "cruise") for c in
      ("stiff_today", "soft_z_07", "soft_z_05", "torque_limit_z_10", "position_slip_z_10")),
    *((c, "rigid_body", "decel") for c in ("stiff_today", "soft_z_07", "torque_limit_z_10", "position_slip_z_10")),
)
SCENES: tuple[str, ...] = ("free", "belt", "item_early")
POSES: tuple[str, ...] = touch.TOUCH_POSES
SPEEDS_MM_S: tuple[float, ...] = (50.0, 100.0, 200.0)
REACTIONS: tuple[str, ...] = touch.REACTIONS  # ("none", "watch_lift")
BELT_STIFFNESS_N_MM = 20.0
# the position slip (CRISP's error clip on z)
SLIP_LATCH_TICKS = 5
SLIP_DLS_DAMPING = 1e-6
SLIP_NEWTON_STEPS = 3
SLIP_TOLERANCE_M = 1e-5
LEVER_STEP_RAD = 1e-6
# the traces
TRACE_BEFORE_S = 0.3
TRACE_AFTER_S = 0.9
TRACE_SCENES = ("belt", "item_early")
TRACE_SPEEDS = (100.0, 200.0)
TRACE_POSES = ("R1", "R2")
TRACE_EXTRA = (("soft_z_07", "rigid_body_coulomb", "cruise"), ("torque_limit_z_10", "rigid_body_coulomb", "cruise"))
TRACE_MANTISSA_BITS = 13  # float32 rounded to 13 of 23 mantissa bits (~4 significant digits) so 160 traces fit 4 MB
SETTLED_FROM_S = 0.3  # press_settled_n: the median force over [touch + 0.3, touch + 0.5] s (added after the middle rung)
SETTLED_TO_S = 0.5
CHATTER_BEFORE_S = 0.05
CHATTER_AFTER_S = 0.5
LEDGER_DIGITS = 6


@dataclass(frozen=True)
class ExploreEpisode:
    controller: str
    ff: str
    profile: str
    scene: str
    speed_mm_s: float
    pose: str
    reaction: str

    @property
    def variant(self) -> str:
        return f"{self.controller}|{self.ff}|{self.profile}"

    @property
    def stiffness_n_mm(self) -> float | None:
        return None if self.scene == "free" else BELT_STIFFNESS_N_MM

    @property
    def key(self) -> str:
        stiffness = "-" if self.scene == "free" else f"{BELT_STIFFNESS_N_MM:g}N/mm"
        return f"{self.variant}|{self.scene}|{self.speed_mm_s:g}mm/s|{stiffness}|{self.pose}|{self.reaction}"

    def frozen(self) -> touch.TouchEpisode:
        """The frozen study's episode with the same scene, speed, pose and reaction (its scene, rung and gates)."""
        return touch.TouchEpisode("jtc_deployed", self.scene, float(self.speed_mm_s), self.stiffness_n_mm, self.pose,
                                  self.reaction)


def episodes() -> list[ExploreEpisode]:
    """All 765: variant → scene → pose → speed → reaction (free: none only)."""
    out = []
    for controller, ff, profile in VARIANTS:
        for scene in SCENES:
            for pose in POSES:
                for speed in SPEEDS_MM_S:
                    for reaction in (("none",) if scene == "free" else REACTIONS):
                        out.append(ExploreEpisode(controller, ff, profile, scene, speed, pose, reaction))
    return out


def middle_rung() -> list[ExploreEpisode]:
    """The 30 episodes run (and looked at) before the full run (docs/force_limited_z.md "Middle rung")."""
    out = [ExploreEpisode(c, f, p, "item_early", 100.0, "R2", "watch_lift") for c, f, p in VARIANTS]
    out += [ExploreEpisode(c, f, "cruise", "free", 100.0, "R1", "none") for c, f in (
        ("stiff_today", "rigid_body"), ("stiff_today", "rigid_body_coulomb"), ("soft_z_05", "rigid_body"),
        ("soft_z_05", "rigid_body_coulomb"), ("limp_z", "rigid_body"), ("position_slip_z_5", "rigid_body"))]
    out += [ExploreEpisode(c, "rigid_body", p, "belt", 100.0, "R2", "watch_lift") for c, p in (
        ("stiff_today", "cruise"), ("stiff_today", "decel"), ("limp_z", "cruise"), ("torque_limit_z_10", "cruise"),
        ("position_slip_z_10", "cruise"))]
    out += [ExploreEpisode("stiff_today", "rigid_body", "cruise", "belt", 50.0, "R1", "none"),
            ExploreEpisode("stiff_today", "rigid_body", "cruise", "item_early", 200.0, "R2", "watch_lift")]
    return out


def traced(episode: ExploreEpisode) -> bool:
    """Whether the episode's trace goes into traces_compare.npz."""
    if episode.scene not in TRACE_SCENES or episode.speed_mm_s not in TRACE_SPEEDS or episode.pose not in TRACE_POSES:
        return False
    return (episode.ff, episode.profile) == ("rigid_body", "cruise") or (
        (episode.controller, episode.ff, episode.profile) in TRACE_EXTRA)


# ── kinematics: the tip, its lever, its stiffness ─────────────────────────────────────────────────────────


def tip_height_m(q: Any) -> float:
    """The claw tip sphere's lowest point (world z, m) at drive angles q."""
    q = np.asarray(q, dtype=float)
    return float(touch.tip_z_m(q[None, :], [tool_position(q)[2]])[0])


def tip_lever(q: Any) -> np.ndarray:
    """L = ∂z_tip/∂q (m/rad), six drives, central differences of 1e-6 rad."""
    q = np.asarray(q, dtype=float)
    out = np.zeros(len(q))
    for j in range(len(q)):
        step = np.zeros(len(q))
        step[j] = LEVER_STEP_RAD
        out[j] = (tip_height_m(q + step) - tip_height_m(q - step)) / (2.0 * LEVER_STEP_RAD)
    return out


@functools.lru_cache(maxsize=8)
def pose_lever(pose: str) -> tuple[float, ...]:
    return tuple(float(v) for v in tip_lever(touch.touch_pose(pose).grasp_q))


@functools.lru_cache(maxsize=8)
def tip_stiffness_n_m(pose: str) -> float:
    """K_z = 1 / (L K_q⁻¹ Lᵀ) at the pose's grasp, K_q = diag(deployed kp), all six drives."""
    lever = np.asarray(pose_lever(pose))
    kp = np.asarray(fivebar_board_config().kp_nm_rad, dtype=float)
    return float(1.0 / np.sum(lever**2 / kp))


def static_bind_force_n(pose: str, force_limit_n: float) -> dict[str, float | None]:
    """Per drive: the static downward press F (N) at which |g − L·F| reaches the torque-limit cell b = min(cap, |g| +
    coulomb + |L|·F_max) at the grasp with gravity feed-forward (None when it never does for F ≥ 0)."""
    q = np.asarray(touch.touch_pose(pose).grasp_q, dtype=float)
    gravity = FivebarFeedforward("gravity")(q, np.zeros(6), np.zeros(6))
    lever = np.asarray(pose_lever(pose))
    caps = np.asarray(fivebar_board_config().torque_cap_nm, dtype=float)
    out: dict[str, float | None] = {}
    for j, joint in enumerate(FIVEBAR_JOINTS):
        cell = min(caps[j], abs(gravity[j]) + FIVEBAR_TRUTH.coulomb_nm[j] + abs(lever[j]) * force_limit_n)
        # the motor's static torque under a press F (up on the tip): g − L·F; it reaches ±cell at F = (g ∓ cell) / L
        if abs(lever[j]) < 1e-9:
            out[joint] = None
            continue
        roots = [(gravity[j] - cell) / lever[j], (gravity[j] + cell) / lever[j]]
        positive = [float(r) for r in roots if r >= 0.0]
        out[joint] = min(positive) if positive else None
    return out


# ── the nominal: profile and feed-forward ─────────────────────────────────────────────────────────────────


def decel_segments(pose: touch.TouchPose, speed_mm_s: float) -> tuple[tuple, ...]:
    """`decel`: hold at hover; the frozen blend 0 → v to the band top; one quintic v → 0 over the band to G exactly."""
    v = speed_mm_s / 1000.0
    surface = np.asarray(pose.grasp_position_m, dtype=float)
    up = np.array([0.0, 0.0, 1.0])
    hover, band = surface + touch.HOVER_ABOVE_M * up, surface + touch.BAND_ABOVE_M * up
    return (
        ("hold", hover, touch.FIRST_HOLD_S),
        ("blend", hover, band, 0.0, v, 2.0 * (touch.HOVER_ABOVE_M - touch.BAND_ABOVE_M) / v),
        # WHY: Zach's "I would start to decelerate slightly as I go in": at rest exactly on the planned surface
        ("blend", band, surface, v, 0.0, 2.0 * touch.BAND_ABOVE_M / v),
        ("hold", surface, touch.END_HOLD_S),
    )


@functools.lru_cache(maxsize=64)
def nominal(pose_name: str, profile: str, speed_mm_s: float, ff: str) -> JointTrajectory:
    """The plain trajectory: `cruise` + `rigid_body` is the frozen study's own (`touch.nominal_trajectory`); `decel`
    the same IK and sampling on `decel_segments`; `rigid_body_coulomb` refills the effort column."""
    if profile == "cruise":
        base = touch.nominal_trajectory(pose_name, "descent", float(speed_mm_s))
    elif profile == "decel":
        pose = touch.touch_pose(pose_name)
        t, points, velocities = touch.sample_path(decel_segments(pose, float(speed_mm_s)))
        q = np.zeros((len(t), len(FIVEBAR_JOINTS)))
        qd = np.zeros_like(q)
        seed = np.asarray(pose.hover_q, dtype=float)
        for index in range(len(t)):
            q[index] = seed = touch.solve_pose(points[index], pose.rotation, seed)
            if np.any(velocities[index]):
                twist = np.concatenate([velocities[index], np.zeros(3)])
                qd[index] = np.linalg.solve(touch.pose_jacobian(q[index]), twist)
        qdd = np.gradient(qd, t, axis=0, edge_order=2)
        base = JointTrajectory(t=t, joint_names=FIVEBAR_JOINTS, positions=q, velocities=qd, accelerations=qdd,
                               effort=FivebarFeedforward("rigid_body")(q, qd, qdd))
    else:
        raise KeyError(f"unknown profile {profile!r}; known: {PROFILES}")
    if ff == "rigid_body":
        return base
    if ff != "rigid_body_coulomb":
        raise KeyError(f"unknown feed-forward {ff!r}; known: {FEEDFORWARDS}")
    # WHY: Zach's "if you're going slow, shouldn't you have feed forward that should basically run for a lot of
    # that stuff?": the friction the rigid-body model leaves out, fed forward along the reference velocity
    effort = FivebarFeedforward("rigid_body_coulomb")(np.asarray(base.positions), np.asarray(base.velocities),
                                                      np.asarray(base.accelerations))
    return JointTrajectory(t=base.t, joint_names=base.joint_names, positions=base.positions,
                           velocities=base.velocities, accelerations=base.accelerations, effort=effort)


def episode_nominal(episode: ExploreEpisode) -> JointTrajectory:
    return nominal(episode.pose, episode.profile, float(episode.speed_mm_s), episode.ff)


def planned_end_z_m(episode: ExploreEpisode) -> float:
    """The nominal's final tool-site z: G − 10 mm (cruise) or G (decel)."""
    return float(tool_position(np.asarray(episode_nominal(episode).positions)[-1])[2])


def planned_contact_s(episode: ExploreEpisode) -> float:
    """When the reference meets the planned obstacle (the tool site at G, or at G + 20 mm for the item): the frozen
    value for `cruise`; for `decel` the first nominal sample at or below it, interpolated."""
    if episode.profile == "cruise":
        return touch.planned_contact_s(episode.frozen())
    path = episode_nominal(episode)
    z = tool_position(np.asarray(path.positions))[:, 2]
    level = touch.touch_pose(episode.pose).grasp_position_m[2] + (
        touch.ITEM_HEIGHT_M if episode.scene == "item_early" else 0.0)
    t = np.asarray(path.t, dtype=float)
    below = np.nonzero(z <= level + 1e-9)[0]
    if below.size == 0:
        return float(t[-1])
    k = int(below[0])
    if k == 0:
        return float(t[0])
    return float(np.interp(level, [z[k], z[k - 1]], [t[k], t[k - 1]]))


# ── the controllers' messages ─────────────────────────────────────────────────────────────────────────────


def message(episode: ExploreEpisode) -> JointTrajectory | CompliantJointTrajectory:
    """The controller's input: the plain nominal (stiff_today, position slip: the slip is host-side), or a
    `CompliantJointTrajectory` with its columns over the frozen band."""
    path = episode_nominal(episode)
    controller = episode.controller
    if controller == "stiff_today" or controller.startswith("position_slip"):
        return path
    board = fivebar_board_config()
    band = touch.band_time_s(episode.speed_mm_s)
    times = np.asarray(path.t, dtype=float)
    n, joints = len(times), len(FIVEBAR_JOINTS)
    z = touch.z_joints(episode.pose)
    if controller in SOFT_FACTORS:
        f = touch.stiffness_factor(times, band, SOFT_FACTORS[controller])
        stiffness = np.full((n, joints), np.nan)
        damping = np.full((n, joints), np.nan)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in z:
                stiffness[:, j] = board.kp_nm_rad[j] * f
                # limp: "damping stays at the deployed value"; soft: the joint's damping ratio kept (round 2)
                damping[:, j] = board.kd_nm_s_rad[j] * (1.0 if controller == "limp_z" else np.sqrt(f))
        return CompliantJointTrajectory(trajectory=path, stiffness=stiffness, damping=damping)
    if controller.startswith("torque_limit"):
        share = touch.ramp_share(times, band)
        effort = np.abs(np.asarray(path.effort, dtype=float))
        lever = np.abs(np.asarray(pose_lever(episode.pose)))
        coulomb = np.asarray(FIVEBAR_TRUTH.coulomb_nm, dtype=float)
        caps = np.asarray(board.torque_cap_nm, dtype=float)
        # WHY: the brief's "the spring is as stiff as today until the tool would push harder than F_max, then the
        # boards saturate": |feed-forward| + friction + the lever's share of F_max, on every drive
        banded = np.minimum(caps, effort + coulomb + lever * FORCE_LIMIT_N[controller])
        max_effort = caps + share[:, None] * (banded - caps)
        return CompliantJointTrajectory(trajectory=path, max_effort=max_effort)
    raise KeyError(f"unknown controller {controller!r}; known: {CONTROLLERS}")


# ── the position slip: a host-side filter on the command ──────────────────────────────────────────────────


class PositionSlip:
    """CRISP's error clip on z (docs/force_limited_z.md): from the band top until a reaction replaces the input, a
    command whose tip height is more than e_max = F_max / K_z below the measured tip's is pulled up along z (damped
    least squares over the z joints) to exactly e_max below, with the z joints' velocity 0; after 5 clipped ticks in a
    row it latches and holds that tick's slipped target (velocity 0 on every joint)."""

    def __init__(self, pose: str, force_limit_n: float, band_s: float) -> None:
        self.pose = pose
        self.force_limit_n = float(force_limit_n)
        self.band_s = float(band_s)
        self.k_z_n_m = tip_stiffness_n_m(pose)
        self.e_max_m = self.force_limit_n / self.k_z_n_m
        z = touch.z_joints(pose)
        self.mask = np.array([joint in z for joint in FIVEBAR_JOINTS])
        self.active = True
        self.run = 0
        self.clipped_ticks = 0
        self.latched: np.ndarray | None = None
        self.latched_t: float | None = None

    def filter(self, t: float, command: Any, measured_q: np.ndarray) -> Any:
        if not self.active or t < self.band_s - 1e-9:
            return command
        if self.latched is not None:
            return command.replace(position=self.latched.copy(), velocity=np.zeros(len(self.latched)))
        q_cmd = np.asarray(command.position, dtype=float).copy()
        target = tip_height_m(measured_q) - self.e_max_m
        z_cmd = tip_height_m(q_cmd)
        if z_cmd >= target:
            self.run = 0
            return command
        for _ in range(SLIP_NEWTON_STEPS):
            delta = target - z_cmd
            if abs(delta) < SLIP_TOLERANCE_M:
                break
            lever = tip_lever(q_cmd) * self.mask
            q_cmd = q_cmd + lever * delta / (float(lever @ lever) + SLIP_DLS_DAMPING)
            z_cmd = tip_height_m(q_cmd)
        velocity = np.asarray(command.velocity if command.velocity is not None else np.zeros(len(q_cmd)), dtype=float)
        velocity = np.where(self.mask, 0.0, velocity)
        self.run += 1
        self.clipped_ticks += 1
        if self.run >= SLIP_LATCH_TICKS:
            # WHY: Zach's "if it doesn't move, then I would just stop pushing"
            self.latched, self.latched_t = q_cmd.copy(), float(t)
            velocity = np.zeros(len(q_cmd))
        return command.replace(position=q_cmd, velocity=velocity)


class ExplorePlant(touch._FeedforwardRecordingPlant):
    """The frozen study's plant (it remembers the feed-forward sent, for the watch) that also remembers the state the
    host read, records every command actually sent (after the slip filter) and runs the slip filter when given."""

    def __init__(self) -> None:
        super().__init__()
        self.slip: PositionSlip | None = None
        self.last_read: Any = None
        self.sent_t: list[float] = []
        self.sent_position: list[np.ndarray] = []

    def read(self) -> Any:
        self.last_read = super().read()
        return self.last_read

    def write(self, command: Any, defines: Any = None) -> Any:
        if self.slip is not None and self.last_read is not None:
            command = self.slip.filter(float(command.header.stamp), command,
                                       np.asarray(self.last_read.position, dtype=float))
        self.sent_t.append(float(command.header.stamp))
        self.sent_position.append(np.asarray(command.position, dtype=float).copy())
        return super().write(command, defines)


class _SlipPlantFactory:
    """Builds an `ExplorePlant` with the episode's slip (a class, so a run pickles) and keeps the last plant built."""

    def __init__(self, slip: PositionSlip | None) -> None:
        self.slip = slip
        self.plant: ExplorePlant | None = None

    def __call__(self) -> ExplorePlant:
        self.plant = ExplorePlant()
        self.plant.slip = self.slip
        return self.plant


class _Reaction:
    """The frozen `watch_lift` (or none); when it replaces the input, the slip filter stops."""

    def __init__(self, inner: Any, factory: _SlipPlantFactory) -> None:
        self.inner, self.factory = inner, factory

    def __call__(self, wake: float, state: Any, plant: Any, controller: Any, events: list) -> Any:
        out = self.inner(wake, state, plant, controller, events) if self.inner is not None else None
        if out is not None and self.factory.slip is not None:
            self.factory.slip.active = False
        return out


def run_explore_episode(episode: ExploreEpisode) -> tuple[EpisodeLog, ExplorePlant]:
    """One episode on the five-bar twin with the frozen rung, scene, timing, layout and reaction."""
    from robot_controllers.bench.loop import run_episode

    msg = message(episode)
    frozen = episode.frozen()
    rung = touch.touch_rung(frozen, msg)
    spec = touch.touch_controller_spec(frozen)
    slip = None
    if episode.controller.startswith("position_slip"):
        slip = PositionSlip(episode.pose, FORCE_LIMIT_N[episode.controller], touch.band_time_s(episode.speed_mm_s))
    factory = _SlipPlantFactory(slip)
    inner = touch.WatchLiftReaction(msg) if episode.reaction == "watch_lift" else None
    log = run_episode(spec, rung, seed=touch.SEED, reaction=_Reaction(inner, factory), plant_factory=factory)
    return log, factory.plant


# ── one row ───────────────────────────────────────────────────────────────────────────────────────────────


def torque_rate_rms(log: EpisodeLog, anchor_t: float) -> dict[str, float | None]:
    """Per drive: RMS of Δτ/Δt (N·m/s) of the board's applied torque over [anchor − 0.05, anchor + 0.5] s."""
    t = np.asarray(log.t, dtype=float)
    tau = np.asarray(log.tau, dtype=float)
    keep = (t >= anchor_t - CHATTER_BEFORE_S - 1e-9) & (t <= anchor_t + CHATTER_AFTER_S + 1e-9)
    out: dict[str, float | None] = {}
    if keep.sum() < 3:
        return {joint: None for joint in FIVEBAR_JOINTS}
    rate = np.diff(tau[keep], axis=0) / np.diff(t[keep])[:, None]
    for j, joint in enumerate(FIVEBAR_JOINTS):
        out[joint] = float(np.sqrt(np.mean(rate[:, j] ** 2)))
    return out


def explore_row(episode: ExploreEpisode, log: EpisodeLog, plant: ExplorePlant | None) -> dict[str, Any]:
    """The frozen `touch_row` (metrics, touched, events), with reach and belt gap against this nominal's own end,
    the press over F_max, the chatter and the slip's record."""
    from robot_controllers.metrics.touch import belt_gap_mm, reach_error_mm

    frozen = episode.frozen()
    base = touch.touch_row(frozen, log)
    metrics = dict(base["metrics"])
    path = episode_nominal(episode)
    end_s = float(path.t[-1])
    t = np.asarray(log.t, dtype=float)
    tool_z = np.asarray(log.tool_pos, dtype=float)[:, 2]
    pose = touch.touch_pose(episode.pose)
    band = touch.band_time_s(episode.speed_mm_s)
    metrics["reach_error_mm"] = None
    metrics["belt_gap_mm"] = None
    if episode.scene == "free":
        metrics["reach_error_mm"] = reach_error_mm(t, tool_z, planned_z_m=planned_end_z_m(episode), end_s=end_s)
    elif episode.scene == "belt":
        window = (t >= band - 1e-9) & (t <= end_s + 1e-9)
        if window.any():
            tips = touch.tip_z_m(np.asarray(log.q)[window], tool_z[window])
            metrics["belt_gap_mm"] = belt_gap_mm(t[window], tips, surface_z_m=pose.surface_z_m, start_s=band,
                                                 end_s=end_s)
    # added after the middle rung (docs/force_limited_z.md, "Changes after the middle rung"): the force the spring
    # settles at, which press_peak_n (a peak that still carries the first hit's ring-down) hides
    metrics["press_settled_n"] = None
    if base["touch_t"] is not None:
        settle = (t >= base["touch_t"] + SETTLED_FROM_S - 1e-9) & (t <= base["touch_t"] + SETTLED_TO_S + 1e-9)
        if settle.any():
            metrics["press_settled_n"] = float(np.median(np.linalg.norm(np.asarray(log.contact_force)[settle], axis=1)))
    limit = FORCE_LIMIT_N.get(episode.controller)
    press = metrics.get("press_peak_n")
    metrics["press_over_fmax_n"] = None if limit is None or press is None else float(press) - limit
    anchor = base["touch_t"] if base["touch_t"] is not None else planned_contact_s(episode)
    rates = torque_rate_rms(log, anchor)
    for joint, value in rates.items():
        metrics[f"torque_rate_rms_nm_s.{joint}"] = value
    finite = [v for v in rates.values() if v is not None]
    metrics["torque_rate_rms_nm_s"] = max(finite) if finite else None
    slip = plant.slip if plant is not None else None
    metrics["slip_clipped_ticks"] = None if slip is None else float(slip.clipped_ticks)
    metrics["slip_latched_t"] = None if slip is None else slip.latched_t
    metrics = {k: (None if v is None or not math.isfinite(float(v)) else float(v)) for k, v in metrics.items()}
    return {
        **asdict(episode),
        "variant": episode.variant,
        "stiffness_n_mm": episode.stiffness_n_mm,
        "key": episode.key,
        "touched": base["touched"],
        "touch_t": base["touch_t"],
        "planned_contact_t": planned_contact_s(episode),
        "metrics": metrics,
        "gates": [],
        "passed": None,
        "events": base["events"],
        "diverged": bool(log.event_times("diverged")),
        "failed": None,
    }


# ── the trace ─────────────────────────────────────────────────────────────────────────────────────────────


def trace_arrays(episode: ExploreEpisode, log: EpisodeLog, plant: ExplorePlant, rate_hz: float) -> dict[str, Any]:
    """The viewer's trace on a grid at `rate_hz` over [planned contact − 0.3 s, + 0.9 s] (the plant sample at or
    after each grid time), float32: see results/force_limited_z/traces_compare.README.md."""
    t = np.asarray(log.t, dtype=float)
    anchor = planned_contact_s(episode)
    grid = anchor + np.arange(-TRACE_BEFORE_S, TRACE_AFTER_S + 1e-9, 1.0 / rate_hz)
    picks = np.clip(np.searchsorted(t, grid - 1e-9), 0, t.size - 1)
    q = np.asarray(log.q, dtype=float)[picks]
    tool_z = np.asarray(log.tool_pos, dtype=float)[picks, 2]
    surface = touch.touch_pose(episode.pose).surface_z_m
    force = np.asarray(log.contact_force, dtype=float)[picks]
    # the command as the boards ran it: each sent command from its latch time (sent + the bus's command delay)
    sent_t = np.asarray(plant.sent_t, dtype=float) + touch.TOUCH_TIMING.command_delay_s
    sent_q = np.asarray(plant.sent_position, dtype=float)
    which = np.clip(np.searchsorted(sent_t, t[picks], side="right") - 1, 0, len(sent_t) - 1)
    cmd_q = sent_q[which]
    unique, inverse = np.unique(which, return_inverse=True)
    cmd_tip = np.array([tip_height_m(sent_q[k]) for k in unique])[inverse]
    rated = np.array([FIVEBAR_GEAR_RATINGS[j].rated_nm for j in FIVEBAR_JOINTS])
    gear = np.asarray(log.gear_torque, dtype=float)[picks]
    load = np.abs(gear) / rated
    worst = np.unravel_index(int(np.argmax(load)), load.shape)
    tau_ff = np.asarray(log.tau_ff, dtype=float)[picks] if log.tau_ff is not None else np.full_like(gear, np.nan)
    return {
        "time_ms": (1000.0 * (t[picks] - anchor)).astype(np.float32),
        "force_n": np.linalg.norm(force, axis=1).astype(np.float32),
        "force_z_n": force[:, 2].astype(np.float32),
        "tip_height_mm": (1000.0 * (touch.tip_z_m(q, tool_z) - surface)).astype(np.float32),
        "cmd_tip_height_mm": (1000.0 * (cmd_tip - surface)).astype(np.float32),
        "cmd_torque_nm": np.asarray(log.tau, dtype=float)[picks].astype(np.float32),
        "ff_torque_nm": tau_ff.astype(np.float32),
        "felt_torque_nm": gear.astype(np.float32),
        "gear_load": load.astype(np.float32),
        "at_cap": np.asarray(log.at_cap, dtype=bool)[picks],
        "pos_err_deg": np.degrees(cmd_q - q).astype(np.float32),
        "worst_gear_load": float(load[worst]),
        "worst_drive": FIVEBAR_JOINTS[int(worst[1])],
    }


# ── gates and the headline ────────────────────────────────────────────────────────────────────────────────


def _free_reference(rows: Iterable[Mapping[str, Any]]) -> dict[tuple, Mapping[str, Any]]:
    """stiff_today's free rows by (ff, profile, pose, speed): G1 / G1b compare with the same feed-forward and
    profile."""
    return {(r["ff"], r["profile"], r["pose"], float(r["speed_mm_s"])): r for r in rows
            if r["scene"] == "free" and r["controller"] == "stiff_today"}


def row_gates(row: Mapping[str, Any], reference: Mapping[str, Any] | None) -> tuple:
    """The frozen gates (`touch.touch_gates`) with G1 / G1b against stiff_today's free row (same ff and profile)."""
    return touch.touch_gates(row, jtc_free_row=reference)


def judge_rows(rows: list[dict[str, Any]]) -> None:
    references = _free_reference(rows)
    for row in rows:
        if row.get("failed"):
            row["gates"], row["passed"] = [], None
            continue
        ref = references.get((row["ff"], row["profile"], row["pose"], float(row["speed_mm_s"])))
        results = row_gates(row, ref)
        row["gates"] = touch._json_safe(touch.gate_rows(results))
        row["passed"] = all(r.passed for r in results) if results else None


HEADLINE_CHECKS = touch.HEADLINE_CHECKS  # G1b, G2b, G2 (hit, gear), G3 (press, gear, cap hold)


def _checks(rows_by_key: Mapping[tuple, Mapping[str, Any]], references: Mapping[tuple, Mapping[str, Any]],
            variant: tuple[str, str, str], speed: float) -> list[dict[str, Any]]:
    controller, ff, profile = variant
    out = []
    for label, metric, scene in HEADLINE_CHECKS:
        for pose in POSES:
            reaction = "none" if scene == "free" else "watch_lift"
            row = rows_by_key.get((controller, ff, profile, scene, float(speed), pose, reaction))
            if row is None or row.get("failed"):
                out.append(touch._failure(label, metric, pose, scene, speed, None, None))
                continue
            ref = references.get((ff, profile, pose, float(speed))) if scene == "free" else None
            results = [r for r in row_gates(row, ref) if r.gate.metric == metric and r.gate.why.split(":")[0] == label]
            if not results or not all(r.passed for r in results):
                out.append(touch._failure(label, metric, pose, scene, speed, results[0].value if results else None,
                                          row))
    return out


def headline(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per variant: the highest speed passing G1b, G2 + G2b and G3 (watch_lift) at it and every lower speed on every
    pose; `limiting` the first failing check at the lowest failing speed; `failures` every failing check there."""
    by_key = {(r["controller"], r["ff"], r["profile"], r["scene"], float(r["speed_mm_s"]), r["pose"], r["reaction"]): r
              for r in rows}
    references = _free_reference(rows)
    out = {}
    for variant in VARIANTS:
        safe, failures, fail_speed = None, [], None
        for speed in SPEEDS_MM_S:
            failures = _checks(by_key, references, variant, speed)
            if failures:
                fail_speed = speed
                break
            safe = float(speed)
        out["|".join(variant)] = {"speed_mm_s": safe, "fails_at_mm_s": fail_speed,
                                   "limiting": failures[0] if failures else None, "failures": failures}
    return out


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The headline, plus per variant: worst gear load and press on item_early watch_lift, reach error, G1 counts."""
    out: dict[str, Any] = {"headline": headline(rows), "variants": {}}
    for controller, ff, profile in VARIANTS:
        mine = [r for r in rows if (r["controller"], r["ff"], r["profile"]) == (controller, ff, profile)
                and not r.get("failed")]
        per: dict[str, Any] = {}
        for scene in SCENES:
            for speed in SPEEDS_MM_S:
                sel = [r for r in mine if r["scene"] == scene and float(r["speed_mm_s"]) == speed
                       and r["reaction"] == ("none" if scene == "free" else "watch_lift")]
                metrics = [r["metrics"] for r in sel]

                def worst(name: str, ms: list = metrics) -> float | None:
                    values = [m.get(name) for m in ms if m.get(name) is not None]
                    return max(values) if values else None

                per[f"{scene}|{speed:g}"] = {
                    "gear_load_ratio_max": worst("gear_load_ratio_max"), "press_peak_n": worst("press_peak_n"),
                    "press_settled_n": worst("press_settled_n"),
                    "first_hit_peak_n": worst("first_hit_peak_n"), "reach_error_mm": worst("reach_error_mm"),
                    "belt_gap_mm": worst("belt_gap_mm"), "cap_hold_max_s": worst("cap_hold_max_s"),
                    "torque_rate_rms_nm_s": worst("torque_rate_rms_nm_s"),
                    "press_over_fmax_n": worst("press_over_fmax_n"),
                }
        g1 = [all(g["passed"] for g in r["gates"] if (g.get("gate") or str(g.get("why", "")).split(":")[0]) == "G1") for r in mine if r["scene"] == "free"]
        per["g1_passed"] = f"{sum(g1)}/{len(g1)}"
        out["variants"]["|".join((controller, ff, profile))] = per
    return out


# ── the definition as data ────────────────────────────────────────────────────────────────────────────────


def definition() -> dict[str, Any]:
    board = fivebar_board_config()
    poses = {}
    for pose in POSES:
        k_z = tip_stiffness_n_m(pose)
        poses[pose] = {
            "z_joints": list(touch.z_joints(pose)),
            "tip_lever_m_per_rad": list(pose_lever(pose)),
            "tip_stiffness_n_mm": k_z / 1000.0,
            "e_max_mm": {f"{f:g}": 1000.0 * f / k_z for f in (5.0, 10.0)},
            "surface_z_m": touch.touch_pose(pose).surface_z_m,
        }
    return touch._json_safe({
        "doc": DEFINITION_DOC,
        "controllers": {c: DISPLAY_NAMES[c] for c in CONTROLLERS},
        "variants": ["|".join(v) for v in VARIANTS],
        "scenes": list(SCENES), "poses": list(POSES), "speeds_mm_s": list(SPEEDS_MM_S), "reactions": list(REACTIONS),
        "belt_stiffness_n_mm": BELT_STIFFNESS_N_MM,
        "episodes": len(episodes()),
        "soft_factors": SOFT_FACTORS, "force_limit_n": FORCE_LIMIT_N,
        "ramp_s": touch.RAMP_S, "band_above_m": touch.BAND_ABOVE_M,
        "board": {"kp_nm_rad": list(board.kp_nm_rad), "kd_nm_s_rad": list(board.kd_nm_s_rad),
                  "torque_cap_nm": list(board.torque_cap_nm)},
        "coulomb_nm": list(FIVEBAR_TRUTH.coulomb_nm),
        "ratings_nm": {j: FIVEBAR_GEAR_RATINGS[j].rated_nm for j in FIVEBAR_JOINTS},
        "poses_detail": poses,
        "torque_limit": {
            "rule": "max_effort_i = cap_i + λ(t)·(min(cap_i, |effort_i(t)| + coulomb_i + |L_i|·F_max) − cap_i)",
            "static_bind_force_n": {pose: {f"{f:g}": static_bind_force_n(pose, f) for f in (5.0, 10.0)}
                                    for pose in POSES},
        },
        "position_slip": {"latch_ticks": SLIP_LATCH_TICKS, "dls_damping": SLIP_DLS_DAMPING,
                          "newton_steps": SLIP_NEWTON_STEPS, "tolerance_m": SLIP_TOLERANCE_M},
        "watch": "the frozen watch_lift (bench.touch.WatchLiftReaction)",
        "lookahead_ms": list(touch.TOUCH_LOOKAHEAD_MS),
        "gates": "the frozen G1, G1b, G2, G2b, G3 (bench.touch); G1/G1b against stiff_today with the same ff and "
        "profile; headline: G1b (free), G2 + G2b (belt, watch_lift), G3 (item_early, watch_lift)",
        "traces": {"scenes": list(TRACE_SCENES), "speeds": list(TRACE_SPEEDS), "poses": list(TRACE_POSES),
                   "before_s": TRACE_BEFORE_S, "after_s": TRACE_AFTER_S,
                   "variants": ["rigid_body|cruise (all controllers)", *("|".join(v) for v in TRACE_EXTRA)]},
    })


# ── the run: streamed to JSONL, resumable ─────────────────────────────────────────────────────────────────


def _job(item: tuple[ExploreEpisode, str | None, float]) -> dict[str, Any]:
    """One episode → its row (and its trace npz in `trace_dir` when traced). Never raises."""
    episode, trace_dir, rate_hz = item
    started = time.perf_counter()
    try:
        log, plant = run_explore_episode(episode)
        row = explore_row(episode, log, plant)
        if trace_dir is not None and traced(episode):
            arrays = trace_arrays(episode, log, plant, rate_hz)
            name = episode.key.replace("|", "__").replace("/", "_")
            np.savez(Path(trace_dir) / f"{name}.npz", key=episode.key, **arrays)
    except Exception as error:  # noqa: BLE001 - a failed episode is a finding, recorded, never fatal
        row = {**asdict(episode), "variant": episode.variant, "key": episode.key, "metrics": {}, "gates": [],
               "passed": None, "events": [], "diverged": False, "failed": f"{type(error).__name__}: {error}"}
    row["wall_s"] = round(time.perf_counter() - started, 2)
    return row


def run(which: Sequence[ExploreEpisode], out: Path, *, workers: int = 3, traces: bool = True,
        rate_hz: float = 1000.0) -> Path:
    """Run `which`, appending each row to <out>/rows.jsonl as it finishes; rows already there are skipped."""
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    trace_dir = out / "traces"
    trace_dir.mkdir(exist_ok=True)
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    todo = [e for e in which if e.key not in done]
    started = time.perf_counter()
    print(f"force-limited z: {len(todo)} to run ({len(done)} already in {rows_path}), {workers} worker(s)", flush=True)
    jobs = [(e, str(trace_dir) if traces else None, rate_hz) for e in todo]
    count = 0
    with rows_path.open("a") as sink:
        def take(row: dict[str, Any]) -> None:
            nonlocal count
            count += 1
            sink.write(json.dumps(touch._json_safe(row), separators=(",", ":")) + "\n")
            sink.flush()
            if count % 10 == 0 or row.get("failed") or count == len(jobs):
                print(f"  [{count}/{len(jobs)}] {time.perf_counter() - started:.0f} s  {row['key']}"
                      f"{'  FAILED ' + row['failed'] if row.get('failed') else ''}", flush=True)

        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_job, job) for job in jobs]
                for future in as_completed(futures):
                    take(future.result())
        else:
            for job in jobs:
                take(_job(job))
    return rows_path


def read_rows(out: Path) -> list[dict[str, Any]]:
    rows = {}
    for line in (out / "rows.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["key"]] = row
    order = {e.key: i for i, e in enumerate(episodes())}
    return sorted(rows.values(), key=lambda r: order.get(r["key"], len(order)))


def ledger(out: Path, *, wall_s: float | None = None, workers: int | None = None) -> dict[str, Any]:
    from robot_controllers.bench.run import code_version, robot_msgs_version

    rows = read_rows(out)
    judge_rows(rows)
    for row in rows:
        row["metrics"] = touch._rounded(row["metrics"], LEDGER_DIGITS)
        # WHY compact: the ledger must stay under 2 MB; each gate's sentence is in definition.gate_sentences once
        row["gates"] = [{"gate": str(g["why"]).split(":")[0], "metric": g["metric"], "op": g["op"],
                         "value": g["value"], "measured": g["measured"], "passed": g["passed"],
                         **({"note": g["note"]} if g.get("note") else {})}
                        for g in touch._rounded(row["gates"], LEDGER_DIGITS)]
        row["events"] = touch._rounded(row["events"], 4)
        for name in ("touch_t", "planned_contact_t"):
            if isinstance(row.get(name), float):
                row[name] = float(f"{row[name]:.{LEDGER_DIGITS}g}")
    sha, dirty = code_version()
    import mujoco

    return {
        "schema": SCHEMA,
        "generated": {
            "commit": sha, "dirty": dirty, "robot_msgs": robot_msgs_version(),
            "plant": "bam_fivebar (FivebarPlant(): truth and deployed boards)", "host": socket.gethostname(),
            "python": platform.python_version(), "mujoco": mujoco.__version__,
            "date": _dt.date.today().isoformat(), "workers": workers, "episodes": len(rows),
            "diverged": sum(bool(r.get("diverged")) for r in rows),
            "failed": sum(bool(r.get("failed")) for r in rows),
            "episode_wall_s_sum": round(sum(float(r.get("wall_s", 0.0)) for r in rows), 1),
            "wall_s": wall_s,
        },
        "definition": {**definition(), "gate_sentences": sorted({g.why for g in (*touch.G2, touch.G2B, *touch.G3)}
                                                                 | {touch.g1_gate(1.0).why, touch.g1b_gate(1.0).why})},
        "rows": rows,
        "summary": touch._rounded(summarize(rows), LEDGER_DIGITS),
    }


def round_mantissa(values: np.ndarray, bits: int = TRACE_MANTISSA_BITS) -> np.ndarray:
    """float32 `values` rounded to `bits` mantissa bits (round half up on the magnitude; NaN and inf kept)."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    drop = 23 - int(bits)
    raw = values.view(np.uint32)
    rounded = ((raw + np.uint32(1 << (drop - 1))) & np.uint32((0xFFFFFFFF << drop) & 0xFFFFFFFF)).view(np.float32)
    return np.where(np.isfinite(values), rounded, values).astype(np.float32)


def assemble_traces(out: Path, path: Path, rate_hz: float) -> dict[str, Any]:
    """Every per-episode trace npz under <out>/traces into one npz (compressed), in `episodes()` order."""
    files = {}
    for file in sorted((out / "traces").glob("*.npz")):
        with np.load(file) as data:
            files[str(data["key"])] = {k: data[k] for k in data.files if k != "key"}
    order = [e for e in episodes() if e.key in files]
    if not order:
        raise FileNotFoundError(f"no traces under {out / 'traces'}")
    length = min(len(files[e.key]["time_ms"]) for e in order)
    stacked: dict[str, Any] = {}
    for name in ("time_ms", "force_n", "force_z_n", "tip_height_mm", "cmd_tip_height_mm", "cmd_torque_nm",
                 "ff_torque_nm", "felt_torque_nm", "gear_load", "at_cap", "pos_err_deg"):
        stacked[name] = np.stack([files[e.key][name][:length] for e in order])
        if stacked[name].dtype == np.float32 and name != "time_ms":
            stacked[name] = round_mantissa(stacked[name])
    stacked["worst_gear_load"] = np.array([float(files[e.key]["worst_gear_load"]) for e in order], dtype=np.float32)
    stacked["worst_drive"] = np.array([str(files[e.key]["worst_drive"]) for e in order])
    stacked["key"] = np.array([e.key for e in order])
    for field in ("controller", "ff", "profile", "scene", "pose", "reaction"):
        stacked[field] = np.array([getattr(e, field) for e in order])
    stacked["speed_mm_s"] = np.array([e.speed_mm_s for e in order], dtype=np.float32)
    stacked["display_name"] = np.array([DISPLAY_NAMES[e.controller] + ("" if e.ff == "rigid_body" else
                                        " + friction FF") for e in order])
    stacked["drives"] = np.array(FIVEBAR_JOINTS)
    stacked["rated_nm"] = np.array([FIVEBAR_GEAR_RATINGS[j].rated_nm for j in FIVEBAR_JOINTS], dtype=np.float32)
    stacked["rate_hz"] = np.array(rate_hz, dtype=np.float32)
    stacked["mantissa_bits"] = np.array(TRACE_MANTISSA_BITS)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **stacked)
    return {"path": str(path), "traces": len(order), "bytes": path.stat().st_size, "samples": length}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robot_controllers.bench.touch_explore")
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--stage", choices=("middle", "full"), required=True)
    go.add_argument("--out", type=Path, required=True)
    go.add_argument("--workers", type=int, default=3)
    go.add_argument("--no-traces", action="store_true")
    go.add_argument("--rate-hz", type=float, default=500.0)
    book = sub.add_parser("ledger")
    book.add_argument("--out", type=Path, required=True)
    book.add_argument("--path", type=Path, default=Path("results/force_limited_z/results.json"))
    book.add_argument("--wall-s", type=float, default=None)
    book.add_argument("--workers", type=int, default=None)
    tr = sub.add_parser("traces")
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--path", type=Path, default=Path("results/force_limited_z/traces_compare.npz"))
    tr.add_argument("--rate-hz", type=float, default=500.0)
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.command == "run":
        which = middle_rung() if args.stage == "middle" else episodes()
        started = time.perf_counter()
        run(which, args.out, workers=args.workers, traces=not args.no_traces, rate_hz=args.rate_hz)
        print(f"done in {time.perf_counter() - started:.0f} s", flush=True)
    elif args.command == "ledger":
        document = ledger(args.out, wall_s=args.wall_s, workers=args.workers)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        args.path.write_text(json.dumps(document, separators=(",", ":"), allow_nan=False))
        print(f"{args.path}: {args.path.stat().st_size / 1e6:.2f} MB, {len(document['rows'])} rows")
    else:
        print(json.dumps(assemble_traces(args.out, args.path, args.rate_hz)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
