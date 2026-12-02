"""The five-bar touch ladder (CONTRACT amendment 9, §9.6-9.8, round 2 §9.11): how fast may the claw touch the belt,
and which gearbox limits it, for the JTC as deployed and softened or capped controllers, side by side.

    robot-controllers touch [--workers 2] [--subset]         # -> results/touch/results.json + the trace sidecar

    from robot_controllers.bench.touch import episodes, run_touch_episode, touch_row
    log = run_touch_episode(episodes()[0])

Zach, 2026-12-02: "we want to protect our gear boxes.. so like what is the maximum force mabye the joints are
feeling? the normal contact force is good to proect the obejcts in contact." / "Success means we have done the
nessary things so its safe to turn off the descent guard and we are now able to robustly pick faster!" / on this
controller's gate 2: "make sure that we also are able to do like our speed sweeps on it and it tracks with low
error", "from 0.1 to 1".

Round 2 (§9.11) over round 1 (§9.6, kept runnable as the reference):

- **Controllers** (`TOUCH_CONTROLLERS`): `jtc_deployed` plays the plain nominal; `soft_z_05` / `soft_z_07` /
  `soft_z_03` drop the z joints to 50 / 70 / 30 % stiffness (√ of it in damping) over the three ticks before the
  band top (`soft_z_03` is round 1's `soft_z`); `cap_only` keeps the deployed gains and lowers the z joints' and
  w1's torque cap to gravity + a margin (`CAP_ONLY_MARGIN_NM`) over the same ramp.
- **Poses** R1-R3 (`REAL_POSES`): grasps from real five-bar pick runs; P1-P3 (round 1's, synthetic) stay defined.
- **Lookahead**: every round-2 episode runs the layout controller with the board's gains and the bus-delay
  lookahead (`touch_controller_spec`); `lookahead="none"` reproduces round 1's JTC / compliant JTC.
- **Reaction `watch_lift`**: the real pick code's `ContactWatch` (measured torque less the previous tick's
  feed-forward, less a 10-tick baseline, judged while the reference moves, three ticks running), then the real
  back-out: hold 0.2 s where the arm was measured, lift 30 mm at 10 mm/s.
- **Reach** (`reach_error_mm`, `belt_gap_mm`, gates G1b / G2b): a controller too soft to reach the grasp height or
  the belt fails for that named reason.
- **The trajectory-speed sweep** (`bench.touch_sweep`, re-exported here): four legs at 25-100 % of rated speed,
  with and without the columns, gates S1 (exact parity with no column) and S2.
- **The ledger** carries no traces; every row's trace is in the gzip sidecar under
  /archive/datasets/robot_controllers/touch/<run_id>/.
"""

from __future__ import annotations

import copy
import datetime as _dt
import functools
import gzip
import hashlib
import json
import math
import os
import platform
import socket
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.trajectory import CompliantJointTrajectory, JointTrajectory

from robot_controllers.bench.fivebar import (
    FIVEBAR_GEAR_RATINGS,
    FIVEBAR_JOINTS,
    STATION_HOME_Q,
    TOOL_SITE,
    ContactItem,
    ContactPost,
    FivebarContact,
    FivebarFeedforward,
    FivebarPlant,
    _Chain,
    _contact_model,
    _kinematics,
    fivebar_board_config,
    tool_position,
    tool_tip_below_site_m,
)
from robot_controllers.bench.rungs import SAMPLE_PERIOD_S, quintic
from robot_controllers.bench.types import (
    EpisodeLog,
    Gate,
    GateResult,
    HostTiming,
    Rung,
    Scene,
    gate_rows,
    judge,
)
from robot_controllers.registry import JOINT_TRAJECTORY
from robot_controllers.timing import BusTiming

STUDY_ROUND = 2  # §9.11: round-1 acceptance tests that pin round-1 constants skip on a round-2 build
SCHEMA = "robot-controllers/touch-2"
TRACES_SCHEMA = "robot-controllers/touch-2-traces"
SIDECAR_ROOT = Path("/archive/datasets/robot_controllers/touch")

# ── what the ladder is (§9.6) ──────────────────────────────────────────────────────────────────────────────

# round 2 (§9.11.1): in this order; the headline reads the first four (`MAIN_CONTROLLERS`)
TOUCH_CONTROLLERS: tuple[str, ...] = ("jtc_deployed", "soft_z_05", "soft_z_07", "cap_only", "soft_z_03")
MAIN_CONTROLLERS: tuple[str, ...] = TOUCH_CONTROLLERS[:4]
SOFT_FACTORS: dict[str, float] = {"soft_z_03": 0.3, "soft_z_05": 0.5, "soft_z_07": 0.7}
# cap_only's banded cap = gravity + m (§9.11.1): m ≥ 5x the largest departure from the resting load a free descent
# needed at <= 100 mm/s in round 1's ledger (07e6a41: j1 0.79, j2 0.52, c1 0.28, w1 0.10 N·m) and 1.5-1.6x the
# watch's margins (2.5 / 0.3 N·m), so a press can still pass the watch's margin before the cap clips it
CAP_ONLY_MARGIN_NM: dict[str, float] = {"j1": 4.0, "j2": 4.0, "c1": 4.0, "w1": 0.45, "w2": 0.45, "w3": 0.45}
TOUCH_SCENES: tuple[str, ...] = ("free", "belt", "item_early", "post")
TOUCH_SPEEDS_MM_S: tuple[float, ...] = (10.0, 20.0, 50.0, 100.0, 200.0, 340.0)
# today's touch-off readings (2.7 and 20.5 N/mm, Dec 2); round 1's 100 N/mm assumption stays only on the post
BELT_STIFFNESS_N_MM: tuple[float, ...] = (2.7, 20.0)
TOUCH_POSES: tuple[str, ...] = ("R1", "R2", "R3")
REACTIONS: tuple[str, ...] = ("none", "watch_lift")
ROUND_1_POSES: tuple[str, ...] = ("P1", "P2", "P3")
POSE_TABLE: dict[str, tuple[float, float, float]] = {  # round 1's synthetic poses: (r m, Δφ deg, z m)
    "P1": (0.30, 0.0, -0.56),
    "P2": (0.40, 15.0, -0.56),
    "P3": (0.35, -15.0, -0.60),
}
# lookahead "none" (round 1's controllers): the JTC, or the compliant JTC on a CompliantJointTrajectory
CONTROLLER_SPECS = {
    "jtc_deployed": "joint_trajectory_controller",
    **{name: "compliant_trajectory_controller" for name in TOUCH_CONTROLLERS[1:]},
    "soft_z": "compliant_trajectory_controller",
}
# the lookahead (§9.11.5): the ladder's bus and the friction-aware bus delay every "calibrated" population config
# reads, measured by the ruler author and frozen here (a test asserts the calibration still returns them)
TOUCH_BUS = BusTiming(command_delay_s=0.0055, reply_delay_s=0.0015, jitter_s=0.0, source="twin")
TOUCH_LOOKAHEAD_MS: tuple[float, ...] = (5.75, 12.5, 12.75, 5.25, 5.5, 5.5)
TOUCH_LAYOUT = ("trajectory", "trajectory", "board_gains", "board", "secant_mid_ff")
LOOKAHEADS = ("calibrated", "none")
# the real grasp poses (§9.11.4), read only from real five-bar pick runs: all first_grasp.json outcome "success",
# grasped, claw mount yaw 0. grasp = the last row of the grasp_stop.hold move after the descent; hover_t_s = the
# contact watch's first tick of the `hover->grasp (slow)` move (cycles/cNNN/first_grasp.json, contact_watch trace,
# planned 50.0 mm above the grasp). Bench order (j1, j2, c1, w1, w2, w3), rad.
REAL_RUNS_ROOT = "/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real"
REAL_POSES: dict[str, dict[str, Any]] = {
    "R1": {"run": "175245", "utc": "2026-12-02T17:52Z", "cycle": 2, "item": "clear_vial", "where": "far",
           "grasp_t_s": 1074.3427, "hover_t_s": 1068.242,
           "grasp_q": (-0.030227, 0.475703, 1.202392, 0.620805, 1.688105, -1.268244),
           "real_hover_q": (-0.033870, 0.628046, 1.170274, 0.478816, 1.689351, -1.268628),
           "real_belt_z_m": -0.67502},
    "R2": {"run": "214256", "utc": "2026-12-01T21:42Z", "cycle": 1, "item": "clear_vial", "where": "near",
           "grasp_t_s": 104.5624, "hover_t_s": 98.472,
           "grasp_q": (-0.274417, 0.677421, 2.227378, 1.518951, 1.523969, -2.869624),
           "real_hover_q": (-0.303850, 0.937814, 2.138024, 1.380413, 1.552251, -2.870583),
           "real_belt_z_m": -0.68539},
    "R3": {"run": "034959", "utc": "2026-12-02T03:49Z", "cycle": 4, "item": "blue_cap", "where": "mid",
           "grasp_t_s": 294.5693, "hover_t_s": 289.755,
           "grasp_q": (-0.220057, 0.508683, 2.075131, 1.894488, 1.642948, 2.029239),
           "real_hover_q": (-0.244025, 0.798222, 1.973313, 1.718943, 1.663081, 2.034704),
           "real_belt_z_m": -0.68281},
}
for _name, _pose in REAL_POSES.items():
    _pose["folder"] = f"{REAL_RUNS_ROOT}/pick_loop_full_arm_repick_real_{_pose['run']}"

# the descent
HOVER_ABOVE_M = 0.050
FIRST_HOLD_S = 0.2
# the band top: the item excess 20 mm + the camera's budgeted top error 5 mm (first_grasp.CAMERA_BUDGET_MM)
ITEM_EXCESS_M = 0.020
CAMERA_BUDGET_M = 0.005
BAND_ABOVE_M = ITEM_EXCESS_M + CAMERA_BUDGET_M
AIM_BELOW_M = 0.010  # aim 10 mm below the planned surface, as R3
END_HOLD_S = 0.5
EPISODE_TAIL_S = 0.5  # the episode runs 0.5 s past the trajectory's end
# the transfer (post scene)
POST_SPEED_MM_S = 340.0  # the session speed
POST_STIFFNESS_N_MM = 100.0
TRANSFER_BLEND_M = 0.030
TRANSFER_CRUISE_M = 0.040
POST_RADIUS_M = 0.015
POST_HEIGHT_M = 0.300
POST_MEETS_AT_M = 0.050  # the post's surface meets the arm when the reference tool site is 50 mm along the line
# the soft columns
SOFT_FACTOR = 0.3  # f after the band top: 30 % stiffness
RAMP_S = 0.06  # f ramps 1 -> 0.3 over the three 50 Hz ticks before the band top
CAP_MARGIN = 0.25  # (c): the banded cap is gravity + a quarter of the cap
# the scenes
CONTACT_DAMPING_RATIO = 0.3
MASS_BEHIND_TIP_KG = 1.6  # the plan note's median (CONTRACT 9.10 question 6: not computed per pose)
ITEM_SIZE_XY_M = (0.06, 0.06)
ITEM_HEIGHT_M = ITEM_EXCESS_M
# host and bus: the twin's (amendment 5.8), compute off the send time so a rerun gives the same numbers
TOUCH_TIMING = HostTiming(rate_hz=50.0, command_delay_s=0.0055, reply_delay_s=0.0015, include_compute=False)
SEED = 0
# the watch: bam_ws-armhold first_grasp.py:331-345 (DESCENT_HEAD_REAL_STOP_S 0.145 + one 20 ms tick)
WATCH_THRESHOLDS_NM: dict[str, float] = {"j2": 2.5, "c1": 2.5, "w1": 0.3, "w2": 0.3, "w3": 0.3}
WATCH_HOLD_S = 0.060
WATCH_ARM_AFTER_S = 0.2
WATCH_STOP_DELAY_S = 0.145 + 0.020
# round 2's watch, as the real code runs it (§9.11.3; bam_ws-armhold first_grasp.py ContactWatch 5236-5372,
# constants 245-246, 432-437, 455-459): measured torque less the previous tick's feed-forward, less its median over
# the move's first 10 residuals, |.| over the margin on three judged ticks running; J1 is not watched
WATCH_MARGINS_NM: dict[str, float] = {"j2": 2.5, "c1": 2.5, "w1": 0.3, "w2": 0.3, "w3": 0.3}
CONTACT_BASELINE_TICKS = 10
CONTACT_DEBOUNCE_TICKS = 3
JUDGE_SPEED_FRACTION = 0.25
JUDGE_STILL_M_S = 0.001  # a path whose max |ż_ref| is under 1 mm/s (the post's transfer) is judged on every tick
# the back-out (first_grasp.py back_out 6623-6683, _rise_line 6441-6460): hold where the arm is, then 30 mm up
BACK_OUT_HOLD_S = 0.2
CONTACT_LIFT_M = 0.030
SLOW_SPEED_M_S = 0.010
LIFT_S = 1.875 * CONTACT_LIFT_M / SLOW_SPEED_M_S  # a rest-to-rest quintic peaking at 10 mm/s: 5.625 s
BACK_OUT_TAIL_S = 0.3
BACK_OUT_S = BACK_OUT_HOLD_S + LIFT_S + BACK_OUT_TAIL_S
# IK (§9.6)
IK_STEP_RAD = 1e-7
IK_DAMPING_SQ = 1e-6
IK_STEP_CLIP_RAD = 0.05
IK_TOLERANCE = 1e-10
IK_MAX_ITERATIONS = 200
Z_LEVER_STEP_RAD = 1e-6
Z_LEVER_SHARE = 0.25
# the ledger's trace (§9.8): 1 kHz from 50 ms before the touch to 0.5 s after it (the press window), the planned
# surface crossing standing in where nothing was touched. WHY a window, not the run: 720 whole runs at 1 kHz are
# ~190 MB of JSON; this window is everything the gates read and the report plots.
TRACE_RATE_HZ = 1000.0
TRACE_BEFORE_S = 0.050
TRACE_AFTER_S = 0.500
TRACE_DIGITS = 4
LEDGER_DIGITS = 6  # every float in the ledger's metrics, gates and summary (§9.11.7)


@dataclass(frozen=True)
class TouchEpisode:
    controller: str
    scene: str
    speed_mm_s: float
    stiffness_n_mm: float | None
    pose: str
    reaction: str
    lookahead: str = "calibrated"  # "none": round 1's controllers (§9.11.5)

    @property
    def key(self) -> str:
        stiffness = "-" if self.stiffness_n_mm is None else f"{self.stiffness_n_mm:g}N/mm"
        key = f"{self.controller}|{self.scene}|{self.speed_mm_s:g}mm/s|{stiffness}|{self.pose}|{self.reaction}"
        return key + ("|la=none" if self.lookahead == "none" else "")


def episodes() -> list[TouchEpisode]:
    """Every round-2 episode (§9.11.7), in the contract's order: scene → pose → speed → stiffness → reaction →
    controller; `soft_z_03` only in the free and belt scenes under reaction none (the two that showed round 1's
    stall). 726 episodes, every one with the calibrated lookahead."""
    out = []
    for scene in TOUCH_SCENES:
        for pose in TOUCH_POSES:
            speeds = (POST_SPEED_MM_S,) if scene == "post" else TOUCH_SPEEDS_MM_S
            stiffnesses: tuple[float | None, ...] = (
                (None,) if scene == "free" else (POST_STIFFNESS_N_MM,) if scene == "post" else BELT_STIFFNESS_N_MM
            )
            reactions = ("none",) if scene == "free" else REACTIONS
            for speed in speeds:
                for stiffness in stiffnesses:
                    for reaction in reactions:
                        for controller in TOUCH_CONTROLLERS:
                            if controller == "soft_z_03" and not (scene in ("free", "belt") and reaction == "none"):
                                continue
                            out.append(TouchEpisode(controller, scene, float(speed), stiffness, pose, reaction))
    return out


# ── poses (IK on the closed chain) ─────────────────────────────────────────────────────────────────────────


def site_pose(q: Any) -> tuple[np.ndarray, np.ndarray]:
    """The tool site's world position (m) and rotation at drive angles q (the loop closed)."""
    chain = _kinematics()
    site = chain.model.site(TOOL_SITE).id
    chain.close(np.asarray(q, dtype=float))
    return chain.data.site_xpos[site].copy(), chain.data.site_xmat[site].reshape(3, 3).copy()


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """The axis-angle vector (rad) of a rotation matrix."""
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if angle < 1e-6:
        return 0.5 * skew  # sin(angle) ~ angle
    return angle / (2.0 * math.sin(angle)) * skew


def rz(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose_jacobian(q: Any) -> np.ndarray:
    """6x6 d(position, rotation)/dq of the tool site: central differences of the closed-chain forward kinematics
    (1e-7 rad); the rotation rows are the world angular displacement per radian."""
    q = np.asarray(q, dtype=float)
    jacobian = np.zeros((6, len(q)))
    for j in range(len(q)):
        step = np.zeros(len(q))
        step[j] = IK_STEP_RAD
        ahead_p, ahead_r = site_pose(q + step)
        behind_p, behind_r = site_pose(q - step)
        jacobian[:3, j] = (ahead_p - behind_p) / (2.0 * IK_STEP_RAD)
        jacobian[3:, j] = rotation_vector(ahead_r @ behind_r.T) / (2.0 * IK_STEP_RAD)
    return jacobian


def solve_pose(position: Any, rotation: np.ndarray, seed: Any) -> np.ndarray:
    """Drive angles putting the tool site at `position` with `rotation`: damped Gauss-Newton on the 6x6 pose
    Jacobian (λ² = 1e-6), steps clipped to 0.05 rad, from `seed`, until |position error| (m) + |rotation error|
    (rad) < 1e-10. ValueError when it does not converge."""
    target = np.asarray(position, dtype=float)
    q = np.asarray(seed, dtype=float).copy()
    for _ in range(IK_MAX_ITERATIONS):
        p, r = site_pose(q)
        error = np.concatenate([target - p, rotation_vector(rotation @ r.T)])
        if np.linalg.norm(error[:3]) + np.linalg.norm(error[3:]) < IK_TOLERANCE:
            return q
        jacobian = pose_jacobian(q)
        step = np.linalg.solve(jacobian.T @ jacobian + IK_DAMPING_SQ * np.eye(len(q)), jacobian.T @ error)
        q = q + np.clip(step, -IK_STEP_CLIP_RAD, IK_STEP_CLIP_RAD)
    raise ValueError(f"the tool site pose {np.round(target, 4).tolist()} did not converge from {np.round(seed, 4)}")


def _posed_site(q: Any) -> tuple[np.ndarray, np.ndarray]:
    """The tool site's position and rotation from the model posed at the closed-chain qpos (`closed_qpos`, then
    `mj_kinematics` on fresh data): the public definition of a real pose, bit for bit. (MuJoCo's xmat is orthonormal
    only to ~1e-15: at R1, trace(RᵀR) − 3 = −2.2e-15, so an arccos check of R against itself reads 4.7e-8 rad.)"""
    import mujoco

    from robot_controllers.bench.fivebar import closed_qpos, load_model

    model = load_model(nominal=True)
    data = mujoco.MjData(model)
    data.qpos[:] = closed_qpos(q)
    mujoco.mj_kinematics(model, data)
    site = model.site(TOOL_SITE).id
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


@dataclass(frozen=True)
class TouchPose:
    name: str
    grasp_position_m: tuple[float, float, float]  # G
    rotation: np.ndarray  # R = Rz(Δφ)·R_s
    grasp_q: tuple[float, ...]
    hover_q: tuple[float, ...]  # G + 50 mm in z
    surface_z_m: float  # where the tip touches when the tool site is at G
    real_hover_q: tuple[float, ...] | None = None  # a real pose's measured hover (recorded, not used)
    real_belt_z_m: float | None = None  # a real pose's measured belt (recorded, not used: §9.11.10 question 4)

    @property
    def hover_position_m(self) -> np.ndarray:
        return np.asarray(self.grasp_position_m) + np.array([0.0, 0.0, HOVER_ABOVE_M])


@functools.lru_cache(maxsize=8)
def touch_pose(name: str) -> TouchPose:
    """The pose `name`. A real pose R1-R3 (§9.11.4): `grasp_q` the run's exactly, G and R the tool site's position
    and rotation there, `hover_q` §9.6's IK at G + 50 mm·ẑ with R seeded by `grasp_q`. A synthetic pose P1-P3 (§9.6):
    G = (r cos(φ_s + Δφ), r sin(φ_s + Δφ), z), R = Rz(Δφ)·R_s around the station home."""
    if name in REAL_POSES:
        real = REAL_POSES[name]
        grasp_q = np.asarray(real["grasp_q"], dtype=float)
        grasp, rotation = _posed_site(grasp_q)
        hover_q = solve_pose(grasp + [0.0, 0.0, HOVER_ABOVE_M], rotation, grasp_q)
        surface = float(grasp[2] - tool_tip_below_site_m(grasp_q))
        return TouchPose(name, tuple(float(v) for v in grasp), rotation, tuple(float(v) for v in grasp_q),
                         tuple(float(v) for v in hover_q), surface, tuple(float(v) for v in real["real_hover_q"]),
                         float(real["real_belt_z_m"]))
    if name not in POSE_TABLE:
        raise KeyError(f"no touch pose {name!r}; known: {TOUCH_POSES + ROUND_1_POSES}")
    radius, turn, height = POSE_TABLE[name]
    station_position, station_rotation = site_pose(STATION_HOME_Q)
    phi = math.atan2(station_position[1], station_position[0]) + math.radians(turn)
    grasp = np.array([radius * math.cos(phi), radius * math.sin(phi), height])
    rotation = rz(turn) @ station_rotation
    grasp_q = solve_pose(grasp, rotation, STATION_HOME_Q)
    hover_q = solve_pose(grasp + [0.0, 0.0, HOVER_ABOVE_M], rotation, grasp_q)
    surface = float(grasp[2] - tool_tip_below_site_m(grasp_q))
    return TouchPose(name, tuple(float(v) for v in grasp), rotation, tuple(float(v) for v in grasp_q),
                     tuple(float(v) for v in hover_q), surface)


@functools.lru_cache(maxsize=8)
def z_joints(pose: str) -> tuple[str, ...]:
    """The drives with |∂z_site/∂q_j| ≥ 0.25 · the largest at the pose's grasp (central differences, 1e-6 rad)."""
    return z_joints_at(touch_pose(pose).grasp_q)


def cap_only_joints(pose: str) -> tuple[str, ...]:
    """`cap_only`'s capped drives (§9.11.1): the pose's z joints and w1, in `FIVEBAR_JOINTS` order. WHY w1: the
    drive round 1 pinned at its cap on an early item."""
    return _with_w1(z_joints(pose))


def _with_w1(joints: Sequence[str]) -> tuple[str, ...]:
    return tuple(joint for joint in FIVEBAR_JOINTS if joint in joints or joint == "w1")


def z_joints_at(q: Any) -> tuple[str, ...]:
    """The lever rule (§9.6) at drive angles q: the drives with |∂z_site/∂q_j| ≥ 0.25 · the largest (central
    differences, 1e-6 rad), in `FIVEBAR_JOINTS` order."""
    q = np.asarray(q, dtype=float)
    lever = []
    for j in range(len(q)):
        step = np.zeros(len(q))
        step[j] = Z_LEVER_STEP_RAD
        lever.append(abs((tool_position(q + step)[2] - tool_position(q - step)[2]) / (2.0 * Z_LEVER_STEP_RAD)))
    lever = np.asarray(lever)
    return tuple(joint for joint, value in zip(FIVEBAR_JOINTS, lever, strict=True)
                 if value >= Z_LEVER_SHARE * lever.max())


# ── tool paths (3-D, as rungs.sample_tool_path) ────────────────────────────────────────────────────────────

# ("hold", point, duration) | ("blend", start, end, start_speed, end_speed, duration) | ("cruise", start, end,
# duration): rungs' segments in 3-D


def _segment(segment: tuple, local_t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kind, count = segment[0], len(local_t)
    if kind == "hold":
        return np.tile(np.asarray(segment[1], float), (count, 1)), np.zeros((count, 3)), np.zeros((count, 3))
    start, end = np.asarray(segment[1], float), np.asarray(segment[2], float)
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    if kind == "blend":
        u, du, ddu = quintic(0.0, segment[3], 0.0, length, segment[4], 0.0, segment[5], local_t)
        return start + np.outer(u, direction), np.outer(du, direction), np.outer(ddu, direction)
    if kind == "cruise":
        speed = length / segment[3]
        u = speed * np.clip(local_t, 0.0, segment[3])
        return start + np.outer(u, direction), np.outer(np.full(count, speed), direction), np.zeros((count, 3))
    raise ValueError(f"unknown segment {kind!r}")


def sample_path(segments: Sequence[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, points, velocities) every 4 ms, end included (`t[-1]` = the total), as `rungs.sample_tool_path`."""
    durations = [float(segment[-1]) for segment in segments]
    total = sum(durations)
    count = int(round(total / SAMPLE_PERIOD_S))
    t = np.arange(count + 1) * SAMPLE_PERIOD_S
    t[-1] = total
    boundaries = np.cumsum([0.0, *durations])
    which = np.clip(np.searchsorted(boundaries, t + 1e-12, side="right") - 1, 0, len(segments) - 1)
    points, velocities = np.zeros((count + 1, 3)), np.zeros((count + 1, 3))
    for index, segment in enumerate(segments):
        mask = which == index
        if mask.any():
            p, v, _ = _segment(segment, t[mask] - boundaries[index])
            points[mask], velocities[mask] = p, v
    return t, points, velocities


def band_time_s(speed_mm_s: float) -> float:
    """t_B: when the descent's reference crosses the band top."""
    return FIRST_HOLD_S + 2.0 * (HOVER_ABOVE_M - BAND_ABOVE_M) / (speed_mm_s / 1000.0)


def descent_segments(pose: TouchPose, speed_mm_s: float) -> tuple[tuple, ...]:
    v = speed_mm_s / 1000.0
    surface = np.asarray(pose.grasp_position_m, dtype=float)  # S = G: the tool site when the tip is on the surface
    up = np.array([0.0, 0.0, 1.0])
    hover, band, bottom = surface + HOVER_ABOVE_M * up, surface + BAND_ABOVE_M * up, surface - AIM_BELOW_M * up
    return (
        ("hold", hover, FIRST_HOLD_S),
        ("blend", hover, band, 0.0, v, 2.0 * (HOVER_ABOVE_M - BAND_ABOVE_M) / v),
        ("cruise", band, surface, BAND_ABOVE_M / v),
        ("blend", surface, bottom, v, 0.0, 2.0 * AIM_BELOW_M / v),
        ("hold", bottom, END_HOLD_S),
    )


def transfer_direction(pose: TouchPose) -> np.ndarray:
    hover = pose.hover_position_m
    return np.array([-hover[0], -hover[1], 0.0]) / float(np.linalg.norm(hover[:2]))


def transfer_segments(pose: TouchPose) -> tuple[tuple, ...]:
    v = POST_SPEED_MM_S / 1000.0
    hover = pose.hover_position_m
    u = transfer_direction(pose)
    first, second = hover + TRANSFER_BLEND_M * u, hover + (TRANSFER_BLEND_M + TRANSFER_CRUISE_M) * u
    end = hover + (2 * TRANSFER_BLEND_M + TRANSFER_CRUISE_M) * u
    return (
        ("hold", hover, FIRST_HOLD_S),
        ("blend", hover, first, 0.0, v, 2.0 * TRANSFER_BLEND_M / v),
        ("cruise", first, second, TRANSFER_CRUISE_M / v),
        ("blend", second, end, v, 0.0, 2.0 * TRANSFER_BLEND_M / v),
        ("hold", end, END_HOLD_S),
    )


@functools.lru_cache(maxsize=64)
def nominal_trajectory(pose_name: str, path: str, speed_mm_s: float) -> JointTrajectory:
    """The plain trajectory of one pose, path ("descent" | "transfer") and speed: every sample's joints solve the
    tool site's pose (seeded by the previous sample, the first by the station home), q̇ = J(q)⁻¹·(ṗ, 0), q̈ =
    np.gradient(q̇, t, edge_order=2), effort = the rigid-body feed-forward."""
    pose = touch_pose(pose_name)
    segments = descent_segments(pose, speed_mm_s) if path == "descent" else transfer_segments(pose)
    t, points, velocities = sample_path(segments)
    q = np.zeros((len(t), len(FIVEBAR_JOINTS)))
    qd = np.zeros_like(q)
    # WHY a real pose seeds at its hover: its grasp is far from the station home, where another branch of the IK
    # could answer; the hover is the solution the descent starts from (§9.11.4). A synthetic pose keeps §9.6's seed.
    seed = np.asarray(pose.hover_q if pose_name in REAL_POSES else STATION_HOME_Q, dtype=float)
    for index in range(len(t)):
        q[index] = seed = solve_pose(points[index], pose.rotation, seed)
        if np.any(velocities[index]):
            twist = np.concatenate([velocities[index], np.zeros(3)])
            qd[index] = np.linalg.solve(pose_jacobian(q[index]), twist)
    qdd = np.gradient(qd, t, axis=0, edge_order=2)
    effort = FivebarFeedforward("rigid_body")(q, qd, qdd)
    return JointTrajectory(t=t, joint_names=FIVEBAR_JOINTS, positions=q, velocities=qd, accelerations=qdd,
                           effort=effort)


# ── the controllers' messages (§9.6) ───────────────────────────────────────────────────────────────────────


def ramp_share(time_s: Any, band_s: float | None) -> np.ndarray:
    """λ(t) (§9.11.1): 0 until t_B − 0.06 s, linear to 1 at t_B, 1 after; 0 everywhere without a band (the post)."""
    time_s = np.asarray(time_s, dtype=float)
    if band_s is None:
        return np.zeros_like(time_s)
    return np.clip((time_s - (band_s - RAMP_S)) / RAMP_S, 0.0, 1.0)


def stiffness_factor(time_s: Any, band_s: float | None, floor: float = SOFT_FACTOR) -> np.ndarray:
    """f_s(t): 1 until t_B − 0.06 s, linear to `floor` at t_B, `floor` after; 1 everywhere without a band."""
    return 1.0 - (1.0 - float(floor)) * ramp_share(time_s, band_s)


def _path(episode: TouchEpisode) -> str:
    return "transfer" if episode.scene == "post" else "descent"


def touch_trajectory(episode: TouchEpisode) -> JointTrajectory | CompliantJointTrajectory:
    """`jtc_deployed`: the plain nominal; every other controller a `CompliantJointTrajectory` on it with its columns
    (§9.11.1)."""
    nominal = nominal_trajectory(episode.pose, _path(episode), float(episode.speed_mm_s))
    band = None if episode.scene == "post" else band_time_s(episode.speed_mm_s)
    return banded_message(nominal, episode.controller, band, z_joints(episode.pose))


def banded_message(nominal: JointTrajectory, controller: str, band_s: float | None,
                   z: Sequence[str]) -> JointTrajectory | CompliantJointTrajectory:
    """One controller's message on `nominal` with a touch band starting at `band_s` (None: no band) over the z joints
    `z` (§9.11.1, the sweep's §9.11.6): `jtc_deployed` the nominal itself; `plain` it wrapped with no column; a soft
    controller (factor s) stiffness kp·f_s, damping kd·√f_s on the z joints (NaN elsewhere), no cap; `cap_only` no gain
    column and a cap on the z joints and w1 of cap + λ·(min(cap, |gravity(q)| + m) − cap)."""
    if controller == "jtc_deployed":
        return nominal
    if controller == "plain":
        return CompliantJointTrajectory.plain(nominal)
    board = fivebar_board_config()
    n, joints = len(nominal), len(FIVEBAR_JOINTS)
    times = np.asarray(nominal.t, dtype=float)
    if controller in SOFT_FACTORS:
        f = stiffness_factor(times, band_s, SOFT_FACTORS[controller])
        stiffness = np.full((n, joints), np.nan)
        damping = np.full((n, joints), np.nan)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in z:
                stiffness[:, j] = board.kp_nm_rad[j] * f
                damping[:, j] = board.kd_nm_s_rad[j] * np.sqrt(f)  # the joint's damping ratio kept
        return CompliantJointTrajectory(trajectory=nominal, stiffness=stiffness, damping=damping)
    if controller == "cap_only":
        share = ramp_share(times, band_s)
        gravity = np.abs(FivebarFeedforward("gravity")(np.asarray(nominal.positions), np.zeros((n, joints)),
                                                       np.zeros((n, joints))))
        capped = _with_w1(z)
        max_effort = np.full((n, joints), np.nan)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in capped:
                cap = board.torque_cap_nm[j]
                banded = np.minimum(cap, gravity[:, j] + CAP_ONLY_MARGIN_NM[joint])
                max_effort[:, j] = cap + share * (banded - cap)
        return CompliantJointTrajectory(trajectory=nominal, max_effort=max_effort)
    raise KeyError(f"unknown touch controller {controller!r}; known: {TOUCH_CONTROLLERS}")


# ── scenes (§9.6) ──────────────────────────────────────────────────────────────────────────────────────────


def contact_damping_n_s_m(stiffness_n_m: float) -> float:
    """B = 2·0.3·√(K·1.6 kg): a contact damping ratio of 0.3 on the plan note's median mass behind the tip."""
    return 2.0 * CONTACT_DAMPING_RATIO * math.sqrt(stiffness_n_m * MASS_BEHIND_TIP_KG)


def touch_scene(episode: TouchEpisode) -> Scene:
    pose = touch_pose(episode.pose)
    start = tuple(pose.hover_q)
    if episode.scene == "free":
        return Scene(start_q=start)
    stiffness = (POST_STIFFNESS_N_MM if episode.scene == "post" else float(episode.stiffness_n_mm)) * 1000.0
    item = post = None
    if episode.scene == "item_early":
        grasp = pose.grasp_position_m
        item = ContactItem((grasp[0], grasp[1]), ITEM_SIZE_XY_M, ITEM_HEIGHT_M)
    elif episode.scene == "post":
        post = post_for(episode.pose)
    elif episode.scene != "belt":
        raise ValueError(f"unknown touch scene {episode.scene!r}")
    return Scene(
        belt=True,
        belt_speed_m_s=0.0,
        contact_stiffness_n_m=stiffness,
        contact_damping_n_s_m=contact_damping_n_s_m(stiffness),
        start_q=start,
        extras={"contact": FivebarContact(pose.surface_z_m, item=item, post=post)},
    )


@functools.lru_cache(maxsize=8)
def post_for(pose_name: str) -> ContactPost:
    """The post on the transfer line: its surface first meets the arm's contact geoms when the reference tool site
    is 50 mm along the line (orientation R), found by moving it along the line toward the arm until the geoms'
    first overlap (MuJoCo's own collision of the contact model's pairs), bisected to 1e-12 m."""
    import mujoco

    pose = touch_pose(pose_name)
    u = transfer_direction(pose)
    hover = pose.hover_position_m
    top = pose.surface_z_m + POST_HEIGHT_M
    meeting_q = solve_pose(hover + POST_MEETS_AT_M * u, pose.rotation, pose.hover_q)
    placeholder = ContactPost((hover[0] + u[0], hover[1] + u[1]), POST_RADIUS_M, top)
    model, _, arm_ids, scene_ids = _contact_model(0.0, _plant_truth(), FivebarContact(pose.surface_z_m, post=placeholder),
                                                  1e5, contact_damping_n_s_m(1e5))
    model = copy.deepcopy(model)
    data = mujoco.MjData(model)
    data.qpos[:] = _Chain(model).close(meeting_q)
    post_geom = int(model.geom("post").id)
    centre_z = float(model.geom_pos[post_geom][2])

    def overlaps(along: float) -> bool:
        model.geom_pos[post_geom] = (hover[0] + along * u[0], hover[1] + along * u[1], centre_z)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        return any(
            post_geom in (int(data.contact[i].geom[0]), int(data.contact[i].geom[1])) and data.contact[i].dist < 0.0
            for i in range(data.ncon)
        )

    del scene_ids, arm_ids  # every pair is arm geom x scene geom: a post contact is an arm contact
    far = POST_MEETS_AT_M + 0.40
    if overlaps(far):
        raise RuntimeError("post placement: the arm reaches the post even 0.45 m along the line")
    near = far
    while not overlaps(near):  # step toward the arm until the post overlaps a geom
        near -= 0.002
        if near < 0.0:
            raise RuntimeError("post placement: no arm geom on the transfer line")
    low, high = near, near + 0.002  # overlaps at low, clear at high
    for _ in range(50):
        middle = 0.5 * (low + high)
        if overlaps(middle):
            low = middle
        else:
            high = middle
    along = high
    return ContactPost((float(hover[0] + along * u[0]), float(hover[1] + along * u[1])), POST_RADIUS_M, float(top))


def _plant_truth() -> Any:
    from robot_controllers.bench.fivebar import FIVEBAR_TRUTH

    return FIVEBAR_TRUTH


# ── the rung and one episode ───────────────────────────────────────────────────────────────────────────────


class _OneMessage:
    """The input script: the episode's message at t = 0 (a class, not a lambda, so a rung pickles)."""

    def __init__(self, message: Any) -> None:
        self.message = message

    def __call__(self, start_q: np.ndarray) -> list[tuple[float, Any]]:
        return [(0.0, self.message)]


def touch_rung(episode: TouchEpisode, message: Any = None) -> Rung:
    """The episode as a rung: the trajectory's length + 0.5 s, + the back-out (0.2 + 5.625 + 0.3 s) under
    `watch_lift` whether or not the watch trips (§9.11.3)."""
    message = touch_trajectory(episode) if message is None else message
    nominal = message.nominal() if isinstance(message, CompliantJointTrajectory) else message
    duration = float(nominal.t[-1]) + EPISODE_TAIL_S + (BACK_OUT_S if episode.reaction == "watch_lift" else 0.0)
    return Rung(
        id=f"touch/{episode.key}",
        title=f"Touch: {episode.scene} at {episode.speed_mm_s:g} mm/s, {episode.pose}, {episode.controller}",
        box=JOINT_TRAJECTORY,
        family="contact",
        description="The five-bar's claw descends onto the belt (or an item 20 mm early, or strikes a post on a "
        "transfer); how hard the first hit and the press, and what the gears carry (amendment 9).",
        duration_s=duration,
        inputs=_OneMessage(message),
        scene=touch_scene(episode),
        timing=TOUCH_TIMING,
        objective="first_hit_peak_n",
        params={"speed_mm_s": episode.speed_mm_s, "pose": episode.pose, "scene": episode.scene,
                "reaction": episode.reaction, "controller": episode.controller, "lookahead": episode.lookahead},
        plant="bam_fivebar",
    )


class ContactWatch:
    """The real pick code's contact watch (bam_ws-armhold first_grasp.py:331-345): armed from wake `arm_after_s`;
    trips on the first tick at which some watched drive has been over its threshold on every tick since a tick t0
    with wake − t0 ≥ `hold_s` (1e-9 allowance; at 50 Hz the fourth tick in a row). It trips once."""

    def __init__(self, thresholds_nm: Mapping[str, float], hold_s: float, arm_after_s: float) -> None:
        self.thresholds_nm = dict(thresholds_nm)
        self.hold_s = float(hold_s)
        self.arm_after_s = float(arm_after_s)
        self._since: float | None = None
        self.tripped_at: float | None = None

    def update(self, wake_t: float, residual: Mapping[str, float]) -> float | None:
        """One host tick: the residual per drive (N·m). The trip time (this wake) on the tick it trips, else None."""
        if self.tripped_at is not None or wake_t < self.arm_after_s - 1e-9:
            return None
        over = any(float(residual.get(joint, 0.0)) > limit for joint, limit in self.thresholds_nm.items())
        if not over:
            self._since = None
            return None
        if self._since is None:
            self._since = float(wake_t)
        if wake_t - self._since >= self.hold_s - 1e-9:
            self.tripped_at = float(wake_t)
            return self.tripped_at
        return None


def contact_watch() -> ContactWatch:
    return ContactWatch(WATCH_THRESHOLDS_NM, hold_s=WATCH_HOLD_S, arm_after_s=WATCH_ARM_AFTER_S)


class WatchReaction:
    """The `watch` reaction for `run_episode`: each wake, the residual |tau − tau_ff| of the board sample the host
    read feeds the watch; on the first wake ≥ trip + 0.165 s the input is replaced by a one-sample hold at the
    controller's predicted position (velocity 0, the gravity feed-forward; for a compliant message, the columns
    sampled at that clock). Events `watch_trip` and `watch_stop` carry that tick's wake."""

    def __init__(self, message: Any) -> None:
        self.message = message
        self.watch = contact_watch()
        self.stopped = False
        self._gravity = FivebarFeedforward("gravity")

    def __call__(self, wake: float, state: Any, plant: Any, controller: Any, events: list) -> Any:
        if self.stopped:
            return None
        trip = self.watch.tripped_at
        if trip is None:
            sample = plant.board_sample(state.header.stamp)
            if sample is None:
                return None
            residual = np.abs(sample["tau"] - sample["tau_ff"])
            joints = tuple(plant.joint_names)
            if self.watch.update(wake, dict(zip(joints, residual.tolist(), strict=True))) is not None:
                events.append({"t": float(wake), "kind": "watch_trip"})
            return None
        if wake < trip + WATCH_STOP_DELAY_S - 1e-9:
            return None
        self.stopped = True
        events.append({"t": float(wake), "kind": "watch_stop", "trip_t": float(trip)})
        return self.hold(controller)

    def hold(self, controller: Any) -> Any:
        clock = float(controller.clock_s)
        position = np.asarray(controller.predicted_state(clock).position, dtype=float)
        nominal = self.message.nominal() if isinstance(self.message, CompliantJointTrajectory) else self.message
        joints = len(nominal.joint_names)
        hold = JointTrajectory(
            t=np.array([0.0]), joint_names=nominal.joint_names, positions=position[None, :],
            velocities=np.zeros((1, joints)),
            effort=self._gravity(position, np.zeros(joints), np.zeros(joints))[None, :],
        )
        if not isinstance(self.message, CompliantJointTrajectory):
            return hold
        stiffness, damping, max_effort = self.message.gains_at(clock, extrapolate="clamp")

        def row(values: np.ndarray | None) -> np.ndarray | None:
            return None if values is None else np.asarray(values, dtype=float)[None, :]

        return CompliantJointTrajectory(trajectory=hold, stiffness=row(stiffness), damping=row(damping),
                                        max_effort=row(max_effort))


# ── round 2's watch, as the real code runs it, and the back-out (§9.11.3) ──────────────────────────────────


class RealContactWatch:
    """bam_ws-armhold first_grasp.py `ContactWatch` (5236-5372) on the bench: per watched drive the residual (the
    caller's raw value: measured torque less the previous tick's feed-forward) less a baseline, the per-drive median
    of the first `baseline_ticks` residuals (never judged); on a judged tick, some drive with |residual| over its
    margin counts one, any other tick (or one not judged) resets the count; the `debounce`-th in a row trips. It
    trips once. `observe` returns the trip record `{"t", "joints", "residual_nm"}` on that tick, else None."""

    def __init__(self, margins_nm: Mapping[str, float] = WATCH_MARGINS_NM, baseline_ticks: int = CONTACT_BASELINE_TICKS,
                 debounce: int = CONTACT_DEBOUNCE_TICKS) -> None:
        self.margins_nm = {str(joint): float(value) for joint, value in margins_nm.items()}
        self.joints = tuple(self.margins_nm)
        self._margins = np.array([self.margins_nm[j] for j in self.joints])
        self.baseline_ticks, self.debounce = int(baseline_ticks), int(debounce)
        self._raw: list[np.ndarray] = []
        self.baseline: np.ndarray | None = None
        self.over = 0
        self.tripped: dict[str, Any] | None = None
        self.max_abs_judged = np.zeros(len(self.joints))

    def observe(self, wake_t: float, residual_nm: Mapping[str, float], judged: bool) -> dict[str, Any] | None:
        values = np.array([float(residual_nm.get(joint, math.nan)) for joint in self.joints])
        if self.tripped is not None:
            return None
        if self.baseline is None:
            self._raw.append(values)
            if len(self._raw) >= self.baseline_ticks:
                with np.errstate(all="ignore"):
                    base = np.nanmedian(np.array(self._raw[: self.baseline_ticks]), axis=0)
                self.baseline = np.where(np.isfinite(base), base, 0.0)
            return None
        residual = values - self.baseline
        finite = np.isfinite(residual)
        magnitude = np.where(finite, np.abs(residual), 0.0)
        if not judged:
            self.over = 0
            return None
        self.max_abs_judged = np.maximum(self.max_abs_judged, magnitude)
        over = finite & (magnitude > self._margins)
        self.over = self.over + 1 if over.any() else 0
        if self.over >= self.debounce:
            self.tripped = {
                "t": float(wake_t),
                "joints": [self.joints[i] for i in np.nonzero(over)[0]],
                "residual_nm": {self.joints[i]: float(residual[i]) for i in range(len(self.joints)) if finite[i]},
            }
            return self.tripped
        return None


class JudgeMask:
    """When the real watch judges (§9.11.3): trajectory time s ≤ the nominal's end and |ż_ref(s)| ≥ 0.25 × the
    largest, ż_ref = np.gradient of the nominal's tool z on its own grid, linear between samples; a path whose
    largest |ż_ref| is under 1 mm/s (a horizontal transfer) is judged on every tick up to its end."""

    def __init__(self, nominal: JointTrajectory) -> None:
        self.t = np.asarray(nominal.t, dtype=float)
        z = tool_position(np.asarray(nominal.positions, dtype=float))[:, 2]
        self.speed = np.abs(np.gradient(z, self.t))
        self.top = float(self.speed.max()) if self.speed.size else 0.0
        self.end = float(self.t[-1])

    def __call__(self, s: float) -> bool:
        if s > self.end + 1e-9:
            return False
        if self.top < JUDGE_STILL_M_S:
            return True
        return bool(float(np.interp(s, self.t, self.speed)) >= JUDGE_SPEED_FRACTION * self.top)


def watch_judged(nominal: JointTrajectory, s: float) -> bool:
    """Whether the real watch judges trajectory time `s` of `nominal` (`JudgeMask`)."""
    return JudgeMask(nominal)(float(s))


def lift_trajectory(q_m: Any) -> JointTrajectory:
    """The back-out after a trip (§9.11.3): hold 0.2 s at the measured q_m (velocity 0, the gravity feed-forward),
    then 30 mm straight up from the tool site at q_m, its rotation kept, one rest-to-rest quintic of 5.625 s (peak 10
    mm/s), every 4 ms with the end, joints by §9.6's IK seeded at q_m, q̇ = J⁻¹·(ṗ, 0), q̈ = np.gradient, the
    rigid-body effort; then the last sample held (the sampler holds the end)."""
    q_m = np.asarray(q_m, dtype=float)
    start, rotation = site_pose(q_m)
    top = start + np.array([0.0, 0.0, CONTACT_LIFT_M])
    t, points, velocities = sample_path((("hold", start, BACK_OUT_HOLD_S),
                                         ("blend", start, top, 0.0, 0.0, LIFT_S)))
    q = np.zeros((len(t), len(q_m)))
    qd = np.zeros_like(q)
    seed = q_m
    for index in range(len(t)):
        if t[index] <= BACK_OUT_HOLD_S + 1e-12:
            q[index] = q_m  # the hold: exactly where the arm was measured
            continue
        q[index] = seed = solve_pose(points[index], rotation, seed)
        if np.any(velocities[index]):
            qd[index] = np.linalg.solve(pose_jacobian(q[index]), np.concatenate([velocities[index], np.zeros(3)]))
    qdd = np.gradient(qd, t, axis=0, edge_order=2)
    effort = FivebarFeedforward("rigid_body")(q, qd, qdd)
    holding = t <= BACK_OUT_HOLD_S + 1e-12
    effort[holding] = FivebarFeedforward("gravity")(q_m, np.zeros(len(q_m)), np.zeros(len(q_m)))
    return JointTrajectory(t=t, joint_names=FIVEBAR_JOINTS, positions=q, velocities=qd, accelerations=qdd,
                           effort=effort)


class _FeedforwardRecordingPlant(FivebarPlant):
    """`FivebarPlant()` that remembers the feed-forward of the last command written: what the real watch subtracts
    (the host's previous tick's)."""

    def __init__(self) -> None:
        super().__init__()
        self.sent_feedforward: np.ndarray | None = None

    def write(self, command: Any, defines: Any = None) -> Any:
        effort = command.feedforward_effort
        self.sent_feedforward = (np.zeros(len(self.joint_names)) if effort is None
                                 else np.asarray(effort, dtype=float).copy())
        return super().write(command, defines)


class WatchLiftReaction:
    """The `watch_lift` reaction for `run_episode` (§9.11.3). Each wake k ≥ 1, residual = the measured torque of the
    board sample the host read (`tau`) less the feed-forward sent on tick k − 1, into `RealContactWatch` (judged per
    `JudgeMask` at s = wake); on the trip tick the event `watch_trip`; on the next wake the input is replaced by ONE
    plain `lift_trajectory` from the measured position read that tick (events `watch_stop` at that wake and
    `watch_lift` at its lift's start). WHY plain: the real back-out runs at the session's gains, and a plain input
    clears a compliant controller's columns."""

    def __init__(self, message: Any) -> None:
        nominal = message.nominal() if isinstance(message, CompliantJointTrajectory) else message
        self.judge = JudgeMask(nominal)
        self.watch = RealContactWatch()
        self.tick = 0
        self.trip: dict[str, Any] | None = None
        self.stopped = False

    def __call__(self, wake: float, state: Any, plant: Any, controller: Any, events: list) -> Any:
        if self.stopped:
            return None
        if self.trip is not None:
            self.stopped = True
            q_m = np.asarray(state.joint_state().position, dtype=float)
            events.append({"t": float(wake), "kind": "watch_stop", "trip_t": float(self.trip["t"])})
            events.append({"t": float(wake) + BACK_OUT_HOLD_S, "kind": "watch_lift", "lift_m": CONTACT_LIFT_M,
                           "duration_s": LIFT_S})
            return lift_trajectory(q_m)
        k = self.tick
        self.tick += 1
        previous = getattr(plant, "sent_feedforward", None)
        if k == 0 or previous is None:
            return None  # tick 0 has no previous command: not observed
        sample = plant.board_sample(state.header.stamp)
        if sample is None:
            return None
        joints = tuple(plant.joint_names)
        residual = {joint: float(sample["tau"][j] - previous[j]) for j, joint in enumerate(joints)
                    if joint in self.watch.margins_nm}
        trip = self.watch.observe(wake, residual, self.judge(float(wake)))
        if trip is not None:
            self.trip = trip
            events.append({"t": float(wake), "kind": "watch_trip", "joints": list(trip["joints"]),
                           "residual_nm": dict(trip["residual_nm"])})
        return None


# ── the controller an episode runs (§9.11.5) ──────────────────────────────────────────────────────────────


def touch_lookahead_s() -> tuple[float, ...]:
    """The bus-delay lookahead per drive (s): `population.scenario_calibration("bam_fivebar", TOUCH_BUS, 50.0)`'s
    `lookahead_s`, frozen as `TOUCH_LOOKAHEAD_MS` (the calibration is a simulation; a test asserts it still returns
    these)."""
    return tuple(ms / 1000.0 for ms in TOUCH_LOOKAHEAD_MS)


@functools.lru_cache(maxsize=1)
def _calibrated_spec() -> Any:
    from robot_controllers.bench.layouts import layout_spec

    ff_model, ff_at, fb_model, fb_at, interpolation = TOUCH_LAYOUT
    return layout_spec(ff_model, ff_at, fb_model, fb_at, touch_lookahead_s(), interpolation, arm="bam_fivebar")


def touch_controller_spec(episode: Any) -> Any:
    """The `ControllerSpec` an episode runs: for lookahead "calibrated" (every round-2 episode, whatever the
    controller) the layout controller with the trajectory's effort, the board's gains and the bus-delay lookahead
    with the secant (P4s's family); for "none" round 1's `joint_trajectory_controller` (jtc_deployed) or
    `compliant_trajectory_controller`."""
    if getattr(episode, "lookahead", "calibrated") == "calibrated":
        return _calibrated_spec()
    from robot_controllers import controller

    return controller(CONTROLLER_SPECS[episode.controller])


def run_touch_episode(episode: TouchEpisode, message: Any = None) -> EpisodeLog:
    """One episode on the five-bar twin (seed 0, the deployed boards), with the watch its reaction names: round 2's
    `watch_lift` or round 1's `watch` (the freeze, kept as the reference)."""
    from robot_controllers.bench.loop import run_episode

    message = touch_trajectory(episode) if message is None else message
    rung = touch_rung(episode, message)
    spec = touch_controller_spec(episode)
    if episode.reaction == "watch_lift":
        return run_episode(spec, rung, seed=SEED, reaction=WatchLiftReaction(message),
                           plant_factory=_FeedforwardRecordingPlant)
    reaction = WatchReaction(message) if episode.reaction == "watch" else None
    return run_episode(spec, rung, seed=SEED, reaction=reaction)


# ── one ledger row ─────────────────────────────────────────────────────────────────────────────────────────


def _significant(values: Any, digits: int = TRACE_DIGITS) -> list[float | None]:
    out = []
    for value in np.asarray(values, dtype=float).reshape(-1):
        out.append(float(f"{value:.{digits}g}") if math.isfinite(value) else None)
    return out


def touch_trace(log: EpisodeLog, anchor_t: float, end_t: float | None = None) -> dict[str, list[float | None]]:
    """§9.8's trace at 1 kHz over [anchor − 50 ms, anchor + 0.5 s] (to `end_t` when later: a back-out's lift end +
    0.3 s, §9.11.7): |contact force|, tool z − reference tool z (mm), each drive's gear torque ÷ its rated torque
    (signed), 4 significant digits."""
    t = np.asarray(log.t, dtype=float)
    stop = max(anchor_t + TRACE_AFTER_S, end_t if end_t is not None else -math.inf)
    grid = np.arange(max(t[0], anchor_t - TRACE_BEFORE_S), min(t[-1], stop) + 1e-9, 1.0 / TRACE_RATE_HZ)
    picks = np.unique(np.clip(np.searchsorted(t, grid - 1e-9), 0, t.size - 1))
    out: dict[str, list[float | None]] = {"t": _significant(t[picks])}
    out["tool_force_n"] = _significant(np.linalg.norm(np.asarray(log.contact_force)[picks], axis=1))
    if log.ref_tool_pos is not None:
        reference_z = np.interp(t[picks], np.asarray(log.sent_t), np.asarray(log.ref_tool_pos)[:, 2])
        out["tool_z_err_mm"] = _significant(1000.0 * (np.asarray(log.tool_pos)[picks, 2] - reference_z))
    else:
        out["tool_z_err_mm"] = [None] * len(picks)
    for j, joint in enumerate(log.joint_names):
        rating = FIVEBAR_GEAR_RATINGS[joint].rated_nm
        values = (np.full(len(picks), np.nan) if log.gear_torque is None
                  else np.asarray(log.gear_torque)[picks, j] / rating)
        out[f"gear_ratio.{joint}"] = _significant(values)
    return out


def planned_contact_s(episode: TouchEpisode) -> float:
    """When the reference meets the planned obstacle: the surface crossing (the item's top 20 mm earlier: still in
    the cruise, so 0.020 / v sooner) or, for the post, the reference at 50 mm along the line."""
    if episode.scene == "post":
        v = POST_SPEED_MM_S / 1000.0
        # 30 mm of blend (2·0.03/v), then 20 mm of the 40 mm cruise
        return FIRST_HOLD_S + 2.0 * TRANSFER_BLEND_M / v + (POST_MEETS_AT_M - TRANSFER_BLEND_M) / v
    v = episode.speed_mm_s / 1000.0
    surface = band_time_s(episode.speed_mm_s) + BAND_ABOVE_M / v
    return surface - (ITEM_HEIGHT_M / v if episode.scene == "item_early" else 0.0)


def tip_z_m(q_rows: Any, tool_z_m: Any) -> np.ndarray:
    """The claw tip sphere's lowest point (world z, m) per row: the tool site's z less `tool_tip_below_site_m(q)`, on
    one kinematic chain for every row."""
    from robot_controllers.bench.fivebar import CLAW_TIP_RADIUS_M, _claw_tip

    chain = _kinematics()
    site = chain.model.site(TOOL_SITE).id
    tip, _ = _claw_tip()
    rows = np.atleast_2d(np.asarray(q_rows, dtype=float))
    below = np.empty(rows.shape[0])
    for index in range(rows.shape[0]):
        chain.close(rows[index])
        centre = chain.data.site_xpos[site] + chain.data.site_xmat[site].reshape(3, 3) @ tip
        below[index] = chain.data.site_xpos[site][2] - (centre[2] - CLAW_TIP_RADIUS_M)
    return np.asarray(tool_z_m, dtype=float).reshape(-1) - below


def touch_row(episode: TouchEpisode, log: EpisodeLog, *, trace: bool = False) -> dict[str, Any]:
    """The ledger row (§9.8, §9.11.7): the episode's fields and key, `touched`, `touch_t`, metrics (touch_metrics with
    cap_hold_s per drive, tool_p95_mm, tracking_p95_deg, reach_error_mm on a free row, belt_gap_mm on a belt row),
    events; no trace (`touch_trace` goes to the sidecar; `trace=True` adds it, for a one-off look). `gates` and
    `passed` are filled by `judge_rows` once every row is in (G1 and G1b need the JTC's free row)."""
    from robot_controllers.metrics import tracking
    from robot_controllers.metrics.contact import first_touch_index
    from robot_controllers.metrics.episode import _json_value
    from robot_controllers.metrics.touch import belt_gap_mm, reach_error_mm, touch_metrics, watch_stop_t

    metrics = touch_metrics(log, ratings=FIVEBAR_GEAR_RATINGS, stop_t=watch_stop_t(log.events))
    errors = tracking.joint_errors(log.sent_t, log.ref_position, log.t, log.q)
    metrics["tracking_p95_deg"] = tracking.joint_tracking_metrics(errors)["tracking_p95_deg"]
    metrics["tool_p95_mm"] = tracking.tool_tracking_metrics(log.sent_t, log.ref_tool_pos, log.t, log.tool_pos)[
        "tool_p95_mm"]
    pose = touch_pose(episode.pose)
    nominal = nominal_trajectory(episode.pose, _path(episode), float(episode.speed_mm_s))
    end_s = float(nominal.t[-1])
    t = np.asarray(log.t, dtype=float)
    tool_z = np.asarray(log.tool_pos, dtype=float)[:, 2]
    metrics["reach_error_mm"] = None
    metrics["belt_gap_mm"] = None
    if episode.scene == "free":
        metrics["reach_error_mm"] = reach_error_mm(t, tool_z, planned_z_m=pose.grasp_position_m[2] - AIM_BELOW_M,
                                                   end_s=end_s)
    elif episode.scene == "belt":
        start_s = band_time_s(episode.speed_mm_s)
        window = (t >= start_s - 1e-9) & (t <= end_s + 1e-9)
        if window.any():
            tips = tip_z_m(np.asarray(log.q)[window], tool_z[window])
            metrics["belt_gap_mm"] = belt_gap_mm(t[window], tips, surface_z_m=pose.surface_z_m, start_s=start_s,
                                                 end_s=end_s)
    metrics = {name: (None if value is None or not math.isfinite(float(value)) else float(value))
               for name, value in metrics.items()}
    touch = first_touch_index(log.in_contact)
    anchor = float(log.t[touch]) if touch is not None else planned_contact_s(episode)
    kept = {"touch", "watch_trip", "watch_stop", "watch_lift", "abort", "diverged", "watchdog", "refused"}
    row: dict[str, Any] = {
        **asdict(episode),
        "key": episode.key,
        "touched": touch is not None,
        "touch_t": anchor if touch is not None else None,
        "planned_contact_t": planned_contact_s(episode),
        "metrics": metrics,
        "gates": [],
        "passed": None,
        "events": [_json_value(dict(e)) for e in log.events if e.get("kind") in kept],
        "wall_s": float(log.meta.get("wall_s", 0.0)),
    }
    if trace:
        row["trace"] = touch_trace(log, anchor, trace_end_s(log))
    return row


def trace_end_s(log: EpisodeLog) -> float | None:
    """A row with a `watch_stop`: the lift's end + 0.3 s (the sidecar's window extends to it)."""
    from robot_controllers.metrics.touch import watch_stop_t

    stop = watch_stop_t(log.events)
    return None if stop is None else stop + BACK_OUT_HOLD_S + LIFT_S + BACK_OUT_TAIL_S


# ── gates and the headline (§9.7, §9.11.2, §9.11.8) ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TouchGateResult(GateResult):
    """`bench.types.GateResult` with its value also named `measured` (the ledger's word)."""

    @property
    def measured(self) -> float | None:
        return self.value

    @classmethod
    def of(cls, result: GateResult) -> TouchGateResult:
        return cls(result.gate, result.value, result.passed, result.note)


G2 = (
    Gate("first_hit_peak_n", "<=", 30.0, "G2: a planned touch hits the belt with more than 30 N"),
    Gate("gear_load_ratio_max", "<=", 0.6, "G2: a planned touch loads a gear past 0.6 of its rating"),
)
G2B = Gate("belt_gap_mm", "<=", 0.0, "G2b: a planned touch never reached the belt")
G3 = (
    Gate("press_peak_n", "<=", 30.0, "G3: an item 20 mm early is pressed with more than 30 N"),
    Gate("gear_load_ratio_max", "<=", 1.0, "G3: an item 20 mm early loads a gear past its rating"),
    Gate("cap_hold_max_s", "<=", 0.1, "G3: a drive sits at its torque cap for more than 0.1 s"),
)
G4 = (
    Gate("gear_momentary_ratio_max", "<=", 1.0, "G4: a strike at session speed passes a gear's momentary limit"),
    Gate("force_release_s", "<=", 0.2, "G4: the force does not let go within 0.2 s of the watch's stop"),
)
G1_FACTOR = 1.10
G1B_MARGIN_MM = 2.0


def g1_gate(jtc_value: float | None) -> Gate:
    value = math.nan if jtc_value is None else G1_FACTOR * float(jtc_value)
    return Gate("tool_p95_mm", "<=", value, "G1: in free space it tracks more than 10 % worse than the JTC")


def g1b_gate(jtc_value: float | None) -> Gate:
    value = math.nan if jtc_value is None else float(jtc_value) + G1B_MARGIN_MM
    return Gate("reach_error_mm", "<=", value,
                "G1b: it rests more than 2 mm higher above its planned end than the deployed JTC does")


def _relative(gate: Gate, measured: Any, jtc_value: Any, metric: str) -> TouchGateResult:
    if jtc_value is None:
        return TouchGateResult(gate, measured, False, f"not measured: no jtc_deployed {metric} at this pose and speed")
    result = TouchGateResult.of(judge(gate, measured))
    if not result.passed and result.value is not None and metric == "reach_error_mm":
        return TouchGateResult(gate, result.value, False, f"rests {result.value:.1f} mm above the plan, the deployed "
                                                          f"JTC {float(jtc_value):.1f} mm")
    return result


def touch_gates(row: Mapping[str, Any], *, jtc_free_row: Mapping[str, Any] | None = None) -> tuple[GateResult, ...]:
    """The row's round-2 gates (§9.7, §9.11.2, §9.11.8), judged by `bench.types.judge` (a None is "not measured" and
    fails): free G1 and G1b (both against the JTC's free row at the same pose and speed), belt G2 and G2b (every
    reaction), item_early G3 (every reaction), post G4 under a watch (none under reaction `none`: reported)."""
    metrics = row.get("metrics") or {}
    scene = row["scene"]
    if scene == "free":
        jtc = (jtc_free_row.get("metrics") or {}) if jtc_free_row is not None else {}
        return (_relative(g1_gate(jtc.get("tool_p95_mm")), metrics.get("tool_p95_mm"), jtc.get("tool_p95_mm"),
                          "tool_p95_mm"),
                _relative(g1b_gate(jtc.get("reach_error_mm")), metrics.get("reach_error_mm"),
                          jtc.get("reach_error_mm"), "reach_error_mm"))
    if scene == "post" and row["reaction"] == "none":
        return ()
    if scene == "belt":
        results = [TouchGateResult.of(judge(gate, metrics.get(gate.metric))) for gate in G2]
        gap = metrics.get("belt_gap_mm")
        g2b = TouchGateResult.of(judge(G2B, gap))
        if not g2b.passed and g2b.value is not None:
            g2b = TouchGateResult(G2B, g2b.value, False, f"the tip stopped {g2b.value:.1f} mm above the belt")
        return (*results, g2b)
    gates = {"item_early": G3, "post": G4}[scene]
    return tuple(TouchGateResult.of(judge(gate, metrics.get(gate.metric))) for gate in gates)


def _jtc_free_rows(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, float], Mapping[str, Any]]:
    return {(r["pose"], float(r["speed_mm_s"])): r for r in rows
            if r["scene"] == "free" and r["controller"] == "jtc_deployed"}


def judge_rows(rows: list[dict[str, Any]]) -> None:
    """Fill every row's `gates` (gate_rows) and `passed` (None for a row with no gate)."""
    jtc = _jtc_free_rows(rows)
    for row in rows:
        results = touch_gates(row, jtc_free_row=jtc.get((row["pose"], float(row["speed_mm_s"]))))
        row["gates"] = _json_safe(gate_rows(results))
        row["passed"] = all(r.passed for r in results) if results else None


# the headline's checks in their order (§9.11.8): label, metric, scene
HEADLINE_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("G1b", "reach_error_mm", "free"),
    ("G2b", "belt_gap_mm", "belt"),
    ("G2", "first_hit_peak_n", "belt"),
    ("G2", "gear_load_ratio_max", "belt"),
    ("G3", "press_peak_n", "item_early"),
    ("G3", "gear_load_ratio_max", "item_early"),
    ("G3", "cap_hold_max_s", "item_early"),
)
HEADLINE_REACTION = "watch_lift"


class _Index:
    """The rows the headline reads, by (controller, scene, speed, stiffness, pose)."""

    def __init__(self, rows: Iterable[Mapping[str, Any]]) -> None:
        self.rows: dict[tuple, Mapping[str, Any]] = {}
        rows = list(rows)
        self.jtc = _jtc_free_rows(rows)
        for row in rows:
            scene = row["scene"]
            if scene == "free":
                key = (row["controller"], scene, float(row["speed_mm_s"]), None, row["pose"])
            elif scene in ("belt", "item_early") and row["reaction"] == HEADLINE_REACTION:
                key = (row["controller"], scene, float(row["speed_mm_s"]), float(row["stiffness_n_mm"]), row["pose"])
            else:
                continue
            self.rows[key] = row

    def failures(self, controller: str, stiffness: float, speed: float) -> list[dict[str, Any]]:
        """Every failing check at one speed, in the headline's order (gate, then pose R1 → R3)."""
        out = []
        for label, metric, scene in HEADLINE_CHECKS:
            for pose in TOUCH_POSES:
                key = (controller, scene, float(speed), None if scene == "free" else float(stiffness), pose)
                row = self.rows.get(key)
                if row is None:
                    out.append(_failure(label, metric, pose, scene, speed, None, None))
                    continue
                jtc = self.jtc.get((pose, float(speed))) if scene == "free" else None
                results = [r for r in touch_gates(row, jtc_free_row=jtc)
                           if r.gate.metric == metric and r.gate.why.split(":")[0] == label]
                if not results or not all(r.passed for r in results):
                    measured = results[0].value if results else None
                    out.append(_failure(label, metric, pose, scene, speed, measured, row))
        return out


def _failure(label: str, metric: str, pose: str, scene: str, speed: float, measured: float | None,
             row: Mapping[str, Any] | None) -> dict[str, Any]:
    drive = None
    if row is not None and metric in ("gear_load_ratio_max", "cap_hold_max_s"):
        prefix = "gear_load_ratio." if metric == "gear_load_ratio_max" else "cap_hold_s."
        values = {joint: (row.get("metrics") or {}).get(prefix + joint) for joint in FIVEBAR_JOINTS}
        values = {joint: float(v) for joint, v in values.items() if v is not None}
        if values:
            drive = max(values, key=values.get)
    return {"speed_mm_s": float(speed), "gate": label, "metric": metric, "pose": pose, "scene": scene,
            "measured": None if measured is None else float(measured), "drive": drive}


def _safe(index: _Index, controller: str, stiffness: float) -> tuple[float | None, list[dict[str, Any]]]:
    safe = None
    for speed in TOUCH_SPEEDS_MM_S:
        failures = index.failures(controller, stiffness, speed)
        if failures:
            return safe, failures
        safe = float(speed)
    return safe, []


def safe_touch_speeds(rows: Iterable[Mapping[str, Any]]) -> dict[str, float | None]:
    """Round 2's headline (§9.11.8): for each of the first four controllers × belt stiffness (key
    `controller|stiffness|watch_lift`), the highest listed speed s such that at s and every lower listed speed, for
    every pose, the free row passes G1b, the belt `watch_lift` row G2 and G2b, and the item_early `watch_lift` row
    G3; None when 10 mm/s fails (a missing row or metric fails). WHY "and every lower": a safe speed that a slower
    touch fails is not safe."""
    index = _Index(rows)
    return {f"{controller}|{stiffness:g}|{HEADLINE_REACTION}": _safe(index, controller, stiffness)[0]
            for controller in MAIN_CONTROLLERS for stiffness in BELT_STIFFNESS_N_MM}


def headline(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per controller: `speed_mm_s` = the lower of its two stiffnesses' safe speeds (None if either is None),
    `stiffness_n_mm` = the one giving it (ties: 2.7), `limiting` = at the lowest listed speed failing at that stiffness
    the first failing check (G1b, G2b, G2, G3; poses R1 → R3) with the drive named for a gear or cap-hold metric; None
    when 340 mm/s passes."""
    index = _Index(rows)
    out: dict[str, dict[str, Any]] = {}
    for controller in MAIN_CONTROLLERS:
        per = {stiffness: _safe(index, controller, stiffness) for stiffness in BELT_STIFFNESS_N_MM}

        def rank(stiffness: float, per: dict = per) -> tuple[float, int]:
            speed = per[stiffness][0]
            return (-1.0 if speed is None else speed, BELT_STIFFNESS_N_MM.index(stiffness))

        stiffness = min(BELT_STIFFNESS_N_MM, key=rank)  # the lowest speed; ties: the first listed (2.7)
        speed, failures = per[stiffness]
        out[controller] = {"speed_mm_s": speed, "stiffness_n_mm": stiffness,
                           "limiting": failures[0] if failures else None,
                           "per_stiffness": {f"{k:g}": per[k][0] for k in BELT_STIFFNESS_N_MM}}
    return out


def _passing(rows: Sequence[Mapping[str, Any]], label: str) -> tuple[int, int]:
    passed = total = 0
    for row in rows:
        mine = [g for g in row.get("gates") or [] if str(g.get("why", "")).split(":")[0] == label]
        if mine:
            total += 1
            passed += all(g["passed"] for g in mine)
    return passed, total


def summarize(rows: list[dict[str, Any]], sweep_rows: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """The ledger's summary (§9.11.7): the headline and its safe speeds, G1, G1b and G4 per controller, the
    continuity of `soft_z_03` with round 1's `soft_z`, the sweep's S1 / S2."""
    g1: dict[str, Any] = {}
    g1b: dict[str, Any] = {}
    g4: dict[str, Any] = {}
    for controller in TOUCH_CONTROLLERS:
        free = [r for r in rows if r["scene"] == "free" and r["controller"] == controller]
        passed, total = _passing(free, "G1")
        g1[controller] = {"passed": passed, "total": total,
                          "worst_tool_p95_mm": _max(r["metrics"].get("tool_p95_mm") for r in free)}
        passed, total = _passing(free, "G1b")
        reach = [r["metrics"].get("reach_error_mm") for r in free]
        g1b[controller] = {"passed": passed, "total": total, "reach_error_mm_min": _min(reach),
                           "reach_error_mm_max": _max(reach)}
        if controller in MAIN_CONTROLLERS:
            post = [r for r in rows if r["scene"] == "post" and r["controller"] == controller
                    and r["reaction"] == HEADLINE_REACTION]
            passed, total = _passing(post, "G4")
            g4[controller] = {
                "passed": passed, "total": total,
                "worst_gear_momentary_ratio": _max(r["metrics"].get("gear_momentary_ratio_max") for r in post),
                "worst_force_release_s": _max(r["metrics"].get("force_release_s") for r in post),
                "tripped": sum(any(e.get("kind") == "watch_trip" for e in r.get("events") or []) for r in post),
            }
    soft = [r for r in rows if r["controller"] == "soft_z_03"]
    belt = [r for r in soft if r["scene"] == "belt" and r["reaction"] == "none"]
    reach = [r["metrics"].get("reach_error_mm") for r in soft if r["scene"] == "free"]
    continuity = {
        "soft_z_03": {"belt_rows": len(belt), "never_touched": sum(not r.get("touched") for r in belt),
                      "reach_error_mm_min": _min(reach), "reach_error_mm_max": _max(reach),
                      "poses": list(TOUCH_POSES), "lookahead": "calibrated"},
        "round_1_soft_z": dict(ROUND_1_SOFT_Z),
    }
    sweep: dict[str, Any] = {}
    if sweep_rows:
        plain = [r for r in sweep_rows if r["run"] == "plain"]
        sweep["S1"] = {"passed": sum(bool(r["passed"]) for r in plain), "total": len(plain)}
        sweep["S2"] = {}
        for run in ("soft_z_05", "soft_z_07", "cap_only"):
            mine = [r for r in sweep_rows if r["run"] == run]
            sweep["S2"][run] = {"passed": sum(bool(r["passed"]) for r in mine), "total": len(mine)}
        jtc = [r for r in sweep_rows if r["run"] == "jtc_deployed"]
        sweep["jtc_tool_p95_mm_max"] = _max(r["metrics"].get("tool_p95_mm") for r in jtc)
    return _rounded({"safe_touch_speed": safe_touch_speeds(rows), "headline": headline(rows), "g1": g1,
                     "g1b": g1b, "g4": g4, "continuity": continuity, "sweep": sweep})


# round 1's soft_z (ledger 07e6a41, P1-P3, no lookahead): 21 of its 54 belt rows under reaction none never touched;
# its free rows rested 7-11 mm above the planned end (the JTC 0.6-4 mm)
ROUND_1_SOFT_Z = {"ledger": "07e6a41", "belt_rows": 54, "never_touched": 21, "reach_error_mm_range": [7.0, 11.0],
                  "jtc_reach_error_mm_range": [0.6, 4.0], "poses": list(ROUND_1_POSES), "lookahead": "none"}


def _max(values: Iterable[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return max(present) if present else None


def _min(values: Iterable[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return min(present) if present else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _rounded(value: Any, digits: int = LEDGER_DIGITS) -> Any:
    """`value` JSON-safe with every float at `digits` significant digits (§9.11.7)."""
    value = _json_safe(value)
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    return value


# ── the definition, the run, the ledger and its sidecar (§9.11.7) ──────────────────────────────────────────


def definition() -> dict[str, Any]:
    """Everything §9.11 freezes (and the §9.6 parts it keeps), as data."""
    from robot_controllers.bench.touch_sweep import sweep_definition

    board = fivebar_board_config()
    poses = {}
    for name in TOUCH_POSES:
        pose = touch_pose(name)
        poses[name] = {
            "grasp_position_m": list(pose.grasp_position_m), "rotation": pose.rotation.tolist(),
            "grasp_q_deg": np.degrees(pose.grasp_q).tolist(), "hover_q_deg": np.degrees(pose.hover_q).tolist(),
            "real_hover_q_deg": np.degrees(pose.real_hover_q).tolist(),
            "surface_z_m": pose.surface_z_m, "real_belt_z_m": pose.real_belt_z_m,
            "tool_tip_below_site_m": tool_tip_below_site_m(pose.grasp_q), "post": asdict(post_for(name)),
        }
    real = {name: {k: (list(v) if isinstance(v, tuple) else v) for k, v in REAL_POSES[name].items()}
            for name in TOUCH_POSES}
    spec = _calibrated_spec()
    return _json_safe({
        "study_round": STUDY_ROUND,
        "controllers": {
            "order": list(TOUCH_CONTROLLERS),
            "main": list(MAIN_CONTROLLERS),
            "jtc_deployed": "the plain nominal (JointTrajectory); no column",
            "soft_z_05": "z joints: stiffness kp·f_s, damping kd·√f_s, s = 0.5; others NaN; no max_effort column",
            "soft_z_07": "as soft_z_05 with s = 0.7",
            "cap_only": "no stiffness or damping column (the deployed gains); max_effort on z joints ∪ {w1}: "
            "cap + λ·(min(cap, |gravity(q_ref)| + m) − cap)",
            "soft_z_03": "as soft_z_05 with s = 0.3: round 1's soft_z (free and belt scenes, reaction none only)",
            "ramp": {"f_s": "1 for t ≤ t_B − 0.06 s, linear 1 → s over [t_B − 0.06, t_B], s after",
                     "lambda": "0 for t ≤ t_B − 0.06 s, linear 0 → 1 over the same 60 ms, 1 after",
                     "ramp_s": RAMP_S, "post": "no band: f_s = 1, λ = 0"},
        },
        "soft_factors": SOFT_FACTORS,
        "cap_only_margin_nm": CAP_ONLY_MARGIN_NM,
        "real_poses": real,
        "poses": poses,
        "z_joints": {name: list(z_joints(name)) for name in TOUCH_POSES},
        "cap_only_joints": {name: list(cap_only_joints(name)) for name in TOUCH_POSES},
        "lookahead": {"ms": list(TOUCH_LOOKAHEAD_MS), "layout": spec.name, "bus": asdict(TOUCH_BUS),
                      "source": "population.scenario_calibration('bam_fivebar', TOUCH_BUS, 50.0)['lookahead_s']"},
        "watch": {"margins_nm": WATCH_MARGINS_NM, "baseline_ticks": CONTACT_BASELINE_TICKS,
                  "debounce_ticks": CONTACT_DEBOUNCE_TICKS, "judge_speed_fraction": JUDGE_SPEED_FRACTION,
                  "judge_still_m_s": JUDGE_STILL_M_S,
                  "residual": "board tau of the sample the host read − the feed-forward sent on the previous tick − "
                  "the per-drive median of ticks 1-10",
                  "lift": {"hold_s": BACK_OUT_HOLD_S, "lift_m": CONTACT_LIFT_M, "speed_m_s": SLOW_SPEED_M_S,
                           "lift_s": LIFT_S, "tail_s": BACK_OUT_TAIL_S, "message": "one plain JointTrajectory"},
                  "source": "bam_ws-armhold src/dev/bam_rack_twin/bam_rack_twin/hardware/first_grasp.py ContactWatch "
                  "5236-5372, back_out 6623-6683"},
        "speeds_mm_s": list(TOUCH_SPEEDS_MM_S),
        "belt_stiffness_n_mm": list(BELT_STIFFNESS_N_MM),
        "scenes": list(TOUCH_SCENES),
        "reactions": list(REACTIONS),
        "post": {"speed_mm_s": POST_SPEED_MM_S, "stiffness_n_mm": POST_STIFFNESS_N_MM, "radius_m": POST_RADIUS_M,
                 "height_m": POST_HEIGHT_M, "meets_at_m": POST_MEETS_AT_M,
                 "transfer": {"blend_m": TRANSFER_BLEND_M, "cruise_m": TRANSFER_CRUISE_M, "hold_s": FIRST_HOLD_S}},
        "descent": {"hover_above_m": HOVER_ABOVE_M, "first_hold_s": FIRST_HOLD_S, "band_above_m": BAND_ABOVE_M,
                    "aim_below_m": AIM_BELOW_M, "end_hold_s": END_HOLD_S, "episode_tail_s": EPISODE_TAIL_S},
        "contact": {"damping_ratio": CONTACT_DAMPING_RATIO, "mass_behind_tip_kg": MASS_BEHIND_TIP_KG,
                    "item_size_xy_m": list(ITEM_SIZE_XY_M), "item_height_m": ITEM_HEIGHT_M},
        "timing": asdict(TOUCH_TIMING),
        "seed": SEED,
        "board": {"kp_nm_rad": list(board.kp_nm_rad), "kd_nm_s_rad": list(board.kd_nm_s_rad),
                  "torque_cap_nm": list(board.torque_cap_nm)},
        "ratings": {joint: asdict(rating) for joint, rating in FIVEBAR_GEAR_RATINGS.items()},
        "sweep": sweep_definition(),
        "gates": {
            "G1": {"scene": "free", "metric": "tool_p95_mm", "op": "<=",
                   "value": f"{G1_FACTOR:g} x the jtc_deployed row's at the same pose and speed"},
            "G1b": {"scene": "free", "metric": "reach_error_mm", "op": "<=",
                    "value": f"the jtc_deployed row's at the same pose and speed + {G1B_MARGIN_MM:g}"},
            "G2": [{"scene": "belt", **_gate_dict(g)} for g in G2],
            "G2b": {"scene": "belt", **_gate_dict(G2B)},
            "G3": [{"scene": "item_early", **_gate_dict(g)} for g in G3],
            "G4": [{"scene": "post", "reaction": HEADLINE_REACTION, **_gate_dict(g)} for g in G4],
            "headline": "per controller x stiffness: the highest speed with every lower one passing G1b (free), G2 + "
            "G2b (belt, watch_lift) and G3 (item_early, watch_lift) on every pose",
        },
        "trace": {"rate_hz": TRACE_RATE_HZ, "before_s": TRACE_BEFORE_S, "after_s": TRACE_AFTER_S,
                  "anchor": "the first touch, else the planned contact time", "digits": TRACE_DIGITS,
                  "extended": "a row with a watch_stop: to the lift's end + 0.3 s", "where": "the sidecar"},
    })


def _gate_dict(gate: Gate) -> dict[str, Any]:
    return {"metric": gate.metric, "op": gate.op, "value": gate.value, "why": gate.why}


def subset() -> list[TouchEpisode]:
    """The small rung before the full run (about 20 touch episodes): every scene, every pose (one per scene), two
    speeds (20 and 100 mm/s), 20 N/mm, both reactions, all five controllers where they run."""
    pose_of = {"free": "R1", "belt": "R2", "item_early": "R3", "post": "R1"}
    keep = []
    for episode in episodes():
        if episode.pose != pose_of[episode.scene]:
            continue
        if episode.scene == "post":
            keep.append(episode)
        elif episode.speed_mm_s in (20.0, 100.0) and episode.stiffness_n_mm in (None, 20.0):
            keep.append(episode)
    return keep


def sweep_subset() -> list[tuple[str, float]]:
    """Four sweep groups' worth of the small rung: R1-R2 at 25 % and 100 %, path at 50 %, R2-R3 at 75 %."""
    return [("R1-R2", 0.25), ("R1-R2", 1.0), ("path", 0.5), ("R2-R3", 0.75)]


def _job(item: tuple[str, Any, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One job: a touch episode (its row and its trace) or a sweep group (its rows). Never raises."""
    kind, what, message = item
    started = time.perf_counter()
    if kind == "sweep":
        from robot_controllers.bench.touch_sweep import SWEEP_RUNS, SweepEpisode, run_sweep_group

        leg, fraction = what
        try:
            rows = run_sweep_group(leg, fraction)
            for row in rows:
                row["failed"] = None
        except Exception as error:  # noqa: BLE001 - a failed episode is a finding, recorded, never fatal
            rows = [{"leg": leg, "fraction": fraction, "run": run, "key": SweepEpisode(leg, fraction, run).key,
                     "metrics": {}, "gates": [], "passed": None, "diverged": False,
                     "failed": f"{type(error).__name__}: {error}"} for run in SWEEP_RUNS]
        return rows, {}
    episode = what
    traces: dict[str, Any] = {}
    try:
        log = run_touch_episode(episode, message)
        row = touch_row(episode, log)
        row["diverged"] = bool(log.event_times("diverged"))
        row["failed"] = None
        trace = touch_trace(log, row["touch_t"] if row["touch_t"] is not None else row["planned_contact_t"],
                            trace_end_s(log))
        # WHY compressed here: the parent holds every row's trace until the sidecar is written; as Python lists
        # 726 traces are ~1 GB, as gzip bytes ~40 MB (the full run was OOM-killed on a loaded host, 2026-12-02)
        traces[episode.key] = gzip.compress(json.dumps(_json_safe(trace), separators=(",", ":"),
                                                       allow_nan=False).encode(), compresslevel=6)
    except Exception as error:  # noqa: BLE001 - a failed episode is a finding, recorded, never fatal
        row = {**asdict(episode), "key": episode.key, "touched": False, "touch_t": None, "metrics": {}, "gates": [],
               "passed": None, "events": [], "diverged": False, "failed": f"{type(error).__name__}: {error}"}
    row["wall_s"] = round(time.perf_counter() - started, 2)
    return [row], traces


def run_id_now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def run_touch(
    which: Sequence[TouchEpisode] | None = None,
    *,
    sweep: Sequence[tuple[str, float]] | None = None,
    workers: int = 1,
    sidecar_root: Path | None = SIDECAR_ROOT,
    progress: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Run the touch episodes (default: all 726) and the sweep groups (default: all 16 = 80 episodes), write every
    touch row's trace to the gzip sidecar `<sidecar_root>/<run_id>/traces.json.gz` (None: no sidecar) and return the
    ledger document. The nominals are built here once and handed to the workers."""
    from robot_controllers.bench.run import code_version, robot_msgs_version
    from robot_controllers.bench.touch_sweep import judge_sweep_rows

    run_id = run_id_now()
    which = list(episodes() if which is None else which)
    groups = list([(leg, float(f)) for leg in SWEEP_LEGS for f in SWEEP_FRACTIONS] if sweep is None else sweep)
    started = time.perf_counter()
    if progress:
        progress(f"touch {run_id}: {len(which)} touch episodes + {len(groups)} sweep groups "
                 f"({5 * len(groups)} episodes), {workers} worker(s)")
    # WHY no message in the job: each worker builds (and caches) its own nominals; 726 pickled messages queued at
    # once cost ~0.4 GB on the parent
    jobs: list[tuple[str, Any, Any]] = [("sweep", group, None) for group in groups]
    jobs += [("touch", episode, None) for episode in which]
    rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    traces: dict[str, Any] = {}
    done = 0

    def report(result: tuple[list[dict[str, Any]], dict[str, Any]]) -> None:
        nonlocal done
        out, trace = result
        done += 1
        (sweep_rows if "leg" in out[0] else rows).extend(out)
        traces.update(trace)
        failed = [r["failed"] for r in out if r.get("failed")]
        if progress and (done % 10 == 0 or done == len(jobs) or failed):
            progress(f"  [{done}/{len(jobs)}] {time.perf_counter() - started:.0f} s  last {out[-1]['key']}"
                     f"{'  FAILED ' + failed[0] if failed else ''}")

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_job, jobs, chunksize=1):
                report(result)
    else:
        for job in jobs:
            report(_job(job))
    order = {e.key: i for i, e in enumerate(which)}
    rows.sort(key=lambda r: order[r["key"]])
    sweep_order = {e.key: i for i, e in enumerate(sweep_episodes())}
    sweep_rows.sort(key=lambda r: sweep_order[r["key"]])
    judge_rows(rows)
    judge_sweep_rows(sweep_rows)
    sha, dirty = code_version()
    import mujoco

    outputs: dict[str, Any] = {"report_html": None, "hero_video": None, "traces": None, "traces_sha256": None}
    if sidecar_root is not None:
        path, digest = write_traces(traces, run_id, Path(sidecar_root))
        outputs["traces"], outputs["traces_sha256"] = str(path), digest
    for row in rows:
        row["metrics"] = _rounded(row["metrics"])
        row["gates"] = _rounded(row["gates"])
    for row in sweep_rows:
        row["metrics"] = _rounded(row["metrics"])
        row["gates"] = _rounded(row["gates"])
    return {
        "schema": SCHEMA,
        "generated": {
            "run_id": run_id,
            "commit": sha,
            "dirty": dirty,
            "robot_msgs": robot_msgs_version(),
            "robot_msgs_dirty": _robot_msgs_dirty(),
            "plant": "bam_fivebar (FivebarPlant(): truth and deployed boards)",
            "host": socket.gethostname(),
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "date": _dt.date.today().isoformat(),
            "workers": workers,
            "episodes": len(rows),
            "sweep_episodes": len(sweep_rows),
            "diverged": sum(bool(r.get("diverged")) for r in rows + sweep_rows),
            "failed": sum(bool(r.get("failed")) for r in rows + sweep_rows),
            "wall_s": round(time.perf_counter() - started, 1),
            "load_average_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        },
        "definition": definition(),
        "rows": rows,
        "sweep_rows": sweep_rows,
        "summary": summarize(rows, sweep_rows),
        "outputs": outputs,
    }


def write_traces(traces: Mapping[str, Any], run_id: str, root: Path = SIDECAR_ROOT) -> tuple[Path, str]:
    """The sidecar (§9.11.7): gzip JSON {"schema", "run_id", "traces": {row key: trace}} at <root>/<run_id>/
    traces.json.gz, outside git. Returns its path and sha256."""
    folder = Path(root) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "traces.json.gz"
    with gzip.GzipFile(path, "wb", compresslevel=6, mtime=0) as out:  # streamed: one trace in memory at a time
        out.write(json.dumps({"schema": TRACES_SCHEMA, "run_id": run_id}, separators=(",", ":"))[:-1].encode())
        out.write(b',"traces":{')
        for index, (key, trace) in enumerate(traces.items()):
            body = (gzip.decompress(trace) if isinstance(trace, bytes) else
                    json.dumps(_json_safe(trace), separators=(",", ":"), allow_nan=False).encode())
            out.write((b"," if index else b"") + json.dumps(str(key)).encode() + b":" + body)
        out.write(b"}}")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def read_traces(document: Mapping[str, Any], keys: Iterable[str] | None = None) -> dict[str, Any]:
    """The ledger's sidecar traces (only `keys`' when given), checked against the ledger (its sha256 and run_id);
    FileNotFoundError or ValueError naming the path when it is missing or does not match. WHY `keys`: all 726 traces
    as Python lists take ~2 GB; a report needs a few dozen."""
    outputs = document.get("outputs") or {}
    path = Path(str(outputs.get("traces")))
    if not outputs.get("traces") or not path.is_file():
        raise FileNotFoundError(f"the touch ladder's trace sidecar {path} is missing: rerun `robot-controllers touch`")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != outputs.get("traces_sha256"):
        raise ValueError(f"the trace sidecar {path} does not match the ledger's traces_sha256")
    text = gzip.decompress(data).decode()
    del data
    decoder = json.JSONDecoder()
    head_end = text.index('"traces":{')
    head = json.loads(text[:head_end].rstrip(",") + "}")
    if head.get("run_id") != (document.get("generated") or {}).get("run_id"):
        raise ValueError(f"the trace sidecar {path} is run {head.get('run_id')}, the ledger's is "
                         f"{(document.get('generated') or {}).get('run_id')}")
    wanted = None if keys is None else set(keys)
    out: dict[str, Any] = {}
    at = head_end + len('"traces":{')
    while text[at] != "}":  # one trace parsed at a time; the ones not wanted are dropped at once
        key, at = decoder.raw_decode(text, at)
        value, at = decoder.raw_decode(text, at + 1)  # past the ":"
        if wanted is None or key in wanted:
            out[key] = value
        if text[at] == ",":
            at += 1
    return out


def _robot_msgs_dirty() -> bool:
    import subprocess

    import robot_msgs

    root = Path(robot_msgs.__file__).resolve().parents[2]
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "src"], capture_output=True,
                            text=True, check=False).stdout
    return bool(status.strip())


def ledger_path() -> Path:
    from robot_controllers.bench.run import RESULTS_DIR

    return RESULTS_DIR / "touch" / "results.json"


def write_touch(document: Mapping[str, Any], path: Path | None = None) -> Path:
    path = ledger_path() if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(document), separators=(",", ":"), allow_nan=False)
    path.write_text(text + "\n")
    return path


# the sweep (§9.11.6) lives in its own module; the tests import its names from here
from robot_controllers.bench.touch_sweep import (  # noqa: E402
    RATED_SPEED_RAD_S as RATED_SPEED_RAD_S,
)
from robot_controllers.bench.touch_sweep import (
    SWEEP_FRACTIONS as SWEEP_FRACTIONS,
)
from robot_controllers.bench.touch_sweep import (
    SWEEP_LEGS as SWEEP_LEGS,
)
from robot_controllers.bench.touch_sweep import (
    SWEEP_RUNS as SWEEP_RUNS,
)
from robot_controllers.bench.touch_sweep import (
    SweepEpisode as SweepEpisode,
)
from robot_controllers.bench.touch_sweep import (
    command_mismatch_ticks as command_mismatch_ticks,
)
from robot_controllers.bench.touch_sweep import (
    run_sweep_episode as run_sweep_episode,
)
from robot_controllers.bench.touch_sweep import (
    sweep_band_s as sweep_band_s,
)
from robot_controllers.bench.touch_sweep import (
    sweep_episodes as sweep_episodes,
)
from robot_controllers.bench.touch_sweep import (
    sweep_gates as sweep_gates,
)
from robot_controllers.bench.touch_sweep import (
    sweep_leg as sweep_leg,
)
from robot_controllers.bench.touch_sweep import (
    sweep_message as sweep_message,
)
from robot_controllers.bench.touch_sweep import (
    sweep_time_scale as sweep_time_scale,
)
from robot_controllers.bench.touch_sweep import (
    sweep_trajectory as sweep_trajectory,
)
