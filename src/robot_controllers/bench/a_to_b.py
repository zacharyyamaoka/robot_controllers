"""Point-to-point moves on the 1-DOF pendulum twin, on CALIBRATED vs NOMINAL parameters: the rung `B2.PendulumAToB`.

    from robot_controllers.bench.a_to_b import nominal_params, move_limits, run_a_to_b
    nominal = nominal_params()                         # the parts-derived description: "can11_hinge.<name>" -> SI value
    calibrated = ...                                   # sim2real.unit_record: state.params(nominal) / apply(nominal, record)
    limits = move_limits(calibrated)                   # the joint's velocity / acceleration / jerk limits
    row = run_a_to_b(1.0, feedforward_params=calibrated, limits=limits, variant="calibrated")

Zach, Milestone 2: "machines that can just move around smoothly, accurately, fast; not doing any particular task".
This is that, on one joint: a tour of A-to-B moves at 25 / 50 / 100 % of the joint's limits, each followed by a 1 s
hold, run with PD + feed-forward (no integrator) where the feed-forward model is either the NOMINAL description
(datasheet inertia, no friction, the identified link) or the CALIBRATED one (the twin's hidden truth carried in a
sim2real `CalibrationRecord`, applied by its own `apply`). Same moves, same PD, same twin: only the model differs.

- **Parameters** are plain `"<joint>.<name>" -> SI value` pairs in sim2real's record vocabulary (`gravity_moment`
  kg·m, `armature` kg·m², `coulomb_friction` N·m, `viscous_friction` N·m·s/rad, `kt_scale`), plus two this joint
  needs that the vocabulary does not name: `link_inertia` (kg·m², the link about the axis) and `gravity_zero_angle`
  (rad, board frame: where gravity pulls no torque). WHY plain pairs: that is what `UnitState.params(nominal)` and
  `apply(nominal, record)` return, so this module never imports sim2real (it is a test-only dependency).
- **The feed-forward** (`ParamsFeedforward`, physical output N·m): m·r·g·sin(q − zero) + (link + armature)·q̈ +
  viscous·q̇ + Coulomb·tanh(q̇ / 0.05). The hold after each move sends its static part, the gravity term. `kt_scale`
  is not in the model: it is the driver edge's belief (`PendulumPlant(kt_scale=...)`, `to_board_torque`), the set's
  own value (calibrated 1.04, nominal 1.0; the mutant sends no feed-forward, 1.0).
- **The cap.** 4.0 N·m (`A_TO_B_TORQUE_CAP_NM`): the cap CAN 11 ran under when this rung was built (v0.2), not the
  datasheet's 12.61. Since 2026-12-10 the real joint's cap is the datasheet value
  (`pendulum.BOARD_CONFIGURED_TORQUE_CAP_NM`, 12.416), so 4.0 here is this rung's own planning cap and no longer a
  limit of the joint: every result below still holds as "under a 4.0 N·m cap", and re-planning on the new cap
  (moves through horizontal, higher acceleration) is a new rung, not an edit of this one. Under 4.0, holding
  the link horizontal takes 4.25 N·m on the twin (4.66 on the rig), so no move may end at or pass through horizontal.
  The tour stays within ±20° of the bottom: moving up through 1.08 N·m of friction with a quarter of the cap kept for
  the feedback leaves about 27° (asin((3.0 − 1.08) / 4.25)); ±20° keeps room to accelerate.
- **The limits** (`move_limits`) follow robot_joint_limits' rules: velocity = the motor's 3200 r/min / 10;
  acceleration = (cap × 0.75 − Coulomb − worst gravity on the tour) / inertia (`acceleration_from_torque`, the
  static worst case); jerk = acceleration × 10 Hz (`jerk_from_mode`, the first mode guessed at 10 Hz, unmeasured).
  A speed fraction f is the fastest move those limits allow played 1/f as slow (velocity × f, acceleration × f²,
  jerk × f³): every fraction is inside the f-scaled limits.

WHY the moves are planned on the calibrated limits for BOTH models: planned on the nominal description the limits are
about twice as fast (its inertia is about half the twin's and it knows no friction), and the true joint would need
more than the cap; running nominal on the calibrated plan is generous to nominal, so a nominal failure is the model's.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import math
import platform
import socket
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.bench.bringup import _host_loop, _round
from robot_controllers.bench.bringup import TIMING as HOST_TIMING
from robot_controllers.bench.pendulum import (
    BOTTOM_RAD,
    HOLD_DAMPING_NM_S_RAD,
    HOLD_STIFFNESS_NM_RAD,
    PENDULUM_JOINTS,
    PENDULUM_TRUTH,
    PendulumPlant,
    pendulum_board_config,
    pendulum_hold_feedback,
    pendulum_max_speed_rad_s,
)
from robot_controllers.bench.types import Gate, Scene, gate_rows, judge
from robot_controllers.controllers.joint_hold import JointHoldConfig, JointHoldController
from robot_controllers.controllers.layout import LayoutConfig, LayoutController
from robot_controllers.models import Layout

SCHEMA = "robot-controllers/a-to-b-1"
RUNG = "B2.PendulumAToB"
REPO = Path(__file__).resolve().parents[3]
LEDGER_PATH = REPO / "results" / "a_to_b_pendulum" / "results.json"

JOINT = "can11_hinge"  # the description's joint (bam_robot_descriptions PendulumCan11); the twin calls it can11
GRAVITY_M_S2 = 9.81  # MuJoCo's default gravity, the twin's
# the tour, degrees up from the gravity bottom: moves of 20, 40, 30, 20 and 10 degrees, both ways
TOUR_DEG: tuple[float, ...] = (0.0, 20.0, -20.0, 10.0, -10.0, 0.0)
SPEED_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 1.0)
LEAD_S = 0.3  # a hold at the start before the first move
DWELL_S = 1.0  # the hold after every move
SETTLE_WINDOW_S = 0.25  # a move's settle error is read over the last 0.25 s of its dwell
SAMPLE_S = 0.005  # trajectory samples
FEEDBACK_RESERVE = 0.25  # the share of the cap the limits leave to the PD
# WHY this rung keeps 4.0 N·m as its own number (2026-12-10, Milestone 2): it was planned, simulated and judged under the cap
# CAN 11 ran then, and its ruler (tests/test_a_to_b_pendulum.py) and ledger are frozen on it. The real joint's cap is now the
# datasheet value (pendulum.BOARD_CONFIGURED_TORQUE_CAP_NM), so this is a planning cap, no longer the joint's limit.
A_TO_B_TORQUE_CAP_NM = 4.0
VIBRATION_MODE_HZ = 10.0  # robot_joint_limits' example f1, unmeasured on CAN 11
# WHY 0.002 rad/s and not the identified FF_MODEL's 0.05: the Coulomb term is evaluated on the PLAN's velocity (no
# measured noise to chatter on), and with a 0.05 band it fades over the start and end of every slow move, so the
# joint breaks away late and sticks short by friction / stiffness (0.084 deg at 25 % speed, measured 2026-12-10).
COULOMB_BAND_RAD_S = 0.002
# the board's bus delay (HostTiming's command delay): the plan is sampled that far ahead so the board, which
# latches a command 5.5 ms after it is sent, plays the reference on time
LOOKAHEAD_S = 0.0055
VARIANTS: tuple[str, ...] = ("calibrated", "nominal", "ff_zeroed")

# ── the nominal description (bam_ws origin/main 9a1e6694c, bam_robot_descriptions PendulumCan11().build()) ──────────
# WHY typed here and not built: the core depends on numpy + robot_msgs only, and the description needs robotparts +
# robot_models. Sources: pendulum.py LINK_MASS_KG / LINK_COM_M (identified link, m·g·r = 4.66 N·m at horizontal, the
# 2026-10-23 sweep) and the composed servo's output inertia 4.5e-3 kg·m² (pendulum_twin_of_record's docstring: the
# twin's fitted 0.061 is "13.5x the composed 4.5e-3"). Friction: unstated by every datasheet, so 0 ("not modelled").
DESCRIPTION_LINK_MASS_KG = 3.7033253600034106
DESCRIPTION_LINK_COM_M = (0.04683677313081719, -0.1194485671420032)
DESCRIPTION_ARMATURE_KG_M2 = 4.5e-3


def _key(name: str) -> str:
    return f"{JOINT}.{name}"


def nominal_params() -> dict[str, float]:
    """The nominal parameter set: the parts-derived description, as `"can11_hinge.<name>" -> SI value`."""
    radius = math.hypot(*DESCRIPTION_LINK_COM_M)
    return {
        _key("gravity_moment"): DESCRIPTION_LINK_MASS_KG * radius,
        _key("link_inertia"): DESCRIPTION_LINK_MASS_KG * radius * radius,  # a point mass: no part states more
        _key("armature"): DESCRIPTION_ARMATURE_KG_M2,
        _key("coulomb_friction"): 0.0,
        _key("viscous_friction"): 0.0,
        _key("kt_scale"): 1.0,
        _key("gravity_zero_angle"): BOTTOM_RAD,  # the home: the bottom as homing defines it
    }


def twin_truth_values() -> dict[str, float]:
    """What a perfect calibration of the twin finds: its hidden truth (`PENDULUM_TRUTH`) in the record's
    vocabulary. The link's inertia stays the description's; the armature carries the rest of the axis inertia."""
    truth = PENDULUM_TRUTH
    link = nominal_params()[_key("link_inertia")]
    return {
        _key("gravity_moment"): truth.gravity_nm / GRAVITY_M_S2,
        _key("armature"): truth.inertia_kg_m2 - link,
        _key("coulomb_friction"): truth.coulomb_nm,
        _key("viscous_friction"): truth.viscous_nm_s_rad,
        _key("kt_scale"): truth.torque_scale,
        _key("gravity_zero_angle"): truth.gravity_bottom_rad,
    }


@dataclass(frozen=True)
class ParamsFeedforward:
    """`ff(q, qd, qdd) -> tau` in physical output N·m from one parameter set: (1,) -> (1,), (N, 1) -> (N, 1). Pure.
    `kt_scale` rides along for the driver edge (physical per board N·m); the model never applies it."""

    gravity_nm: float  # m·r·g, the torque at horizontal (joint side)
    gravity_zero_rad: float
    inertia_kg_m2: float  # link + armature
    coulomb_nm: float
    viscous_nm_s_rad: float
    kt_scale: float  # joint torque per board torque: the driver edge's belief, not a model term

    @classmethod
    def from_params(cls, params: dict[str, float]) -> ParamsFeedforward:
        return cls(
            gravity_nm=params[_key("gravity_moment")] * GRAVITY_M_S2,
            gravity_zero_rad=params[_key("gravity_zero_angle")],
            inertia_kg_m2=params[_key("link_inertia")] + params[_key("armature")],
            coulomb_nm=params[_key("coulomb_friction")],
            viscous_nm_s_rad=params[_key("viscous_friction")],
            kt_scale=params[_key("kt_scale")],
        )

    def __call__(self, q: Any, qd: Any, qdd: Any) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        qd = np.asarray(qd, dtype=np.float64)
        qdd = np.asarray(qdd, dtype=np.float64)
        joint = (
            self.gravity_nm * np.sin(q - self.gravity_zero_rad)
            + self.inertia_kg_m2 * qdd
            + self.viscous_nm_s_rad * qd
            + self.coulomb_nm * np.tanh(qd / COULOMB_BAND_RAD_S)
        )
        return joint


@dataclass(frozen=True)
class MoveLimits:
    """The joint's limits a move is planned inside (rad/s, rad/s², rad/s³) and where each came from."""

    velocity_rad_s: float
    acceleration_rad_s2: float
    jerk_rad_s3: float
    torque_budget_nm: float  # board torque left to accelerate the inertia (the acceleration's numerator)

    def at(self, fraction: float) -> MoveLimits:
        """These limits for a move played 1/fraction as slow: velocity × f, acceleration × f², jerk × f³."""
        return MoveLimits(
            self.velocity_rad_s * fraction,
            self.acceleration_rad_s2 * fraction**2,
            self.jerk_rad_s3 * fraction**3,
            self.torque_budget_nm,
        )


def move_limits(params: dict[str, float], tour_deg: tuple[float, ...] = TOUR_DEG) -> MoveLimits:
    """The joint's limits for `tour_deg` on `params` (robot_joint_limits' rules; module docstring).

    WHY board torque throughout: the cap is the board's. Gravity, friction and inertia are divided by kt_scale."""
    model = ParamsFeedforward.from_params(params)
    worst = max(abs(math.sin(math.radians(angle) + BOTTOM_RAD - model.gravity_zero_rad)) for angle in tour_deg)
    budget = (
        A_TO_B_TORQUE_CAP_NM * (1.0 - FEEDBACK_RESERVE)
        - model.coulomb_nm / model.kt_scale
        - model.gravity_nm * worst / model.kt_scale
    )
    acceleration = max(budget, 0.0) / (model.inertia_kg_m2 / model.kt_scale)
    return MoveLimits(pendulum_max_speed_rad_s(), acceleration, acceleration * VIBRATION_MODE_HZ, budget)


# ── the moves ────────────────────────────────────────────────────────────────────────────────────────────────────

# minimum-jerk peaks per unit distance: velocity 15/8 Δ/T, acceleration 10/√3 Δ/T², jerk 60 Δ/T³ (at the ends)
PEAK_VELOCITY = 15.0 / 8.0
PEAK_ACCELERATION = 10.0 / math.sqrt(3.0)
PEAK_JERK = 60.0


def move_duration_s(distance_rad: float, limits: MoveLimits) -> float:
    """The shortest minimum-jerk duration whose peaks stay inside `limits`."""
    distance = abs(distance_rad)
    return max(
        PEAK_VELOCITY * distance / limits.velocity_rad_s,
        math.sqrt(PEAK_ACCELERATION * distance / limits.acceleration_rad_s2),
        (PEAK_JERK * distance / limits.jerk_rad_s3) ** (1.0 / 3.0),
    )


def a_to_b_move(q0_rad: float, q1_rad: float, duration_s: float) -> JointTrajectory:
    """A rest-to-rest minimum-jerk move with its exact velocities and accelerations, 5 ms samples plus the end."""
    times = np.arange(0.0, duration_s, SAMPLE_S)
    if duration_s - times[-1] < 1e-6:
        times = times[:-1]
    times = np.append(times, duration_s)
    s = times / duration_s
    distance = q1_rad - q0_rad
    position = q0_rad + distance * (10 * s**3 - 15 * s**4 + 6 * s**5)
    velocity = distance * (30 * s**2 - 60 * s**3 + 30 * s**4) / duration_s
    acceleration = distance * (60 * s - 180 * s**2 + 120 * s**3) / duration_s**2
    return JointTrajectory(
        joint_names=PENDULUM_JOINTS,
        t=times,
        positions=position[:, None],
        velocities=velocity[:, None],
        accelerations=acceleration[:, None],
    )


def move_jerk(trajectory: JointTrajectory) -> np.ndarray:
    """|jerk| of a minimum-jerk move at its samples (rad/s³), from its own closed form."""
    duration = float(trajectory.t[-1])
    distance = float(trajectory.positions[-1, 0] - trajectory.positions[0, 0])
    s = np.asarray(trajectory.t) / duration
    return np.abs(distance * (60 - 360 * s + 360 * s**2) / duration**3)


@dataclass(frozen=True)
class PlannedMove:
    start_deg: float
    end_deg: float
    start_s: float
    duration_s: float


def plan_tour(limits: MoveLimits, fraction: float) -> list[PlannedMove]:
    """The tour's moves at `fraction` of `limits`, in time order (a lead hold first, a dwell after each)."""
    fastest = [
        move_duration_s(math.radians(b - a), limits) for a, b in zip(TOUR_DEG[:-1], TOUR_DEG[1:], strict=True)
    ]
    moves, at = [], LEAD_S
    for (a, b), duration in zip(zip(TOUR_DEG[:-1], TOUR_DEG[1:], strict=True), fastest, strict=True):
        moves.append(PlannedMove(a, b, at, duration / fraction))
        at += duration / fraction + DWELL_S
    return moves


# ── the run ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _pose(angle_deg: float) -> float:
    return BOTTOM_RAD + math.radians(angle_deg)


def run_a_to_b(
    speed_fraction: float,
    *,
    feedforward_params: dict[str, float] | None,
    limits: MoveLimits,
    variant: str,
    seed: int = 0,
    keep_trace: bool = False,
) -> dict[str, Any]:
    """One run of the tour at `speed_fraction` of `limits` and its ledger row (no gates: `judge_row` adds them).

    `feedforward_params` None is the mutant: the moves and the holds send no feed-forward, the PD is unchanged."""
    model = None if feedforward_params is None else ParamsFeedforward.from_params(feedforward_params)
    feedback = pendulum_hold_feedback()
    move_config = LayoutConfig(
        feedforward=model,
        feedback=feedback,
        layout=Layout("plan" if model is not None else "none", "board", lookahead_s=LOOKAHEAD_S),
        control_period_s=HOST_TIMING.period_s,
    )
    hold_config = JointHoldConfig(
        feedforward=model, stiffness_nm_rad=HOLD_STIFFNESS_NM_RAD, damping_nm_s_rad=HOLD_DAMPING_NM_S_RAD
    )
    moves = plan_tour(limits, speed_fraction)
    trajectories = [a_to_b_move(_pose(m.start_deg), _pose(m.end_deg), m.duration_s) for m in moves]
    phases: list[tuple[float, float, Any]] = [
        (0.0, LEAD_S, JointHoldController(JointState(name=PENDULUM_JOINTS, position=[_pose(TOUR_DEG[0])]), hold_config))
    ]
    for move, trajectory in zip(moves, trajectories, strict=True):
        end = move.start_s + move.duration_s
        phases.append((move.start_s, end, LayoutController(trajectory, move_config)))
        hold = JointHoldController(JointState(name=PENDULUM_JOINTS, position=[_pose(move.end_deg)]), hold_config)
        phases.append((end, end + DWELL_S, hold))
    duration = phases[-1][1]
    first_wake: dict[int, float] = {}

    def controller_at(wake: float) -> Any:
        for index, (start, end, controller) in enumerate(phases):
            if start - 1e-9 <= wake < end - 1e-9:
                first_wake.setdefault(index, wake)
                return controller
        return phases[-1][2]

    commanded_ff: list[float] = []

    def on_command(command: Any) -> None:
        if command.feedforward_effort is not None:  # in board torque, as the cap: what the driver edge sends
            commanded_ff.append(float(np.max(np.abs(command.feedforward_effort))) / (1.0 if model is None else model.kt_scale))

    plant = PendulumPlant(
        board_config=replace(pendulum_board_config(), torque_cap_nm=(A_TO_B_TORQUE_CAP_NM,)),
        kt_scale=1.0 if model is None else model.kt_scale,
    )
    plant.reset(Scene(start_q=(_pose(TOUR_DEG[0]),)), seed, timing=HOST_TIMING, duration_s=duration)
    _host_loop(plant, duration, seed, controller_at, on_command)

    samples = plant.samples()
    t, q, qd, tau = samples["t"], samples["q"][:, 0], samples["qd"][:, 0], samples["tau"][:, 0]
    reference = np.full_like(q, np.nan)
    per_move, errors = [], []
    for index, (move, trajectory) in enumerate(zip(moves, trajectories, strict=True)):
        # the move's controller first ticked at this wake: its t = 0 is played on the board from then on
        start = first_wake[1 + 2 * index]
        end_pose = _pose(move.end_deg)
        rows = (t >= start) & (t < start + move.duration_s)
        ref = np.interp(t[rows] - start, trajectory.t, trajectory.positions[:, 0])
        reference[rows] = ref
        error = np.abs(q[rows] - ref)
        errors.append(error)
        dwell_end = move.start_s + move.duration_s + DWELL_S
        settle_rows = (t >= dwell_end - SETTLE_WINDOW_S - 1e-9) & (t < dwell_end - 1e-9)
        reference[(t >= start + move.duration_s) & (t < dwell_end)] = end_pose
        per_move.append(
            {
                "from_deg": move.start_deg,
                "to_deg": move.end_deg,
                "duration_s": move.duration_s,
                "peak_velocity_deg_s": float(np.degrees(np.max(np.abs(trajectory.velocities)))),
                "tracking_p95_deg": float(np.degrees(np.percentile(error, 95))),
                "tracking_max_deg": float(np.degrees(np.max(error))),
                "settle_error_deg": float(np.degrees(np.max(np.abs(q[settle_rows] - end_pose)))),
                "settle_speed_deg_s": float(np.degrees(np.max(np.abs(qd[settle_rows])))),
            }
        )
    all_errors = np.concatenate(errors)
    scaled = limits.at(speed_fraction)
    metrics = {
        "tracking_p95_deg": float(np.degrees(np.percentile(all_errors, 95))),
        "tracking_max_deg": float(np.degrees(np.max(all_errors))),
        "settle_error_deg": max(move["settle_error_deg"] for move in per_move),
        "peak_torque_nm": float(np.max(np.abs(tau))),
        "feedforward_peak_nm": max(commanded_ff, default=0.0),
        "saturation_share": float(100.0 * np.mean(samples["at_cap"])),
        "commanded_velocity_rad_s": max(float(np.max(np.abs(tr.velocities))) for tr in trajectories),
        "commanded_acceleration_rad_s2": max(float(np.max(np.abs(tr.accelerations))) for tr in trajectories),
        "commanded_jerk_rad_s3": max(float(np.max(move_jerk(tr))) for tr in trajectories),
        "velocity_limit_rad_s": scaled.velocity_rad_s,
        "acceleration_limit_rad_s2": scaled.acceleration_rad_s2,
        "jerk_limit_rad_s3": scaled.jerk_rad_s3,
        "torque_cap_nm": A_TO_B_TORQUE_CAP_NM,
    }
    row: dict[str, Any] = {
        "variant": variant,
        "mutant": feedforward_params is None,
        "speed_fraction": speed_fraction,
        "seed": seed,
        "duration_s": duration,
        "feedforward": None if model is None else asdict(model),
        "moves": per_move,
        "metrics": metrics,
    }
    if keep_trace:
        row["trace"] = {"t": t, "q": q, "reference": reference, "tau": tau}
    return row


# ── the gate ─────────────────────────────────────────────────────────────────────────────────────────────────────

# WHY these bounds (measured on the twin 2026-12-10; docs/CONTRACT.md amendment 16): calibrated tracking p95 was
# 0.010 / 0.021 / 0.048 deg at 25 / 50 / 100 %, so 0.075 keeps 1.5x margin at the top speed; its settle error was
# at most 0.008 deg, so 0.03 keeps ~4x and beats the 0.33 deg the real board parked short with nominal PD
# (Milestone 1) tenfold. Nominal measured 0.097 / 0.101 / 0.121 deg tracking and 0.088 deg settle: it fails both.
TRACKING_P95_LIMIT_DEG = 0.075
SETTLE_LIMIT_DEG = 0.03


def gates_for(row: dict[str, Any]) -> list[Any]:
    """The rung's gates on one row: accuracy, the cap, and the generator's own limits."""
    metrics = row["metrics"]
    tolerance = 1.0 + 1e-9
    return [
        judge(Gate("tracking_p95_deg", "<=", TRACKING_P95_LIMIT_DEG, "follows the move within 0.075 deg (p95)"),
              metrics["tracking_p95_deg"]),
        judge(Gate("settle_error_deg", "<=", SETTLE_LIMIT_DEG, "lands on B, well inside the real board's 0.33 deg"),
              metrics["settle_error_deg"]),
        judge(Gate("saturation_share", "==", 0.0, "the board never clips at its 4.0 N.m cap"),
              metrics["saturation_share"]),
        judge(Gate("feedforward_over_cap", "<=", 1.0, "no feed-forward asks more than the cap"),
              metrics["feedforward_peak_nm"] / A_TO_B_TORQUE_CAP_NM),
        judge(Gate("acceleration_over_limit", "<=", tolerance, "the move stays inside the generator's acceleration limit"),
              metrics["commanded_acceleration_rad_s2"] / metrics["acceleration_limit_rad_s2"]),
        judge(Gate("jerk_over_limit", "<=", tolerance, "the move stays inside the generator's jerk limit"),
              metrics["commanded_jerk_rad_s3"] / metrics["jerk_limit_rad_s3"]),
        judge(Gate("velocity_over_limit", "<=", tolerance, "the move stays inside the datasheet speed"),
              metrics["commanded_velocity_rad_s"] / metrics["velocity_limit_rad_s"]),
    ]


def judge_row(row: dict[str, Any]) -> dict[str, Any]:
    """`row` with its gates and `passed` (every gate passed)."""
    results = gates_for(row)
    return {**row, "gates": gate_rows(results), "passed": all(result.passed for result in results)}


def a_to_b_rows(calibrated_params: dict[str, float]) -> list[dict[str, Any]]:
    """Every row of the rung: calibrated, nominal and the zeroed feed-forward at each speed, judged."""
    limits = move_limits(calibrated_params)
    models = {"calibrated": calibrated_params, "nominal": nominal_params(), "ff_zeroed": None}
    return [
        judge_row(run_a_to_b(fraction, feedforward_params=models[variant], limits=limits, variant=variant))
        for variant in VARIANTS
        for fraction in SPEED_FRACTIONS
    ]


@functools.lru_cache(maxsize=1)
def _nominal_plan_finding() -> dict[str, float]:
    """What planning on the nominal description alone would ask of the true joint at 100 %: its acceleration limit
    and the board torque the twin's truth needs for it at the tour's worst pose."""
    nominal = move_limits(nominal_params())
    truth = ParamsFeedforward.from_params({**nominal_params(), **twin_truth_values()})
    worst = max(abs(math.sin(math.radians(a) + BOTTOM_RAD - truth.gravity_zero_rad)) for a in TOUR_DEG)
    needed = (truth.gravity_nm * worst + truth.coulomb_nm + truth.inertia_kg_m2 * nominal.acceleration_rad_s2)
    return {
        "nominal_acceleration_limit_rad_s2": nominal.acceleration_rad_s2,
        "true_torque_needed_nm": needed / truth.kt_scale,
        "torque_cap_nm": A_TO_B_TORQUE_CAP_NM,
    }


def a_to_b_document(calibrated_params: dict[str, float], record: dict[str, Any]) -> dict[str, Any]:
    """Run the rung and return the ledger document; `record` is the CalibrationRecord's `to_dict()`."""
    import mujoco

    from robot_controllers.bench.run import code_version, robot_msgs_version

    sha, dirty = code_version(REPO)
    rows = a_to_b_rows(calibrated_params)
    limits = move_limits(calibrated_params)
    by = {(row["variant"], row["speed_fraction"]): row for row in rows}
    top = max(SPEED_FRACTIONS)
    document = {
        "schema": SCHEMA,
        "generated": {
            "commit": sha,
            "dirty": dirty,
            "robot_msgs": robot_msgs_version(),
            "host": socket.gethostname(),
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "date": _dt.date.today().isoformat(),
        },
        "plant": {
            "name": "pendulum",
            "torque_cap_nm": A_TO_B_TORQUE_CAP_NM,
            "feedback": {"kp_nm_rad": HOLD_STIFFNESS_NM_RAD, "kd_nm_s_rad": HOLD_DAMPING_NM_S_RAD},
            "host": {"rate_hz": 1.0 / HOST_TIMING.period_s, "jitter_s": HOST_TIMING.jitter_s},
            "lookahead_s": LOOKAHEAD_S,
        },
        "a_to_b": {
            "rung": RUNG,
            "tour_deg": list(TOUR_DEG),
            "speed_fractions": list(SPEED_FRACTIONS),
            "dwell_s": DWELL_S,
            "settle_window_s": SETTLE_WINDOW_S,
            "limits": asdict(limits),
            "bounds": {"tracking_p95_deg": TRACKING_P95_LIMIT_DEG, "settle_error_deg": SETTLE_LIMIT_DEG},
            "nominal_params": nominal_params(),
            "calibrated_params": dict(calibrated_params),
            "calibration_record": record,
            "nominal_plan": _nominal_plan_finding(),
            "rows": rows,
        },
        "summary": {
            "calibrated_passed": all(row["passed"] for row in rows if row["variant"] == "calibrated"),
            "nominal_failed_at_top_speed": not by[("nominal", top)]["passed"],
            "mutant_caught": not any(row["passed"] for row in rows if row["mutant"]),
            "calibrated_tracking_p95_deg_max": max(
                row["metrics"]["tracking_p95_deg"] for row in rows if row["variant"] == "calibrated"
            ),
            "calibrated_settle_error_deg_max": max(
                row["metrics"]["settle_error_deg"] for row in rows if row["variant"] == "calibrated"
            ),
            "nominal_tracking_p95_deg_top_speed": by[("nominal", top)]["metrics"]["tracking_p95_deg"],
            "nominal_settle_error_deg_max": max(
                row["metrics"]["settle_error_deg"] for row in rows if row["variant"] == "nominal"
            ),
        },
    }
    return _round(document)


def write_a_to_b_ledger(
    calibrated_params: dict[str, float], record: dict[str, Any], path: Path | str | None = None
) -> Path:
    """Run the rung and (re)write its ledger; returns the path."""
    target = Path(path) if path is not None else LEDGER_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(a_to_b_document(calibrated_params, record), indent=1, allow_nan=False) + "\n")
    return target
