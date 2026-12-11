"""Bring-up on the 1-DOF pendulum twin: the hold rung `B1.PendulumHold` and its ledger (CONTRACT amendment 15).

    from robot_controllers.bench.bringup import run_pendulum_hold, write_bringup_ledger

    row = run_pendulum_hold()                                     # the identified model as it is
    row = run_pendulum_hold(model_error=ModelError(0.10, seed=0))  # the gravity term 10 % wrong
    row = run_pendulum_hold(hold_feedforward=None)                 # the mutant: no feed-forward in the holds
    row = run_pendulum_guide(GUIDE_CASES[0])                       # gravity compensation under a scripted hand
    write_bringup_ledger()                                         # results/bringup_pendulum/results.json

Zach, 2026-12-10 (Milestone 2): a "calibrated, homed robot" that is ready to go; "define good, then achieve good
then release". This file is "define good" for holding a pose: one run from the home (the gravity bottom) that
holds 0, 45 and 90 degrees for 2 s each, joined by 1 s minimum-jerk moves, and reads the steady error over the
last 0.5 s of every hold on the true joint.

WHY arrive by a move (§15.3): a joint placed at rest on its setpoint is held there by dry friction alone (1.12
N·m on the twin, more than a 10 % gravity error), so that test cannot fail. Arriving is what leaves the error a
PD without an integrator has to live with.
"""

from __future__ import annotations

import copy
import datetime as _dt
import functools
import json
import math
import platform
import socket
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.bench.pendulum import (
    BOTTOM_RAD,
    HOLD_DAMPING_NM_S_RAD,
    HOLD_STIFFNESS_NM_RAD,
    PENDULUM_JOINTS,
    TIP_LENGTH_M,
    PendulumPlant,
    load_model,
    pendulum_feedforward,
    pendulum_hold_feedback,
    pendulum_rated_torque_nm,
    pendulum_torque_cap_nm,
)
from robot_controllers.bench.plant import PREROLL_S, TIME_TOLERANCE_S
from robot_controllers.bench.types import Gate, HostTiming, Scene, gate_rows, judge
from robot_controllers.controllers.gravity_compensation import (
    GravityCompensationConfig,
    GravityCompensationController,
)
from robot_controllers.controllers.joint_hold import JointHoldConfig, JointHoldController
from robot_controllers.controllers.layout import LayoutConfig, LayoutController
from robot_controllers.models import Layout, ModelError

SCHEMA = "robot-controllers/bringup-1"
REPO = Path(__file__).resolve().parents[3]
LEDGER_PATH = REPO / "results" / "bringup_pendulum" / "results.json"

HOLD_RUNG = "B1.PendulumHold"
HOLD_ANGLES_DEG: tuple[float, ...] = (0.0, 45.0, 90.0)  # up from the gravity bottom, the home
HOLD_S = 2.0
MOVE_S = 1.0
STEADY_S = 0.5  # a hold is read over its last 0.5 s
MOVE_SAMPLE_S = 0.01
NOMINAL_LIMIT_DEG = 0.1
WRONG_MODEL_LIMIT_DEG = 0.5
# the bench's rack host (100 Hz, 5.5 ms command / 1.5 ms reply delay) with 0.3 ms of seeded wake jitter, as the
# sibling rulers use: a controller is not tuned to a perfectly periodic host
TIMING = HostTiming(jitter_s=0.0003)
HOLD_VARIANTS: tuple[str, ...] = ("nominal", "gravity+10%", "gravity-10%", "ff_zeroed")


def _min_jerk(fraction: float) -> float:
    s = min(max(fraction, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def min_jerk_move(q0_rad: float, q1_rad: float, duration_s: float = MOVE_S) -> JointTrajectory:
    """A rest-to-rest minimum-jerk move of the pendulum's joint, 10 ms samples, with its derivatives."""
    count = int(round(duration_s / MOVE_SAMPLE_S)) + 1
    times = np.arange(count) * MOVE_SAMPLE_S
    path = np.array([_min_jerk(t / duration_s) for t in times])
    positions = (q0_rad + (q1_rad - q0_rad) * path)[:, None]
    return JointTrajectory(joint_names=PENDULUM_JOINTS, t=times, positions=positions).with_derivatives()


def _host_loop(
    plant: Any,
    duration_s: float,
    seed: int,
    controller_at: Callable[[float], Any],
    on_command: Callable[[Any], None] | None = None,
) -> None:
    """The bench's host loop reduced to what bring-up needs: wake at k·period plus seeded jitter, advance the
    plant, read, tick the controller `controller_at(wake)` gives, stamp the command and write it. A controller
    that was not ticking on the wake before gets dt = 0 on its first tick.

    WHY the command is stamped at the wake and not wake + compute time (as `run_episode` does): the compute time
    is this machine's, so stamping it would make the ledger's numbers differ from run to run."""
    period = TIMING.period_s
    rng = np.random.default_rng(seed)
    previous_wake: float | None = None
    previous_controller: Any = None
    for index in range(int(math.ceil(duration_s / period)) + 1):
        jitter = float(np.clip(rng.normal(0.0, TIMING.jitter_s), -period / 2.0, period / 2.0))
        wake = max(index * period + jitter, 0.0, previous_wake or 0.0)
        if wake >= duration_s - 1e-9:
            break
        plant.advance(wake)
        state = plant.read()
        controller = controller_at(wake)
        fresh = controller is not previous_controller or previous_wake is None
        command, _defines = controller.tick(state.joint_state(), 0.0 if fresh else wake - previous_wake)
        if on_command is not None:
            on_command(command)
        plant.write(
            command.replace(
                header=command.header.replace(stamp=wake), state_stamp=state.header.stamp, state_seq=state.seq
            )
        )
        previous_wake, previous_controller = wake, controller
    plant.advance(duration_s)


def _variant(model_error: ModelError | None, hold_feedforward: str | None) -> str:
    wrong = model_error is not None and not model_error.is_nominal
    name = "nominal"
    if wrong:
        name = f"gravity{100.0 * (float(model_error.link_factors(1)[0]) - 1.0):+.0f}%"
    if hold_feedforward is None:
        return "ff_zeroed" if not wrong else f"ff_zeroed·{name}"
    return name


def run_pendulum_hold(
    *, model_error: ModelError | None = None, hold_feedforward: str | None = "gravity", seed: int = 0
) -> dict[str, Any]:
    """One run of `B1.PendulumHold` and its ledger row (§15.3).

    `model_error` makes every model the run uses that wrong (the moves' feed-forward and the holds').
    `hold_feedforward` is the pendulum feed-forward the holds send the static part of (`gravity`); None is the
    mutant: the holds send no feed-forward at all, the moves keep theirs.
    """
    feedback = pendulum_hold_feedback()
    move_feedforward = pendulum_feedforward("rigid_body_coulomb", model_error)
    hold_config = JointHoldConfig(
        feedforward=None if hold_feedforward is None else pendulum_feedforward(hold_feedforward, model_error),
        stiffness_nm_rad=HOLD_STIFFNESS_NM_RAD,
        damping_nm_s_rad=HOLD_DAMPING_NM_S_RAD,
    )
    move_config = LayoutConfig(
        feedforward=move_feedforward,
        feedback=feedback,
        layout=Layout("plan", "board"),
        control_period_s=TIMING.period_s,
    )
    poses = [BOTTOM_RAD + math.radians(angle) for angle in HOLD_ANGLES_DEG]
    # the phases, in time order: (start_s, end_s, controller, hold index or None)
    phases: list[tuple[float, float, Any, int | None]] = []
    at = 0.0
    for index, pose in enumerate(poses):
        if index:
            move = LayoutController(min_jerk_move(poses[index - 1], pose), move_config)
            phases.append((at, at + MOVE_S, move, None))
            at += MOVE_S
        hold = JointHoldController(JointState(name=PENDULUM_JOINTS, position=[pose]), hold_config)
        phases.append((at, at + HOLD_S, hold, index))
        at += HOLD_S
    duration = at

    def controller_at(wake: float) -> Any:
        for start, end, phase_controller, _ in phases:
            if start - 1e-9 <= wake < end - 1e-9:
                return phase_controller
        return phases[-1][2]

    plant = PendulumPlant()
    plant.reset(Scene(start_q=(BOTTOM_RAD,)), seed, timing=TIMING, duration_s=duration)
    _host_loop(plant, duration, seed, controller_at)

    samples = plant.samples()
    t, q, qd, tau = samples["t"], samples["q"][:, 0], samples["qd"][:, 0], samples["tau"][:, 0]
    wrong = model_error is not None and not model_error.is_nominal
    limit = WRONG_MODEL_LIMIT_DEG if wrong else NOMINAL_LIMIT_DEG
    rated = pendulum_rated_torque_nm()
    holds, gates = [], []
    for start, end, _, index in phases:
        if index is None:
            continue
        rows = (t >= end - STEADY_S - 1e-9) & (t < end - 1e-9)
        angle = HOLD_ANGLES_DEG[index]
        error = float(np.degrees(np.max(np.abs(q[rows] - poses[index]))))
        holds.append(
            {
                "angle_deg": angle,
                "start_s": start,
                "end_s": end,
                "hold_error_deg": error,
                "hold_error_signed_deg": float(np.degrees(np.mean(q[rows] - poses[index]))),
                "hold_speed_deg_s": float(np.degrees(np.max(np.abs(qd[rows])))),
                "hold_torque_nm": float(np.max(np.abs(tau[rows]))),
            }
        )
        why = (
            "holds the pose in steady state with the gravity term 10 % wrong"
            if wrong
            else "holds the pose in steady state with PD + gravity feed-forward, no integrator"
        )
        gates.append(judge(Gate(f"hold_error_deg@{angle:g}", "<=", limit, why), error))
    metrics = {
        "hold_error_deg_max": max(hold["hold_error_deg"] for hold in holds),
        "hold_torque_nm_max": max(hold["hold_torque_nm"] for hold in holds),
        "peak_torque_nm": float(np.max(np.abs(tau))),
        "saturation_share": float(100.0 * np.mean(samples["at_cap"])),
    }
    gates.append(
        judge(
            Gate("hold_torque_nm", "<=", rated, "a hold stays inside the motor's continuous rating"),
            metrics["hold_torque_nm_max"],
        )
    )
    gates.append(
        judge(Gate("saturation_share", "==", 0.0, "the run never clips at the torque cap"), metrics["saturation_share"])
    )
    return {
        "variant": _variant(model_error, hold_feedforward),
        "mutant": hold_feedforward is None,
        "model_error": None if not wrong else {"scale": model_error.scale, "seed": model_error.seed},
        "gravity_factor": float(model_error.link_factors(1)[0]) if wrong else 1.0,
        "hold_feedforward": hold_feedforward,
        "move_feedforward": "rigid_body_coulomb",
        "seed": seed,
        "duration_s": duration,
        "holds": holds,
        "metrics": metrics,
        "gates": gate_rows(gates),
        "passed": all(gate.passed for gate in gates),
    }


def _seed_for(factor: float) -> int:
    """The `ModelError(0.10, seed)` seed whose one link factor is `factor`."""
    for seed in range(64):
        if abs(float(ModelError(0.10, seed=seed).link_factors(1)[0]) - factor) < 1e-9:
            return seed
    raise ValueError(f"no seed gives a link factor of {factor}")


def hold_rows() -> list[dict[str, Any]]:
    """The hold rung's four ledger rows: nominal, gravity 10 % high and low, and the mutant."""
    return [
        run_pendulum_hold(),
        run_pendulum_hold(model_error=ModelError(0.10, seed=_seed_for(1.1))),
        run_pendulum_hold(model_error=ModelError(0.10, seed=_seed_for(0.9))),
        run_pendulum_hold(hold_feedforward=None),
    ]


# ── gravity compensation under a scripted hand (§15.4) ──────────────────────────────────────────────────────
#
# Ported from /home/bam/gravity_compensation_controller_agent (b6bfb3d, ruler v2): its `ruler/plant.py` hand and
# pendulum payload, its `ruler/cases.py` dev pendulum cases, its `ruler/score.py` metrics. That box is the
# source of the controller this package promoted; these are its pendulum cases, so the promotion is checked on
# the result the box recorded.

GUIDE_SOURCE = "gravity_compensation_controller_agent S007-report-residual @ b6bfb3d (ruler v2, dev split)"
# the hand of a person (the box's PENDULUM_HAND_*): more than the 4.4 N·m weight at horizontal, so a person can
# lift the arm even uncompensated; Kh puts the cap at ~6° of lag; Dh is about 0.7 of critical
HAND_KH_NM_RAD = 60.0
HAND_DH_NM_S_RAD = 3.0
HAND_MAX_NM = 6.0
GUIDE_HOLD_S = 3.0  # the hold after every release
GUIDE_SETTLE_S = 0.3  # a hold's reference pose is the pose 0.3 s into it (the release transient is not drift)
MAX_DRIFT_DEG = 0.5
MAX_SPEED_RAD_S = 0.5
GUIDE_LINK_ERROR = 0.10


@dataclass(frozen=True)
class GuideCase:
    """One of the box's pendulum cases: the joint at rest at `start_q` (rad, board frame), then each guide
    `(start_s, duration_s, target_q)` followed by a 3 s hold."""

    id: str
    model: str  # exact | link_error (ModelError(0.10, model_error_seed)) | payload (an unknown mass at the tip)
    start_q: float
    guides: tuple[tuple[float, float, float], ...]
    model_error_seed: int | None
    payload_kg: float
    seed: int  # host jitter

    @property
    def duration_s(self) -> float:
        start, duration, _ = self.guides[-1]
        return start + duration + GUIDE_HOLD_S

    @property
    def model_error(self) -> ModelError | None:
        return ModelError(GUIDE_LINK_ERROR, seed=self.model_error_seed) if self.model == "link_error" else None

    def hold_windows(self) -> list[tuple[float, float]]:
        """(start, end) of every hold: the first untouched one and the one after each release."""
        windows = [(0.0, self.guides[0][0])]
        for index, (start, duration, _) in enumerate(self.guides):
            end = self.guides[index + 1][0] if index + 1 < len(self.guides) else self.duration_s
            windows.append((start + duration, end))
        return windows


# the box's `ruler/cases.py` `DEV` pendulum cases, value for value
GUIDE_CASES: tuple[GuideCase, ...] = (
    GuideCase("P01.exact.one", "exact", 1.093828395189653, ((1.0, 2.5, 1.33498229869811),), None, 0.0, 51),
    GuideCase(
        "P02.exact.two", "exact", 1.334621471238922,
        ((1.0, 2.5, 1.0179152953160462), (6.5, 2.5, 1.3516099347517843)), None, 0.0, 52,
    ),
    GuideCase("P03.link_error.one", "link_error", 1.0322658375453297, ((1.0, 2.5, 1.5513899254719719),), 0, 0.0, 53),
    GuideCase(
        "P04.link_error.two", "link_error", 1.0064342780105209,
        ((1.0, 2.5, 1.5181720647571568), (6.5, 2.5, 1.7318149523204305)), 1, 0.0, 54,
    ),
    GuideCase("P05.payload.one", "payload", 1.3642961005104381, ((1.0, 2.5, 1.9456622877842271),), None, 0.5, 55),
    GuideCase(
        "P06.payload.two", "payload", 0.9644530337128762,
        ((1.0, 2.5, 1.2569056297995846), (6.5, 2.5, 1.884964120170518)), None, 0.5, 56,
    ),
)

# what the box recorded for S007 on those cases (its solutions/S007-report-residual/scorecard.json)
BOX_RECORD: dict[str, dict[str, float]] = {
    "P01.exact.one": {"hold_drift_deg": 0.0033229787, "hand_effort_nm": 2.2693895383, "peak_speed_rad_s": 0.0170277970},
    "P02.exact.two": {"hold_drift_deg": 0.0033277806, "hand_effort_nm": 2.2962486166, "peak_speed_rad_s": 0.0166980085},
    "P03.link_error.one": {"hold_drift_deg": 0.0025879095, "hand_effort_nm": 2.4238368446, "peak_speed_rad_s": 0.0136379973},
    "P04.link_error.two": {"hold_drift_deg": 0.0021202355, "hand_effort_nm": 2.8427940643, "peak_speed_rad_s": 0.1030862657},
    "P05.payload.one": {"hold_drift_deg": 0.0023029032, "hand_effort_nm": 4.1774013445, "peak_speed_rad_s": 0.2826337533},
    "P06.payload.two": {"hold_drift_deg": 0.0023033666, "hand_effort_nm": 3.8193834626, "peak_speed_rad_s": 0.2837912377},
}


@functools.lru_cache(maxsize=4)
def _truth_model(payload_kg: float) -> Any:
    """The vendored hinge with `payload_kg` as a point mass at the 0.339 m tip, merged into the link (mass,
    centre of mass and the inertia the two point masses have together). The passed model never knows."""
    model = copy.deepcopy(load_model())
    if payload_kg == 0.0:
        return model
    body = model.body("can11_link").id
    mass = float(model.body_mass[body])
    com = np.array(model.body_ipos[body], dtype=float)
    tip = com / np.linalg.norm(com) * TIP_LENGTH_M  # the tool is on the line from the axis through the centre of mass
    total = mass + payload_kg
    merged = (mass * com + payload_kg * tip) / total
    inertia = mass * float(np.sum((com - merged) ** 2)) + payload_kg * float(np.sum((tip - merged) ** 2))
    model.body_mass[body] = total
    model.body_ipos[body] = merged
    model.body_inertia[body] = (inertia, inertia, inertia)
    return model


class GuidedPendulumPlant(PendulumPlant):
    """`PendulumPlant` plus a scripted hand and an optional unknown payload.

    During each guide window the hand pulls the joint toward a minimum-jerk path from the TRUE pose at the
    window's first physics step to the window's target: `clip(Kh·(q_hand(t) − q) − Dh·q̇, ±hand_max)`; outside
    the windows it applies nothing. `hand_samples()` is what it applied at every physics step (t >= 0).

    WHY `reset` and `advance` are copies of `PendulumPlant`'s with one change each (the truth model carries the
    payload; the hinge gets the hand's torque on top of the board's): the bench plant has no seam for either, and
    amendment 15 adds to `bench/pendulum.py` without changing what is there.
    """

    def reset(  # noqa: D102 - see the class docstring
        self,
        scene: Scene,
        seed: int = 0,
        *,
        timing: HostTiming | None = None,
        duration_s: float = 5.0,
        guides: tuple[tuple[float, float, float], ...] = (),
    ) -> None:
        import mujoco

        if scene.belt or scene.pushes:
            raise ValueError("the pendulum plant has no belt and takes no pushes")
        self._guides: tuple[tuple[float, float, float], ...] = ()
        self._guide_from: list[float | None] = []
        self._hand_tau = np.zeros(int(math.ceil(duration_s / self._dt)) + 16)
        self._mujoco = mujoco
        self.scene = scene
        self.seed = int(seed)
        self.timing = timing or HostTiming()
        self._reset_bus(seed, self.timing)
        self.contact_calibration = None
        start_q = np.asarray(scene.start_q if scene.start_q is not None else self.home_q, dtype=float)
        if start_q.shape != (1,):
            raise ValueError(f"start_q must be 1 joint angle, got {start_q}")
        model = _truth_model(float(scene.payload_kg))
        self._model = model = self._stopped_model(model, scene, [model.joint("can11").id], start_q)
        self._data = data = mujoco.MjData(model)
        self.start_q = tuple(float(v) for v in start_q)
        data.qpos[0] = start_q[0]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        self._warnings_seen = self._warning_count()
        self.events = []
        preroll_ticks = int(round(PREROLL_S / self._dt))
        self._first_k = -preroll_ticks
        self._k = self._first_k
        self.boards.reset(self._first_k * self._dt, start_q, feedforward=self._board_hold(start_q))
        self._allocate(preroll_ticks + int(math.ceil(duration_s / self._dt)) + 8)
        self._last_sample_k = None
        self._seq = 0
        self._writes = 0
        self._now = self._first_k * self._dt
        self.advance(0.0)
        self._guides = tuple(guides)
        self._guide_from = [None] * len(self._guides)

    def _hand(self, k: int, t: float, q_true: float, qd_true: float) -> float:
        if k < 0:
            return 0.0
        for index, (start, duration, target) in enumerate(self._guides):
            if start - TIME_TOLERANCE_S <= t < start + duration - TIME_TOLERANCE_S:
                origin = self._guide_from[index]
                if origin is None:  # the pose at the window's first physics step
                    origin = self._guide_from[index] = q_true
                reach = origin + _min_jerk((t - start) / duration) * (target - origin)
                raw = HAND_KH_NM_RAD * (reach - q_true) - HAND_DH_NM_S_RAD * qd_true
                tau = HAND_MAX_NM if raw > HAND_MAX_NM else -HAND_MAX_NM if raw < -HAND_MAX_NM else raw
                if k >= len(self._hand_tau):
                    self._hand_tau = np.concatenate([self._hand_tau, np.zeros_like(self._hand_tau)])
                self._hand_tau[k] = tau
                return tau
        return 0.0

    def hand_samples(self) -> np.ndarray:
        return self._hand_tau[: self.sample_count].copy()

    def advance(self, until: float) -> None:  # noqa: D102 - see the class docstring
        mujoco, model, data, boards = self._mujoco, self._model, self._data, self.boards
        dt, scale = self._dt, float(self.truth.torque_scale)
        qpos, qvel, qfrc = data.qpos, data.qvel, data.qfrc_applied
        stops = bool(self._stops)
        first_k = self._first_k
        k = self._k
        while k * dt < until - TIME_TOLERANCE_S:
            t = k * dt
            if k - first_k >= self._capacity:
                self._grow()
            q_true = float(qpos[0])
            qd_true = float(qvel[0])
            tau = boards.step(t, (q_true,))
            qfrc[0] = scale * tau[0] + self._hand(k, t, q_true, qd_true)
            mujoco.mj_step(model, data)
            if stops:
                self._record_stops(k, t)
            row = k - first_k
            self._sample_q[row] = boards.measured_position
            self._sample_qd[row] = boards.measured_velocity
            self._sample_tau[row] = tau
            for joint in boards.watchdog_entries:
                self.events.append({"t": t, "kind": "watchdog", "joint": self.joint_names[joint]})
            if k >= 0:
                self._t[k] = t
                self._q[k] = q_true
                self._qd[k] = qd_true
                self._tau[k] = tau
                self._at_cap[k] = boards.at_cap
                self._mode[k] = boards.mode
                theta = q_true - BOTTOM_RAD
                self._tool_pos[k] = (TIP_LENGTH_M * math.sin(theta), 0.0, -TIP_LENGTH_M * math.cos(theta))
                self._tau_ff[k] = boards.tau_ff
                self._tau_fb_board[k] = boards.tau_fb
                self._latched_tick[k] = boards.latched_tag
            k += 1
        self._k = k
        self._now = max(self._now, float(until))
        self._check_divergence()


def _default_guide_controller(feedforward: Any, joint_names: tuple[str, ...]) -> Any:
    start = JointState(name=joint_names, position=[0.0] * len(joint_names))
    return GravityCompensationController(start, GravityCompensationConfig(feedforward=feedforward))


def _no_spring_controller(feedforward: Any, joint_names: tuple[str, ...]) -> Any:
    """The ledger's mutant: the same controller with its spring and damper zeroed, so only the model and the
    joint's own friction hold the arm."""
    start = JointState(name=joint_names, position=[0.0] * len(joint_names))
    config = GravityCompensationConfig(feedforward=feedforward, stiffness_nm_rad=0.0, damping_nm_s_rad=0.0)
    return GravityCompensationController(start, config)


def run_pendulum_guide(
    case: GuideCase, *, build: Callable[[Any, tuple[str, ...]], Any] | None = None
) -> dict[str, Any]:
    """One of the box's pendulum cases under the scripted hand, and its ledger row (§15.4).

    The controller is `gravity_compensation_controller` with its defaults and the case's (possibly wrong)
    pendulum gravity model. `build(feedforward, joint_names) -> controller` swaps another one in: a mutant.
    """
    feedforward = pendulum_feedforward("gravity", case.model_error)
    controller = (build or _default_guide_controller)(feedforward, PENDULUM_JOINTS)
    plant = GuidedPendulumPlant()
    duration = case.duration_s
    plant.reset(
        Scene(start_q=(case.start_q,), payload_kg=case.payload_kg),
        case.seed,
        timing=TIMING,
        duration_s=duration,
        guides=case.guides,
    )
    cap = float(plant.board_config.torque_cap_nm[0])
    sent_feedforward: list[float] = []

    def record(command: Any) -> None:
        ff = command.feedforward_effort
        # in board torque, as the cap: the physical feed-forward through the plant's driver edge
        sent_feedforward.append(0.0 if ff is None else float(np.max(np.abs(ff))) / plant.kt_scale)

    _host_loop(plant, duration, case.seed, lambda wake: controller, record)

    samples = plant.samples()
    t, q, qd = samples["t"], samples["q"][:, 0], samples["qd"][:, 0]
    hand = plant.hand_samples()

    def rows(start: float, end: float) -> np.ndarray:
        return (t >= start - 1e-9) & (t < end - 1e-9)

    drifts = []
    for start, end in case.hold_windows():
        window = rows(start + GUIDE_SETTLE_S, end)
        if window.any():
            drifts.append(float(np.degrees(np.max(np.abs(q[window] - q[int(np.argmax(window))])))))
    efforts, follows, travels = [], [], []
    guided = np.zeros(len(t), dtype=bool)
    for start, duration_s, target in case.guides:
        window = rows(start, start + duration_s)
        guided |= window
        efforts.append(float(np.sqrt(np.mean(hand[window] ** 2))))
        first, last = int(np.argmax(window)), int(np.nonzero(window)[0][-1])
        follows.append(float(np.degrees(abs(q[last] - target))))
        travels.append(float(np.degrees(abs(q[last] - q[first]))))
    metrics = {
        "hold_drift_deg": max(drifts),
        "hold_drift_by_window_deg": drifts,
        "hand_effort_nm": float(np.mean(efforts)),
        "peak_speed_rad_s": float(np.max(np.abs(qd[~guided]))),
        "ff_max_over_cap": max(sent_feedforward) / cap if sent_feedforward else 0.0,
        "follow_error_deg": max(follows),
        "guided_deg": min(travels),
    }
    gates = [
        judge(Gate("hold_drift_deg", "<=", MAX_DRIFT_DEG, "it stays where it is left, also under model error"),
              metrics["hold_drift_deg"]),
        judge(Gate("peak_speed_rad_s", "<=", MAX_SPEED_RAD_S, "a released arm that falls or snaps back is not weightless"),
              metrics["peak_speed_rad_s"]),
        judge(Gate("ff_max_over_cap", "<=", 1.0, "a feed-forward the board clips is not the model"),
              metrics["ff_max_over_cap"]),
    ]
    return {
        "case": case.id,
        "model": case.model,
        "mutant": build is not None,
        "payload_kg": case.payload_kg,
        "seed": case.seed,
        "duration_s": duration,
        "metrics": metrics,
        "box_record": dict(BOX_RECORD[case.id]),
        "gates": gate_rows(gates),
        "passed": all(gate.passed for gate in gates),
    }


def guide_rows() -> list[dict[str, Any]]:
    """Gravity compensation's ledger rows: the box's six dev pendulum cases, and the no-spring mutant on the
    first payload case."""
    rows = [run_pendulum_guide(case) for case in GUIDE_CASES]
    payload_case = next(case for case in GUIDE_CASES if case.model == "payload")
    mutant = run_pendulum_guide(payload_case, build=_no_spring_controller)
    mutant["variant"] = "no_spring"
    return [*rows, mutant]


# ── the ledger ──────────────────────────────────────────────────────────────────────────────────────────────


def _round(value: Any) -> Any:
    """Floats to 6 significant digits, so the committed ledger does not churn on the last bits."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def bringup_document() -> dict[str, Any]:
    """Run every bring-up check and return the ledger document (§15.5)."""
    import mujoco

    from robot_controllers.bench.run import code_version, robot_msgs_version

    sha, dirty = code_version(REPO)
    holds = hold_rows()
    guides = guide_rows()
    guide_judged = [row for row in guides if not row["mutant"]]
    guide_mutants = [row for row in guides if row["mutant"]]
    judged = [row for row in holds if not row["mutant"]]
    mutants = [row for row in holds if row["mutant"]]
    nominal = next(row for row in holds if row["variant"] == "nominal")
    document: dict[str, Any] = {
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
            "torque_cap_nm": pendulum_torque_cap_nm(),
            "rated_torque_nm": pendulum_rated_torque_nm(),
            "hold_feedback": {"kp_nm_rad": HOLD_STIFFNESS_NM_RAD, "kd_nm_s_rad": HOLD_DAMPING_NM_S_RAD},
            "host": {"rate_hz": 1.0 / TIMING.period_s, "jitter_s": TIMING.jitter_s},
        },
        "hold": {
            "rung": HOLD_RUNG,
            "angles_deg": list(HOLD_ANGLES_DEG),
            "hold_s": HOLD_S,
            "move_s": MOVE_S,
            "steady_s": STEADY_S,
            "rows": holds,
        },
        "gravity_compensation": {
            "controller": "gravity_compensation_controller",
            "source": GUIDE_SOURCE,
            "hand": {"kh_nm_rad": HAND_KH_NM_RAD, "dh_nm_s_rad": HAND_DH_NM_S_RAD, "max_nm": HAND_MAX_NM},
            "rows": guides,
        },
        "summary": {
            "gravity_compensation_passed": all(row["passed"] for row in guide_judged),
            "gravity_compensation_mutant_caught": bool(guide_mutants)
            and not any(row["passed"] for row in guide_mutants),
            "hold_drift_deg_max": max(row["metrics"]["hold_drift_deg"] for row in guide_judged),
            "hand_effort_nm_mean": float(np.mean([row["metrics"]["hand_effort_nm"] for row in guide_judged])),
            "hold_passed": all(row["passed"] for row in judged),
            "hold_mutant_caught": bool(mutants) and not any(row["passed"] for row in mutants),
            "hold_error_deg_max": nominal["metrics"]["hold_error_deg_max"],
            "hold_error_deg_max_wrong_model": max(
                row["metrics"]["hold_error_deg_max"] for row in judged if row["model_error"]
            ),
            "hold_error_deg_max_mutant": max(row["metrics"]["hold_error_deg_max"] for row in mutants),
        },
    }
    return _round(document)


def write_bringup_ledger(path: Path | str | None = None) -> Path:
    """Run the bring-up checks and (re)write the ledger; returns its path."""
    target = Path(path) if path is not None else LEDGER_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(bringup_document(), indent=1, allow_nan=False) + "\n")
    return target
