"""Bring-up on the 1-DOF pendulum twin: the hold rung `B1.PendulumHold` and its ledger (CONTRACT amendment 15).

    from robot_controllers.bench.bringup import run_pendulum_hold, write_bringup_ledger

    row = run_pendulum_hold()                                     # the identified model as it is
    row = run_pendulum_hold(model_error=ModelError(0.10, seed=0))  # the gravity term 10 % wrong
    row = run_pendulum_hold(hold_feedforward=None)                 # the mutant: no feed-forward in the holds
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

import datetime as _dt
import json
import math
import platform
import socket
from collections.abc import Callable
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
    PendulumPlant,
    pendulum_feedforward,
    pendulum_hold_feedback,
    pendulum_rated_torque_nm,
    pendulum_torque_cap_nm,
)
from robot_controllers.bench.types import Gate, HostTiming, Scene, gate_rows, judge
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


def _host_loop(plant: Any, duration_s: float, seed: int, controller_at: Callable[[float], Any]) -> None:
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
        "summary": {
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
