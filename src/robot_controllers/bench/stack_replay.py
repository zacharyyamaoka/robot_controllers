"""Replay a commanded bam_fb_v2 trajectory through the redesigned controller stack, device-free.

    from robot_controllers.bench.stack_replay import load_bundle_task, replay
    trajectory = load_bundle_task(bundle_dir, "warmup_tf1.0")       # a rack submission's fullarm_samples task
    receipt = replay(trajectory)                                     # the five-bar twin, joint-named end to end

The stack is the one robot_msgs landed on 2026-11-27/28, wired as a script would wire it on the real arm:

    JointCommandController --follow(trajectory, via="jtc")--> ControllerManager --> JointTrajectoryController
                                     ControllerManager.command --> HardwareInterface(JointTable) --> backend

- `JointTable`: joint names j1 j2 c1 w1 w2 w3 -> servo keys ``"twin#11"`` .. ``"twin#16"`` (the arm's CAN ids). The
  controllers and the manager never see a CAN id.
- The backend is `FivebarPlant` (closed-chain MuJoCo + the moteus board model, the gains fullarm_jtc ran) behind
  a servo-keyed adapter, so swapping it for the moteus bus is a backend change and nothing above it moves.
- The JCC lends the six joints to the JTC for the follow (composition, not nesting); the manager reports the
  JTC's status back, and the JCC's Follow step ends on it.

WHY (W3-HWI-28, 2026-11-28): a device-free proof that a W3 commanded trajectory runs through the new stack
before any of it touches the rig. It never opens a bus; it imports no driver.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from robot_msgs.control import (
    ControllerManager,
    HardwareInterface,
    JointCommandController,
    JointCommandSequence,
    JointTable,
    Servo,
    ServoCommand,
    ServoState,
)
from robot_msgs.control import helpers as h
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.bench.fivebar import CAN_IDS, FIVEBAR_JOINTS, FivebarPlant, fivebar_feedforward
from robot_controllers.bench.types import HostTiming, Scene
from robot_controllers.controllers.joint_trajectory import JointTrajectoryController

BUS = "twin"
TABLE = JointTable(bus=BUS, joints={name: Servo(can_id=can) for name, can in zip(FIVEBAR_JOINTS, CAN_IDS)})


def load_bundle_task(bundle_dir: str | Path, task_id: str, *, feedforward: str = "rigid_body") -> JointTrajectory:
    """One task of a `bam-fullarm-samples/1` bundle (plan.json + samples.npz) as a joint-named trajectory,
    t = 0 at its first sample, with the closed-chain feed-forward as effort (`feedforward=None` for none)."""
    bundle = Path(bundle_dir)
    plan = json.loads((bundle / "plan.json").read_text())
    drives = tuple(plan["drives"])
    if drives != FIVEBAR_JOINTS:
        raise ValueError(f"bundle drives {drives} are not the five-bar's {FIVEBAR_JOINTS}")
    task = next((t for t in plan["tasks"] if t["task_id"] == task_id), None)
    if task is None:
        raise KeyError(f"{task_id!r} not in {[t['task_id'] for t in plan['tasks']]}")
    samples = np.load(bundle / plan["samples"])
    rows = slice(int(task["start_sample"]), int(task["end_sample"]))
    t = np.asarray(samples["t"][rows], dtype=float)
    q = np.asarray(samples["q_reference"][rows], dtype=float)
    qd = np.asarray(samples["qd_reference"][rows], dtype=float)
    return trajectory_from_samples(t - t[0], q, qd, feedforward=feedforward)


def trajectory_from_samples(t: Any, q: Any, qd: Any, *, feedforward: str | None = "rigid_body") -> JointTrajectory:
    t, q, qd = (np.asarray(a, dtype=float) for a in (t, q, qd))
    effort = None
    if feedforward is not None:
        qdd = np.gradient(qd, t, axis=0)
        effort = np.asarray(fivebar_feedforward(feedforward)(q, qd, qdd), dtype=float)
    return JointTrajectory(joint_names=FIVEBAR_JOINTS, t=t, positions=q, velocities=qd, effort=effort)


class PlantBackend:
    """`FivebarPlant` as a robot_msgs `HardwareBackend`: servo keys on both sides, joint names inside the plant."""

    simulated = True

    def __init__(self, plant: FivebarPlant, table: JointTable, period_s: float) -> None:
        self.plant, self.period_s = plant, float(period_s)
        self._keys = tuple(table.key(name) for name in plant.joint_names)
        self._plant_name = dict(zip(self._keys, plant.joint_names))

    def read(self) -> ServoState:
        return self.plant.read().replace(name=self._keys)

    def write(self, command: ServoCommand, defines: Mapping[str, float] | None = None) -> Any:
        unknown = set(command.name) - set(self._keys)
        if unknown:
            raise KeyError(f"servo keys {sorted(unknown)} are not on this bus")
        order = [command.name.index(key) for key in self._keys]
        command = command.select(order) if hasattr(command, "select") else _reorder(command, order)
        command = command.replace(name=self.plant.joint_names)
        plant_defines = {self._plant_name[k]: v for k, v in (defines or {}).items()}
        return self.plant.write(command, plant_defines or None)


def _reorder(command: ServoCommand, order: list[int]) -> ServoCommand:
    fields = {}
    for name in ("position", "velocity", "effort", "stiffness", "damping", "max_effort"):
        value = getattr(command, name, None)
        if value is not None and np.ndim(value) == 1:
            fields[name] = np.asarray(value)[order]
    mode = getattr(command, "mode", None)
    if mode is not None and len(mode) == len(order):
        fields["mode"] = tuple(mode[i] for i in order)
    return command.replace(**fields)


@dataclass(frozen=True)
class Receipt:
    """What the replay proved: the follow's result, the measured tracking and who wrote each joint."""

    result: str
    reason: str
    seconds: float
    ticks: int
    owners: tuple[str, ...]
    rms_deg: tuple[float, ...]
    max_deg: tuple[float, ...]
    final_deg: tuple[float, ...]
    servo_keys: tuple[str, ...]
    t: np.ndarray
    reference: np.ndarray
    measured: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            "result": self.result,
            "reason": self.reason,
            "seconds": round(self.seconds, 3),
            "ticks": self.ticks,
            "owners_during_follow": sorted(set(self.owners)),
            "servo_keys": list(self.servo_keys),
            "joints": list(FIVEBAR_JOINTS),
            "tracking_rms_deg": [round(v, 3) for v in self.rms_deg],
            "tracking_max_deg": [round(v, 3) for v in self.max_deg],
            "final_error_deg": [round(v, 3) for v in self.final_deg],
        }


def replay(
    trajectory: JointTrajectory,
    *,
    timing: HostTiming | None = None,
    settle_s: float = 1.0,
    seed: int = 0,
) -> Receipt:
    """Run `trajectory` from rest at its first sample on the five-bar twin through JCC -> manager -> JTC ->
    HardwareInterface, and measure the joints the interface reports against the trajectory."""
    timing = timing or HostTiming()
    period = timing.period_s
    duration = float(trajectory.t[-1]) + settle_s
    plant = FivebarPlant()
    start = tuple(float(v) for v in np.asarray(trajectory.positions)[0])
    plant.reset(Scene(start_q=start), seed, timing=timing, duration_s=duration + period)
    hw = HardwareInterface(TABLE, backend=PlantBackend(plant, TABLE, period))

    hold = JointTrajectory(
        joint_names=FIVEBAR_JOINTS, t=np.array([0.0, period]), positions=np.vstack([start, start])
    )
    jcc = JointCommandController(FIVEBAR_JOINTS)
    manager = ControllerManager(FIVEBAR_JOINTS)
    manager.add("jcc", jcc, joints=FIVEBAR_JOINTS, priority=10)
    manager.add("jtc", JointTrajectoryController(hold), joints=FIVEBAR_JOINTS, priority=5)
    goal = manager.send_goal(
        "jcc",
        JointCommandSequence(
            name="W3 replay", steps=[h.follow(trajectory, via="jtc", timeout=duration + 1.0)]
        ),
    )
    if goal is None:
        raise RuntimeError(f"the manager refused the goal: {manager.last_refusal}")

    times, measured, owners = [], [], []
    previous = None
    steps = int(math.ceil(duration / period))
    for k in range(steps + 1):
        wake = k * period
        plant.advance(wake)
        state = hw.read()
        out = manager.tick(state, 0.0 if previous is None else wake - previous)
        hw.write(out.command.replace(header=out.command.header.replace(stamp=wake)), out.defines or None)
        times.append(wake)
        measured.append(np.asarray(state.joint_state().position, dtype=float))
        owners.extend(out.owner.values())  # per joint: a controller name, stop, hold or limp
        previous = wake
        if jcc.status in ("done", "aborted", "stopped", "faulted") and wake >= trajectory.t[-1]:
            break

    times_a, measured_a = np.asarray(times), np.vstack(measured)
    # the reference at the time each state was sampled (state stamp = now - reply delay)
    sample_t = np.clip(times_a - timing.reply_delay_s, 0.0, float(trajectory.t[-1]))
    q_ref = np.column_stack(
        [np.interp(sample_t, trajectory.t, np.asarray(trajectory.positions)[:, j]) for j in range(6)]
    )
    error = np.degrees(measured_a - q_ref)
    result = jcc.result(goal)
    return Receipt(
        result=str(result.status),
        reason=str(getattr(result, "reason", "")),
        seconds=float(times_a[-1]),
        ticks=len(times),
        owners=tuple(owners),
        rms_deg=tuple(float(v) for v in np.sqrt(np.mean(error**2, axis=0))),
        max_deg=tuple(float(v) for v in np.max(np.abs(error), axis=0)),
        final_deg=tuple(float(v) for v in error[-1]),
        servo_keys=tuple(TABLE.key(j) for j in FIVEBAR_JOINTS),
        t=times_a,
        reference=q_ref,
        measured=measured_a,
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bundle", help="a fullarm_samples bundle dir (plan.json + samples.npz)")
    parser.add_argument("task", help="task id, e.g. warmup_tf1.0")
    parser.add_argument("--out", help="write the receipt JSON (+ .npz traces beside it)")
    parser.add_argument("--feedforward", default="rigid_body", help="gravity | rigid_body | none")
    args = parser.parse_args(argv)
    ff = None if args.feedforward == "none" else args.feedforward
    receipt = replay(load_bundle_task(args.bundle, args.task, feedforward=ff))
    summary = {"bundle": str(Path(args.bundle).resolve()), "task": args.task, "feedforward": args.feedforward,
               **receipt.summary()}
    text = json.dumps(summary, indent=1)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
        np.savez_compressed(out.with_suffix(".npz"), t=receipt.t, reference=receipt.reference, measured=receipt.measured)
    return 0 if receipt.result == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
