"""Measure robot_controllers' Python joint trajectory controllers against their C++ twins (through ctypes).

The same seeded run for both languages: 20,000 jittered ticks (tests/call_log_scenarios.py seeded_dt and
measured_near), and every 100 ticks a predicted_state 0.5 s ahead followed by a submit (JointTrajectoryController)
or a splice (BranchingJointTrajectoryController) of a 2 s sway that starts exactly at the prediction, so a
trajectory is always active. Every call is timed on its own with perf_counter_ns. Five repeats, each on a fresh
controller; the best repeat is the one with the lowest median tick. The Python and C++ commands of each repeat
are compared bit for bit, so the numbers are for runs that did the same thing.

Then the one-off cost, each in a fresh process: compiling a library into an empty cache, and loading a library
already in the cache.

usage: speed.py <output json>
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

WORKTREE = Path("/home/bam/robot_controllers_wt_cpp_jtc")
sys.path.insert(0, str(WORKTREE / "tests"))

from call_log_scenarios import JOINTS, measured_near, sample_times, seeded_dt, swing  # noqa: E402
from robot_msgs.sensor import JointState  # noqa: E402
from robot_msgs.trajectory import JointTrajectory  # noqa: E402

from robot_controllers.controllers.branching_jtc import BranchingJointTrajectoryController  # noqa: E402
from robot_controllers.controllers.branching_jtc_cpp import BranchingJointTrajectoryControllerCpp  # noqa: E402
from robot_controllers.controllers.joint_trajectory import (  # noqa: E402
    JointTrajectoryConfig,
    JointTrajectoryController,
)
from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp  # noqa: E402

SEED = 20261202
TICKS = 20_000
REPEATS = 5
SUBMIT_EVERY_TICKS = 100
LEAD_S = 0.5
SWAY_S = 2.0
SWAY_RAD_S = 2.0  # angular frequency of the sway


def sway_from(position, velocity) -> JointTrajectory:
    """Starts exactly at (position, velocity) and sways: x(t) = x0 + v0 sin(w t) / w."""
    position, velocity = np.asarray(position, dtype=float), np.asarray(velocity, dtype=float)
    times = sample_times(SWAY_S)
    phase = SWAY_RAD_S * times[:, None]
    return JointTrajectory(
        t=times,
        joint_names=JOINTS,
        positions=position + velocity * np.sin(phase) / SWAY_RAD_S,
        velocities=velocity * np.cos(phase),
        accelerations=-velocity * SWAY_RAD_S * np.sin(phase),
    )


def jtc_config() -> JointTrajectoryConfig:
    return JointTrajectoryConfig(
        max_effort_nm=(3.0, 2.0), continuity_tol_rad=0.05, continuity_tol_rad_s=0.5, blend_s=0.05
    )


def build_jtc(controller_class):
    return controller_class(swing(), jtc_config())


def build_branching(controller_class):
    controller = controller_class(config=JointTrajectoryConfig(max_effort_nm=2.5))
    controller.load(swing(), name="first")
    return controller


def timed_run(controller, branching: bool) -> tuple[dict[str, list[int]], list[bytes]]:
    """One seeded run; per-call nanoseconds by method, and every command's positions as bytes."""
    rng = np.random.default_rng(SEED)
    calls: dict[str, list[int]] = {"tick": [], "predicted_state": [], "splice" if branching else "submit": []}
    commands: list[bytes] = []
    commanded = np.array(swing().positions[0], dtype=float)
    clock = time.perf_counter_ns
    for tick_number in range(TICKS):
        dt = seeded_dt(rng, tick_number)
        measured = JointState(name=JOINTS, position=measured_near(commanded, rng), velocity=np.zeros(2))
        if tick_number % SUBMIT_EVERY_TICKS == SUBMIT_EVERY_TICKS - 1:
            at_s = controller.clock_s + LEAD_S
            started = clock()
            predicted = controller.predicted_state(at_s)
            calls["predicted_state"].append(clock() - started)
            sway = sway_from(predicted.position, predicted.velocity)  # built outside the timed calls
            name = f"sway_{tick_number}"
            if branching:
                started = clock()
                controller.splice(sway, at_s=at_s, name=name)
                calls["splice"].append(clock() - started)
            else:
                started = clock()
                answer = controller.submit(sway, at_s=at_s, name=name)
                calls["submit"].append(clock() - started)
                if not answer.accepted:
                    raise RuntimeError(f"submit refused at tick {tick_number}: {answer}")
        if branching:
            signals = {"gripper_width_m": 0.02 + float(rng.normal(0.0, 1e-5))}
            started = clock()
            command, _ = controller.tick(measured, dt, signals)
        else:
            started = clock()
            command, _ = controller.tick(measured, dt)
        calls["tick"].append(clock() - started)
        if hasattr(controller, "drain_events"):
            controller.drain_events()
        commanded = np.array(command.position, dtype=float)
        commands.append(commanded.tobytes() + np.asarray(command.velocity, dtype=float).tobytes())
    return calls, commands


def statistics(samples: list[int]) -> dict[str, float]:
    values = np.asarray(samples, dtype=np.int64)
    return {
        "calls": int(values.size),
        "median_ns": float(np.median(values)),
        "p99_ns": float(np.percentile(values, 99)),
        "max_ns": int(values.max()),
    }


def measure(build, python_class, cpp_class, branching: bool) -> dict:
    result = {}
    reference_commands = None
    identical = True
    for language, controller_class in (("python", python_class), ("cpp", cpp_class)):
        repeats = []
        for _ in range(REPEATS):
            gc.collect()
            calls, commands = timed_run(build(controller_class), branching)
            if reference_commands is None:
                reference_commands = commands
            identical = identical and commands == reference_commands
            repeats.append({method: statistics(samples) for method, samples in calls.items()})
        best = min(repeats, key=lambda repeat: repeat["tick"]["median_ns"])
        spread = {
            method: {
                "median_ns_min": min(repeat[method]["median_ns"] for repeat in repeats),
                "median_ns_max": max(repeat[method]["median_ns"] for repeat in repeats),
            }
            for method in best
        }
        result[language] = {"best_repeat": best, "spread_over_repeats": spread}
    result["outputs_identical_bit_for_bit"] = identical
    result["speedup_median"] = {
        method: result["python"]["best_repeat"][method]["median_ns"] / result["cpp"]["best_repeat"][method]["median_ns"]
        for method in result["python"]["best_repeat"]
    }
    return result


ONE_OFF = r"""
import os, sys, time, json
from robot_controllers.controllers import joint_trajectory_cpp, branching_jtc_cpp
out = {}
for name, module in (("JointTrajectoryController", joint_trajectory_cpp), ("BranchingJointTrajectoryController", branching_jtc_cpp)):
    started = time.perf_counter(); module.build_library(); built = time.perf_counter() - started
    started = time.perf_counter(); module.load_library(); loaded = time.perf_counter() - started
    out[name] = {"build_library_s": built, "load_library_s": loaded}
print(json.dumps(out))
"""


def one_off(cache: Path) -> dict:
    environment = {**os.environ, "ROBOT_CONTROLLERS_CACHE": str(cache)}
    environment.pop("ROBOT_CONTROLLERS_JTC_LIB", None)
    environment.pop("ROBOT_CONTROLLERS_BJTC_LIB", None)
    answer = subprocess.run([sys.executable, "-c", ONE_OFF], env=environment, capture_output=True, text=True, check=True)
    return json.loads(answer.stdout)


def uptime() -> str:
    return subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()


def main() -> None:
    output = Path(sys.argv[1])
    lane = Path("/archive/datasets/pick_bt/cpp_switch/controllers")
    report = {"uptime_before": uptime(), "ticks": TICKS, "repeats": REPEATS, "seed": SEED}
    report["JointTrajectoryController"] = measure(build_jtc, JointTrajectoryController, JointTrajectoryControllerCpp, False)
    report["uptime_after_jtc"] = uptime()
    report["BranchingJointTrajectoryController"] = measure(
        build_branching, BranchingJointTrajectoryController, BranchingJointTrajectoryControllerCpp, True
    )
    report["uptime_after_branching"] = uptime()
    empty = Path(tempfile.mkdtemp(prefix="empty_cache_", dir=lane / "seal"))
    cold = one_off(empty)  # compiles into the empty cache
    warm = one_off(empty)  # the same cache, now warm: build_library only finds the file
    report["one_off"] = {
        name: {
            "first_use_compile_s": cold[name]["build_library_s"],
            "load_with_warm_cache_s": warm[name]["build_library_s"] + warm[name]["load_library_s"],
        }
        for name in cold
    }
    report["one_off_cache"] = str(empty)
    report["uptime_end"] = uptime()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    print_table(report)


def print_table(report: dict) -> None:
    print(f"uptime: {report['uptime_before']}")
    print(f"{'controller':<36}{'call':<17}{'python med/p99/max ns':>28}{'C++ med/p99/max ns':>28}{'x median':>10}")
    for name in ("JointTrajectoryController", "BranchingJointTrajectoryController"):
        part = report[name]
        for method in part["python"]["best_repeat"]:
            python, cpp = part["python"]["best_repeat"][method], part["cpp"]["best_repeat"][method]
            row = lambda stats: f"{stats['median_ns']:.0f}/{stats['p99_ns']:.0f}/{stats['max_ns']}"
            print(f"{name:<36}{method:<17}{row(python):>28}{row(cpp):>28}{part['speedup_median'][method]:>10.1f}")
        print(f"{'':<36}outputs identical bit for bit: {part['outputs_identical_bit_for_bit']}")
    for name, cost in report["one_off"].items():
        print(f"{name}: first-use compile {cost['first_use_compile_s']:.2f} s, load with warm cache {cost['load_with_warm_cache_s'] * 1000:.1f} ms")
    print(f"uptime at end: {report['uptime_end']}")


if __name__ == "__main__":
    main()
