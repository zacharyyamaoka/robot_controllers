"""The ruler for `gravity_compensation_controller` (CONTRACT amendment 15, §15.1 and §15.4).

Written and committed before `controllers/gravity_compensation.py` and the guided-pendulum part of
`bench/bringup.py`, and read-only to them.

The controller is the best admissible solution of `/home/bam/gravity_compensation_controller_agent`
(`solutions/S007-report-residual`, the command of `S006-drag-hysteresis`) promoted into a library class. Two
oracles hold the promotion to the source:

- the source law itself, copied below as `_SourceLaw` (the box's `controller.py`, pendulum gains): on any stream
  of joint states the library class must send the very same commands;
- the box's recorded result on its six dev pendulum cases (`RECORD`, from its S007 `scorecard.json`): replayed
  on this package's twin, the drift in degrees and the hand's effort must come out the same.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from robot_msgs.control import ServoCommand
from robot_msgs.sensor import JointState

mujoco = pytest.importorskip("mujoco")

from robot_controllers import controller  # noqa: E402
from robot_controllers.bench import pendulum as pd  # noqa: E402

JOINTS = pd.PENDULUM_JOINTS
LEDGER = Path(__file__).resolve().parents[1] / "results" / "bringup_pendulum" / "results.json"
MAX_DRIFT_DEG = 0.5  # the box's hold_drift gate
MAX_SPEED_RAD_S = 0.5  # the box's no_runaway gate
DRIFT_MATCH_DEG = 0.002
EFFORT_MATCH = 0.02

# The box's S007 dev scorecard (gravity_compensation_controller_agent b6bfb3d, ruler v2, robot_controllers
# c4bf728), pendulum cases: typed here on purpose, the ruler does not read its expectations from the code it checks.
RECORD = {
    "P01.exact.one": {"hold_drift_deg": 0.003323, "hand_effort_nm": 2.269390, "peak_speed_rad_s": 0.017028},
    "P02.exact.two": {"hold_drift_deg": 0.003328, "hand_effort_nm": 2.296249, "peak_speed_rad_s": 0.016698},
    "P03.link_error.one": {"hold_drift_deg": 0.002588, "hand_effort_nm": 2.423837, "peak_speed_rad_s": 0.013638},
    "P04.link_error.two": {"hold_drift_deg": 0.002120, "hand_effort_nm": 2.842794, "peak_speed_rad_s": 0.103086},
    "P05.payload.one": {"hold_drift_deg": 0.002303, "hand_effort_nm": 4.177401, "peak_speed_rad_s": 0.282634},
    "P06.payload.two": {"hold_drift_deg": 0.002303, "hand_effort_nm": 3.819383, "peak_speed_rad_s": 0.283791},
}


def _state(q: float, qd: float = 0.0, names: tuple[str, ...] = JOINTS) -> JointState:
    return JointState(name=names, position=[q] * len(names), velocity=[qd] * len(names))


def _gc(**config):
    from robot_controllers.controllers.gravity_compensation import (
        GravityCompensationConfig,
        GravityCompensationController,
    )

    config.setdefault("feedforward", pd.pendulum_feedforward("gravity"))
    return GravityCompensationController(_state(0.0), GravityCompensationConfig(**config))


# ── the source law, as the oracle ───────────────────────────────────────────────────────────────────────────


class _SourceLaw:
    """`solutions/S007-report-residual/controller.py` `DragSetpoint`, copied with the pendulum's gains."""

    BAND_RAD = np.radians(0.3)
    MOVING_RAD_S = 0.05
    STILL_RAD_S = 0.01
    STILL_FOR_S = 0.1

    def __init__(self, gravity, joint_names) -> None:
        self.gravity = gravity
        self.joint_names = tuple(joint_names)
        self.stiffness = np.array([200.0 for _ in self.joint_names])
        self.damping = np.array([0.3 for _ in self.joint_names])
        self.zero = np.zeros(len(self.joint_names))
        self.setpoint = None
        self.dragging = np.zeros(len(self.joint_names), dtype=bool)
        self.still_s = np.zeros(len(self.joint_names))
        self.residual = None

    def tick(self, state, dt):
        index = {name: i for i, name in enumerate(state.name)}
        q = np.array([state.position[index[name]] for name in self.joint_names], dtype=float)
        if self.setpoint is None:
            self.setpoint = q.copy()
        qd = np.array([state.velocity[index[name]] for name in self.joint_names], dtype=float)
        dragged = q - np.clip(q - self.setpoint, -self.BAND_RAD, self.BAND_RAD)
        speed = np.abs(qd)
        self.still_s = np.where(speed < self.STILL_RAD_S, self.still_s + dt, 0.0)
        self.dragging = (self.dragging | (speed > self.MOVING_RAD_S)) & (self.still_s < self.STILL_FOR_S)
        self.setpoint = np.where(self.dragging, dragged, self.setpoint)
        self.residual = self.stiffness * (self.setpoint - q)
        return (self.setpoint.copy(), self.gravity(q), self.stiffness, self.damping)


def _gravity(q: np.ndarray) -> np.ndarray:
    zeros = np.zeros_like(q)
    return np.asarray(pd.pendulum_feedforward("gravity")(q, zeros, zeros), dtype=float)


def test_the_library_class_sends_the_source_laws_commands_on_any_stream_of_states():
    rng = np.random.default_rng(15)
    source = _SourceLaw(_gravity, JOINTS)
    library = _gc()
    q, moved, stills = 1.0, 0, 0
    for step in range(6000):
        # a hand that pushes, lingers, creeps and lets go: speeds on both sides of every threshold
        phase = (step // 400) % 4
        qd = (
            float(rng.normal(0.0, 0.004))
            if phase == 0
            else float(rng.uniform(-0.6, 0.6))
            if phase == 1
            else float(rng.uniform(-0.03, 0.03))
            if phase == 2
            else float(rng.choice((0.0, 0.009, 0.011, 0.049, 0.051, -0.2)))
        )
        dt = 0.0 if step == 0 else float(rng.uniform(0.007, 0.013))
        q += qd * dt
        expected = source.tick(_state(q, qd), dt)
        command, defines = library.tick(_state(q, qd), dt)
        assert isinstance(command, ServoCommand) and command.name == JOINTS and not defines
        np.testing.assert_array_equal(command.position, expected[0])
        np.testing.assert_array_equal(command.feedforward_effort, expected[1])
        np.testing.assert_array_equal(command.stiffness, expected[2])
        np.testing.assert_array_equal(command.damping, expected[3])
        np.testing.assert_array_equal(command.velocity, [0.0])
        assert library.diagnostics()["gravity_residual_nm.can11"] == float(source.residual[0])
        moved += bool(source.dragging[0])
        stills += not bool(source.dragging[0])
    assert moved > 500 and stills > 500  # the stream really crossed the hysteresis both ways


# ── the law, piece by piece ─────────────────────────────────────────────────────────────────────────────────


def test_it_latches_the_first_measured_pose_never_the_messages():
    from robot_controllers.controllers.gravity_compensation import (
        GravityCompensationConfig,
        GravityCompensationController,
    )

    stale = JointState(name=JOINTS, position=[2.5])  # a pose the joint is nowhere near
    gc = GravityCompensationController(stale, GravityCompensationConfig())
    command, _ = gc.tick(_state(0.4), 0.0)
    np.testing.assert_array_equal(command.position, [0.4])
    assert gc.status == "running"


def test_a_still_joint_keeps_its_setpoint_so_slow_creep_meets_the_whole_spring():
    gc = _gc()
    gc.tick(_state(1.0), 0.0)
    q = 1.0
    for _ in range(300):  # 3 s creeping at 0.04 rad/s (under the 0.05 rad/s that starts a drag): 6.9 degrees
        q += 0.04 * 0.01
        command, _ = gc.tick(_state(q, 0.04), 0.01)
    np.testing.assert_array_equal(command.position, [1.0])
    assert gc.diagnostics()["gravity_residual_nm.can11"] == pytest.approx(200.0 * (1.0 - q))


def test_a_moved_joint_drags_its_setpoint_to_within_the_band_and_the_spring_stays_light():
    gc = _gc()
    gc.tick(_state(1.0), 0.0)
    q = 1.0
    for _ in range(100):  # a hand at 0.3 rad/s for 1 s
        q += 0.3 * 0.01
        command, _ = gc.tick(_state(q, 0.3), 0.01)
    band = math.radians(0.3)
    assert q - float(command.position[0]) == pytest.approx(band)
    assert abs(gc.diagnostics()["gravity_residual_nm.can11"]) == pytest.approx(200.0 * band)  # about 1 N.m


def test_the_drag_stops_only_after_a_tenth_of_a_second_of_stillness():
    gc = _gc()
    gc.tick(_state(1.0), 0.0)
    gc.tick(_state(1.2, 0.3), 0.01)  # moving: the setpoint drags
    for _ in range(9):  # 0.09 s slower than 0.01 rad/s: still dragging
        command, _ = gc.tick(_state(1.3, 0.005), 0.01)
    assert float(command.position[0]) == pytest.approx(1.3 - math.radians(0.3))
    gc.tick(_state(1.3, 0.005), 0.01)  # 0.10 s: the drag ends
    command, _ = gc.tick(_state(1.5, 0.005), 0.01)  # and a slow joint no longer moves the setpoint
    assert float(command.position[0]) == pytest.approx(1.3 - math.radians(0.3))


def test_the_feed_forward_is_the_models_static_torque_at_the_measured_pose():
    model = pd.pendulum_feedforward("rigid_body_coulomb")  # its velocity terms must not be used
    gc = _gc(feedforward=model)
    command, _ = gc.tick(_state(1.1, 0.4), 0.0)
    np.testing.assert_array_equal(command.feedforward_effort, _gravity(np.array([1.1])))


def test_it_is_pd_plus_feed_forward_a_standing_offset_never_winds_anything_up():
    # Zach, 2026-11-13: no integrator. Held 2 degrees off its setpoint for 20 s, the command does not change.
    gc = _gc()
    gc.tick(_state(1.0), 0.0)
    off = _state(1.0 - math.radians(2.0))
    first, _ = gc.tick(off, 0.01)
    for _ in range(2000):
        command, _ = gc.tick(off, 0.01)
    for name in ("position", "velocity", "feedforward_effort", "stiffness", "damping"):
        np.testing.assert_array_equal(getattr(command, name), getattr(first, name))


def test_the_tick_is_a_pure_function_of_its_memory():
    from robot_controllers.controllers.gravity_compensation import (
        GravityCompensationConfig,
        GravityCompensationMemory,
        gravity_compensation_tick,
    )

    config = GravityCompensationConfig(feedforward=pd.pendulum_feedforward("gravity"))
    q, qd = np.array([1.0]), np.array([0.2])
    q.setflags(write=False)
    qd.setflags(write=False)
    memory, _ = gravity_compensation_tick(None, q, np.zeros(1), 0.0, JOINTS, config)
    assert isinstance(memory, GravityCompensationMemory) and dataclasses.is_dataclass(memory)
    before = dataclasses.asdict(memory)
    a_memory, a = gravity_compensation_tick(memory, q + 0.1, qd, 0.01, JOINTS, config)
    b_memory, b = gravity_compensation_tick(memory, q + 0.1, qd, 0.01, JOINTS, config)
    assert dataclasses.asdict(memory) == before  # the memory handed in is not written
    assert dataclasses.asdict(a_memory) == dataclasses.asdict(b_memory)
    np.testing.assert_array_equal(a.position, b.position)
    with pytest.raises(dataclasses.FrozenInstanceError):
        memory.still_s = (1.0,)


def test_the_registry_builds_it_and_the_config_carries_the_pendulums_gains():
    spec = controller("gravity_compensation_controller")
    assert spec.maturity == "built" and spec.box.input_name == "JointState"
    config = spec.make_config()
    assert (config.stiffness_nm_rad, config.damping_nm_s_rad) == (200.0, 0.3)
    assert config.band_rad == pytest.approx(math.radians(0.3))
    assert (config.moving_rad_s, config.still_rad_s, config.still_for_s) == (0.05, 0.01, 0.1)
    gc = spec.build(_state(0.0), feedforward=pd.pendulum_feedforward("gravity"), stiffness_nm_rad=150.0)
    command, _ = gc.tick(_state(0.3), 0.0)
    np.testing.assert_array_equal(command.stiffness, [150.0])


def test_per_joint_gains_and_joints_selected_by_name():
    from robot_controllers.controllers.gravity_compensation import (
        GravityCompensationConfig,
        GravityCompensationController,
    )

    names = ("a", "b")
    gc = GravityCompensationController(
        JointState(name=names, position=[0.0, 0.0]),
        GravityCompensationConfig(stiffness_nm_rad=(600.0, 300.0), damping_nm_s_rad=(5.0, 0.5)),
    )
    state = JointState(name=("b", "extra", "a"), position=[0.2, 9.0, 0.1], velocity=[0.0, 0.0, 0.0])
    command, _ = gc.tick(state, 0.0)
    assert command.name == names
    np.testing.assert_array_equal(command.position, [0.1, 0.2])
    np.testing.assert_array_equal(command.stiffness, [600.0, 300.0])
    np.testing.assert_array_equal(command.feedforward_effort, [0.0, 0.0])  # no model: no feed-forward torque
    assert set(gc.diagnostics()) >= {"gravity_residual_nm.a", "gravity_residual_nm.b"}


# ── the box's pendulum result, reproduced on this package's twin ────────────────────────────────────────────


def _cases() -> dict:
    from robot_controllers.bench.bringup import GUIDE_CASES

    return {case.id: case for case in GUIDE_CASES}


@functools.lru_cache(maxsize=None)
def _guide(case_id: str) -> dict:
    from robot_controllers.bench.bringup import run_pendulum_guide

    return run_pendulum_guide(_cases()[case_id])


def test_the_cases_are_the_boxs_six_dev_pendulum_cases_and_its_record():
    from robot_controllers.bench.bringup import BOX_RECORD

    cases = _cases()
    assert tuple(cases) == tuple(RECORD)
    assert {case.model for case in cases.values()} == {"exact", "link_error", "payload"}
    assert cases["P05.payload.one"].payload_kg == 0.5 and cases["P01.exact.one"].payload_kg == 0.0
    assert cases["P01.exact.one"].start_q == pytest.approx(1.093828395189653)
    assert cases["P04.link_error.two"].guides[1][2] == pytest.approx(1.7318149523204305)
    for case_id, record in RECORD.items():
        for key, value in record.items():
            assert BOX_RECORD[case_id][key] == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("case_id", list(RECORD))
def test_it_stays_where_it_is_left_as_the_box_recorded(case_id):
    row = _guide(case_id)
    metrics = row["metrics"]
    # the box's gates
    assert metrics["hold_drift_deg"] <= MAX_DRIFT_DEG
    assert metrics["peak_speed_rad_s"] <= MAX_SPEED_RAD_S
    assert metrics["ff_max_over_cap"] <= 1.0
    assert row["passed"] is True and row["mutant"] is False
    # the reproduction: the drift in degrees and the hand's effort are the box's
    assert metrics["hold_drift_deg"] == pytest.approx(RECORD[case_id]["hold_drift_deg"], abs=DRIFT_MATCH_DEG)
    assert metrics["hand_effort_nm"] == pytest.approx(RECORD[case_id]["hand_effort_nm"], rel=EFFORT_MATCH)
    # the hand really moved the joint, and it followed: the test is not a joint that never left its start
    assert metrics["guided_deg"] >= 10.0 and metrics["follow_error_deg"] <= 5.0


def test_the_drift_gate_goes_red_when_the_setpoint_just_follows_the_joint():
    # the mutation: no spring. The setpoint is the measured pose on every tick, so only the model and the
    # joint's own friction hold the arm, and an unknown 0.5 kg at the tip takes it down.
    from robot_controllers.bench.bringup import run_pendulum_guide
    from robot_controllers.controllers.gravity_compensation import (
        GravityCompensationConfig,
        gravity_compensation_tick,
    )

    class Follows:
        status = "running"

        def __init__(self, feedforward, joint_names):
            self.config = GravityCompensationConfig(feedforward=feedforward)
            self.joint_names = tuple(joint_names)

        def tick(self, state, dt):
            index = [state.name.index(name) for name in self.joint_names]
            q, qd = np.asarray(state.position)[index], np.asarray(state.velocity)[index]
            _, command = gravity_compensation_tick(None, q, qd, dt, self.joint_names, self.config)
            return command, {}

    row = run_pendulum_guide(_cases()["P05.payload.one"], build=Follows)
    assert row["metrics"]["hold_drift_deg"] > MAX_DRIFT_DEG
    assert row["passed"] is False and row["mutant"] is True
    assert any(gate["metric"] == "hold_drift_deg" and not gate["passed"] for gate in row["gates"])


def test_the_committed_ledger_carries_the_six_cases_and_the_boxs_record():
    document = json.loads(LEDGER.read_text())
    block = document["gravity_compensation"]
    assert "S007-report-residual" in block["source"]
    rows = {row["case"]: row for row in block["rows"] if not row["mutant"]}
    assert tuple(rows) == tuple(RECORD)
    for case_id, row in rows.items():
        assert row["passed"] is True
        assert row["metrics"]["hold_drift_deg"] == pytest.approx(_guide(case_id)["metrics"]["hold_drift_deg"], abs=1e-4)
        assert row["box_record"]["hold_drift_deg"] == pytest.approx(RECORD[case_id]["hold_drift_deg"], abs=1e-6)
    mutants = [row for row in block["rows"] if row["mutant"]]
    assert mutants and not any(row["passed"] for row in mutants)
    summary = document["summary"]
    assert summary["gravity_compensation_passed"] is True and summary["gravity_compensation_mutant_caught"] is True
    assert summary["hold_drift_deg_max"] <= 0.01
