"""Feed-forwards speak physical output-shaft N·m in robot_models' parameters; the board's kt belief lives at the driver
edge (`to_board_torque`). Zach, 2026-12-11, on the pendulum feed-forward identified in the board's torque: "yes that
needs to be updated"."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest
from robot_msgs.control import ServoCommand

from robot_controllers.bench import pendulum as pd
from robot_controllers.models import JointFeedforward, servo_feedforward, to_board_torque

ROBOTPARTS = pathlib.Path("/home/bam/bam_ws/src/core/robotparts")


def _sine(seconds: float = 2.0, amplitude_rad: float = math.radians(40.0), hz: float = 1.0):
    """plot_06's test motion, about the pendulum's bottom: (q, qd, qdd) as (N, 1)."""
    t = np.linspace(0.0, seconds, 2001)[:, None]
    w = 2.0 * math.pi * hz
    return (
        pd.BOTTOM_RAD + amplitude_rad * np.sin(w * t),
        amplitude_rad * w * np.cos(w * t),
        -amplitude_rad * w * w * np.sin(w * t),
    )


def test_ff_model_is_the_board_identification_times_the_kt_it_was_identified_under():
    board, physical = pd.IDENTIFIED_IN_BOARD_TORQUE, pd.FF_MODEL
    kt = pd.IDENTIFIED_KT_SCALE
    assert kt == pd.PENDULUM_TRUTH.torque_scale == 1.04
    assert physical.gravity_nm == pytest.approx(board.gravity_nm * kt)
    assert physical.inertia_kg_m2 == pytest.approx(board.inertia_kg_m2 * kt)
    assert physical.coulomb_friction == pytest.approx(board.coulomb_nm * kt)
    assert physical.viscous_friction == pytest.approx(board.viscous_nm_per_rad_s * kt)
    assert physical.gravity_bottom_rad == board.gravity_bottom_rad and physical.coulomb_band_rad_s == board.band_rad_s


def test_the_driver_edge_tells_the_board_exactly_what_it_was_told_before():
    """Physical feed-forward through the edge at the identified kt = the old board-torque feed-forward, bit for bit
    up to rounding: the twin runs as before, with no fudge factor anywhere in the model."""
    q, qd, qdd = _sine()
    board = pd.IDENTIFIED_IN_BOARD_TORQUE
    old = (
        board.gravity_nm * np.sin(q - board.gravity_bottom_rad)
        + board.inertia_kg_m2 * qdd
        + board.coulomb_nm * np.tanh(qd / board.band_rad_s)
        + board.viscous_nm_per_rad_s * qd
    )
    physical = pd.pendulum_feedforward("rigid_body_coulomb")(q, qd, qdd)
    command = ServoCommand(name=pd.PENDULUM_JOINTS, position=q[0], feedforward_effort=physical[0], stiffness=[700.0])
    sent = to_board_torque(command, pd.IDENTIFIED_KT_SCALE)
    np.testing.assert_allclose(sent.feedforward_effort, old[0], rtol=1e-12)
    np.testing.assert_allclose(physical / pd.IDENTIFIED_KT_SCALE, old, rtol=1e-12)
    np.testing.assert_array_equal(sent.stiffness, [700.0])  # board-native gains pass unchanged
    assert to_board_torque(command, 1.0) is command
    with pytest.raises(ValueError, match="kt_scale"):
        to_board_torque(command, 0.0)


def test_a_robot_models_rung_bound_with_the_identified_parameters_is_the_pendulum_feedforward():
    """The slot fills straight from a bound robot_models servo rung: M2.coulomb_viscous holding FF_MODEL's own
    numbers (output_inertia = the identified axis inertia) gives the same torque, no conversion in between."""
    robot_models = pytest.importorskip("robot_models")
    m = pd.FF_MODEL
    rung = robot_models.IntegratedServo["M2.coulomb_viscous"](
        output_inertia=m.inertia_kg_m2, gear_ratio=10.0, coulomb_friction=m.coulomb_friction,
        viscous_friction=m.viscous_friction,
    )
    q, qd, qdd = _sine()
    moving = np.abs(qd[:, 0]) > 0.5  # WHY: the rung's Coulomb is sign(q̇), the identification's tanh(q̇ / 0.05)
    ff = servo_feedforward(rung, gravity_nm=m.gravity_nm, gravity_bottom_rad=m.gravity_bottom_rad)
    expected = pd.pendulum_feedforward("rigid_body_coulomb")(q, qd, qdd)
    np.testing.assert_allclose(ff(q, qd, qdd)[moving], expected[moving], atol=1e-6)
    joint = rung.joint_model(gravity_nm=m.gravity_nm, gravity_bottom_rad=m.gravity_bottom_rad).joint
    assert JointFeedforward.from_servo_joint(joint, coulomb_band_rad_s=m.coulomb_band_rad_s) == m


def _datasheet_feedforward():
    """CAN 11 from its datasheets alone: JMC 60ASM200 + AD60 10:1 + moteus r4.11 composed (plot_06's `can11`), the
    servo family's M1.datasheet rung, carrying the description's link (a_to_b's nominal: the identified link mass and
    COM as a point mass)."""
    pytest.importorskip("robot_models")
    if not (ROBOTPARTS / "python").exists():
        pytest.skip("robotparts is not on this machine")
    sys.path[:0] = [str(ROBOTPARTS / "python"), str(ROBOTPARTS)]
    import user
    from robot_models import IntegratedServo
    from robot_models.actuators.servo import BldcMotor, Gearbox
    from robot_models.actuators.servo.compose import compose_servo
    from robot_models.actuators.servo.foc_controller.foc_controller import FocController

    from robot_controllers.bench.a_to_b import GRAVITY_M_S2, nominal_params

    servo = compose_servo(
        BldcMotor.from_part(user.datasheet("jmc-60asm200-5-1024c")),
        Gearbox.from_part(user.datasheet("stepperonline-ad60-g10-d14")),
        FocController.from_part(user.datasheet("mjbots-moteus-r4-11"), mapping={"max_phase_current": "peak_phase_current"}),
    )
    link = nominal_params()
    return servo_feedforward(
        IntegratedServo["M1.datasheet"].from_part(servo),
        gravity_nm=link["can11_hinge.gravity_moment"] * GRAVITY_M_S2,
        gravity_bottom_rad=link["can11_hinge.gravity_zero_angle"],
        load_inertia_kg_m2=link["can11_hinge.link_inertia"],
    )


def test_a_datasheet_feedforward_shares_the_identified_gravity_in_physical_units():
    """Without the old 1.04 fudge the datasheet + description gravity lands within 10 % of the identified one, and
    its bottom within 1°: the two now compare in the same unit."""
    ff, m = _datasheet_feedforward(), pd.FF_MODEL
    assert ff.joint.gravity_nm == pytest.approx(m.gravity_nm, rel=0.10)  # 4.661 vs 4.278 N·m (+9 %)
    assert math.degrees(abs(ff.joint.gravity_bottom_rad - m.gravity_bottom_rad)) < 1.0  # 0.57°


@pytest.mark.xfail(
    strict=True,
    reason="datasheet + description is not the identified pendulum: inertia 0.0655 vs 0.110 kg·m² (the link as a "
    "point mass misses ~40 %) and no friction (no datasheet states it; identified Coulomb 0.64 N·m, viscous "
    "0.085 N·m·s/rad): a 37 % rms gap on ±40° at 0.25 Hz, mostly the missing Coulomb. Flips to a failure when the "
    "description gains the link's real inertia and a friction source.",
)
def test_a_datasheet_feedforward_matches_the_identified_pendulum_within_15_percent_rms():
    ff = _datasheet_feedforward()
    # WHY 0.25 Hz, not plot_06's 1 Hz: 1 Hz sits at the pendulum's own swing (√(G/J) ≈ 6.2 rad/s), where gravity and
    # inertia cancel and any relative gap is magnified (150 % there)
    q, qd, qdd = _sine(seconds=8.0, hz=0.25)
    identified = pd.pendulum_feedforward("rigid_body_coulomb")(q, qd, qdd)
    gap = np.sqrt(np.mean((ff(q, qd, qdd) - identified) ** 2)) / np.sqrt(np.mean(identified**2))
    assert gap < 0.15, f"rms gap {100 * gap:.0f} % of the identified torque"
