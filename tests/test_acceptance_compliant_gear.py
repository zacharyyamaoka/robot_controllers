"""Acceptance 9.3/9.4: the gear-torque identity tau_gear = tau_motor - armature * qdd on a 1-DoF rotor-and-link hitting
a stop, against an independent two-body model and the analytic shock share; and the gear ratings with their sources.

Ported from the archived lane (bam_ws `refs/archive/claude/bam-impedance-controller`,
`src/core/mdp/agent/controllers/bam_impedance_controller/tests/test_gearbox.py`, 2026-10-27), whose numbers it repeats.
Ruler, written 2026-12-02 before the build; read-only to the builder.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

# one link on a hinge (2 kg at 0.5 m) hits a Kelvin-Voigt stop (1e5 N/m, 200 N.s/m at the tip) under a constant motor
# torque. WHY an explicit stop force, not a MuJoCo contact: MuJoCo's solref is in acceleration units and scales with
# the mass that hits, so a lumped and a two-body model would meet two different physical contacts.
XML = """
<mujoco>
  <option timestep="{dt}" integrator="Euler" gravity="0 0 0"/>
  <worldbody>
    {rotor}
    <body name="link">
      <joint name="link" type="hinge" axis="0 1 0" armature="{armature}"/>
      <body pos="0.5 0 0"><inertial pos="0 0 0" mass="{mass}" diaginertia="1e-4 1e-4 1e-4"/></body>
    </body>
  </worldbody>
</mujoco>
"""
ROTOR = ('<body name="rotor" pos="0 1 0"><joint name="rotor" type="hinge" axis="0 1 0"/>'
         '<inertial pos="0 0 0" mass="0.1" diaginertia="{i} {i} {i}"/></body>')
RADIUS, STOP_RAD, DT, SECONDS = 0.5, 0.02, 2e-6, 0.08


def gear_torque(*args):
    from robot_controllers.metrics.gear import gear_torque as function

    return function(*args)


def stop_torque(angle: float, speed: float, stiffness: float = 1e5, damping: float = 200.0) -> float:
    if angle <= STOP_RAD:
        return 0.0
    return -max(0.0, RADIUS**2 * (stiffness * (angle - STOP_RAD) + damping * speed))


def lumped(rotor_inertia: float, mass: float = 2.0, motor: float = 2.0, speed: float = 1.0):
    """The bench's model: the rotor as the joint's armature, the gear torque from `metrics.gear.gear_torque`."""
    model = mujoco.MjModel.from_xml_string(XML.format(dt=DT, rotor="", armature=rotor_inertia, mass=mass))
    data = mujoco.MjData(model)
    data.qvel[0] = speed
    gear, stop = [], []
    for _ in range(int(SECONDS / DT)):
        contact = stop_torque(data.qpos[0], data.qvel[0])
        data.qfrc_applied[0] = motor + contact
        before = data.qvel.copy()
        mujoco.mj_step(model, data)
        gear.append(float(np.asarray(gear_torque([motor], [rotor_inertia], before, data.qvel.copy(), DT))[0]))
        stop.append(contact)
    return np.array(gear), np.array(stop)


def two_body(rotor_inertia: float, mass: float = 2.0, motor: float = 2.0, speed: float = 1.0,
             natural_hz: float = 5000.0, zeta: float = 0.7) -> np.ndarray:
    """The independent model: rotor and link as two bodies joined by a stiff spring-damper standing in for the gear,
    whose force IS the gear torque. The motor drives the rotor; the stop acts on the link."""
    model = mujoco.MjModel.from_xml_string(XML.format(dt=DT, rotor=ROTOR.format(i=rotor_inertia), armature=0.0,
                                                      mass=mass))
    data = mujoco.MjData(model)
    rotor, link = model.joint("rotor").dofadr[0], model.joint("link").dofadr[0]
    rotor_q, link_q = model.joint("rotor").qposadr[0], model.joint("link").qposadr[0]
    link_inertia = mass * RADIUS**2 + 1e-4
    effective = 1.0 / (1.0 / rotor_inertia + 1.0 / link_inertia)
    stiffness = (2.0 * math.pi * natural_hz) ** 2 * effective
    damping = 2.0 * zeta * math.sqrt(stiffness * effective)
    data.qvel[rotor] = data.qvel[link] = speed
    data.qpos[rotor_q] = motor * link_inertia / (link_inertia + rotor_inertia) / stiffness  # pre-wound
    gear = []
    for _ in range(int(SECONDS / DT)):
        spring = stiffness * (data.qpos[rotor_q] - data.qpos[link_q]) + damping * (data.qvel[rotor] - data.qvel[link])
        data.qfrc_applied[rotor] = motor - spring
        data.qfrc_applied[link] = spring + stop_torque(data.qpos[link_q], data.qvel[link])
        mujoco.mj_step(model, data)
        gear.append(spring)
    return np.array(gear)


@pytest.mark.parametrize("rotor_inertia", [0.0052156, 0.5], ids=["fivebar_j2_rotor", "harmonic_rotor"])
def test_gear_torque_matches_a_two_body_gear(rotor_inertia):
    lumped_gear, _ = lumped(rotor_inertia)
    real_gear = two_body(rotor_inertia)
    # the archived lane measured 70.690 vs 70.688 N.m (I_r 0.5) and the RMS gap 0.45 % of the peak at a 5 kHz gear
    assert abs(real_gear.max() / lumped_gear.max() - 1.0) < 0.005
    assert np.sqrt(np.mean((real_gear - lumped_gear) ** 2)) / lumped_gear.max() < 0.01


def test_at_impact_the_gear_carries_the_rotors_share_of_the_stop():
    """Analytic: while the stop decelerates the link, the gear must also decelerate the rotor, so its extra load is
    I_r / (I_r + I_link) of the stop torque (a big rotor loads the gear with most of the shock, a QDD's with ~1 %)."""
    link = 2.0 * RADIUS**2 + 1e-4
    peaks = {}
    for inertia in (0.5, 0.0052156):
        gear, stop = lumped(inertia)
        share = (gear.max() - 2.0) / -stop.min()
        assert share == pytest.approx(inertia / (inertia + link), rel=0.05)
        peaks[inertia] = gear.max() - 2.0  # the shock's share: the peak less the constant 2 N·m motor torque
    # ruler round 2 (2026-12-02): the round-1 line compared the whole peaks (70.69 vs 3.01 N·m, 23.5x), and both carry
    # the constant 2 N·m motor torque, which is not the rotor's share of the stop. The property is the shock share:
    # analytic shares 0.5/(0.5+0.5001) = 0.500 and 0.0052156/(0.0052156+0.5001) = 0.0103, a ratio of 48 on equal
    # stops (measured 68.7 vs 1.01 N·m, 68x: the bigger rotor also meets a harder stop). 30 keeps the round-1 bound,
    # well under both; a gear torque that ignored the armature fails the share line above first.
    assert peaks[0.5] > 30 * peaks[0.0052156]


def test_gear_torque_is_elementwise_and_pure():
    motor = np.array([1.0, -2.0, 0.5])
    armature = np.array([0.01, 0.02, 0.001])
    before = np.array([0.0, 1.0, -1.0])
    after = np.array([0.1, 0.9, -1.0])
    out = np.asarray(gear_torque(motor, armature, before, after, 0.001))
    np.testing.assert_allclose(out, motor - armature * (after - before) / 0.001, rtol=1e-15)
    np.testing.assert_array_equal(before, [0.0, 1.0, -1.0])


# ── the ratings ───────────────────────────────────────────────────────────────────────────────────────────────

PARTS = Path("/home/bam/robotparts/parts")


def test_the_fivebar_gear_ratings_are_the_parts_datasheet_values_with_their_sources():
    from robot_controllers.bench.fivebar import FIVEBAR_GEAR_RATINGS
    from robot_controllers.metrics.gear import GearRating

    assert set(FIVEBAR_GEAR_RATINGS) == {"j1", "j2", "c1", "w1", "w2", "w3"}
    for joint in ("j1", "j2", "c1"):
        rating = FIVEBAR_GEAR_RATINGS[joint]
        assert isinstance(rating, GearRating)
        assert (rating.rated_nm, rating.momentary_nm) == (18.0, 80.0)
        assert rating.part == "stepperonline-ad60-g10-d14"
        assert "stepperonline-ad60-g10-d14/part.py" in rating.source
    for joint in ("w1", "w2", "w3"):
        rating = FIVEBAR_GEAR_RATINGS[joint]
        assert (rating.rated_nm, rating.momentary_nm) == (1.05, 3.82)
        assert rating.part == "aifitlab-8541438771336"
        assert "aifitlab-8541438771336/part.py" in rating.source


@pytest.mark.skipif(not PARTS.exists(), reason="robotparts is not on this machine (the independent oracle)")
def test_the_ratings_match_robotparts_itself():
    ad60 = (PARTS / "stepperonline-ad60-g10-d14" / "part.py").read_text()
    gim = (PARTS / "aifitlab-8541438771336" / "part.py").read_text()
    assert re.search(r'"peak_torque":\s*Spec\(18\.0,', ad60)
    assert re.search(r'"momentary_permissible_torque":\s*Spec\(80\.0,', ad60)
    assert re.search(r'"rated_torque_nm":\s*Spec\(1\.05,', gim)
    assert re.search(r'"peak_torque_nm":\s*Spec\(3\.82,', gim)
