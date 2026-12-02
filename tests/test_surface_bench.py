"""The surface bench is what it says it is: a belt-like contact stiffness, the closed 2F-85's geometry, and video
meshes that never change the dynamics the acceptance tests ran on."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from robot_controllers.bench import surface as S  # noqa: E402


def test_the_surface_is_as_stiff_as_a_belt_cover():
    # bed_level_calibration_agent's worlds hold belts of 25-70 kN/m; press at 10 N without sliding and measure
    press = dataclasses.replace(S.SCENES["table_slide"], end_xy=(0.331, 0.0), speed_m_s=0.0003)
    log = S.run_surface(press)
    contact = [e for e in log.events if e.name == "surface_contact"][0].time_s
    window = (log.t > contact + 0.8) & (log.t < contact + 2.8)
    force = log.rows["contact_truth_n"][window].mean()
    penetration = 0.10 - log.rows["tip_z"][window].mean()
    assert 8.0 < force < 12.0
    assert 25e3 <= force / penetration <= 70e3


def test_video_meshes_do_not_change_the_dynamics():
    if not (S.MENAGERIE / "universal_robots_ur5e" / "ur5e.xml").exists():
        pytest.skip("MuJoCo Menagerie not in ~/.cache: the video model cannot be built here")
    scene = S.SCENES["table_edge"]
    plain, visual = S.scene_model(scene), S.scene_model(scene, visuals=True)
    q = np.array(S.solve_ik(plain, np.array([0.45, 0.0, 0.12])))
    masses = []
    for model in (plain, visual):
        data = mujoco.MjData(model)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, full)
        masses.append((full, data.qfrc_bias.copy(), data.site("fingertip").xpos.copy()))
    for a, b in zip(masses[0], masses[1], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_the_closed_pads_match_the_menagerie_linkage():
    if not (S.MENAGERIE / "robotiq_2f85" / "2f85.xml").exists():
        pytest.skip("MuJoCo Menagerie not in ~/.cache")
    pads = [(pos, size) for name, pos, _, size in S.closed_gripper_poses() if name.startswith("pad:")]
    bottom = max(pos[2] + size[2] for pos, size in pads) + S.GRIPPER_MOUNT_M
    assert bottom == pytest.approx(S.FINGERTIP_M, abs=0.5e-3)
    assert max(abs(pos[0]) for pos, _ in pads) == pytest.approx(S.GRIPPER_PAD_CENTRE_X_M, abs=0.5e-3)
