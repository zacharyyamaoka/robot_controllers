"""Acceptance 9.6 and 9.8: the touch ladder as frozen — its enumeration, poses, trajectories, columns, scenes, timing
and watch — and the ledger the builder must commit. Ruler, written 2026-12-02 before the build; read-only to the builder.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_msgs.trajectory import JointTrajectory  # noqa: E402

from robot_controllers.bench.fivebar import (  # noqa: E402
    FIVEBAR_JOINTS,
    STATION_HOME_Q,
    FivebarFeedforward,
    closed_qpos,
    fivebar_board_config,
    load_model,
    tool_position,
)

from test_acceptance_compliant_common import compliant_type, round_1_only, study_round  # noqa: E402

CONTROLLERS = ("jtc_deployed", "soft_z", "soft_z_capped")
SCENES = ("free", "belt", "item_early", "post")
SPEEDS = (10.0, 20.0, 50.0, 100.0, 200.0, 340.0)
STIFFNESSES = (2.7, 20.0, 100.0)
POSES = {"P1": (0.30, 0.0, -0.56), "P2": (0.40, 15.0, -0.56), "P3": (0.35, -15.0, -0.60)}
REACTIONS = ("none", "watch")
LEDGER = Path(__file__).resolve().parents[1] / "results" / "touch" / "results.json"


def touch():
    from robot_controllers.bench import touch as module

    return module


def site_pose(q):
    """The tool site's world position and rotation at drive angles q, from the public closed-chain qpos (an oracle
    independent of the builder's IK)."""
    import mujoco

    model = load_model(nominal=True)
    data = mujoco.MjData(model)
    data.qpos[:] = closed_qpos(q)
    mujoco.mj_kinematics(model, data)
    site = model.site("tool").id
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def rz(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0)))


# ── the enumeration ───────────────────────────────────────────────────────────────────────────────────────────


def expected_keys() -> list[str]:
    keys = []
    for scene in SCENES:
        for pose in POSES:
            speeds = (340.0,) if scene == "post" else SPEEDS
            stiffnesses = (None,) if scene == "free" else (100.0,) if scene == "post" else STIFFNESSES
            reactions = ("none",) if scene == "free" else REACTIONS
            for speed in speeds:
                for stiffness in stiffnesses:
                    for reaction in reactions:
                        for controller in CONTROLLERS:
                            k = "-" if stiffness is None else f"{stiffness:g}N/mm"
                            keys.append(f"{controller}|{scene}|{speed:g}mm/s|{k}|{pose}|{reaction}")
    return keys


@round_1_only("test_acceptance_compliant_r2_controllers.py::test_the_round_2_constants")
def test_the_constants_are_the_contracts():
    t = touch()
    assert t.TOUCH_CONTROLLERS == CONTROLLERS
    assert t.TOUCH_SCENES == SCENES
    assert tuple(map(float, t.TOUCH_SPEEDS_MM_S)) == SPEEDS
    assert tuple(map(float, t.BELT_STIFFNESS_N_MM)) == STIFFNESSES
    assert t.TOUCH_POSES == tuple(POSES)
    assert t.REACTIONS == REACTIONS


@round_1_only("test_acceptance_compliant_r2_controllers.py::test_the_enumeration_is_726_episodes_in_this_order")
def test_the_enumeration_is_720_episodes_with_these_keys_in_this_order():
    episodes = touch().episodes()
    keys = [episode.key for episode in episodes]
    assert len(episodes) == 720
    assert len(set(keys)) == 720
    assert keys == expected_keys()
    counts = {scene: sum(e.scene == scene for e in episodes) for scene in SCENES}
    assert counts == {"free": 54, "belt": 324, "item_early": 324, "post": 18}
    first = episodes[0]
    assert (first.controller, first.scene, first.speed_mm_s, first.stiffness_n_mm, first.pose, first.reaction) == (
        "jtc_deployed", "free", 10.0, None, "P1", "none")


# ── poses, the z joints ───────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(POSES))
def test_each_pose_is_the_defined_grasp_point_and_orientation(name):
    r, dphi, z = POSES[name]
    station_position, station_rotation = site_pose(STATION_HOME_Q)
    phi = math.atan2(station_position[1], station_position[0]) + math.radians(dphi)
    grasp = np.array([r * math.cos(phi), r * math.sin(phi), z])
    rotation = rz(dphi) @ station_rotation
    pose = touch().touch_pose(name)
    np.testing.assert_allclose(pose.grasp_position_m, grasp, atol=1e-9)
    np.testing.assert_allclose(pose.rotation, rotation, atol=1e-9)
    position, actual = site_pose(pose.grasp_q)
    np.testing.assert_allclose(position, grasp, atol=1e-6)
    assert rotation_error(actual, rotation) < 1e-6
    position, actual = site_pose(pose.hover_q)
    np.testing.assert_allclose(position, grasp + [0.0, 0.0, 0.050], atol=1e-6)
    assert rotation_error(actual, rotation) < 1e-6
    assert pose.surface_z_m < grasp[2]  # the tip is below the tool site
    assert pose.surface_z_m > grasp[2] - 0.30


@pytest.mark.parametrize("name", list(POSES))
def test_the_z_joints_are_those_with_a_quarter_of_the_largest_z_lever(name):
    pose = touch().touch_pose(name)
    q = np.asarray(pose.grasp_q, dtype=float)
    lever = []
    for j in range(6):
        step = np.zeros(6)
        step[j] = 1e-6
        lever.append(abs((tool_position(q + step)[2] - tool_position(q - step)[2]) / 2e-6))
    lever = np.array(lever)
    expected = tuple(joint for joint, value in zip(FIVEBAR_JOINTS, lever, strict=True) if value >= 0.25 * lever.max())
    assert touch().z_joints(name) == expected
    # ruler round 2 (2026-12-02): round 1 also asserted "j1" not in the set ("the pan moves the tool in the plane
    # only"). That was wrong for this arm: j1 (revolute_3) turns about a horizontal axis, so ∂z/∂j1 is the tool's
    # lateral offset from it (measured at grasp_q: P1 -0.016, P2 +0.109, P3 -0.090 m/rad against j2's 0.26 / 0.22 /
    # 0.16), and the contract's rule (a quarter of the largest lever) rightly takes j1 at P2 and P3. What must hold on
    # every pose is that the five-bar's two drives, which carry the vertical stroke, are in the set.
    assert {"j2", "c1"} <= set(expected), expected


# ── trajectories ──────────────────────────────────────────────────────────────────────────────────────────────


def episode(controller="soft_z", scene="belt", speed=100.0, stiffness=20.0, pose="P2", reaction="none"):
    t = touch()
    if study_round() >= 2:
        # ruler round 2 (2026-12-02): round 1's episodes are no longer enumerated; the round-1 episode is built as it
        # was (no lookahead, round 1's soft_z = round 2's soft_z_03, the synthetic poses) so its mechanisms stay tested
        controller = {"soft_z": "soft_z_03"}.get(controller, controller)
        return t.TouchEpisode(controller, scene, speed, None if scene == "free" else stiffness, pose,
                              "none" if scene == "free" else reaction, lookahead="none")
    matches = [e for e in t.episodes() if (e.controller, e.scene, e.speed_mm_s, e.stiffness_n_mm, e.pose, e.reaction)
               == (controller, scene, speed, None if scene == "free" else stiffness, pose,
                   "none" if scene == "free" else reaction)]
    assert len(matches) == 1
    return matches[0]


def nominal_of(message):
    return message.nominal() if hasattr(message, "nominal") else message


def descent_times(speed_mm_s: float) -> dict[str, float]:
    v = speed_mm_s / 1000.0
    band = 0.2 + 2 * 0.025 / v
    surface = band + 0.025 / v
    end = surface + 2 * 0.010 / v
    return {"hover_end": 0.2, "band": band, "surface": surface, "end": end, "total": end + 0.5}


@pytest.mark.parametrize("speed", [20.0, 100.0, 340.0])
def test_the_descent_is_vertical_with_the_defined_profile(speed):
    t = touch()
    message = t.touch_trajectory(episode(controller="jtc_deployed", speed=speed))
    assert type(message) is JointTrajectory  # (a) plays the plain nominal
    pose = t.touch_pose("P2")
    times = descent_times(speed)
    assert message.t[0] == 0.0 and message.t[-1] == pytest.approx(times["total"], abs=1e-9)
    assert np.allclose(np.diff(message.t)[:-1], 0.004, atol=1e-9)
    grasp = np.asarray(pose.grasp_position_m)
    expected_z = {"hover_end": 0.050, "band": 0.025, "surface": 0.0, "end": -0.010}
    for label, z_above in expected_z.items():
        q = message.joint_state_at(times[label]).position
        position, rotation = site_pose(q)
        np.testing.assert_allclose(position[:2], grasp[:2], atol=2e-5, err_msg=label)
        assert position[2] - grasp[2] == pytest.approx(z_above, abs=2e-5), label
        assert rotation_error(rotation, pose.rotation) < 1e-4, label
    # cruise at the touch speed through the band
    a, b = times["band"] + 0.25 * (times["surface"] - times["band"]), times["band"] + 0.75 * (
        times["surface"] - times["band"])
    za, zb = (site_pose(message.joint_state_at(x).position)[0][2] for x in (a, b))
    assert (za - zb) / (b - a) == pytest.approx(speed / 1000.0, rel=0.01)
    np.testing.assert_allclose(message.effort[0], FivebarFeedforward("rigid_body")(
        message.positions[0], message.velocities[0], message.accelerations[0]), atol=1e-9)


@round_1_only("test_acceptance_compliant_r2_controllers.py::test_the_five_controllers_share_one_nominal")
def test_the_three_controllers_and_the_three_descent_scenes_share_one_nominal():
    t = touch()
    reference = nominal_of(t.touch_trajectory(episode(controller="jtc_deployed", scene="belt")))
    for controller in CONTROLLERS:
        for scene in ("free", "belt", "item_early"):
            assert nominal_of(t.touch_trajectory(episode(controller=controller, scene=scene))) == reference


def test_the_post_transfer_is_horizontal_toward_the_base_at_session_speed():
    t = touch()
    message = nominal_of(t.touch_trajectory(episode(controller="jtc_deployed", scene="post", speed=340.0,
                                                    stiffness=100.0)))
    pose = t.touch_pose("P2")
    hover = np.asarray(pose.grasp_position_m) + [0.0, 0.0, 0.050]
    u = -hover[:2] / np.linalg.norm(hover[:2])
    v = 0.34
    total = 0.2 + 2 * 0.03 / v + 0.04 / v + 2 * 0.03 / v + 0.5
    assert message.t[-1] == pytest.approx(total, abs=1e-9)
    start, _ = site_pose(message.positions[0])
    end, _ = site_pose(message.positions[-1])
    np.testing.assert_allclose(start, hover, atol=2e-5)
    np.testing.assert_allclose(end, hover + np.append(0.1 * u, 0.0), atol=2e-5)
    mid = 0.2 + 2 * 0.03 / v + 0.5 * 0.04 / v
    a, b = (site_pose(message.joint_state_at(x).position)[0] for x in (mid - 0.02, mid + 0.02))
    assert np.linalg.norm(b - a) / 0.04 == pytest.approx(v, rel=0.01)
    assert abs(b[2] - a[2]) < 2e-5


def factor(time: float, band: float) -> float:
    if time <= band - 0.06:
        return 1.0
    if time >= band:
        return 0.3
    return 1.0 - 0.7 * (time - (band - 0.06)) / 0.06


@round_1_only("test_acceptance_compliant_r2_controllers.py::test_each_controllers_columns_exactly")
@pytest.mark.parametrize("controller", ["soft_z", "soft_z_capped"])
def test_the_softened_columns_follow_the_ramp_on_the_z_joints_only(controller):
    t = touch()
    message = t.touch_trajectory(episode(controller=controller))
    assert isinstance(message, compliant_type())
    board = fivebar_board_config()
    z = set(t.z_joints("P2"))
    band = descent_times(100.0)["band"]
    grid = message.nominal().t
    wanted = (0.1, band - 0.06, band - 0.03, band, band + 0.1, descent_times(100.0)["end"])
    # WHY at sample times: f has kinks at band - 0.06 and band that need not fall on the 4 ms grid, and between
    # samples the column is linear by definition
    for time in (float(grid[int(np.argmin(np.abs(grid - w)))]) for w in wanted):
        stiffness, damping, cap = message.gains_at(time)
        f = factor(time, band)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in z:
                assert stiffness[j] == pytest.approx(board.kp_nm_rad[j] * f, rel=1e-6), (joint, time)
                assert damping[j] == pytest.approx(board.kd_nm_s_rad[j] * math.sqrt(f), rel=1e-6), (joint, time)
            else:
                assert np.isnan(stiffness[j]) and np.isnan(damping[j]), (joint, time)
        if controller == "soft_z":
            assert cap is None
    nominal = message.nominal()
    if controller == "soft_z_capped":
        gravity = FivebarFeedforward("gravity")
        for index in (0, int(round((band + 0.1) / 0.004)), len(nominal) - 1):
            time = float(nominal.t[index])
            _, _, cap = message.gains_at(time)
            g = np.abs(gravity(nominal.positions[index], np.zeros(6), np.zeros(6)))
            lam = (1.0 - factor(time, band)) / 0.7
            for j, joint in enumerate(FIVEBAR_JOINTS):
                if joint in z:
                    banded = min(board.torque_cap_nm[j], g[j] + 0.25 * board.torque_cap_nm[j])
                    expected = board.torque_cap_nm[j] + lam * (banded - board.torque_cap_nm[j])
                    assert cap[j] == pytest.approx(expected, rel=1e-6), (joint, time)
                else:
                    assert np.isnan(cap[j])


@round_1_only("test_acceptance_compliant_r2_controllers.py::test_each_controllers_columns_exactly (post)")
def test_in_the_post_scene_the_columns_carry_the_deployed_values():
    t = touch()
    message = t.touch_trajectory(episode(controller="soft_z_capped", scene="post", speed=340.0, stiffness=100.0))
    board = fivebar_board_config()
    z = set(t.z_joints("P2"))
    for time in (0.0, 0.4, float(message.nominal().t[-1])):
        stiffness, _, cap = message.gains_at(time)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in z:
                assert stiffness[j] == pytest.approx(board.kp_nm_rad[j])
                assert cap[j] == pytest.approx(board.torque_cap_nm[j])


# ── scenes and timing ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("stiffness", STIFFNESSES)
def test_the_scenes_place_the_belt_item_and_post_with_the_contracts_contact_law(stiffness):
    t = touch()
    pose = t.touch_pose("P2")
    k = stiffness * 1000.0
    belt = t.touch_scene(episode(scene="belt", stiffness=stiffness))
    assert belt.belt and belt.belt_speed_m_s == 0.0
    assert belt.contact_stiffness_n_m == pytest.approx(k)
    assert belt.contact_damping_n_s_m == pytest.approx(2 * 0.3 * math.sqrt(k * 1.6))
    contact = belt.extras["contact"]
    assert contact.belt_top_z_m == pytest.approx(pose.surface_z_m) and contact.item is None and contact.post is None
    item = t.touch_scene(episode(scene="item_early", stiffness=stiffness)).extras["contact"]
    assert item.item.height_m == pytest.approx(0.020)
    np.testing.assert_allclose(item.item.center_xy_m, np.asarray(pose.grasp_position_m)[:2], atol=1e-9)
    np.testing.assert_allclose(item.item.size_xy_m, (0.06, 0.06))
    free = t.touch_scene(episode(scene="free"))
    assert not free.belt and "contact" not in free.extras


def test_the_post_stands_on_the_transfer_line_ahead_of_the_tool():
    t = touch()
    scene = t.touch_scene(episode(controller="jtc_deployed", scene="post", speed=340.0, stiffness=100.0))
    assert scene.contact_stiffness_n_m == pytest.approx(1e5)
    post = scene.extras["contact"].post
    pose = t.touch_pose("P2")
    hover = np.asarray(pose.grasp_position_m)[:2]
    u = -hover / np.linalg.norm(hover)
    offset = np.asarray(post.center_xy_m) - hover
    along = float(offset @ u)
    assert abs(float(offset @ np.array([-u[1], u[0]]))) < 1e-9  # on the line
    assert 0.050 + post.radius_m < along < 0.100 + post.radius_m + 0.10
    assert post.radius_m == pytest.approx(0.015)
    assert post.top_z_m == pytest.approx(scene.extras["contact"].belt_top_z_m + 0.300)


def test_every_episode_runs_at_50_hz_on_the_twins_bus_without_compute_in_the_send_time():
    t = touch()
    for e in (episode(), episode(scene="post", speed=340.0, stiffness=100.0), episode(scene="free")):
        rung = t.touch_rung(e)
        assert rung.plant == "bam_fivebar"
        assert rung.timing.rate_hz == 50.0
        assert rung.timing.command_delay_s == pytest.approx(0.0055)
        assert rung.timing.reply_delay_s == pytest.approx(0.0015)
        assert rung.timing.include_compute is False and rung.timing.jitter_s == 0.0
        assert rung.duration_s == pytest.approx(float(nominal_of(t.touch_trajectory(e)).t[-1]) + 0.5)


# ── the watch on a real strike ────────────────────────────────────────────────────────────────────────────────


def test_the_watch_trips_on_the_residual_the_host_saw_and_freezes_the_reference():
    t = touch()
    e = episode(controller="jtc_deployed", scene="post", speed=340.0, stiffness=100.0, pose="P1", reaction="watch")
    log = t.run_touch_episode(e)
    trips = log.event_times("watch_trip")
    stops = log.event_times("watch_stop")
    assert len(trips) == 1 and len(stops) == 1, "a post at 340 mm/s must trip the watch"
    # recompute the trip from the log: residual |tau - tau_ff| of the sample each host tick read
    thresholds = {"j2": 2.5, "c1": 2.5, "w1": 0.3, "w2": 0.3, "w3": 0.3}
    rows = np.searchsorted(log.t, log.state_stamp - 1e-12)
    since = None
    expected_trip = None
    for wake, row in zip(log.tick_t, rows, strict=True):
        if wake < 0.2 - 1e-9:
            continue
        residual = np.abs(log.tau[row] - log.tau_ff[row])
        over = any(residual[FIVEBAR_JOINTS.index(j)] > limit for j, limit in thresholds.items())
        since = (since if since is not None else wake) if over else None
        if over and wake - since >= 0.060 - 1e-9:
            expected_trip = float(wake)
            break
    assert trips[0] == pytest.approx(expected_trip, abs=1e-9)
    assert trips[0] + 0.165 <= stops[0] + 1e-9 < trips[0] + 0.165 + 0.02 + 1e-9
    after = log.sent_t > stops[0] + 1e-9
    assert after.sum() >= 10
    np.testing.assert_array_equal(log.cmd_velocity[after], 0.0)
    np.testing.assert_array_equal(log.cmd_position[after], np.broadcast_to(log.cmd_position[after][0],
                                                                           log.cmd_position[after].shape))
    assert log.gear_torque is not None and log.contact_force.any()


# ── the ledger ────────────────────────────────────────────────────────────────────────────────────────────────


@round_1_only("test_acceptance_compliant_r2_ledger.py")
def test_the_ledger_holds_every_episode_with_its_metrics_gates_and_the_headline():
    assert LEDGER.exists(), f"run the touch ladder and commit {LEDGER}"
    ledger = json.loads(LEDGER.read_text())
    assert ledger["schema"] == "robot-controllers/touch-1"
    for field in ("commit", "dirty", "robot_msgs", "plant", "mujoco", "date"):
        assert field in ledger["generated"], field
    assert [row["key"] for row in ledger["rows"]] == expected_keys()
    names = {"first_hit_peak_n", "press_peak_n", "touch_speed_mm_s", "overtravel_mm", "gear_load_ratio_max",
             "gear_momentary_ratio_max", "cap_hold_max_s", "force_release_s", "tool_p95_mm", "tracking_p95_deg",
             *(f"gear_peak_nm.{j}" for j in FIVEBAR_JOINTS), *(f"gear_load_ratio.{j}" for j in FIVEBAR_JOINTS)}
    for row in ledger["rows"]:
        assert names <= set(row["metrics"]), row["key"]
        assert {"gates", "passed", "events", "trace"} <= set(row), row["key"]
        assert {"t", "tool_force_n", "tool_z_err_mm", *(f"gear_ratio.{j}" for j in FIVEBAR_JOINTS)} <= set(
            row["trace"]), row["key"]
        # ruler round 2 (2026-12-02): round 1 asserted that every contact row under reaction "none" touches. 42 soft
        # rows (soft_z and soft_z_capped on the belt, 10-100 mm/s) really never reach the belt: at 30 % stiffness the
        # drives' friction stalls the tool 9-11 mm above its planned end (free rows: soft_z 7-11 mm vs the JTC's
        # 0.6-4 mm), and the belt is 10 mm under that end. That is a finding, not a wrong ledger. The intended
        # property: a row that never touches says so (`touch_t` None), carries "not measured" for every touch metric,
        # and cannot pass a gate that reads one.
        touched = row["metrics"]["first_hit_peak_n"] is not None
        assert "touch_t" in row, row["key"]
        assert (row["touch_t"] is not None) == touched, row["key"]
        if not touched:
            for name in ("first_hit_peak_n", "press_peak_n", "touch_speed_mm_s", "overtravel_mm", "force_release_s"):
                assert row["metrics"][name] is None, (row["key"], name)
            touch_gates = [g for g in row["gates"] if g["metric"] in ("first_hit_peak_n", "press_peak_n",
                                                                      "force_release_s")]
            assert all(not g["passed"] and g["measured"] is None for g in touch_gates), row["key"]
            if touch_gates:
                assert row["passed"] is False, row["key"]
        # the deployed JTC reaches every obstacle when nothing stops it, and every controller meets the post (no band
        # there): a misplaced belt, item or post fails here
        if row["reaction"] == "none" and (row["scene"] == "post" or (
                row["scene"] in ("belt", "item_early") and row["controller"] == "jtc_deployed")):
            assert touched, f"{row['key']}: never touched"
        if row["scene"] == "free":
            assert not touched, row["key"]
    safe = ledger["summary"]["safe_touch_speed"]
    assert set(safe) == {f"{c}|{k:g}|{r}" for c in CONTROLLERS for k in STIFFNESSES for r in REACTIONS}
    assert all(v is None or v in SPEEDS for v in safe.values())
    definition = ledger["definition"]
    assert set(definition["z_joints"]) == set(POSES)
    assert definition["gates"] and definition["ratings"]
    for key in ("report_html", "hero_video"):
        assert Path(ledger["outputs"][key]).is_file(), key
