"""touch_tilt: a tilted pose keeps the fingertip where the base pose has it, and importing never changes the frozen
study's scene."""

import numpy as np

from robot_controllers.bench import touch, touch_tilt


def test_import_leaves_frozen_scene_alone():
    assert touch.touch_scene is touch_tilt._frozen_touch_scene


def test_tilt_keeps_the_tip_and_turns_the_hand():
    for name in ("R3~t+30", "R2~t+20f"):
        touch_tilt.register(name)
        base = touch.touch_pose(name.split("~")[0])
        tilted = touch.touch_pose(name)
        assert np.allclose(touch_tilt.tip_centre(tilted.grasp_q), touch_tilt.tip_centre(base.grasp_q), atol=1e-7)
        assert np.isclose(tilted.surface_z_m, base.surface_z_m, atol=1e-7)  # same belt
        cos = (np.trace(np.asarray(base.rotation).T @ tilted.rotation) - 1) / 2
        assert np.degrees(np.arccos(np.clip(cos, -1, 1))) > 19.0


def test_flip_moves_w3_off_its_range_end():
    touch_tilt.register("R2~t+30f")
    assert abs(np.degrees(touch.touch_pose("R2~t+30f").grasp_q[5])) < 30.0


def test_parse_round_trip():
    assert touch_tilt.parse("R2~t+20f") == ("R2", "t", 20.0)
    assert touch_tilt.tilted_name("R2", "t", 20.0, flip=True) == "R2~t+20f"
    assert touch_tilt.parse("R1") == ("R1", None, 0.0)
