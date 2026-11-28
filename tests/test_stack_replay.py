"""A W3 commanded trajectory replayed device-free through the redesigned stack (W3-HWI-28).

The fixture is the first 3 s of the warm-up ramp's time-factor-1.0 rung (arm_motion_bench
outputs/bam_fb/real/warmup_ramp_1126/bundle, samples_sha256 11c92216...): the bam_fb_v2 grid tour the Trajectory
Tracking Agent submitted to the rack on 2026-11-26/27 (job 1127-093747-dc87, cancelled before it ran).
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
# WHY skip, not fail: CI installs the released robot-msgs (--no-sources), which predates the 2026-11-27/28 stack
# (ControllerManager, HardwareInterface, JointTable); the local editable robot_msgs main has it.
_control = pytest.importorskip("robot_msgs.control")
if not all(hasattr(_control, n) for n in ("ControllerManager", "HardwareInterface", "JointTable")):
    pytest.skip("the installed robot-msgs predates ControllerManager/HardwareInterface", allow_module_level=True)

from robot_controllers.bench.stack_replay import TABLE, replay, trajectory_from_samples  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "w3_warmup_tf1.0_head.npz"


@pytest.fixture(scope="module")
def receipt():
    d = np.load(FIXTURE)
    return replay(trajectory_from_samples(d["t"], d["q_reference"], d["qd_reference"]), settle_s=0.5)


def test_the_follow_ends_done_with_the_jtc_writing_every_joint(receipt):
    assert receipt.result == "done", receipt.reason
    assert set(receipt.owners) == {"jtc"}  # the JCC lent all six joints; the manager wrote them from the JTC


def test_controllers_never_see_a_can_id_only_the_table_does(receipt):
    assert receipt.servo_keys == ("twin#11", "twin#12", "twin#13", "twin#14", "twin#15", "twin#16")
    assert TABLE.names == ("j1", "j2", "c1", "w1", "w2", "w3")


def test_the_twin_tracks_the_commanded_trajectory_within_one_degree(receipt):
    assert max(receipt.max_deg) < 1.0, receipt.max_deg
