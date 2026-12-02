"""The robot_msgs this package needs is the one it says it needs (Codex audit, 2026-12-02).

WHY: `controllers/compliant_trajectory.py` imports `CompliantJointTrajectory`, which robot_msgs first has in 0.20.0.
The range used to read `robot-msgs>=0.3.0`, which admits 0.19.0 (PlaneFit, no compliant type): an ImportError at
import time on a version the package claimed to support.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

MINIMUM = (0, 20, 0)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def test_the_declared_minimum_is_the_first_robot_msgs_with_the_compliant_type():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    requirement = next(d for d in project["project"]["dependencies"] if d.replace("_", "-").startswith("robot-msgs"))
    lower = re.search(r">=\s*([0-9.]+)", requirement)
    assert lower is not None, f"robot-msgs has no lower bound: {requirement!r}"
    assert _version(lower.group(1)) >= MINIMUM, f"{requirement!r} admits a robot_msgs without CompliantJointTrajectory"


def test_the_installed_robot_msgs_meets_the_minimum_and_has_the_type():
    import robot_msgs
    from robot_msgs.trajectory import CompliantJointTrajectory

    assert _version(robot_msgs.__version__) >= MINIMUM
    assert CompliantJointTrajectory.type_name == "trajectory/CompliantJointTrajectory"
