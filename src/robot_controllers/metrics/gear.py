"""The gear's share of a drive's torque, and what the gear is rated for (CONTRACT amendment 9, §9.3-9.5).

    from robot_controllers.metrics.gear import GearRating, gear_torque
    tau_gear = gear_torque(tau_motor, armature, qd_before, qd_after, dt)   # per drive, N·m

Zach, 2026-12-02: "we want to protect our gear boxes.. so like what is the maximum force mabye the joints are
feeling?"

- **The split.** The motor's torque drives the rotor and, through the gear, the link: τ_motor = I_r·q̈ + τ_gear, so the
  gear carries τ_gear = τ_motor − I_r·q̈ with I_r the rotor's reflected inertia (MuJoCo's armature) and q̈ the drive's
  acceleration over the step. In a shock the link stops and the gear must also stop the rotor, so it carries
  I_r / (I_r + I_link) of the stop's torque on top of the motor's. Friction is counted on the link side of the gear
  (conservative for a shock). Ported from the archived bam_impedance_controller lane (bam_ws
  `refs/archive/claude/bam-impedance-controller`, `sim/gearbox.py` `gear_torque`; its `tests/test_gearbox.py` is the
  1-DoF check in `tests/test_acceptance_compliant_gear.py`).
- **The rating** (`GearRating`): the torque the load ratio divides by (`rated_nm`) and the momentary limit a strike may
  not pass (`momentary_nm`), with the part and the source line they come from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GearRating:
    """One drive's gearbox rating (N·m at the output). `rated_nm` is the torque a load ratio of 1.0 means;
    `momentary_nm` the momentary (emergency) limit; `part` the robotparts id; `source` the file and line."""

    rated_nm: float
    momentary_nm: float
    part: str
    source: str


def gear_torque(
    motor_nm: Any, armature_kg_m2: Any, qd_before: Any, qd_after: Any, dt: float
) -> np.ndarray:
    """τ_gear = τ_motor − armature · (qd_after − qd_before) / dt, elementwise (N·m). Pure: new arrays only."""
    motor = np.asarray(motor_nm, dtype=float)
    armature = np.asarray(armature_kg_m2, dtype=float)
    acceleration = (np.asarray(qd_after, dtype=float) - np.asarray(qd_before, dtype=float)) / float(dt)
    return motor - armature * acceleration
