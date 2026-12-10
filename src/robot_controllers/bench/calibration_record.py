"""The a-to-b rung's calibration, as a real sim2real `CalibrationRecord` (sim2real.unit_record, PEP 0002).

    from robot_controllers.bench.calibration_record import calibrated_params, twin_calibration_record
    record = twin_calibration_record()        # the twin's hidden truth, as the record a calibration would write
    params = calibrated_params(record)        # sim2real's apply(nominal, record), checked against the nominal's hash

sim2real is a TEST-ONLY dependency here (the core depends on numpy + robot_msgs; sim2real is not on PyPI). It is
imported from an installed `sim2real` when there is one, else from the commit `SIM2REAL_PIN` of a local sim2real
clone (`$SIM2REAL_REPO`, default /home/bam/sim2real), extracted once with `git archive` into a cache folder. WHY a
pinned commit and not the clone's working tree: another lane may have that checkout on any branch; the record
contract this rung was built against is the one at the pin. `unit_record` is standard library only.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

SIM2REAL_PIN = "130af5b5850c9cf4da33044b42f02b578d845903"  # sim2real origin/main: unit_record + PEP 0002
SIM2REAL_REPO = Path(os.environ.get("SIM2REAL_REPO", "/home/bam/sim2real"))
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "robot_controllers" / f"sim2real-{SIM2REAL_PIN[:12]}"
UNIT_ID = "moteus:can11-twin"  # the twin's unit: no real board answers for it
RECORD_DATE = "2026-12-10"


def load_unit_record() -> ModuleType:
    """`sim2real.unit_record`: installed, else the pinned commit of the local clone (module docstring)."""
    try:
        return importlib.import_module("sim2real.unit_record")
    except ImportError:
        pass
    root = CACHE / "src"
    if not (root / "sim2real" / "unit_record" / "__init__.py").exists():
        if not (SIM2REAL_REPO / ".git").exists():
            raise ImportError(
                f"sim2real.unit_record is not installed and there is no sim2real clone at {SIM2REAL_REPO} "
                f"(set SIM2REAL_REPO) to take commit {SIM2REAL_PIN[:12]} from"
            )
        CACHE.mkdir(parents=True, exist_ok=True)
        archive = CACHE / "sim2real.tar"
        subprocess.run(
            ["git", "-C", str(SIM2REAL_REPO), "archive", "--format=tar", "-o", str(archive), SIM2REAL_PIN,
             "src/sim2real/__init__.py", "src/sim2real/unit_record"],
            check=True, capture_output=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
        archive.unlink()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("sim2real.unit_record")


def twin_calibration_record(created_utc: str = f"{RECORD_DATE}T00:00:00Z") -> Any:
    """The record a perfect calibration of the twin writes: `a_to_b.twin_truth_values()` as identified values,
    made against the nominal description's `params_hash`."""
    from robot_controllers.bench.a_to_b import nominal_params, twin_truth_values

    unit_record = load_unit_record()
    units = {
        "gravity_moment": "kg.m", "armature": "kg.m^2", "coulomb_friction": "N.m",
        "viscous_friction": "N.m.s/rad", "kt_scale": "1", "gravity_zero_angle": "rad",
    }
    values = {
        key: unit_record.FittedValue(value, units[key.rsplit(".", 1)[1]], "identified", "twin:PENDULUM_TRUTH", RECORD_DATE)
        for key, value in twin_truth_values().items()
    }
    return unit_record.CalibrationRecord(
        unit=unit_record.UnitIdentity(UNIT_ID, "twin", ("jmc-60asm200-5-1024c", "stepperonline-ad60-g10-d14", "mjbots-moteus-r4-11")),
        description_hash=unit_record.params_hash(nominal_params()),
        created_utc=created_utc,
        values=values,
        source_run="robot_controllers bench.pendulum PENDULUM_TRUTH (the twin's hidden plant)",
        note="what a perfect calibration of the CAN 11 twin finds; the a-to-b rung's calibrated model",
    )


def calibrated_params(record: Any) -> dict[str, float]:
    """The nominal parameters with `record` on them, the way a calibrated unit reads them: the record is written to a
    fresh `<hardware folder>/calibration/`, read back by sim2real's one reader (`read_state`) and applied with
    `UnitState.params(nominal)`. A record the reader does not accept as fresh for this unit and this nominal (another
    unit, another description, a corrupt file) raises ValueError with the reader's reason: never a silent nominal."""
    import tempfile
    from datetime import timedelta

    from robot_controllers.bench.a_to_b import nominal_params

    unit_record = load_unit_record()
    nominal = nominal_params()
    with tempfile.TemporaryDirectory(prefix="a_to_b_hardware_") as hardware_folder:
        folder = unit_record.calibration_dir(hardware_folder)
        Path(folder).mkdir(parents=True, exist_ok=True)
        unit_record.write(folder, record)
        state = unit_record.read_state(
            folder, record.unit, unit_record.params_hash(nominal),
            now=record.stamp + timedelta(minutes=1), boot_id_now=None,
        )
    if not state.calibrated:
        raise ValueError(f"the calibration record was not accepted: {state.calibration.reason}")
    return state.params(nominal)
