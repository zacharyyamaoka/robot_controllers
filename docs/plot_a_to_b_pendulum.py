"""Plot the pendulum A-to-B rung: one PNG per speed, calibrated vs nominal, angle and tracking error in degrees.

    cd ~/robot_controllers && env -u VIRTUAL_ENV uv run --frozen --extra test python docs/plot_a_to_b_pendulum.py --out /tmp/a_to_b

Runs the calibrated and nominal tours at 25 / 50 / 100 % (bench/a_to_b.py, the twin, a few seconds) and writes
`a_to_b_<percent>.png` into `--out`. matplotlib is a test / site extra, never a runtime dependency.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np


def _traces() -> dict[tuple[str, float], dict[str, Any]]:
    from robot_controllers.bench import a_to_b as ab
    from robot_controllers.bench.calibration_record import calibrated_params, twin_calibration_record

    calibrated = calibrated_params(twin_calibration_record())
    limits = ab.move_limits(calibrated)
    models = {"calibrated": calibrated, "nominal": ab.nominal_params()}
    return {
        (variant, fraction): ab.run_a_to_b(
            fraction, feedforward_params=params, limits=limits, variant=variant, keep_trace=True
        )
        for variant, params in models.items()
        for fraction in ab.SPEED_FRACTIONS
    }


def write_plots(out_dir: Path | str, traces: dict[tuple[str, float], dict[str, Any]] | None = None) -> list[Path]:
    """One PNG per speed in `out_dir`; `traces` maps (variant, fraction) to a `run_a_to_b(..., keep_trace=True)` row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from robot_controllers.bench.a_to_b import SETTLE_LIMIT_DEG, TRACKING_P95_LIMIT_DEG
    from robot_controllers.bench.pendulum import BOTTOM_RAD

    traces = traces if traces is not None else _traces()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    colors = {"calibrated": "#1f77b4", "nominal": "#d62728"}
    paths = []
    for fraction in sorted({fraction for _, fraction in traces}):
        figure, (angle_axis, error_axis) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        for variant in ("calibrated", "nominal"):
            row = traces.get((variant, fraction))
            if row is None:
                continue
            trace, metrics = row["trace"], row["metrics"]
            t = np.asarray(trace["t"])
            q = np.degrees(np.asarray(trace["q"]) - BOTTOM_RAD)
            reference = np.degrees(np.asarray(trace["reference"]) - BOTTOM_RAD)
            error = q - reference
            label = (f"{variant}: tracking p95 {metrics['tracking_p95_deg']:.3f} deg, "
                     f"settle {metrics['settle_error_deg']:.3f} deg")
            if variant == "calibrated":
                angle_axis.plot(t, reference, color="0.6", linewidth=3, label="reference (A to B)")
            angle_axis.plot(t, q, color=colors[variant], linewidth=1, label=variant)
            error_axis.plot(t, error, color=colors[variant], linewidth=1, label=label)
        for bound in (TRACKING_P95_LIMIT_DEG, -TRACKING_P95_LIMIT_DEG):
            error_axis.axhline(bound, color="0.3", linestyle="--", linewidth=0.8)
        for bound in (SETTLE_LIMIT_DEG, -SETTLE_LIMIT_DEG):
            error_axis.axhline(bound, color="0.3", linestyle=":", linewidth=0.8)
        angle_axis.set_ylabel("angle from the bottom (deg)")
        angle_axis.set_title(f"CAN 11 twin, A-to-B tour at {fraction:.0%} of the joint limits, 4.0 N.m board cap")
        angle_axis.legend(loc="upper right", fontsize=8)
        error_axis.set_ylabel("joint - reference (deg)")
        error_axis.set_xlabel("time (s)")
        error_axis.set_ylim(-0.25, 0.25)
        error_axis.legend(loc="lower right", fontsize=8, title="dashed: tracking bound, dotted: settle bound",
                          title_fontsize=7)
        figure.tight_layout()
        path = out / f"a_to_b_{round(100 * fraction)}.png"
        figure.savefig(path, dpi=110)
        plt.close(figure)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the folder to write the PNGs into")
    for path in write_plots(parser.parse_args().out):
        print(path)


if __name__ == "__main__":
    main()
