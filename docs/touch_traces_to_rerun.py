"""results/force_limited_z/traces_compare.npz -> ONE Rerun recording (.rrd) to compare the touch controllers.

    cd ~/robot_controllers && uv run --frozen --with rerun-sdk python docs/touch_traces_to_rerun.py \
        [--npz results/force_limited_z/traces_compare.npz] [--out results/force_limited_z/traces_compare.rrd]

Reads only the npz (its README: results/force_limited_z/traces_compare.README.md). Entity paths
`/<scene>-<speed>-<pose>-<reaction>/<controller display name>/...`, one timeline "time from touch (ms)" (0 = the planned
contact), and a blueprint with one tab per case, one column per controller and five rows: contact force; commanded
torque per drive; felt (gear) torque per drive; gear load per drive with the rated line at 1.0; tip height. Every row
has the same y range across its columns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

TIMELINE = "time from touch (ms)"
ROWS = (  # (sub-path, view title, unit)
    ("contact_force", "contact force", "N"),
    ("commanded_torque", "commanded torque (board, after its cap)", "N·m"),
    ("felt_torque", "felt (gear) torque", "N·m"),
    ("gear_load", "gear load (felt / rated)", "×rated"),
    ("tip_height", "tip height above the planned surface", "mm"),
)


def case_name(scene: str, speed: float, pose: str, reaction: str) -> str:
    return f"{scene}-{speed:g}mms-{pose}-{reaction}"


def _range(values: list[np.ndarray], floor: float | None = None) -> tuple[float, float]:
    finite = np.concatenate([v[np.isfinite(v)].ravel() for v in values]) if values else np.zeros(1)
    low, high = float(finite.min()), float(finite.max())
    if floor is not None:
        high = max(high, floor)
    pad = 0.05 * max(high - low, 1e-6)
    return low - pad, high + pad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, default=Path("results/force_limited_z/traces_compare.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/force_limited_z/traces_compare.rrd"))
    args = parser.parse_args()
    data = np.load(args.npz)
    drives = [str(d) for d in data["drives"]]
    names = [str(n) for n in data["display_name"]]
    cases = [case_name(str(s), float(v), str(p), str(r)) for s, v, p, r in
             zip(data["scene"], data["speed_mm_s"], data["pose"], data["reaction"], strict=True)]
    rr.init("touch_traces_compare", spawn=False)
    rr.save(str(args.out))
    tabs = []
    for case in dict.fromkeys(cases):
        rows = [i for i, c in enumerate(cases) if c == case]
        series: dict[str, list[np.ndarray]] = {key: [] for key, _, _ in ROWS}
        for i in rows:
            base = f"/{case}/{rr.escape_entity_path_part(names[i])}"
            time = rr.TimeColumn(TIMELINE, sequence=np.round(data["time_ms"][i]).astype(np.int64))

            def send(path: str, values: np.ndarray, time: rr.TimeColumn = time) -> None:
                rr.send_columns(path, indexes=[time], columns=rr.Scalars.columns(scalars=values.astype(np.float64)))

            send(f"{base}/contact_force/magnitude", data["force_n"][i])
            send(f"{base}/contact_force/vertical", data["force_z_n"][i])
            send(f"{base}/tip_height/measured", data["tip_height_mm"][i])
            send(f"{base}/tip_height/commanded", data["cmd_tip_height_mm"][i])
            send(f"{base}/gear_load/rated", np.ones_like(data["gear_load"][i][:, 0]))
            for j, drive in enumerate(drives):
                send(f"{base}/commanded_torque/{drive}", data["cmd_torque_nm"][i][:, j])
                send(f"{base}/feedforward_torque/{drive}", data["ff_torque_nm"][i][:, j])
                send(f"{base}/felt_torque/{drive}", data["felt_torque_nm"][i][:, j])
                send(f"{base}/gear_load/{drive}", data["gear_load"][i][:, j])
                send(f"{base}/at_cap/{drive}", data["at_cap"][i][:, j].astype(np.float64))
                send(f"{base}/position_error_deg/{drive}", data["pos_err_deg"][i][:, j])
            series["contact_force"] += [data["force_n"][i], data["force_z_n"][i]]
            series["commanded_torque"].append(data["cmd_torque_nm"][i])
            series["felt_torque"].append(data["felt_torque_nm"][i])
            series["gear_load"].append(data["gear_load"][i])
            series["tip_height"] += [data["tip_height_mm"][i], data["cmd_tip_height_mm"][i]]
        ranges = {key: _range(series[key], floor=1.05 if key == "gear_load" else None) for key, _, _ in ROWS}
        columns = []
        for i in rows:
            base = f"/{case}/{rr.escape_entity_path_part(names[i])}"
            views = [rrb.TimeSeriesView(origin=f"{base}/{key}", name=f"{title} ({unit})",
                                        axis_y=rrb.ScalarAxis(range=ranges[key], zoom_lock=True))
                     for key, title, unit in ROWS]
            columns.append(rrb.Vertical(*views, name=names[i]))
        tabs.append(rrb.Horizontal(*columns, name=case))
    rr.send_blueprint(rrb.Blueprint(rrb.Tabs(*tabs), collapse_panels=True))
    rr.disconnect()
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB, {len(cases)} traces in {len(tabs)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
