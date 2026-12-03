"""Summarize results/touch_tilt/rows.jsonl: per pose, the highest touch speed passing the frozen belt and early-item
gates (G2, G2b, G3; G1b reported as the free reach error), and the wrist gear load per speed."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "results/touch_tilt/rows.jsonl"
SPEEDS = (50.0, 100.0, 150.0, 200.0)

CHECKS = {
    "belt": (("first_hit_peak_n", 30.0), ("gear_load_ratio_max", 0.6), ("belt_gap_mm", 0.0)),
    "item_early": (("press_peak_n", 30.0), ("gear_load_ratio_max", 1.0), ("cap_hold_max_s", 0.1)),
}


def load() -> list[dict]:
    rows = {}
    for line in ROWS.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["key"]] = row
    return list(rows.values())


def failures(row: dict) -> list[str]:
    if row.get("failed"):
        return [f"run failed: {row['failed'][:80]}"]
    out = []
    for metric, limit in CHECKS.get(row["scene"], ()):
        value = row["metrics"].get(metric)
        if value is None:
            if metric == "first_hit_peak_n":
                out.append("never touched")
            continue
        if value > limit:
            drive = ""
            if metric == "gear_load_ratio_max":
                loads = {k.split(".")[1]: v for k, v in row["metrics"].items()
                         if k.startswith("gear_load_ratio.") and v is not None}
                drive = " " + max(loads, key=loads.get)
            out.append(f"{metric}{drive}={value:.3g}>{limit:g}")
    return out


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(dict)
    for row in rows:
        by[row["pose"]][(row["scene"], float(row["speed_mm_s"]))] = row
    out = {}
    for pose, cells in by.items():
        safe, first_fail = None, None
        for speed in SPEEDS:
            fails = []
            for scene in CHECKS:
                row = cells.get((scene, speed))
                if row is None:
                    fails.append(f"{scene} missing")
                    continue
                fails += [f"{scene}: {f}" for f in failures(row)]
            if fails:
                first_fail = {"speed_mm_s": speed, "why": fails}
                break
            safe = speed
        per_speed = {}
        for speed in SPEEDS:
            entry = {}
            for scene in ("free", "belt", "item_early"):
                row = cells.get((scene, speed))
                if not row or row.get("failed"):
                    continue
                m = row["metrics"]
                entry[scene] = {k: m.get(k) for k in (
                    "first_hit_peak_n", "press_peak_n", "press_settled_n", "gear_load_ratio_max", "belt_gap_mm",
                    "reach_error_mm", "cap_hold_max_s")}
                entry[scene]["wrist_load"] = {d: m.get(f"gear_load_ratio.{d}") for d in ("w1", "w2", "w3")}
                entry[scene]["arm_load"] = {d: m.get(f"gear_load_ratio.{d}") for d in ("j1", "j2", "c1")}
            per_speed[f"{speed:g}"] = entry
        out[pose] = {"safe_speed_mm_s": safe, "first_fail": first_fail, "per_speed": per_speed}
    return out


def main() -> int:
    summary = summarize(load())
    (ROOT / "results/touch_tilt/summary.json").write_text(json.dumps(summary, indent=1))
    for pose in sorted(summary, key=lambda p: (p.split("~")[0], p)):
        s = summary[pose]
        g = lambda sp, sc: (s["per_speed"].get(sp, {}).get(sc) or {}).get("gear_load_ratio_max")  # noqa: E731
        print(f"{pose:10s} safe={s['safe_speed_mm_s']!s:>6}  belt gear@100={g('100', 'belt')}  item gear@100="
              f"{g('100', 'item_early')}  fail={(s['first_fail'] or {}).get('why', '')[:2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
