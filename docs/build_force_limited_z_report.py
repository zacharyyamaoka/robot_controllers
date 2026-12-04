"""The force-limited Z report: one self-contained HTML page from the ledger and the traces file.

    cd ~/robot_controllers && uv run --frozen --extra test --extra site python docs/build_force_limited_z_report.py \
        [--ledger results/force_limited_z/results.json] [--traces results/force_limited_z/traces_compare.npz] \
        [--out reports/force-limited-z-2026-12-02.html]

Every number is read from the ledger (results/force_limited_z/results.json, definition docs/force_limited_z.md);
every time series from traces_compare.npz. The findings text (`FINDINGS`) was written after reading the ledger; its
numbers are filled in from the ledger by `numbers()`, never typed.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DRIVES = ("j1", "j2", "c1", "w1", "w2", "w3")
DRIVE_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")  # fixed order, one per drive
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CONTROLLERS = ("stiff_today", "soft_z_07", "soft_z_05", "limp_z", "torque_limit_z_5", "torque_limit_z_10",
               "position_slip_z_5", "position_slip_z_10")
PLAIN = {
    "stiff_today": ("Stiff (today's gains)", "The arm as it runs today: full position gains all the way down."),
    "soft_z_07": ("Soft Z x0.7 near contact", "In the last 25 mm the drives that move the claw up and down keep 70 % of "
                  "their stiffness (round 2's best)."),
    "soft_z_05": ("Soft Z x0.5 near contact", "The same with 50 % stiffness."),
    "limp_z": ("Limp Z near contact", "In the last 25 mm those drives have no stiffness at all: only damping and the "
               "feed-forward hold the arm up (Zach's 'if you just drop and the gearbox is limp')."),
    "torque_limit_z_5": ("Force-limited Z, 5 N (torque limit)", "Today's gains, but in the last 25 mm each board's "
                         "torque limit is lowered to what the feed-forward and friction need plus a 5 N push."),
    "torque_limit_z_10": ("Force-limited Z, 10 N (torque limit)", "The same with a 10 N push."),
    "position_slip_z_5": ("Position slip, 5 N", "Today's gains; the host never lets the target sit more than 5 N of "
                          "spring below where the claw is, and after 5 such ticks it stops pushing and holds "
                          "(Zach's 'position slip ... maximum force on the spring')."),
    "position_slip_z_10": ("Position slip, 10 N", "The same with 10 N."),
}
FF_WORDS = {"rigid_body": "rigid-body FF", "rigid_body_coulomb": "rigid-body + friction FF"}


def png(fig: Any) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def fmt(value: Any, digits: int = 3, unit: str = "") -> str:
    if value is None:
        return "not measured"
    if isinstance(value, float):
        text = f"{value:.0f}" if abs(value) >= 10 ** digits else f"{value:#.{digits}g}".rstrip(".")
    else:
        text = str(value)
    return f"{text} {unit}".strip()


def esc(text: Any) -> str:
    return html.escape(str(text))


def variant_label(variant: str) -> str:
    controller, ff, profile = variant.split("|")
    extra = [] if ff == "rigid_body" else ["+ friction FF"]
    extra += [] if profile == "cruise" else ["decelerating"]
    return PLAIN[controller][0] + (" (" + ", ".join(extra) + ")" if extra else "")


class Ledger:
    def __init__(self, document: dict[str, Any]) -> None:
        self.doc = document
        self.rows = document["rows"]
        self.by_key = {r["key"]: r for r in self.rows}

    def row(self, controller: str, ff: str, profile: str, scene: str, speed: float, pose: str,
            reaction: str) -> dict[str, Any] | None:
        stiffness = "-" if scene == "free" else "20N/mm"
        return self.by_key.get(f"{controller}|{ff}|{profile}|{scene}|{speed:g}mm/s|{stiffness}|{pose}|{reaction}")

    def metric(self, name: str, *args: Any) -> float | None:
        row = self.row(*args)
        return None if row is None else row["metrics"].get(name)

    def worst(self, name: str, controller: str, ff: str, profile: str, scene: str, speed: float, reaction: str,
              poses: tuple[str, ...] = ("R1", "R2", "R3")) -> float | None:
        values = [self.metric(name, controller, ff, profile, scene, speed, pose, reaction) for pose in poses]
        values = [v for v in values if v is not None]
        return max(values) if values else None

    def argmax_drive(self, controller: str, ff: str, profile: str, scene: str, speed: float,
                     reaction: str) -> tuple[str | None, str | None, float | None]:
        best = (None, None, None)
        for pose in ("R1", "R2", "R3"):
            row = self.row(controller, ff, profile, scene, speed, pose, reaction)
            if row is None:
                continue
            for drive in DRIVES:
                value = row["metrics"].get(f"gear_load_ratio.{drive}")
                if value is not None and (best[2] is None or value > best[2]):
                    best = (drive, pose, value)
        return best


# ── figures ───────────────────────────────────────────────────────────────────────────────────────────────


def small_multiples(traces: Any, scene: str, speed: float, pose: str, reaction: str) -> list[tuple[str, str]]:
    """One figure per quantity; inside it one panel per controller (shared axes), never controllers overlaid."""
    pick = [i for i in range(len(traces["key"])) if str(traces["scene"][i]) == scene
            and float(traces["speed_mm_s"][i]) == speed and str(traces["pose"][i]) == pose
            and str(traces["reaction"][i]) == reaction]
    order = {c: k for k, c in enumerate(CONTROLLERS)}
    pick.sort(key=lambda i: (str(traces["ff"][i]) != "rigid_body", order[str(traces["controller"][i])]))
    def per_drive(field: str, drives: tuple[int, ...]) -> Any:
        return lambda i: [(DRIVES[j], traces[field][i][:, j], DRIVE_COLORS[j]) for j in drives]

    big, wrist = (0, 1, 2), (3, 4, 5)
    rows = (
        ("contact force", "N", lambda i: [("|F|", traces["force_n"][i], INK)], None),
        ("commanded torque, big drives j1 j2 c1 (board, after its cap)", "N·m", per_drive("cmd_torque_nm", big), None),
        ("commanded torque, wrist w1 w2 w3 (board, after its cap)", "N·m", per_drive("cmd_torque_nm", wrist), None),
        ("felt torque at the gear, big drives (τ_motor − rotor inertia·q̈)", "N·m", per_drive("felt_torque_nm", big),
         None),
        ("felt torque at the gear, wrist (τ_motor − rotor inertia·q̈)", "N·m", per_drive("felt_torque_nm", wrist), None),
        ("gear load, every drive (|felt| / rated torque)", "× rated", per_drive("gear_load", big + wrist), 1.0),
    )
    out = []
    for title, unit, series, rating in rows:
        columns = 5
        lines = (len(pick) + columns - 1) // columns
        fig, axes = plt.subplots(lines, columns, figsize=(15, 2.4 * lines + 0.9), sharex=True, sharey=True,
                                 squeeze=False, layout="constrained")
        for k, i in enumerate(pick):
            ax = axes[k // columns][k % columns]
            t = traces["time_ms"][i]
            for name, values, color in series(i):
                ax.plot(t, values, color=color, lw=1.2, label=name)
            if rating is not None:
                ax.axhline(rating, color="#ec4647", lw=1.0, ls="--", label="rated (1.0)")
            ax.axvline(0.0, color=INK2, lw=0.6, ls=":")
            name = PLAIN[str(traces["controller"][i])][0]
            if str(traces["ff"][i]) != "rigid_body":
                name += " + friction FF"
            ax.set_title(name, fontsize=8.5, color=INK)
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(labelsize=7.5, colors=INK2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for k in range(len(pick), lines * columns):
            axes[k // columns][k % columns].axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("time from planned contact (ms)", fontsize=8, color=INK2)
        for line in axes:
            line[0].set_ylabel(unit, fontsize=8, color=INK2)
        handles, labels = axes[0][0].get_legend_handles_labels()
        if len(labels) > 1:
            fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8, frameon=False)
        fig.suptitle(f"{title} ({unit})", fontsize=10.5, color=INK)
        out.append((title, png(fig)))
    return out


def speed_figure(ledger: Ledger) -> str:
    """Worst gear load (item 20 mm early, watch_lift, worst pose) against touch speed: one panel per controller."""
    variants = [v for v in ledger.doc["definition"]["variants"]]
    fig, axes = plt.subplots(3, 6, figsize=(15, 7.6), sharex=True, sharey=True, layout="constrained")
    flat = axes.ravel()
    speeds = (50.0, 100.0, 200.0)
    for k, variant in enumerate(variants):
        ax = flat[k]
        c, ff, profile = variant.split("|")
        for j, drive in enumerate(DRIVES):
            values = []
            for s in speeds:
                vs = [ledger.metric(f"gear_load_ratio.{drive}", c, ff, profile, "item_early", s, p, "watch_lift")
                      for p in ("R1", "R2", "R3")]
                vs = [v for v in vs if v is not None]
                values.append(max(vs) if vs else np.nan)
            ax.plot(speeds, values, color=DRIVE_COLORS[j], lw=1.5, marker="o", ms=4, label=drive)
        ax.axhline(1.0, color="#ec4647", lw=1.0, ls="--", label="rated")
        ax.set_title(variant_label(variant), fontsize=7.5, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(labelsize=7.5, colors=INK2)
        ax.set_xticks(speeds)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for k in range(len(variants), len(flat)):
        flat[k].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("touch speed (mm/s)", fontsize=8, color=INK2)
    for line in axes:
        line[0].set_ylabel("gear load (× rated)", fontsize=8, color=INK2)
    handles, labels = flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8, frameon=False)
    return png(fig)


# ── tables ────────────────────────────────────────────────────────────────────────────────────────────────


def table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    out = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    return "".join(out) + "</tbody></table>"


GATE_WORDS = {"G1b": "stops short in free air (G1b)", "G2b": "never reaches the belt (G2b)",
              "G2": "planned touch (G2)", "G3": "item 20 mm early (G3)"}
METRIC_WORDS = {"reach_error_mm": "rest height", "belt_gap_mm": "tip-to-belt gap", "first_hit_peak_n": "first hit",
                "gear_load_ratio_max": "gear load", "press_peak_n": "press", "cap_hold_max_s": "time at cap"}
METRIC_UNITS = {"reach_error_mm": "mm", "belt_gap_mm": "mm", "first_hit_peak_n": "N", "gear_load_ratio_max": "× rated",
                "press_peak_n": "N", "cap_hold_max_s": "s"}


def headline_table(ledger: Ledger) -> str:
    rows = []
    for variant, h in ledger.doc["summary"]["headline"].items():
        lim = h.get("limiting")
        if lim is None:
            why = "passes at 200 mm/s"
        else:
            why = (f"at {lim['speed_mm_s']:g} mm/s: {GATE_WORDS.get(lim['gate'], lim['gate'])}, "
                   f"{METRIC_WORDS.get(lim['metric'], lim['metric'])} {fmt(lim['measured'], 3, METRIC_UNITS.get(lim['metric'], ''))}"
                   f" on {lim['pose']}" + (f", drive {lim['drive']}" if lim.get("drive") else ""))
            more = len(h.get("failures") or []) - 1
            if more > 0:
                why += f" (+{more} more failing checks there)"
        speed = h.get("speed_mm_s")
        rows.append([esc(variant_label(variant)), "<b>none</b>" if speed is None else f"<b>{speed:g} mm/s</b>", esc(why)])
    return table(["controller", "safe touch speed", "what stops it (first failing gate at the next speed)"], rows)


def reach_table(ledger: Ledger) -> str:
    rows = []
    for c in ("stiff_today", "soft_z_07", "soft_z_05", "torque_limit_z_10", "position_slip_z_10"):
        for speed in (50.0, 100.0, 200.0):
            cells = [esc(PLAIN[c][0]), f"{speed:g}"]
            for ff in ("rigid_body", "rigid_body_coulomb"):
                values = [ledger.metric("reach_error_mm", c, ff, "cruise", "free", speed, p, "none") for p in ("R1", "R2", "R3")]
                cells.append(" / ".join(fmt(v, 2) for v in values))
            rows.append(cells)
    return table(["controller", "speed (mm/s)", "rests above plan, R1 / R2 / R3 (mm): rigid-body FF",
                  "the same with friction FF"], rows)


def friction_cost_table(ledger: Ledger) -> str:
    rows = []
    for c in ("stiff_today", "soft_z_07", "soft_z_05", "torque_limit_z_10", "position_slip_z_10"):
        for speed in (100.0, 200.0):
            cells = [esc(PLAIN[c][0]), f"{speed:g}"]
            for name, scene, reaction in (("belt_gap_mm", "belt", "watch_lift"), ("press_peak_n", "item_early", "watch_lift"),
                                          ("press_settled_n", "item_early", "none"),
                                          ("gear_load_ratio_max", "item_early", "watch_lift")):
                pair = [ledger.worst(name, c, ff, "cruise", scene, speed, reaction) for ff in ("rigid_body", "rigid_body_coulomb")]
                cells.append(" → ".join(fmt(v, 3) for v in pair))
            rows.append(cells)
    return table(["controller", "speed (mm/s)", "belt gap, worst pose (mm)", "item: press peak (N)",
                  "item, no watch: settled press (N)", "item: worst gear load (× rated)"], rows)


def decel_table(ledger: Ledger) -> str:
    rows = []
    for c in ("stiff_today", "soft_z_07", "torque_limit_z_10", "position_slip_z_10"):
        for speed in (50.0, 100.0, 200.0):
            cells = [esc(PLAIN[c][0]), f"{speed:g}"]
            for name, scene, reaction in (("first_hit_peak_n", "item_early", "watch_lift"),
                                          ("gear_load_ratio_max", "item_early", "watch_lift"),
                                          ("first_hit_peak_n", "belt", "watch_lift"), ("belt_gap_mm", "belt", "watch_lift"),
                                          ("reach_error_mm", "free", "none")):
                pair = [ledger.worst(name, c, "rigid_body", profile, scene, speed, reaction) for profile in ("cruise", "decel")]
                cells.append(" → ".join(fmt(v, 3) for v in pair))
            rows.append(cells)
    return table(["controller", "speed (mm/s)", "item: first hit (N)", "item: worst gear load (× rated)",
                  "belt: first hit (N)", "belt: tip-to-belt gap (mm)", "free: rests above plan (mm)"], rows)


def limit_table(ledger: Ledger) -> str:
    rows = []
    for c in ("stiff_today", "limp_z", "torque_limit_z_5", "torque_limit_z_10", "position_slip_z_5", "position_slip_z_10"):
        for speed in (100.0, 200.0):
            drive, pose, load = ledger.argmax_drive(c, "rigid_body", "cruise", "item_early", speed, "watch_lift")
            rows.append([esc(PLAIN[c][0]), f"{speed:g}",
                         fmt(ledger.worst("first_hit_peak_n", c, "rigid_body", "cruise", "item_early", speed, "watch_lift"), 3),
                         fmt(ledger.worst("press_peak_n", c, "rigid_body", "cruise", "item_early", speed, "watch_lift"), 3),
                         fmt(ledger.worst("press_settled_n", c, "rigid_body", "cruise", "item_early", speed, "none"), 3),
                         ("n/a (no limit)" if "limit" not in c and "slip" not in c else
                          fmt(ledger.worst("press_over_fmax_n", c, "rigid_body", "cruise", "item_early", speed, "watch_lift"), 3)),
                         f"{load:.2f} ({drive}, {pose})" if load is not None else "not measured",
                         fmt(ledger.worst("cap_hold_max_s", c, "rigid_body", "cruise", "item_early", speed, "watch_lift"), 2),
                         fmt(ledger.worst("torque_rate_rms_nm_s", c, "rigid_body", "cruise", "item_early", speed, "watch_lift"), 3)])
    return table(["controller", "speed (mm/s)", "first hit (N)", "press peak (N)", "settled press, no watch (N)",
                  "press over F_max (N)", "worst gear load (drive, pose)", "time at cap (s)", "torque rate RMS (N·m/s)"],
                 rows)


def driver_table(ledger: Ledger) -> str:
    rows = []
    for variant in ledger.doc["definition"]["variants"]:
        c, ff, profile = variant.split("|")
        cells = [esc(variant_label(variant))]
        for speed in (50.0, 100.0, 200.0):
            drive, pose, load = ledger.argmax_drive(c, ff, profile, "item_early", speed, "watch_lift")
            cells.append(f"{drive} {load:.2f} ({pose})" if drive else "not measured")
        rows.append(cells)
    return table(["controller", "50 mm/s", "100 mm/s", "200 mm/s"], rows)


CSS = """
:root{--ink:#191919;--ink2:#666;--line:#e3e3e3;--bg:#fff;--accent:#257de0}
body{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);margin:0}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px;border-top:1px solid var(--line);padding-top:18px}
h3{font-size:15px;margin:22px 0 6px}.lead{font-size:18px;margin:14px 0 18px}.muted{color:var(--ink2);font-size:13px}
table{border-collapse:collapse;margin:8px 0 14px;font-size:13px;width:100%}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{font-weight:600;background:#f7f7f7}img{max-width:100%;height:auto;display:block;margin:6px 0 18px}
dl.legend dt{font-weight:600;margin-top:6px}dl.legend dd{margin:0 0 4px 0;color:#333}
.answer{background:#f6f9fe;border-left:3px solid var(--accent);padding:8px 12px;margin:8px 0}
.scroll{overflow-x:auto}
"""


def build(ledger_path: Path, traces_path: Path, out: Path, findings: dict[str, str]) -> Path:
    document = json.loads(ledger_path.read_text())
    ledger = Ledger(document)
    traces = np.load(traces_path)
    generated = document["generated"]
    figures = small_multiples(traces, "item_early", 100.0, "R2", "watch_lift")
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'><title>Force-limited Z</title>"
             f"<style>{CSS}</style></head><body><main>",
             "<h1>Force-limited Z: touching the belt without hurting the wrist</h1>",
             f"<p class=muted>Simulation only (five-bar twin, 4 kHz boards, 50 Hz host). {generated['episodes']} episodes, "
             f"{generated['diverged']} diverged, {generated['failed']} failed; commit {esc(generated['commit'])[:12]}, "
             f"{esc(generated['date'])}. Definition written before the run: docs/force_limited_z.md. "
             f"Ledger: results/force_limited_z/results.json.</p>",
             f"<p class=lead>{findings['lead']}</p>",
             "<h2>The controllers, in plain words</h2><dl class=legend>"]
    for c in CONTROLLERS:
        parts.append(f"<dt>{esc(PLAIN[c][0])}</dt><dd>{esc(PLAIN[c][1])}</dd>")
    parts.append("<dt>+ friction FF</dt><dd>The feed-forward also pushes against each gearbox's dry friction in the "
                 "direction the reference moves (rigid_body_coulomb).</dd><dt>decelerating</dt><dd>The claw slows from "
                 "the touch speed at 25 mm above the planned surface to rest exactly on it, instead of arriving at "
                 "speed and aiming 10 mm below.</dd></dl>")
    parts.append("<h2>How fast can each one touch?</h2><p class=muted>Highest touch speed (of 50, 100, 200 mm/s) at which, "
                 "at that speed and every slower one, on all three real grasp poses: it still reaches its planned rest height "
                 "in free air (within 2 mm of today's controller with the same feed-forward, G1b), a planned belt touch "
                 "reaches the belt (G2b) with a first hit ≤ 30 N and gears ≤ 0.6 of rated (G2), and an item 20 mm taller "
                 "than planned is pressed ≤ 30 N with every gear ≤ its rating and no drive at its torque cap > 0.1 s (G3), "
                 "with the real contact watch and its 30 mm lift. Belt 20 N/mm.</p>")
    parts.append(f"<div class=scroll>{headline_table(ledger)}</div>")
    parts.append("<h2>Answers</h2>")
    for key, title in (("a", "(a) Does a force limit keep the too-tall item's press and every gear under the gates at 100 "
                        "and 200 mm/s? Which mechanism is better?"), ("b", "(b) What does limp Z do to the first hit and "
                        "the press?"), ("c", "(c) Does friction feed-forward remove soft Z's stop-short, and what does it "
                        "cost after a touch?"), ("d", "(d) What does decelerating into the surface change?"),
                       ("e", "(e) Which drive limits each controller?")):
        parts.append(f"<h3>{esc(title)}</h3><div class=answer>{findings[key]}</div>")
    parts.append("<h2>One touch, controller by controller: item 20 mm early, 100 mm/s, pose R2, real watch</h2>"
                 "<p class=muted>One panel per controller, shared axes; 0 ms = when the reference reaches the item's top. "
                 "Drive colours: j1 blue, j2 orange, c1 aqua, w1 yellow, w2 pink, w3 green. Red dashed: the gear's rated "
                 "torque.</p>")
    for _, image in figures:
        parts.append(image)
    parts.append("<h3>Worst gear load per drive against touch speed (item 20 mm early, real watch, worst pose)</h3>")
    parts.append(speed_figure(ledger))
    parts.append("<h2>The force limits on the too-tall item (rigid-body FF, cruise, worst pose)</h2>"
                 f"<div class=scroll>{limit_table(ledger)}</div>")
    parts.append("<h2>Reach in free air, with and without friction feed-forward</h2>"
                 "<p class=muted>Mean tool height over the last 0.1 s of the planned end hold, minus the plan (positive: "
                 f"stops short).</p><div class=scroll>{reach_table(ledger)}</div>"
                 "<h3>What friction feed-forward costs after a touch (rigid-body FF → + friction FF)</h3>"
                 f"<div class=scroll>{friction_cost_table(ledger)}</div>")
    parts.append("<h2>Cruise vs decelerating into the surface (rigid-body FF; cruise → decel)</h2>"
                 "<p class=muted>Worst pose. 'not measured' on the belt's first hit: the claw never touched the belt.</p>"
                 f"<div class=scroll>{decel_table(ledger)}</div>")
    parts.append("<h2>Which drive carries the worst gear load (item 20 mm early, real watch)</h2>"
                 f"<div class=scroll>{driver_table(ledger)}</div>")
    parts.append(f"<h2>Notes</h2>{findings['notes']}")
    parts.append("</main></body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts))
    return out


def numbers(ledger: Ledger) -> dict[str, Any]:
    """Every number the findings quote, read from the ledger."""
    n: dict[str, Any] = {}
    for c in CONTROLLERS:
        for speed in (50.0, 100.0, 200.0):
            for name in ("press_peak_n", "gear_load_ratio_max", "first_hit_peak_n", "press_settled_n", "cap_hold_max_s",
                         "press_over_fmax_n"):
                n[f"{c}.{speed:g}.{name}"] = ledger.worst(name, c, "rigid_body", "cruise", "item_early", speed, "watch_lift")
                n[f"{c}.{speed:g}.none.{name}"] = ledger.worst(name, c, "rigid_body", "cruise", "item_early", speed, "none")
    return n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=ROOT / "results/force_limited_z/results.json")
    parser.add_argument("--traces", type=Path, default=ROOT / "results/force_limited_z/traces_compare.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/force-limited-z-2026-12-02.html")
    args = parser.parse_args()
    from force_limited_z_findings import findings  # docs/: the words, written after reading the ledger

    ledger = Ledger(json.loads(args.ledger.read_text()))
    path = build(args.ledger, args.traces, args.out, findings(ledger, numbers(ledger), fmt))
    print(f"{path}: {path.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    del statistics
    raise SystemExit(main())
