"""The touch ladder's report (CONTRACT amendment 9, §9.8; round 2 §9.11.8): one self-contained HTML page from the
committed ledger and its trace sidecar.

    MUJOCO_GL=egl env -u VIRTUAL_ENV uv run --frozen --extra test python docs/touch_hero_video.py \
        --out /home/bam/robot_controllers/reports/media/touch-ladder-2026-12-02 --pick-from results/touch/results.json
    env -u VIRTUAL_ENV uv run --frozen --extra test python docs/build_touch_report.py
    -> /home/bam/robot_controllers/reports/touch-ladder-2026-12-02.html (plots and the hero MP4 inlined; the GIF and
       MP4 beside it in reports/media/touch-ladder-2026-12-02/), and the ledger's `outputs` block filled in

Every number on the page is read from `results/touch/results.json`; every time series is drawn from the sidecar it
names (`outputs.traces`, checked against the ledger's sha256 and run_id: a missing or mismatched sidecar fails loudly).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
LEDGER = ROOT / "results" / "touch" / "results.json"
MAIN = Path("/home/bam/robot_controllers")
NAME = "touch-ladder-2026-12-02"
OUT = MAIN / "reports" / f"{NAME}.html"
MEDIA = MAIN / "reports" / "media" / NAME
CONTROLLERS = ("jtc_deployed", "soft_z_05", "soft_z_07", "cap_only")
ALL_CONTROLLERS = (*CONTROLLERS, "soft_z_03")
LABELS = {"jtc_deployed": "JTC as deployed", "soft_z_05": "soft z, 50 %", "soft_z_07": "soft z, 70 %",
          "cap_only": "cap only", "soft_z_03": "soft z, 30 % (round 1)"}
COLOURS = {"jtc_deployed": "#e8710a", "soft_z_05": "#1a9e5c", "soft_z_07": "#2f6fdb", "cap_only": "#b8327a",
           "soft_z_03": "#8a8f98"}
DASHES = {"jtc_deployed": "", "soft_z_05": "", "soft_z_07": "6 3", "cap_only": "2 3", "soft_z_03": "1 2"}
MPL_STYLES = {"jtc_deployed": "-", "soft_z_05": "-", "soft_z_07": "--", "cap_only": ":", "soft_z_03": "-."}
JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")
# WHY no anatomical names: which wrist drive is pitch / roll / yaw was not checked against the description here
DRIVE_WORDS = {"j1": "arm drive j1", "j2": "five-bar drive j2", "c1": "five-bar drive c1", "w1": "wrist drive w1",
               "w2": "wrist drive w2", "w3": "wrist drive w3"}
JOINT_COLOURS = {"j1": "#7f7f7f", "j2": "#d62728", "c1": "#9467bd", "w1": "#17becf", "w2": "#bcbd22", "w3": "#8c564b"}
SPEEDS = (10.0, 20.0, 50.0, 100.0, 200.0, 340.0)
STIFFNESSES = (2.7, 20.0)
POSES = ("R1", "R2", "R3")
GATE_WORDS = {"G1": "tracks as well as the JTC in free space", "G1b": "reaches the grasp height",
              "G2": "planned belt touch is gentle", "G2b": "reaches the belt", "G3": "an item 20 mm early is safe",
              "G4": "a post strike at session speed is safe", "S1": "with no column it is the JTC exactly",
              "S2": "tracks as well as the JTC outside the touch band"}
METRIC_WORDS = {"reach_error_mm": "rest height above plan", "belt_gap_mm": "closest tip-to-belt gap",
                "first_hit_peak_n": "first-hit force", "gear_load_ratio_max": "worst gear load",
                "press_peak_n": "press force", "cap_hold_max_s": "time at a torque cap",
                "gear_momentary_ratio_max": "gear load against its momentary limit",
                "force_release_s": "time to let go", "tool_p95_mm": "tool error p95",
                "tool_p95_outside_band_mm": "tool error p95 outside the band",
                "command_mismatch_ticks": "commands that differ from the JTC's"}
UNITS = {"reach_error_mm": "mm", "belt_gap_mm": "mm", "first_hit_peak_n": "N", "press_peak_n": "N",
         "gear_load_ratio_max": "× rated", "cap_hold_max_s": "s", "gear_momentary_ratio_max": "× momentary",
         "force_release_s": "s", "tool_p95_mm": "mm", "tool_p95_outside_band_mm": "mm",
         "command_mismatch_ticks": "ticks"}


# ── small helpers ──────────────────────────────────────────────────────────────────────────────────────────


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if value == 0:
            return "0"
        if abs(float(value)) >= 10 ** digits:
            return f"{float(value):.0f}"  # WHY: "2e+02 mm" reads worse than "196 mm"
        return f"{float(value):.{digits}g}"
    return html.escape(str(value))


def esc(text: Any) -> str:
    return html.escape(str(text))


def png(fig: plt.Figure) -> str:
    """The figure as an inline PNG (an adaptive 128-colour palette keeps the page small)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB").quantize(colors=96, method=Image.MEDIANCUT)
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return base64.b64encode(out.getvalue()).decode()


def figure(data: str, caption: str) -> str:
    return (f'<figure><img alt="{esc(caption)}" src="data:image/png;base64,{data}">'
            f"<figcaption>{caption}</figcaption></figure>")


def index_rows(rows: list[dict]) -> dict[tuple, dict]:
    return {(r["controller"], r["scene"], float(r["speed_mm_s"]),
             None if r["stiffness_n_mm"] is None else float(r["stiffness_n_mm"]), r["pose"], r["reaction"]): r
            for r in rows}


def worst(values) -> float | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None


def worst_drive(metrics: dict, prefix: str) -> str | None:
    values = {j: metrics.get(prefix + j) for j in JOINTS}
    values = {j: v for j, v in values.items() if v is not None}
    return max(values, key=values.get) if values else None


def label_of(gate: dict) -> str:
    return str(gate.get("why", "")).split(":")[0]


def verdict(row: dict | None) -> tuple[str, str]:
    """(class, text): green when every gate passes, yellow when one failed only for want of a measurement, red when a
    measured value broke one; the text names the gate (and, for a gear or cap metric, the drive)."""
    if row is None:
        return "yellow", "row missing"
    gates = row.get("gates") or []
    if not gates:
        return "na", "not gated"
    failed = [g for g in gates if not g["passed"]]
    if not failed:
        return "green", "pass"
    measured = [g for g in failed if g["measured"] is not None]
    labels = list(dict.fromkeys(label_of(g) for g in failed))
    also = "" if len(labels) < 2 else f" (also {', '.join(labels[1:])})"
    if measured:
        g = measured[0]
        if label_of(g) != labels[0]:
            also = f" (also {', '.join(x for x in labels if x != label_of(g))})"
        drive = ""
        if g["metric"] in ("gear_load_ratio_max", "cap_hold_max_s", "gear_momentary_ratio_max"):
            name = worst_drive(row["metrics"], "cap_hold_s." if g["metric"] == "cap_hold_max_s" else
                               "gear_load_ratio.")
            drive = f" on {DRIVE_WORDS.get(name, name)}" if name else ""
        return "red", (f"{label_of(g)}: {METRIC_WORDS.get(g['metric'], g['metric'])} {fmt(g['measured'])} "
                       f"{UNITS.get(g['metric'], '')} > {fmt(g['value'])}{drive}{also}")
    return "yellow", f"{label_of(failed[0])}: {METRIC_WORDS.get(failed[0]['metric'], failed[0]['metric'])} not measured"


def limiting_words(limit: dict | None) -> str:
    if not limit:
        return "every listed speed up to 340 mm/s passes"
    drive = f", on the {DRIVE_WORDS.get(limit['drive'], limit['drive'])} drive" if limit.get("drive") else ""
    measured = ("not measured" if limit.get("measured") is None else
                f"{fmt(limit['measured'])} {UNITS.get(limit['metric'], '')}")
    scene = {"free": "free space", "belt": "the belt", "item_early": "an item 20 mm early"}[limit["scene"]]
    return (f"at {limit['speed_mm_s']:g} mm/s, {limit['gate']} ({GATE_WORDS[limit['gate']]}) fails on {scene} at "
            f"{limit['pose']}: {METRIC_WORDS.get(limit['metric'], limit['metric'])} {measured}{drive} "
            f"<code>{esc(limit['metric'])}</code>")


# ── the key figure: worst gear load on the too-tall item against touch speed (inline SVG, per drive on hover) ──


def gear_svg(index: dict) -> str:
    """item_early, watch_lift: worst gear_load_ratio_max over the three poses against touch speed, every controller
    on one axis, one panel per belt stiffness, the rated line at 1.0. Hover a point: the pose it came from and each
    drive's ratio."""
    width, height = 1080, 430
    left, right, top, bottom, gap = 64, 18, 44, 58, 60
    panel_w = (width - left - right - gap) / 2
    panel_h = height - top - bottom
    values = []
    for c in CONTROLLERS:
        for k in STIFFNESSES:
            for s in SPEEDS:
                for p in POSES:
                    r = index.get((c, "item_early", s, k, p, "watch_lift"))
                    if r and r["metrics"].get("gear_load_ratio_max") is not None:
                        values.append(r["metrics"]["gear_load_ratio_max"])
    y_max = max(1.2, math.ceil((max(values) if values else 1.0) * 10 + 1) / 10)
    log_lo, log_hi = math.log10(8.0), math.log10(420.0)

    def x_of(panel: int, speed: float) -> float:
        return left + panel * (panel_w + gap) + (math.log10(speed) - log_lo) / (log_hi - log_lo) * panel_w

    def y_of(value: float) -> float:
        return top + panel_h - value / y_max * panel_h

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="worst gear load on an item '
             f'20 mm early against touch speed">']
    for panel, stiffness in enumerate(STIFFNESSES):
        x0 = left + panel * (panel_w + gap)
        parts.append(f'<text class="ttl" x="{x0}" y="{top - 22}">belt {stiffness:g} N/mm, item 20 mm early, watch '
                     f"and lift</text>")
        step = 0.2 if y_max <= 2.0 else 0.5
        tick = 0.0
        while tick <= y_max + 1e-9:
            y = y_of(tick)
            parts.append(f'<line class="grid" x1="{x0}" x2="{x0 + panel_w}" y1="{y:.1f}" y2="{y:.1f}"/>')
            parts.append(f'<text class="tick" x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{tick:.1f}</text>')
            tick += step
        for speed in SPEEDS:
            x = x_of(panel, speed)
            parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + panel_h}"/>')
            parts.append(f'<text class="tick" x="{x:.1f}" y="{top + panel_h + 18}" text-anchor="middle">{speed:g}'
                         "</text>")
        parts.append(f'<text class="axis" x="{x0 + panel_w / 2:.1f}" y="{height - 14}" text-anchor="middle">touch '
                     "speed (mm/s, log)</text>")
        y1 = y_of(1.0)
        parts.append(f'<line class="rated" x1="{x0}" x2="{x0 + panel_w}" y1="{y1:.1f}" y2="{y1:.1f}"/>')
        parts.append(f'<text class="rated-l" x="{x0 + 6}" y="{y1 - 6:.1f}">gear rating (G3 limit, 1.0 × rated)</text>')
        for controller in CONTROLLERS:
            points = []
            for speed in SPEEDS:
                rows = [(p, index.get((controller, "item_early", speed, stiffness, p, "watch_lift"))) for p in POSES]
                rows = [(p, r) for p, r in rows if r and r["metrics"].get("gear_load_ratio_max") is not None]
                if not rows:
                    continue
                pose, row = max(rows, key=lambda pr: pr[1]["metrics"]["gear_load_ratio_max"])
                value = row["metrics"]["gear_load_ratio_max"]
                drives = ", ".join(f"{j} {fmt(row['metrics'].get('gear_load_ratio.' + j), 2)}" for j in JOINTS)
                tip = (f"{LABELS[controller]} · {speed:g} mm/s · {stiffness:g} N/mm · worst pose {pose}: "
                       f"{fmt(value)} × rated on {worst_drive(row['metrics'], 'gear_load_ratio.')}. Per drive: {drives}")
                points.append((x_of(panel, speed), y_of(value), tip))
            if not points:
                continue
            dash = f' stroke-dasharray="{DASHES[controller]}"' if DASHES[controller] else ""
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
            parts.append(f'<polyline fill="none" stroke="{COLOURS[controller]}" stroke-width="2.2"{dash} '
                         f'points="{path}"/>')
            for x, y, tip in points:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{COLOURS[controller]}" stroke="#fff" '
                             f'stroke-width="1.2"><title>{esc(tip)}</title></circle>')
    parts.append(f'<text class="axis" transform="translate(16,{top + panel_h / 2:.0f}) rotate(-90)" '
                 'text-anchor="middle">worst gear load (× rated)</text>')
    parts.append("</svg>")
    legend = "".join(f'<span class="key"><svg width="30" height="10"><line x1="0" x2="30" y1="5" y2="5" '
                     f'stroke="{COLOURS[c]}" stroke-width="3"{" stroke-dasharray=" + chr(34) + DASHES[c] + chr(34) if DASHES[c] else ""}/></svg>'
                     f"{esc(LABELS[c])} <code>{c}</code></span>" for c in CONTROLLERS)
    return f'<div class="legend">{legend}</div><div class="wrap">{"".join(parts)}</div>'


# ── time series from the sidecar ───────────────────────────────────────────────────────────────────────────


def series_figure(index: dict, traces: dict, scene: str, stiffness: float | None, speed: float, pose: str,
                  reaction: str, title: str, controllers=CONTROLLERS) -> str:
    """Every controller side by side on one shared time axis (aligned at each run's touch, or the planned contact
    where nothing touched) and shared scales: contact force, each drive's gear torque over its rating, tool z error."""
    rows = [index.get((c, scene, speed, stiffness, pose, reaction)) for c in controllers]
    found = [(r, traces.get(r["key"])) for r in rows if r]
    gear = [v for _, tr in found if tr for j in JOINTS for v in tr[f"gear_ratio.{j}"] if v is not None]
    gear_low, gear_high = min(-1.05, *gear) if gear else -1.05, max(1.05, *gear) if gear else 1.05
    columns = len(controllers)
    fig, axes = plt.subplots(3, columns, figsize=(3.4 * columns, 7.8), sharex=True, sharey="row")
    window = max(((np.asarray(tr["t"], float)[-1] - (r["touch_t"] if r["touch_t"] is not None else
                                                     r["planned_contact_t"])) * 1000.0)
                 for r, tr in found if tr) if found else 500.0
    for c, (controller, row) in enumerate(zip(controllers, rows, strict=True)):
        if row is None or row["key"] not in traces:
            for r in range(3):
                axes[r, c].text(0.5, 0.5, "no row", transform=axes[r, c].transAxes, ha="center")
            continue
        trace = traces[row["key"]]
        anchor = row["touch_t"] if row["touch_t"] is not None else row["planned_contact_t"]
        local = 1000.0 * (np.asarray(trace["t"], dtype=float) - anchor)
        ax = axes[0, c]
        ax.plot(local, [np.nan if v is None else v for v in trace["tool_force_n"]], color=COLOURS[controller], lw=1.4)
        threshold = {"belt": ("G2: 30 N", 30.0), "item_early": ("G3: 30 N", 30.0)}.get(scene)
        if threshold:
            ax.axhline(threshold[1], color="#b91c1c", lw=0.9, ls=":")
            ax.text(0.97, threshold[1], threshold[0] + " ", color="#b91c1c", fontsize=7.5, va="top", ha="right",
                    transform=ax.get_yaxis_transform())
        stop = next((e["t"] for e in row.get("events") or [] if e.get("kind") == "watch_stop"), None)
        heading = "touch at t = 0" if row["touch_t"] is not None else "no touch: t = 0 is the planned contact"
        if stop is not None:
            heading += f"; watch stop {1000 * (stop - anchor):.0f} ms"
        ax.set_title(f"{LABELS[controller]}\n{heading}", fontsize=9)
        ax = axes[1, c]
        for joint in JOINTS:
            values = np.array([np.nan if v is None else v for v in trace[f"gear_ratio.{joint}"]])
            ax.plot(local, values, color=JOINT_COLOURS[joint], lw=1.0, label=joint)
        for level in (1.0, -1.0):
            ax.axhline(level, color="#111827", lw=0.8)
        ax.set_ylim(gear_low * 1.05, gear_high * 1.12)
        ax = axes[2, c]
        ax.plot(local, [np.nan if v is None else v for v in trace["tool_z_err_mm"]], color=COLOURS[controller], lw=1.4)
        ax.axhline(0.0, color="#9ca3af", lw=0.8)
        ax.set_xlabel("time from touch (ms)")
        for r in range(3):
            if stop is not None:
                axes[r, c].axvline(1000 * (stop - anchor), color="#6b7280", lw=0.8, ls="--")
            axes[r, c].axvline(0.0, color="#9ca3af", lw=0.8, ls=":")
            axes[r, c].grid(alpha=0.25)
            axes[r, c].set_xlim(-60, min(window, 1200.0))
    forces = [v for _, tr in found if tr for v in tr["tool_force_n"] if v is not None]
    axes[0, 0].set_ylim(-1.0, max(36.0, 1.08 * max(forces)) if forces else 36.0)
    axes[0, 0].set_ylabel("contact force |F| (N)")
    axes[1, 0].set_ylabel("gear torque / rated\n(signed; lines at ±1)")
    axes[2, 0].set_ylabel("tool z − reference z (mm)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8.5, title="gear row: drive",
               title_fontsize=8.5, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return png(fig)


# ── tables ─────────────────────────────────────────────────────────────────────────────────────────────────


def headline_table(summary: dict) -> str:
    rows = []
    for controller in CONTROLLERS:
        entry = summary["headline"][controller]
        speed = entry["speed_mm_s"]
        css = "green" if speed == SPEEDS[-1] else "red" if speed is None else "yellow"
        text = "no listed speed" if speed is None else f"{speed:g} mm/s"
        per = entry.get("per_stiffness") or {}
        stiff = " · ".join(f"{k} N/mm: {'—' if v is None else f'{v:g}'}" for k, v in per.items())
        rows.append(f'<tr><th>{esc(LABELS[controller])}<div class="why"><code>{controller}</code></div></th>'
                    f'<td class="{css}"><b>{text}</b><div class="why">{stiff}</div></td>'
                    f"<td>{limiting_words(entry['limiting'])}</td></tr>")
    return ('<div class="wrap"><table><tr><th>controller</th><th>safe touch speed (the lower of the two belts)</th>'
            "<th>what stops the next speed up</th></tr>" + "".join(rows) + "</table></div>")


def early_item_table(index: dict) -> str:
    """The early item on the 20 N/mm belt at 50, 100 and 200 mm/s under watch_lift: worst over the poses."""
    rows = []
    for speed in (50.0, 100.0, 200.0):
        for controller in CONTROLLERS:
            found = [index.get((controller, "item_early", speed, 20.0, p, "watch_lift")) for p in POSES]
            found = [r for r in found if r]
            metrics = [r["metrics"] for r in found]
            press = worst(m.get("press_peak_n") for m in metrics)
            ratio_row = max(found, key=lambda r: r["metrics"].get("gear_load_ratio_max") or -1) if found else None
            ratio = ratio_row["metrics"].get("gear_load_ratio_max") if ratio_row else None
            drive = worst_drive(ratio_row["metrics"], "gear_load_ratio.") if ratio_row else None
            hold_row = max(found, key=lambda r: r["metrics"].get("cap_hold_max_s") or -1) if found else None
            hold = hold_row["metrics"].get("cap_hold_max_s") if hold_row else None
            hold_drive = worst_drive(hold_row["metrics"], "cap_hold_s.") if hold and hold > 0 else None
            fails = [verdict(r) for r in found] if len(found) == len(POSES) else [("yellow", "rows missing")]
            css = "red" if any(v[0] == "red" for v in fails) else "yellow" if any(v[0] == "yellow" for v in fails) \
                else "green"
            first = next((t for c_, t in fails if c_ != "green"), "G3 passes on R1-R3")
            rows.append(f"<tr><td>{speed:g} mm/s</td><td>{esc(LABELS[controller])}</td><td>{fmt(press)} N</td>"
                        f"<td>{fmt(ratio)} ({esc(DRIVE_WORDS.get(drive, '—'))})</td>"
                        f"<td>{fmt(hold)} s{f' ({esc(DRIVE_WORDS.get(hold_drive))})' if hold_drive else ''}</td>"
                        f'<td class="{css}">{esc(first)}</td></tr>')
    return ('<div class="wrap"><table><tr><th>speed</th><th>controller</th><th>press, worst pose '
            "<code>press_peak_n</code></th><th>worst gear load (drive) <code>gear_load_ratio_max</code></th>"
            "<th>longest at a cap <code>cap_hold_max_s</code></th><th>G3 verdict</th></tr>" + "".join(rows)
            + "</table></div>")


def g1_table(index: dict) -> str:
    rows = []
    for controller in ALL_CONTROLLERS:
        for pose in POSES:
            cells = []
            for speed in SPEEDS:
                row = index.get((controller, "free", speed, None, pose, "none"))
                css, text = verdict(row)
                m = (row or {}).get("metrics") or {}
                cells.append(f'<td class="{css}">{fmt(m.get("reach_error_mm"), 2)} mm · p95 {fmt(m.get("tool_p95_mm"), 2)}'
                             f' mm<div class="why">{esc(text)}</div></td>')
            rows.append(f"<tr><th>{esc(LABELS[controller])} · {pose}</th>{''.join(cells)}</tr>")
    head = "".join(f"<th>{s:g} mm/s</th>" for s in SPEEDS)
    return ('<div class="wrap"><table><tr><th>free space: rest height above the planned end '
            f'<code>reach_error_mm</code> · tool p95 <code>tool_p95_mm</code></th>{head}</tr>{"".join(rows)}'
            "</table></div>")


def g4_table(index: dict) -> str:
    rows = []
    for pose in POSES:
        for reaction in ("watch_lift", "none"):
            cells = []
            for controller in CONTROLLERS:
                row = index.get((controller, "post", 340.0, 100.0, pose, reaction))
                if row is None:
                    cells.append('<td class="yellow">missing</td>')
                    continue
                css, text = verdict(row)
                m = row["metrics"]
                tripped = any(e.get("kind") == "watch_trip" for e in row.get("events") or [])
                cells.append(
                    f'<td class="{css}">momentary {fmt(m.get("gear_momentary_ratio_max"))} · let go in '
                    f'{fmt(m.get("force_release_s"))} s · hit {fmt(m.get("first_hit_peak_n"))} N'
                    f'<div class="why">{esc(text if reaction != "none" else "reported, not gated")}'
                    f'{" · watch tripped" if tripped else ""}</div></td>')
            rows.append(f"<tr><td>{pose} · {'watch and lift' if reaction == 'watch_lift' else 'no reaction'}</td>"
                        f"{''.join(cells)}</tr>")
    head = "".join(f"<th>{esc(LABELS[c])}</th>" for c in CONTROLLERS)
    return f'<div class="wrap"><table><tr><th>post at 340 mm/s</th>{head}</tr>{"".join(rows)}</table></div>'


def sweep_table(ledger: dict) -> str:
    rows = {r["key"]: r for r in ledger.get("sweep_rows") or []}
    definition = ledger["definition"]["sweep"]
    out = []
    for leg in definition["legs"]:
        for fraction in definition["fractions"]:
            label = f"{100 * fraction:g}%"
            jtc = rows.get(f"{leg}|{label}|jtc_deployed") or {}
            plain = rows.get(f"{leg}|{label}|plain") or {}
            m = jtc.get("metrics") or {}
            if not jtc:
                out.append(f'<tr><td>{esc(leg)}</td><td>{label}</td><td colspan="8" class="na">not run</td></tr>')
                continue
            ticks = m.get("leg_ticks")
            share = m.get("cap_share")
            short = ticks is not None and ticks <= 12
            cap_note = (f"{100 * share:.0f} %" if share is not None else "—")
            context = []
            if short:
                context.append(f"only {ticks} host ticks long")
            if share and share > 0:
                context.append(f"a drive at its torque cap {cap_note} of the leg")
            pm = (plain.get("metrics") or {}).get("command_mismatch_ticks")
            s1 = ('<td class="green">exact (0 ticks differ)</td>' if plain.get("passed") else
                  f'<td class="red">{fmt(pm)} ticks differ</td>')
            cells = []
            for run in ("soft_z_05", "soft_z_07", "cap_only"):
                row = rows.get(f"{leg}|{label}|{run}") or {}
                rm = row.get("metrics") or {}
                gate = (row.get("gates") or [{}])[0]
                css = "green" if row.get("passed") else ("yellow" if gate.get("measured") is None else "red")
                cells.append(f'<td class="{css}">{fmt(rm.get("tool_p95_outside_band_mm"), 2)} mm'
                             f'<div class="why">limit {fmt(gate.get("value"), 3)} mm · whole leg '
                             f'{fmt(rm.get("tool_p95_mm"), 2)} mm</div></td>')
            out.append(f"<tr><td>{esc(leg)}</td><td>{label}</td><td>{esc(definition['binding_joint'][leg])}</td>"
                       f"<td>{1000 * definition['durations_s'][leg][label]:.0f} ms"
                       f"<div class=\"why\">{ticks} ticks</div></td>"
                       f"<td>{fmt(m.get('tool_p95_mm'), 2)} mm<div class=\"why\">outside band "
                       f"{fmt(m.get('tool_p95_outside_band_mm'), 2)} mm</div></td>"
                       f"<td>{cap_note}{'<div class=\"why\">' + esc('; '.join(context)) + '</div>' if context else ''}"
                       f"</td>{s1}{''.join(cells)}</tr>")
    return ('<div class="wrap"><table><tr><th>leg</th><th>of rated</th><th>binding drive</th><th>duration</th>'
            "<th>JTC tool error p95 <code>tool_p95_mm</code></th><th>leg time any drive at its cap (JTC) "
            "<code>cap_share</code></th><th>S1 no-column parity</th><th>S2 soft z 50 %</th><th>S2 soft z 70 %</th>"
            "<th>S2 cap only</th></tr>" + "".join(out) + "</table></div>")


def what_changed(ledger: dict) -> str:
    continuity = ledger["summary"]["continuity"]
    mine, theirs = continuity["soft_z_03"], continuity["round_1_soft_z"]
    items = [
        "<li><b>Four controllers, not three:</b> soft z at 50 % and 70 % of the deployed stiffness, and <i>cap only</i> "
        "(the deployed gains, a lower torque cap on the vertical drives and wrist drive w1 from the band on). Round 1's "
        "soft z (30 %) is kept as <code>soft_z_03</code> on free space and the belt only; "
        "<code>soft_z_capped</code> is dropped (its cap never bound).</li>",
        "<li><b>A reach gate:</b> G1b (rests at most 2 mm higher than the JTC) and G2b (actually reaches the belt). A "
        "controller too soft to get there now fails for that reason instead of looking gentle.</li>",
        "<li><b>The real watch, and it lifts:</b> measured torque less the previous tick's feed-forward, less a "
        "10-tick baseline, judged while the reference moves, three ticks running; then hold 0.2 s and lift 30 mm at "
        "10 mm/s (round 1 froze the reference and never let go).</li>",
        "<li><b>Real grasp poses</b> R1-R3 from three real pick runs replace the synthetic P1-P3.</li>",
        "<li><b>The deployed lookahead:</b> every run is the layout controller with the bus-delay lookahead "
        "(5.75-12.75 ms per drive) and the secant, as the population's calibrated configs.</li>",
        "<li><b>A trajectory-speed sweep</b> from 25 % to 100 % of rated joint speed, and belts of 2.7 and 20 N/mm "
        "only (today's touch-off readings).</li>",
        f"<li><b>Continuity:</b> <code>soft_z_03</code> never touched the belt in {mine['never_touched']} of its "
        f"{mine['belt_rows']} belt rows (round 1's <code>soft_z</code>: {theirs['never_touched']} of "
        f"{theirs['belt_rows']}) and rests {fmt(mine['reach_error_mm_min'], 2)}-{fmt(mine['reach_error_mm_max'], 2)} "
        f"mm above its planned end in free space (round 1: {theirs['reach_error_mm_range'][0]:g}-"
        f"{theirs['reach_error_mm_range'][1]:g} mm). Different poses and the lookahead, so the counts are "
        "comparable in kind, not row for row.</li>",
    ]
    return "<h2>What changed since round 1</h2><ul>" + "".join(items) + "</ul>"


CSS = """:root{--bg:#fff;--ink:#1d2433;--muted:#5b6472;--line:#e5e7eb;--card:#f6f8fb;--accent:#2563eb;
--g:#dcfce7;--gi:#14532d;--y:#fef9c3;--yi:#713f12;--r:#fee2e2;--ri:#7f1d1d;--chart:#fff;--grid:#e5e7eb;--tick:#4b5563}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#0f1216;--ink:#e6e8eb;--muted:#9aa3ad;
--line:#2a2f36;--card:#161a20;--g:#14361f;--gi:#bbf7d0;--y:#3a3410;--yi:#fef08a;--r:#3f1616;--ri:#fecaca;--chart:#161a20;
--grid:#2a2f36;--tick:#c3c9d1}}
:root[data-theme=dark]{--bg:#0f1216;--ink:#e6e8eb;--muted:#9aa3ad;--line:#2a2f36;--card:#161a20;--g:#14361f;--gi:#bbf7d0;
--y:#3a3410;--yi:#fef08a;--r:#3f1616;--ri:#fecaca;--chart:#161a20;--grid:#2a2f36;--tick:#c3c9d1}
*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,sans-serif;margin:0}
main{max-width:1180px;margin:0 auto;padding:28px 16px 60px}h1{font-size:26px;margin:0 0 4px}
h2{margin-top:40px;border-top:1px solid var(--line);padding-top:20px}h3{margin-top:26px}.muted{color:var(--muted)}
.verdict{font-size:18px;font-weight:600;border-left:4px solid var(--accent);background:var(--card);padding:12px 16px;margin:16px 0}
figure{margin:12px 0}figure img{width:100%;border-radius:6px;border:1px solid var(--line);background:#fff}
video{width:100%;border-radius:6px;border:1px solid var(--line);background:#000;display:block}
figcaption{color:var(--muted);font-size:13px;margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}td,th{border:1px solid var(--line);padding:5px 7px;
text-align:left;vertical-align:top}.wrap{overflow-x:auto}.why{font-size:11.5px;opacity:.85}
td.green{background:var(--g);color:var(--gi)}td.yellow{background:var(--y);color:var(--yi)}td.red{background:var(--r);color:var(--ri)}
td.na{color:var(--muted)}code{font-size:12.5px}ul{padding-left:20px}li{margin:4px 0}
svg.chart{width:100%;min-width:720px;height:auto;background:var(--chart);border:1px solid var(--line);border-radius:6px}
svg.chart .grid{stroke:var(--grid);stroke-width:1}svg.chart .tick{fill:var(--tick);font-size:12px}
svg.chart .axis{fill:var(--tick);font-size:13px}svg.chart .ttl{fill:var(--ink);font-size:14px;font-weight:600}
svg.chart .rated{stroke:#b91c1c;stroke-width:1.6;stroke-dasharray:6 4}svg.chart .rated-l{fill:#b91c1c;font-size:12px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;margin:6px 0}.key{display:inline-flex;gap:6px;align-items:center}"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--media", type=Path, default=MEDIA)
    parser.add_argument("--no-ledger-update", action="store_true")
    args = parser.parse_args()
    from robot_controllers.bench.touch import read_traces

    ledger = json.loads(args.ledger.read_text())
    wanted = {r["key"] for r in ledger["rows"] if (r["scene"], r["speed_mm_s"], r["pose"]) in
              {("item_early", 100.0, "R2"), ("belt", 100.0, "R2"), ("post", 340.0, "R1"), ("free", 100.0, "R2")}}
    # fails loudly, naming the path, when the sidecar is missing or not this run's
    traces = read_traces(ledger, wanted)
    rows = ledger["rows"]
    index = index_rows(rows)
    generated = ledger["generated"]
    summary = ledger["summary"]
    media = args.media
    hero, gif, poster = media / "hero-touch.mp4", media / "hero-touch.gif", media / "hero-touch.jpg"
    pick_path = media / "hero-pick.json"
    pick = json.loads(pick_path.read_text()) if pick_path.exists() else None
    relative = f"media/{media.name}"

    head = summary["headline"]
    best = max(CONTROLLERS, key=lambda c: (head[c]["speed_mm_s"] or 0.0, -CONTROLLERS.index(c)))
    jtc = head["jtc_deployed"]

    def speed_text(value):
        return "no listed speed" if value is None else f"{value:g} mm/s"

    def g1_words(controller: str) -> str:
        """What the headline must say when a controller passes the headline's gates but not G1 (Codex audit,
        2026-12-02: "passes every gate" was wrong for soft z): the poses failing at its headline speed, and overall."""
        g1 = summary["g1"].get(controller) or {}
        if controller == "jtc_deployed" or not g1 or g1["passed"] == g1["total"]:
            return ""
        speed = head[controller]["speed_mm_s"]
        free = {(r["controller"], r["pose"]): r["metrics"]["tool_p95_mm"]
                for r in rows if r["scene"] == "free" and r["speed_mm_s"] == speed}
        poses = sorted(pose for (name, pose) in free if name == controller)
        failing = sum(1 for pose in poses if free[(controller, pose)] > 1.10 * free[("jtc_deployed", pose)])
        return (f", but fails the free-space tracking gate G1 at {failing} of {len(poses)} poses at that speed "
                f"({g1['total'] - g1['passed']} of {g1['total']} free rows overall: up to "
                f"{fmt(g1['worst_tool_p95_mm'], 2)} mm p95 against the JTC's "
                f"{fmt(summary['g1']['jtc_deployed']['worst_tool_p95_mm'], 2)} mm)")

    def stop_words(entry: dict) -> str:
        limit = entry["limiting"]
        if not limit:
            return "nothing up to 340 mm/s"
        drive = f" on the {DRIVE_WORDS.get(limit['drive'])} drive" if limit.get("drive") else ""
        return f"{limit['gate']} ({GATE_WORDS[limit['gate']]}) at {limit['speed_mm_s']:g} mm/s{drive}"

    if head[best]["speed_mm_s"] is None:
        calm = ("No controller passes every gate on all three real poses even at 10 mm/s; the JTC as deployed is "
                f"stopped by {stop_words(jtc)}. Simulation only, with the real watch and lift.")
    else:
        calm = (f"In simulation, {LABELS[best]} (<code>{best}</code>) passes the reach and contact gates up to a "
                f"{speed_text(head[best]['speed_mm_s'])} touch{g1_words(best)}."
                + ("" if best == "jtc_deployed" else
                   f" The deployed JTC passes every gate to {speed_text(jtc['speed_mm_s'])}.")
                + f" Going faster is stopped by {stop_words(head[best])}."
                + " Simulation only, with the real watch and lift.")
    sections = [
        "<h1>Five-bar touch ladder, round 2</h1>"
        f'<p class="muted">robot_controllers amendment 9 §9.11 · ledger <code>results/touch/results.json</code> run '
        f"{esc(generated['run_id'])} @ {esc(generated['commit'])}{' (dirty)' if generated['dirty'] else ''} · "
        f"robot_msgs {esc(generated['robot_msgs'])} · MuJoCo {esc(generated['mujoco'])} · {generated['date']} · "
        f"{generated['episodes']} touch + {generated['sweep_episodes']} sweep episodes, {generated['diverged']} "
        f"diverged, {generated['failed']} failed · simulation only, no hardware</p>",
        f'<div class="verdict">{calm}</div>',
        "<h2>How fast may each controller touch, and what stops it</h2>"
        "<p>The highest listed speed at which, at it and every slower speed and on all three real poses, the free "
        "descent rests within 2 mm of the JTC's height (G1b), the planned belt touch reaches the belt (G2b) with a "
        "first hit ≤ 30 N and every gear ≤ 0.6 × rated (G2), and an item 20 mm early is pressed with ≤ 30 N, every gear "
        "≤ rated and no drive ≥ 0.1 s at its torque cap (G3), the belt and item rows under the real watch and lift. "
        "Green: every speed to 340 mm/s; yellow: a lower speed; red: not even 10 mm/s.</p>" + headline_table(summary),
    ]
    if pick and hero.exists():
        sections.append(
            "<h2>One touch, every controller</h2>"
            f'<figure><video autoplay muted loop playsinline controls preload="auto" poster="data:image/jpeg;base64,'
            f'{base64.b64encode(poster.read_bytes()).decode()}">'
            f'<source type="video/mp4" src="data:video/mp4;base64,{base64.b64encode(hero.read_bytes()).decode()}">'
            f'<img alt="the hero touch as a GIF" src="{relative}/hero-touch.gif"></video>'
            f"<figcaption>{esc(pick['why'])} Rendered offscreen from the sim runs' logged drive angles on the bam_fb_v2 "
            "description's meshes; the plots under it are the logged contact force and the worst gear torque over its "
            f'rating; {pick["slowdown"]:g}x slow motion. <a href="{relative}/hero-touch.gif">GIF</a> · '
            f'<a href="{relative}/hero-touch.mp4">MP4</a></figcaption></figure>')
    sections.append(what_changed(ledger))
    sections.append(
        "<h2>The gearbox on an item 20 mm early</h2>"
        "<p>Worst gear load over the three poses, every controller on one axis, under the real watch and lift. Above "
        "the dashed line a gearbox carries more than its rating. Hover a point for the pose and each drive's load.</p>"
        + gear_svg(index)
        + "<h3>Early item on the 20 N/mm belt, worst over the poses</h3>" + early_item_table(index))
    for scene, stiffness, speed, pose, reaction, title, controllers in (
        ("item_early", 20.0, 100.0, "R2", "watch_lift", "Item 20 mm early, 20 N/mm, 100 mm/s, R2, watch and lift",
         CONTROLLERS),
        ("belt", 20.0, 100.0, "R2", "watch_lift", "Belt 20 N/mm, 100 mm/s, R2, watch and lift", CONTROLLERS),
        ("post", 100.0, 340.0, "R1", "watch_lift", "Post at 340 mm/s (100 N/mm), R1, watch and lift", CONTROLLERS),
        ("free", None, 100.0, "R2", "none", "Free space, 100 mm/s, R2 (aligned at the planned surface)",
         ALL_CONTROLLERS),
    ):
        sections.append(f"<h3>{esc(title)}</h3>" + figure(
            series_figure(index, traces, scene, stiffness, speed, pose, reaction, title, controllers),
            "Columns: the controllers on one shared time axis and shared scales. Rows: contact force, each drive's "
            "gear torque over its rated torque (signed; the solid lines are ±rated), the tool's z minus the "
            "reference's. Dashed grey: the watch's stop, after which it holds 0.2 s and lifts."))
    s = summary["sweep"]
    sections.append(
        "<h2>Trajectory-speed sweep: does it track like the JTC?</h2>"
        f"<p>Four legs (the bench's five-bar path and three 1 s moves between the real poses' hovers) time-scaled so "
        f"the binding drive peaks at 25-100 % of its rated speed (1920 °/s for j1, j2, c1; 1896 °/s for the wrist). "
        f"S1: with no column the commands equal the JTC's on every tick ({s['S1']['passed']} of {s['S1']['total']}). "
        "S2: outside the touch band at the leg's end (its last 25 mm) the tool error p95 stays within 10 % of the "
        "JTC's (" + "; ".join(f"{LABELS[r]} {v['passed']} of {v['total']}" for r, v in s["S2"].items())
        + "). At 75-100 % of rated a leg lasts only a few 50 Hz ticks and some drive sits at its torque cap for most "
        "of it, so its absolute error is large for every controller; the gates compare against the JTC on the same leg. "
        "<b>Read S2 with care:</b> before the band the columns carry the deployed gains, so every run's commands there "
        "are the JTC's and S2 can hardly fail; the whole-leg p95 under each S2 cell is the number that shows what the "
        "softening costs (it is in the band, where the leg ends).</p>" + sweep_table(ledger))
    sections.append("<h2>G1 and G1b: free space</h2><p>G1: tool p95 ≤ 1.10 × the JTC's at the same pose and speed. "
                    "G1b: resting height above the planned end ≤ the JTC's + 2 mm (the JTC itself rests a few mm "
                    "high: the arm's friction).</p>" + g1_table(index))
    sections.append("<h2>G4: a post strike at session speed</h2><p>Under the watch and lift: every gear under its "
                    "momentary limit, and the force under 5 N within 0.2 s of the watch's stop.</p>" + g4_table(index))
    sections.append(notes_html(ledger))
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Five-bar touch ladder</title><style>{CSS}</style>'
            f'</head><body><main>{"".join(sections)}</main></body></html>')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(args.out, f"{args.out.stat().st_size / 1e6:.2f} MB")
    for path in (hero, gif, poster):
        print(path, "ok" if path.exists() else "MISSING")
    if not args.no_ledger_update:
        ledger["outputs"] = {**ledger["outputs"], "report_html": str(args.out), "hero_video": str(hero)}
        text = json.dumps(ledger, separators=(",", ":"), allow_nan=False)
        args.ledger.write_text(text + "\n")


def notes_html(ledger: dict) -> str:
    definition = ledger["definition"]
    margins = definition["cap_only_margin_nm"]
    lookahead = definition["lookahead"]["ms"]
    items = [
        f"<li><b>cap only's cap:</b> gravity + {margins['j2']:g} N·m on j1/j2/c1 and + {margins['w1']:g} N·m on the "
        "wrist drive w1, ramped in over the 60 ms before the band top; its gains are the deployed ones.</li>",
        "<li><b>Soft z:</b> the vertical drives' stiffness drops to 50 / 70 % (damping to √ of it) over the same "
        "60 ms; the other drives keep the deployed gains.</li>",
        f"<li><b>Lookahead</b> per drive (j1 j2 c1 w1 w2 w3): {', '.join(f'{v:g}' for v in lookahead)} ms; layout "
        f"<code>{esc(definition['lookahead']['layout'])}</code>.</li>",
        "<li><b>The belt stays at the planned grasp tip</b> (round 1's meaning); the real runs' belts sat 7.6-9.7 mm "
        "lower, recorded per pose and not used.</li>",
        "<li>Contact law: F = K·depth + B·rate, B = 2·0.3·√(K·1.6 kg). Ratings: AD60 10:1 18 N·m (momentary 80); "
        "GIM4305-10 rated 1.05 N·m (stall 3.82).</li>",
        "<li>Angles: the real poses' joint angles are in the ledger's definition in degrees.</li>",
    ]
    return "<h2>Notes</h2><ul>" + "".join(items) + "</ul>"


if __name__ == "__main__":
    main()
