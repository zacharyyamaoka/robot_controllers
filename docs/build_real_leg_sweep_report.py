"""Build the real-leg speed sweep's HTML report from its ledger (docs/real_leg_sweep.md).

    python docs/build_real_leg_sweep_report.py [results/real_leg_sweep/results.json] [out.html]

Self-contained: inline SVG charts, no external scripts. Default output: the main checkout's
reports/real-leg-sweep-<date>.html.
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "results" / "real_leg_sweep" / "results.json"
MAIN_REPORTS = Path("/home/bam/robot_controllers/reports")
JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")
GROUP_WORDS = {"park_to_hover": "park → hover", "descent": "descent to grasp", "lift": "lift", "retreat": "retreat",
               "to_park": "back to park", "drop_turn": "drop turn", "ready_transfer": "READY transfer"}
RUN_WORDS = {"jtc_deployed": "(a) deployed trajectory controller", "plain": "(b) compliant input, no columns",
             "soft_z_07": "(c) compliant, soft z ×0.7 over the last 25 mm"}
COLOR = {"jtc_deployed": "var(--series-1)", "plain": "var(--series-2)", "soft_z_07": "var(--series-3)"}


def esc(value) -> str:
    return html.escape(str(value))


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def med(aggregate: dict, metric: str):
    return ((aggregate or {}).get(metric) or {}).get("median")


def p95(aggregate: dict, metric: str):
    return ((aggregate or {}).get(metric) or {}).get("p95")


class Axes:
    """A log-x (speed fraction), linear-y (mm) plot box."""

    def __init__(self, width, height, left, right, top, bottom, xs, ymax):
        self.w, self.h, self.l, self.r, self.t, self.b = width, height, left, right, top, bottom
        self.x0, self.x1 = math.log(min(xs)), math.log(max(xs))
        self.ymax = ymax

    def x(self, value):
        return self.l + (math.log(value) - self.x0) / (self.x1 - self.x0) * (self.w - self.l - self.r)

    def y(self, value):
        return self.h - self.b - value / self.ymax * (self.h - self.t - self.b)


def nice_max(value):
    for step in (1, 2, 2.5, 5, 10, 20, 25, 50):
        if value <= step:
            return step
    return math.ceil(value / 10) * 10


def frame(ax: Axes, xs, *, y_label: str, x_label: bool = True, ticks: int = 4, skip_x_labels=()) -> list[str]:
    out = []
    for i in range(ticks + 1):
        v = ax.ymax * i / ticks
        y = ax.y(v)
        out.append(f'<line x1="{ax.l}" x2="{ax.w - ax.r}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{ax.l - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{v:g}</text>')
    for v in xs:
        x = ax.x(v)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{ax.h - ax.b}" y2="{ax.h - ax.b + 4}" class="axis"/>')
        if v not in skip_x_labels:
            out.append(f'<text x="{x:.1f}" y="{ax.h - ax.b + 17}" class="tick" text-anchor="middle">{v:g}×</text>')
    out.append(f'<line x1="{ax.l}" x2="{ax.w - ax.r}" y1="{ax.h - ax.b}" y2="{ax.h - ax.b}" class="axis"/>')
    if y_label:
        out.append(f'<text x="{ax.l - 40}" y="{ax.t + (ax.h - ax.t - ax.b) / 2:.0f}" class="label" text-anchor="middle" '
                   f'transform="rotate(-90 {ax.l - 40} {ax.t + (ax.h - ax.t - ax.b) / 2:.0f})">{esc(y_label)}</text>')
    if x_label:
        out.append(f'<text x="{(ax.l + ax.w - ax.r) / 2:.0f}" y="{ax.h - 4}" class="label" text-anchor="middle">'
                   "speed, × the speed the leg was flown at (log scale)</text>")
    return out


def series(ax: Axes, points, color, *, dashed=False, hollow=False, title="", width=2) -> list[str]:
    pts = [(x, y) for x, y, *_ in points if y is not None]
    if not pts:
        return []
    out = []
    if not hollow:
        path = " ".join(f"{'M' if i == 0 else 'L'}{ax.x(x):.1f},{ax.y(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
                   f'{"stroke-dasharray=\"6 4\"" if dashed else ""} stroke-linejoin="round"/>')
    for x, y, *rest in points:
        if y is None:
            continue
        note = rest[0] if rest else ""
        r = 5 if hollow else 4
        fill = "var(--surface-1)" if (hollow or dashed) else color
        out.append(f'<circle cx="{ax.x(x):.1f}" cy="{ax.y(y):.1f}" r="{r}" fill="{fill}" stroke="{color}" '
                   f'stroke-width="2" class="pt"><title>{esc(title)} at {x:g}×: {y:.2f} mm{esc(note)}</title></circle>')
    return out


def reference(ax: Axes, value, text, *, below=False, right=False) -> list[str]:
    y = ax.y(value)
    ty = y + 14 if below else y - 6
    x, anchor = (ax.w - ax.r - 4, "end") if right else (ax.l + 6, "start")
    return [f'<line x1="{ax.l}" x2="{ax.w - ax.r}" y1="{y:.1f}" y2="{y:.1f}" class="ref"/>',
            f'<text x="{x}" y="{ty:.1f}" class="reflabel" text-anchor="{anchor}">{esc(text)}</text>']


def end_label(ax: Axes, x, y, text, color, dy=0) -> str:
    return (f'<text x="{ax.x(x) + 9:.1f}" y="{ax.y(y) + 4 + dy:.1f}" class="direct" fill="var(--text-primary)">'
            f'<tspan fill="{color}">●</tspan> {esc(text)}</text>')


def spread_labels(entries, min_gap=14):
    """[(y_px, ...)] -> pixel offsets so end labels do not collide."""
    order = sorted(range(len(entries)), key=lambda i: entries[i])
    placed, offsets = [], [0.0] * len(entries)
    for i in order:
        y = entries[i]
        if placed and y < placed[-1] + min_gap:
            y = placed[-1] + min_gap
        offsets[i] = y - entries[i]
        placed.append(y)
    return offsets


def main_chart(summary, fractions, real_rms, real_stop) -> str:
    by = summary["by_fraction"]
    lines = []
    for run in ("jtc_deployed", "plain", "soft_z_07"):
        rms = [(f, med(by.get(f"{f:g}", {}).get(run), "claw_rms_mm"),
                f" (median of {by.get(f'{f:g}', {}).get(run, {}).get('n_clean', 0)} legs)") for f in fractions]
        stop = [(f, med(by.get(f"{f:g}", {}).get(run), "claw_stop_mm"),
                 f" (median of {by.get(f'{f:g}', {}).get(run, {}).get('n_clean', 0)} legs)") for f in fractions]
        lines.append((run, rms, stop))
    values = [y for _, a, b in lines for _, y, _ in a + b if y is not None] + [real_rms, real_stop]
    ax = Axes(860, 400, 64, 300, 20, 44, fractions, nice_max(max(values) * 1.1))
    out = [f'<svg viewBox="0 0 {ax.w} {ax.h}" role="img" aria-label="Claw-centre error against speed fraction" '
           'class="chart">']
    out += frame(ax, fractions, y_label="claw-centre error, mm (median over legs)")
    # the real arm's two medians: dotted lines across, labelled in the end-label column with the series so the
    # labels never sit on a data line
    labels = []
    for value, text in ((real_rms, f"real arm, in motion (RMS): {real_rms:.2f} mm"),
                        (real_stop, f"real arm, at the stop: {real_stop:.2f} mm")):
        y = ax.y(value)
        out.append(f'<line x1="{ax.l}" x2="{ax.w - ax.r}" y1="{y:.1f}" y2="{y:.1f}" class="ref"/>')
        labels.append((y, fractions[-1], value, text, "var(--ref)"))
    for run, rms, stop in lines:
        color = COLOR[run]
        if run == "plain":
            out += series(ax, rms, color, hollow=True, title=RUN_WORDS[run] + ", in motion RMS")
            continue
        out += series(ax, rms, color, title=RUN_WORDS[run] + ", in motion RMS")
        out += series(ax, stop, color, dashed=True, title=RUN_WORDS[run] + ", 0.3 s after the stop")
        last = [p for p in rms if p[1] is not None][-1]
        last_stop = [p for p in stop if p[1] is not None][-1]
        name = "(a) deployed" if run == "jtc_deployed" else "(c) soft z, descents"
        labels.append((ax.y(last[1]), last[0], last[1], f"{name}: in motion", color))
        labels.append((ax.y(last_stop[1]), last_stop[0], last_stop[1], f"{name}: at the stop (dashed)", color))
    labels.append((ax.y([p for p in lines[1][1] if p[1] is not None][-1][1]) + 1, fractions[-1],
                   [p for p in lines[1][1] if p[1] is not None][-1][1], "(b) no columns: on top of (a)", COLOR["plain"]))
    offsets = spread_labels([entry[0] for entry in labels])
    for (ypx, x, y, text, color), dy in zip(labels, offsets, strict=True):
        out.append(end_label(ax, x, y, text, color, dy))
    out.append("</svg>")
    return "\n".join(out)


def group_charts(summary, fractions, track) -> str:
    by_group = summary["by_fraction_group"]
    groups = [g for g in GROUP_WORDS if any(g in by_group.get(f"{f:g}", {}).get("jtc_deployed", {}) for f in fractions)]
    values = []
    for f in fractions:
        for run in ("jtc_deployed", "soft_z_07"):
            for g in groups:
                agg = by_group.get(f"{f:g}", {}).get(run, {}).get(g)
                for metric in ("claw_rms_mm", "claw_stop_mm"):
                    if med(agg, metric) is not None:
                        values.append(med(agg, metric))
    for g in groups:
        real = (track.get("per_group") or {}).get(g) or {}
        values += [v for v in (real.get("real_tcp_rms_mm_median"), real.get("real_tcp_end_mm_median")) if v]
    ymax = nice_max(max(values) * 1.1)
    panels = []
    for g in groups:
        ax = Axes(300, 236, 30, 14, 42, 36, fractions, ymax)
        out = [f'<svg viewBox="0 0 {ax.w} {ax.h}" role="img" aria-label="{esc(GROUP_WORDS[g])}" class="panel">']
        out += frame(ax, fractions, y_label="", x_label=False, skip_x_labels=(0.75, 1.5))
        real = (track.get("per_group") or {}).get(g) or {}
        # the real arm's medians as unlabelled dotted lines; their values go in the caption under the title,
        # so the labels never sit on the data or on each other
        real_bits = []
        for key, word in (("real_tcp_rms_mm_median", "RMS"), ("real_tcp_end_mm_median", "stop")):
            if real.get(key) is not None:
                y = ax.y(real[key])
                out.append(f'<line x1="{ax.l}" x2="{ax.w - ax.r}" y1="{y:.1f}" y2="{y:.1f}" class="ref"/>')
                real_bits.append(f"{word} {real[key]:.1f}")
        if real_bits:
            out.append(f'<text x="8" y="32" class="reflabel">real arm at 1× (dotted): {esc(", ".join(real_bits))} mm'
                       "</text>")
        n = None
        for run in ("jtc_deployed", "soft_z_07"):
            rms, stop = [], []
            for f in fractions:
                agg = by_group.get(f"{f:g}", {}).get(run, {}).get(g)
                if agg is None:
                    continue
                n = agg["n"]
                flagged = agg["n"] - agg["n_clean"]
                note = f" ({agg['n_clean']} of {agg['n']} legs" + (f"; {flagged} flagged, left out" if flagged else "") + ")"
                rms.append((f, med(agg, "claw_rms_mm"), note))
                stop.append((f, med(agg, "claw_stop_mm"), note))
            if rms:
                out += series(ax, rms, COLOR[run], title=RUN_WORDS[run] + ", in motion RMS")
                out += series(ax, stop, COLOR[run], dashed=True, title=RUN_WORDS[run] + ", at the stop")
        out.append(f'<text x="8" y="16" class="ptitle">{esc(GROUP_WORDS[g])} <tspan class="muted">'
                   f'({esc(g)}, {n} legs; mm)</tspan></text>')
        out.append("</svg>")
        panels.append("\n".join(out))
    return '<div class="grid3">' + "\n".join(f"<div>{p}</div>" for p in panels) + "</div>"


def table(head, rows, cls="") -> str:
    out = [f'<div class="tablewrap"><table class="{cls}"><thead><tr>']
    out += [f"<th>{h}</th>" for h in head]
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def build(ledger: dict) -> str:
    summary = ledger["summary"]
    rows = ledger["rows"]
    fractions = [float(f) for f in ledger["definition"]["fractions"] if f"{float(f):g}" in summary["by_fraction"]]
    track = summary["g_track"]
    parity = summary["g_parity"]
    band = summary["g_band"]
    peaks = summary["peak_pct_rated"]
    by = summary["by_fraction"]
    gen = ledger["generated"]
    legs = ledger["legs"]
    real_rms = track["real_tcp_rms_mm_median"] or track["real_tcp_rms_mm_median_all_129"]
    real_stop = track["real_tcp_end_mm_median"] or track["real_tcp_end_mm_median_all_129"]
    a1 = by.get("1", {}).get("jtc_deployed", {})
    a01 = by.get("0.1", {}).get("jtc_deployed", {})
    a2 = by.get("2", {}).get("jtc_deployed", {})

    # the lead: one calm sentence
    lead = (f"In the twin, the deployed trajectory controller tracks today's real pick legs to a median "
            f"{fmt(track['bench_claw_rms_mm_median'])} mm at the claw while moving (real arm: {fmt(real_rms)} mm) and "
            f"barely changes from 0.1× to 2× the flown speed ({fmt(med(a01, 'claw_rms_mm'))} → "
            f"{fmt(med(a2, 'claw_rms_mm'))} mm), because most of the error is a resting offset the controller holds "
            f"even when still ({fmt(track['bench_claw_stop_mm_median'])} mm 0.3 s after the stop, real arm "
            f"{fmt(real_stop)} mm); the compliant input with no columns commands exactly the same "
            f"({parity['all']['passed']} of {parity['all']['total']} legs × speeds).")

    # headline table
    head_rows = []
    for f in fractions:
        k = f"{f:g}"
        a = by.get(k, {}).get("jtc_deployed", {})
        c = by.get(k, {}).get("soft_z_07", {})
        pk = peaks.get(k, {})
        binding = max(JOINTS, key=lambda j: pk.get(j, {}).get("max") or 0)
        head_rows.append([
            f"<b>{f:g}×</b>",
            f"{fmt(med(a, 'claw_rms_mm'))} / {fmt(p95(a, 'claw_rms_mm'))}",
            f"{fmt(med(a, 'tool_p95_mm'))} / {fmt(p95(a, 'tool_p95_mm'))}",
            fmt(med(a, "claw_stop_mm")),
            fmt(med(a, "joint_p95_deg_max"), 3),
            f"{parity.get(k, {}).get('passed')} / {parity.get(k, {}).get('total')}",
            f"{fmt(med(c, 'outside_band_p95_mm'))} (a: {fmt(med(by.get(k, {}).get('jtc_deployed', {}), 'outside_band_p95_mm'))})",
            f"{fmt(band.get(k, {}).get('inside_band_p95_mm_median', {}).get('soft_z_07'))} "
            f"(a: {fmt(band.get(k, {}).get('inside_band_p95_mm_median', {}).get('jtc_deployed'))})",
            f"{band.get(k, {}).get('passed')} / {band.get(k, {}).get('total')}",
            f"{fmt(pk.get(binding, {}).get('max'), 1)} % ({binding})",
            f"{a.get('n_clean', 0)} of {a.get('n', 0)}",
        ])
    headline = table(["speed", "(a) claw RMS in motion, mm<br><small>median / p95 over legs</small>",
                      "(a) tool-site p95 in motion, mm<br><small>median / p95</small>",
                      "(a) claw error 0.3 s after stop, mm<br><small>median</small>",
                      "(a) worst joint p95, °<br><small>median</small>",
                      "(b) exact command parity<br><small>legs passing</small>",
                      "(c) tool p95 outside band, mm<br><small>median, descents</small>",
                      "(c) tool p95 inside band, mm<br><small>median, descents</small>",
                      "(c) within 10 % of (a) outside band<br><small>G-band, legs</small>",
                      "peak joint speed<br><small>max over legs, % of rated</small>",
                      "(a) legs in medians<br><small>unflagged of all</small>"], head_rows, "num")

    # peak speed table
    peak_rows = []
    for f in fractions:
        k = f"{f:g}"
        peak_rows.append([f"<b>{f:g}×</b>"] + [f"{fmt(peaks[k][j]['median'], 2)} / {fmt(peaks[k][j]['max'], 1)}"
                                                for j in JOINTS])
    peak_table = table(["speed"] + [f"{j}<br><small>median / max %</small>" for j in JOINTS], peak_rows, "num")

    # flags
    flag_rows = []
    for f in fractions:
        k = f"{f:g}"
        for run in ("jtc_deployed", "plain", "soft_z_07"):
            sub = [r for r in rows if "error" not in r and r["fraction"] == f and r["controller"] == run]
            if not sub:
                continue
            sat = [r for r in sub if r["flags"]["saturated"]]
            short = [r for r in sub if r["flags"]["too_short"]]
            div = [r for r in sub if r["flags"]["diverged"]]

            def kinds(items):
                counts = {}
                for r in items:
                    counts[r["kind"]] = counts.get(r["kind"], 0) + 1
                return ", ".join(f"{GROUP_WORDS[g]} {n}" for g, n in sorted(counts.items(), key=lambda kv: -kv[1])) or "—"

            caps = {}
            for r in sat:
                share = r["metrics"].get("cap_share_by_joint") or {}
                if share:
                    j = max(share, key=share.get)
                    caps[j] = caps.get(j, 0) + 1
            flag_rows.append([f"{f:g}×", esc(RUN_WORDS[run]), f"{len(sat)} of {len(sub)}", kinds(sat),
                              ", ".join(f"{j} {n}" for j, n in caps.items()) or "—", f"{len(short)}", kinds(short),
                              f"{len(div)}"])
    flag_table = table(["speed", "controller", "saturated<br><small>&gt; 5 % of the leg at a torque cap</small>",
                        "saturated legs by group", "drive most at its cap", "too short<br><small>&lt; 10 ticks</small>",
                        "too-short legs by group", "diverged"], flag_rows)

    # G-band
    band_rows = []
    for f in fractions:
        k = f"{f:g}"
        b = band.get(k, {})
        band_rows.append([f"{f:g}×", f"{b.get('passed')} / {b.get('total')}", fmt(b.get("worst_ratio"), 3),
                          fmt(b.get("inside_band_p95_mm_median", {}).get("jtc_deployed")),
                          fmt(b.get("inside_band_p95_mm_median", {}).get("soft_z_07")),
                          fmt(b.get("rest_above_plan_mm_median", {}).get("jtc_deployed")),
                          fmt(b.get("rest_above_plan_mm_median", {}).get("soft_z_07"))])
    band_table = table(["speed", "G-band passed<br><small>(c) outside-band p95 ≤ 1.10 × (a)'s</small>",
                        "worst (c)/(a) ratio", "(a) inside band p95, mm", "(c) inside band p95, mm",
                        "(a) rests above plan, mm", "(c) rests above plan, mm"], band_rows, "num")

    # G-track by group
    track_rows = [["all replayed", track["legs_clean"], fmt(track["bench_claw_rms_mm_median"]), fmt(real_rms),
                   fmt(track["bench_claw_stop_mm_median"]), fmt(real_stop)]]
    for g, entry in (track.get("per_group") or {}).items():
        track_rows.append([f"{esc(GROUP_WORDS[g])} <small class='muted'>({esc(g)})</small>", entry["legs"],
                           fmt(entry["bench_claw_rms_mm_median"]), fmt(entry["real_tcp_rms_mm_median"]),
                           fmt(entry["bench_claw_stop_mm_median"]), fmt(entry["real_tcp_end_mm_median"])])
    track_table = table(["legs", "n", "twin (a) claw RMS in motion, mm", "real arm TCP RMS, mm",
                         "twin (a) claw error 0.3 s after stop, mm", "real arm TCP error at the last tick, mm"],
                        track_rows, "num")

    dropped = legs["dropped"]
    dropped_text = ("none: every leg converted and replayed" if not dropped else
                    "; ".join(f"{esc(d['run'])}/{esc(d['move_key'])}: {esc(d['reason'])}" for d in dropped))
    episodes = gen.get("episodes")
    errors = summary.get("errors") or []
    by_group_counts = ", ".join(f"{GROUP_WORDS[g]} {n}" for g, n in legs["by_group"].items() if n)

    css = """
:root { color-scheme: light; --surface-0:#f6f5f2; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --text-muted:#76756f; --grid:#e4e3de; --axis:#b9b8b1; --ref:#8a8980; --series-1:#2a78d6; --series-2:#eb6834;
  --series-3:#1baf7a; --border:#e4e3de; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --surface-0:#111110;
  --surface-1:#1a1a19; --text-primary:#f0efec; --text-secondary:#c3c2b7; --text-muted:#9a998f; --grid:#2c2c2a;
  --axis:#4a4a46; --ref:#8f8e85; --series-1:#3987e5; --series-2:#d95926; --series-3:#199e70; --border:#2c2c2a; } }
:root[data-theme="dark"] { color-scheme: dark; --surface-0:#111110; --surface-1:#1a1a19; --text-primary:#f0efec;
  --text-secondary:#c3c2b7; --text-muted:#9a998f; --grid:#2c2c2a; --axis:#4a4a46; --ref:#8f8e85; --series-1:#3987e5;
  --series-2:#d95926; --series-3:#199e70; --border:#2c2c2a; }
* { box-sizing: border-box; }
body { margin:0; background:var(--surface-0); color:var(--text-primary);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 60px; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 34px 0 6px; }
.lead { font-size: 18px; line-height: 1.45; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 10px; padding: 16px 18px; margin: 16px 0; }
.muted, small { color: var(--text-secondary); } p { max-width: 900px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px; overflow-x: auto; }
.chart { min-width: 760px; }
svg { width: 100%; height: auto; display: block; font-family: inherit; }
.grid { stroke: var(--grid); stroke-width: 1; } .axis { stroke: var(--axis); stroke-width: 1; }
.ref { stroke: var(--ref); stroke-width: 1.5; stroke-dasharray: 2 3; }
.tick { fill: var(--text-secondary); font-size: 12px; } .label { fill: var(--text-secondary); font-size: 13px; }
.reflabel { fill: var(--text-secondary); font-size: 12px; } .direct { font-size: 13px; }
.ptitle { fill: var(--text-primary); font-size: 13px; font-weight: 600; } .ptitle .muted { fill: var(--text-secondary); font-weight: 400; }
.pt:hover { stroke-width: 4; }
.grid3 { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 10px; }
.grid3 > div { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 6px; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; margin: 8px 0; color: var(--text-secondary); }
.legend span b { display:inline-block; width: 22px; height: 0; border-top: 2px solid; vertical-align: middle; margin-right: 5px; }
.tablewrap { overflow-x: auto; background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { font-weight: 600; background: var(--surface-1); } table.num td { font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: none; } code { font-size: 12.5px; overflow-wrap: anywhere; }
ul { padding-left: 20px; } li { margin: 3px 0; }
"""
    legend = ('<div class="legend">'
              f'<span><b style="border-color:var(--series-1)"></b>{esc(RUN_WORDS["jtc_deployed"])}</span>'
              f'<span><b style="border-color:var(--series-2);border-top-style:dotted"></b>{esc(RUN_WORDS["plain"])} '
              '(hollow rings)</span>'
              f'<span><b style="border-color:var(--series-3)"></b>{esc(RUN_WORDS["soft_z_07"])} (descent legs only)</span>'
              '<span><b style="border-color:var(--text-secondary);border-top-style:dashed"></b>dashed: 0.3 s after the '
              'stop</span><span><b style="border-color:var(--ref);border-top-style:dotted"></b>grey dotted: the real '
              'arm, same legs</span></div>')

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Real-leg speed sweep</title><style>{css}</style></head>
<body><main>
<h1>Real-leg speed sweep <span class="muted" style="font-weight:400">— five-bar twin, sim only</span></h1>
<div class="muted">run <code>{esc(gen.get('run_id'))}</code> · commit <code>{esc(gen.get('commit'))}</code> ·
{episodes} episodes · {legs['replayed']} of {legs['dataset_total']} real legs · {esc(gen.get('date'))} ·
wall {fmt((gen.get('wall_s') or 0) / 60, 1)} min</div>

<div class="lead">{lead}</div>

<h2>Claw-centre error against speed</h2>
<p class="muted">Median over legs at each speed (flagged legs left out: see "What saturated or was too short").
Hover a point for its value and leg count. 1× = the speed the leg was flown at on the real arm today.</p>
{legend}
<div class="card">{main_chart(summary, fractions, real_rms, real_stop)}</div>

<h2>Headline table</h2>
{headline}

<h2>By leg group</h2>
<p class="muted">Same axes in every panel: (a) blue, (c) green on descents; solid = in motion (RMS), dashed = 0.3 s
after the stop; grey dotted = the real arm's medians for that group (TCP RMS and the last-tick error, legs at 1×).</p>
{group_charts(summary, fractions, track)}

<h2>G-parity: the compliant input with no columns commands exactly what the plain leg does</h2>
<p><b>{parity['all']['passed']} of {parity['all']['total']}</b> leg × speed pairs: every ServoCommand field (position,
velocity, feed-forward, stiffness, damping, max effort) equal at every host tick (<code>command_mismatch_ticks</code> = 0).
Per speed: {", ".join(f"{k}× {v['passed']}/{v['total']}" for k, v in parity.items() if k != 'all')}.</p>

<h2>G-track: the twin beside the real arm at 1×</h2>
{track_table}
<p class="muted">Not the same ruler, so read it as a comparison: the real numbers are the claw TCP through
<code>full_arm_pan.fk</code> against the command as sent, over the whole leg including its settle, ending at the last
logged tick; the twin's are the same claw point (bench tool site + a fitted 86.7 mm hand offset) in motion and 0.3 s
after the end. Real arm on all 129 legs: {track['real_tcp_rms_mm_median_all_129']} mm RMS, {track['real_tcp_end_mm_median_all_129']} mm at the end.</p>

<h2>G-band: soft z over the last 25 mm of the descents</h2>
{band_table}
<p class="muted">Free space (no belt): the band changes only the stiffness of the lever-rule joints, so inside it
(c) sags further from its reference and rests higher above the planned end than (a).</p>

<h2>Peak joint speed as % of rated, per speed</h2>
<p class="muted">Each joint's peak |Δq/Δt| over consecutive command samples (the dataset's rule) × the speed factor,
÷ rated (1920 °/s j1, j2, c1; 1896 °/s w1-w3). Median / max over the {legs['replayed']} legs.</p>
{peak_table}

<h2>What saturated or was too short</h2>
{flag_table}

<h2>What was run</h2>
<ul>
<li><b>Legs:</b> {legs['replayed']} of {legs['dataset_total']} ({by_group_counts}); dropped: {dropped_text}.
Source: the four named runs of <code>/archive/datasets/three_gates/pick_leg_tracking_1202/part1_real_legs.json</code>;
commands read from each run folder (as-sent J2, C1; J1 target; wrist command through the run's homed map) and converted
to the bench (j2 = J2 − 90°, c1 = C1 − 137.4586°).</li>
<li><b>Controllers:</b> all through <code>LayoutController</code> with the calibrated bus-delay lookahead (5.75, 12.5,
12.75, 5.25, 5.5, 5.5 ms), deployed board gains, 50 Hz host, seed 0, the leg + 0.5 s.</li>
<li><b>Flags:</b> saturated = a drive at its torque cap for more than 5 % of the leg; too short = fewer than 10 host
ticks; both kept in the ledger and out of the medians.</li>
<li><b>Failed groups:</b> {len(errors)}.</li>
<li>Definition: <code>docs/real_leg_sweep.md</code> (frozen before the run). Ledger:
<code>results/real_leg_sweep/results.json</code>. Rows stream: <code>{esc(gen.get('stream') or f"results/real_leg_sweep/runs/{gen.get('run_id')}/rows.{gen.get('stage') or 'full'}.jsonl")}</code>
(git-ignored). Run on <code>{esc(gen.get('host'))}</code>, {gen.get('workers')} workers, Python {esc(gen.get('python'))},
{fmt((gen.get('wall_s') or 0) / 60, 1)} min wall.</li>
</ul>
</main></body></html>
"""


def main(argv: list[str]) -> int:
    ledger_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_LEDGER
    ledger = json.loads(ledger_path.read_text())
    date = ledger["generated"].get("date") or "undated"
    out = Path(argv[2]) if len(argv) > 2 else MAIN_REPORTS / f"real-leg-sweep-{date}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(ledger))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
