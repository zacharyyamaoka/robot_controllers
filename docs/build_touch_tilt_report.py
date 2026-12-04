"""The tilted-hand touch report: one self-contained HTML page from results/touch_tilt/.

    uv run --frozen python docs/build_touch_tilt_report.py

Reads rows.jsonl (the contact runs), static.json (+ flip/static.json, the lever screen) and summary.json
(docs/touch_tilt_findings.py). The four comparison traces are simulated once and cached in traces.npz.
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
import touch_tilt_findings as findings  # noqa: E402

RESULTS = ROOT / "results/touch_tilt"
OUT = Path("/home/bam/robot_controllers/reports/touch-tilt-2026-12-03.html")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
POSE_COLORS = {"R1": "#257de0", "R2": "#f47230", "R3": "#00b894"}
COMPARE = (("R2", "R2~t+10"), ("R3", "R3~t+30"))


def png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def style(ax) -> None:
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2)


def rows() -> list[dict]:
    return findings.load()


def tilt_of(pose: str) -> tuple[str, str | None, float, bool]:
    if "~" not in pose:
        return pose, None, 0.0, False
    base, rest = pose.split("~")
    return base, rest[0], float(rest[1:].rstrip("f")), rest.endswith("f")


def chart_safe_speed(summary: dict) -> str:
    best = {b: (b, summary[b]["safe_speed_mm_s"] or 0) for b in ("R1", "R2", "R3")}  # ties keep no tilt
    for pose, s in summary.items():
        base = pose.split("~")[0]
        speed = s["safe_speed_mm_s"] or 0
        if speed > best[base][1]:
            best[base] = (pose, speed)  # noqa
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    groups = ("Today (no tilt)", "Every pose +10° (one rule)", "Best tilt per pose")
    width = 0.26
    for i, base in enumerate(("R1", "R2", "R3")):
        values = [summary[base]["safe_speed_mm_s"] or 0, summary[f"{base}~t+10"]["safe_speed_mm_s"] or 0,
                  best[base][1]]
        for k, value in enumerate(values):
            x = k + (i - 1) * width
            ax.bar(x, value, width * 0.9, color=POSE_COLORS[base], label=base if k == 0 else None)
            label = best[base][0] if k == 2 else ""
            ax.text(x, value + 4, f"{value:g}" + (f"\n{label}" if label and label != base else ""), ha="center",
                    va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(3), groups)
    ax.set_ylabel("highest safe touch speed (mm/s)")
    ax.set_ylim(0, 260)
    ax.legend(frameon=False, ncols=3, loc="upper left")
    style(ax)
    return png(fig)


def chart_load_vs_tilt(all_rows: list[dict]) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, base in zip(axes, ("R1", "R2", "R3")):
        for scene, mark in (("belt", "o-"), ("item_early", "s--")):
            for flip in (False, True):
                points = []
                for r in all_rows:
                    b, axis, deg, f = tilt_of(r["pose"])
                    if b != base or r["scene"] != scene or r["speed_mm_s"] != 100.0 or r.get("failed"):
                        continue
                    if axis not in (None, "t") or f != flip:
                        continue
                    wrist = max(r["metrics"][f"gear_load_ratio.{d}"] for d in ("w1", "w2", "w3"))
                    points.append((deg, wrist))
                if not points:
                    continue
                points.sort()
                x, y = zip(*points)
                label = f"{'belt' if scene == 'belt' else 'item 20 mm early'}{' (claw flipped)' if flip else ''}"
                ax.plot(x, np.minimum(y, 1.6), mark, ms=4, lw=1.4, color=POSE_COLORS[base],
                        alpha=1.0 if not flip else 0.45, label=label)
        ax.axhline(0.6, color="#c0392b", lw=1, ls=":")
        ax.axhline(1.0, color="#c0392b", lw=1, ls="-.")
        ax.set_title(f"{base}", color=INK)
        style(ax)
    axes[0].set_ylabel("worst wrist gear load at 100 mm/s\n(1.0 = rated 1.05 N·m)")
    axes[0].text(-29, 0.62, "belt gate 0.6", fontsize=7, color="#c0392b")
    axes[0].text(-29, 1.02, "item gate 1.0", fontsize=7, color="#c0392b")
    axes[1].legend(frameon=False, fontsize=7, loc="upper center")
    fig.supxlabel("lean about the tangential axis (°); + = wrist end leans outward, away from the base", fontsize=9, y=-0.06,
                  color=INK2)
    return png(fig)


def compare_traces() -> dict:
    cache = RESULTS / "traces.npz"
    if cache.exists():
        return dict(np.load(cache, allow_pickle=True))
    from robot_controllers.bench import touch_explore, touch_tilt
    from robot_controllers.bench.touch_explore import ExploreEpisode

    out = {}
    for pair in COMPARE:
        for pose in pair:
            touch_tilt.register(pose)
            episode = ExploreEpisode("stiff_today", "rigid_body", "cruise", "belt", 100.0, pose, "watch_lift")
            log, plant = touch_explore.run_explore_episode(episode)
            arrays = touch_explore.trace_arrays(episode, log, plant, 1000.0)
            for key in ("time_ms", "force_n", "gear_load", "tip_height_mm"):
                out[f"{pose}|{key}"] = arrays[key]
    np.savez(cache, **out)
    return out


def chart_traces(traces: dict) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.2), sharex=True)
    for col, (base, tilted) in enumerate(COMPARE):
        for pose, ls in ((base, "-"), (tilted, "--")):
            t = traces[f"{pose}|time_ms"]
            axes[0, col].plot(t, traces[f"{pose}|force_n"], ls, color=INK, lw=1.3,
                              label=f"{pose} {'(today)' if pose == base else '(tilted)'}")
            load = traces[f"{pose}|gear_load"]
            for j, drive, color in ((3, "w1", "#f2a600"), (4, "w2", "#ee7fac")):
                axes[1, col].plot(t, load[:, j], ls, color=color, lw=1.3, label=f"{drive} {pose}")
        axes[1, col].axhline(0.6, color="#c0392b", lw=1, ls=":")
        axes[0, col].set_title(f"{base} belt touch, 100 mm/s: today vs {tilted}", color=INK, fontsize=10)
        axes[0, col].legend(frameon=False, fontsize=8)
        axes[1, col].legend(frameon=False, fontsize=7, ncols=2)
        axes[1, col].set_xlabel("time from planned contact (ms)")
        axes[1, col].set_xlim(-50, 400)
        for ax in axes[:, col]:
            style(ax)
    axes[0, 0].set_ylabel("contact force (N)")
    axes[1, 0].set_ylabel("wrist gear load (× rating)")
    return png(fig)


def chart_lean() -> str:
    """To scale: the tip, and the tool site (on the wrist side), in the radial-vertical plane, today vs tilted."""
    from robot_controllers.bench import touch, touch_tilt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, (base, tilted) in zip(axes, (("R1", "R1~t+10"), ("R2", "R2~t+10"), ("R3", "R3~t+30"))):
        for pose, ls in ((base, "-"), (tilted, "--")):
            touch_tilt.register(pose)
            q = touch.touch_pose(pose).grasp_q
            tip = touch_tilt.tip_centre(q)
            site, _ = touch._posed_site(q)
            radial = touch_tilt.horizontal_axes(base)["r"]
            dx, dz = 1000 * float((site - tip) @ radial), 1000 * float(site[2] - tip[2])
            ax.plot([0, dx], [0, dz], ls, color=POSE_COLORS[base], lw=2.5, marker="o",
                    label=f"{pose}: wrist end {dx:+.0f} mm radial")
        ax.add_patch(plt.Rectangle((-60, -25), 120, 15, color="#ddd"))
        ax.text(0, -20, "belt", ha="center", fontsize=8, color=INK2)
        ax.annotate("toward robot base", xy=(-55, 40), xytext=(-20, 40), fontsize=7, color=INK2,
                    arrowprops={"arrowstyle": "->", "color": INK2}, va="center")
        ax.set_aspect("equal")
        ax.set_xlim(-60, 60)
        ax.set_ylim(-25, 170)
        ax.set_xlabel("radial offset from the fingertip (mm)")
        ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.9))
        style(ax)
    axes[0].set_ylabel("height above the fingertip (mm)")
    return png(fig)


def table(summary: dict, static: dict) -> str:
    out = ["<table><tr><th>pose</th><th>safe speed</th><th>limited by (first failing speed)</th>"
           "<th>static: tip force that reaches a wrist's rating</th><th>tip stiffness</th></tr>"]
    order = sorted(summary, key=lambda p: (p.split("~")[0], tilt_of(p)[1] or "", tilt_of(p)[3], tilt_of(p)[2]))
    for pose in order:
        s = summary[pose]
        st = static.get(pose, {})
        why = "; ".join((s["first_fail"] or {}).get("why", [])[:2])
        at = (s["first_fail"] or {}).get("speed_mm_s")
        speed = s["safe_speed_mm_s"]
        cls = ' class="good"' if speed and speed >= 150 else (' class="bad"' if not speed else "")
        out.append(f"<tr><td>{html.escape(pose)}</td><td{cls}>{'—' if speed is None else f'{speed:g} mm/s'}</td>"
                   f"<td>{html.escape(why)}{f' (at {at:g})' if at else ''}</td>"
                   f"<td>{st.get('wrist_force_at_rating_n', '—')} N ({st.get('limiting_wrist', '')})</td>"
                   f"<td>{st.get('tip_stiffness_n_mm', '—')} N/mm</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def main() -> int:
    findings.main()
    summary = json.loads((RESULTS / "summary.json").read_text())
    static = {r["pose"]: r for path in (RESULTS / "static.json", RESULTS / "flip/static.json")
              for r in json.loads(path.read_text())}
    all_rows = rows()
    traces = compare_traces()
    n = len(all_rows)
    body = f"""
<h1>Tilting the hand moves the wrist limit: worst-pose safe touch speed 50 → 100 mm/s with one rule, 150 per pose</h1>
<p class="verdict"><b>Your idea works in sim, but not for the reason you guessed.</b> Keeping the fingertip where it is
and leaning the hand about the horizontal axis that is tangential to the arm's reach lets the arm touch the belt
faster while the wrists stay under their rated load. One fixed rule (+10° lean, wrist outward) raises the slowest pose
from 50 to 100 mm/s. Picking the lean per pose gets it to 150 mm/s (R2 +10°, R3 +30°). The wrists do <i>not</i>
absorb more: W1 and W2 carry <i>less</i> (R3 W1 0.79 → 0.43 of rating). The lean swings the wrist end of the hand to
sit over the fingertip, so the vertical contact force runs closer to the wrist axes and acts on a shorter lever. The
three big drives (rated 18 N·m) take a little more.</p>
<h2>Watch it: lean vs no lean at 150 mm/s</h2>
<video controls autoplay muted loop playsinline poster="media/touch-tilt-2026-12-04/lean-vs-no-lean.jpg"
 style="width:100%;border-radius:6px;background:#0b0b0c">
<source src="media/touch-tilt-2026-12-04/lean-vs-no-lean.mp4" type="video/mp4">
<img src="media/touch-tilt-2026-12-04/lean-vs-no-lean.gif" alt="lean vs no lean, belt touch at 150 mm/s" style="width:100%">
</video>
<p class="small">Four real twin episodes, belt touch at 150 mm/s, today's stiff gains, watch and lift, 5× slow motion; the
camera looks out along each pose's reach so the tangential lean is side-on. Orange is today (no lean), green is leaned.
Peak worst-wrist load over the whole episode: R2 0.79 → 0.50, R3 0.92 → 0.45 × rated (G2 allows 0.6 on the first hit);
peak contact force goes up a little, 16.6 → 19.5 N and 17.0 → 19.2 N. The ~0.4 before touch is the wrists holding the
hand against gravity during the descent. Rendered by <code>docs/touch_tilt_hero_video.py</code> (frames are logged
samples; numbers in <code>media/touch-tilt-2026-12-04/peaks.json</code>).</p>

<p class="small">Simulation only: the five-bar twin and the frozen touch study's scenes, controller (today's stiff
gains), host and bus timing, contact watch, gates and metrics, unchanged. {n} episodes. Code
<code>src/robot_controllers/bench/touch_tilt.py</code>, rows <code>results/touch_tilt/rows.jsonl</code>.</p>

<h2>Highest safe touch speed</h2>
<p>Safe means that at that speed and every slower one, at the pose, the belt touch passes G2 (first hit ≤ 30 N, every
gear ≤ 0.6 of rating) and G2b (the tip reaches the belt), and an item 20 mm higher than planned passes G3 (press
≤ 30 N, gear ≤ 1.0, no drive at its cap for more than 0.1 s). The speeds tried were 50, 100, 150 and 200 mm/s.</p>
{chart_safe_speed(summary)}

<h2>What the lean looks like (to scale)</h2>
<p>The line runs from the fingertip to the tool site, at the wrist end of the claw, in the vertical plane through the
robot base. "+" tilt about the tangential axis swings the wrist end outward, away from the base, so the fingers point
slightly back toward the robot. In every case that passed at 150 mm/s or faster, the wrist end sat about 8 to 18 mm
outside the fingertip.</p>
{chart_lean()}

<h2>Wrist load against lean angle (100 mm/s)</h2>
{chart_load_vs_tilt(all_rows)}
<p class="small">The faded lines are the claw turned 180° (W3 moved by π toward 0, the Dec 2 flip rule). Without the
flip, R2 leaned +20° and +30° pushes W3 to −172° and −179°, onto its range end, and the twin reads 0.97× and 25×
rating there even in free air: a range limit, not contact. Flipped, R2 stays under the wrist gate at every lean.</p>

<h2>Belt touch traces: today vs tilted</h2>
{chart_traces(traces)}
<p class="small">The first hit is about the same or a little larger when leaned (R2 11.1 → 13.4 N, R3 11.0 → 12.9 N). The
pose is a bit stiffer vertically, so the contact force does not shrink. What shrinks is how much of that force the
wrist gears feel.</p>

<h2>What limits each lean</h2>
<ul>
<li><b>Too much lean, item press:</b> at R2 the flipped +20/+30/+40° pass the wrist gate but press the early item
with 31.9 / 36.7 / 43.6 N at 150 mm/s, over the 30 N limit. The vertical tip stiffness rises with lean (R2 1.51 → 1.94
→ 2.34 N/mm), so the press grows.</li>
<li><b>Too much lean, finger edge first:</b> at ±20–30° about the <i>radial</i> axis, and at R1 +20/+30°, a finger
corner of the claw meets the belt before the tip sphere. The watch trips on that corner and the tip stops 0.3–4.7 mm
short (G2b). The rounded tip is only the lowest point within a small lean.</li>
<li><b>Wrong direction:</b> leaning the wrist inward (−t) or sideways (±r) mostly makes it worse, except at R1, which
was already safe to 200 mm/s.</li>
<li><b>R1 does not need it:</b> R1 is already safe at 200 mm/s, and +10° drops it to 100 mm/s (W1 0.69 at 150).
So a single fixed angle costs R1 speed. A per-pose lean (or a lean only when the wrist lever is long) avoids that.</li>
<li><b>The static lever screen alone is not enough:</b> it ranked R1 +10° best (142 N before a wrist reaches
rating, against 32 N today), but the dynamic run was worse. The free-flight inertia load on W1 during the descent
matters as much as the contact lever.</li>
</ul>

<h2>Every pose</h2>
{table(summary, static)}

<h2>Decision surface</h2>
<ul>
<li><b>Done and proved (sim):</b> lean +10° (R2) and +30° (R3) lifts the safe touch speed from 50 to 150 and 200 mm/s
with today's stiff gains. Today's rows reproduce the frozen ledger exactly (R2 belt W2 0.686, R3 W1 0.787).</li>
<li><b>Decided for you:</b> the item in the early-item scene is centred under the fingertip, not under the tool site,
for every pose, base poses included (otherwise a 30° lean would miss the 6 cm item). Undo: drop
<code>touch_scene_tip_item</code> in <code>touch_tilt.py</code>.</li>
<li><b>Next:</b> (1) turn the lean into a planner rule: choose the lean that keeps the wrist end 8–18 mm outside the
fingertip, flip W3 if it nears its range, and cap the lean where the item press passes 30 N. (2) Combine it with Soft Z
×0.7 (round 2's best), which alone reached 100 mm/s. (3) Check that the grasp still closes on the item with a leaned
claw (not modelled here).</li>
<li><b>Not done:</b> nothing on the real arm, no grasp-success model, a hand-picked set of 3 poses, and only today's
stiff controller.</li>
</ul>
"""
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Tilted-hand touch</title><style>
body{{font:15px/1.5 system-ui,sans-serif;color:{INK};max-width:1100px;margin:24px auto;padding:0 16px;background:#fff}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px}} img{{max-width:100%}} .small{{color:{INK2};font-size:13px}}
.verdict{{background:#f4f8ff;border-left:4px solid #257de0;padding:10px 14px}}
table{{border-collapse:collapse;font-size:12.5px}} td,th{{border-bottom:1px solid {GRID};padding:3px 8px;text-align:left}}
.good{{color:#008a17;font-weight:600}} .bad{{color:#c0392b}} code{{background:#f3f3f3;padding:0 3px}}
</style></head><body>{body}</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
