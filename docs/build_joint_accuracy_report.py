"""Build the joint-accuracy report (J1 pan, W1 first wrist, pilot arm, 2026-12-09) as one self-contained HTML page.

    env -u VIRTUAL_ENV uv run --frozen --directory /home/bam/robot_controllers --extra test python docs/build_joint_accuracy_report.py

Reads the real j1.npz files under /archive/datasets/bam_rig/minipc, the fixtures in tests/fixtures/joint_accuracy_1209 and the
twin (robot_controllers.joint_accuracy, the same helpers as tests/test_joint_accuracy_sim_truth.py). Writes
/home/bam/bam_ws/reports/joint-accuracy-j1-w1-2026-12-09.html.
"""

from __future__ import annotations

import datetime
import glob
import html
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_joint_accuracy_sim_truth as T  # noqa: E402  (the test's own twin helpers: one definition of the pans and gains)

from robot_controllers.joint_accuracy import JointTruth, fit_coulomb_from_parks, park_signature, per_rev_to_per_rad  # noqa: E402

OUT = Path("/home/bam/bam_ws/reports/joint-accuracy-j1-w1-2026-12-09.html")
RUN_ROOTS = ("/archive/datasets/bam_rig/minipc/runs", "/archive/datasets/bam_rig/minipc/box_runs_mirror")
BUG = ("20261208T160000Z", "20261208T200000Z")


def real_hovers() -> list[tuple[datetime.datetime, float, int]]:
    seen, rows = set(), []
    for root in RUN_ROOTS:
        for path in sorted(glob.glob(f"{root}/pick_loop_full_arm_repick_real_2026120[89]T*/j1.npz")):
            stamp = path.split("/")[-2].split("_")[-1]
            if not re.fullmatch(r"\d{8}T\d{6}Z", stamp) or stamp in seen:
                continue
            seen.add(stamp)
            data = np.load(path, allow_pickle=True)
            when = datetime.datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
            for index, name in enumerate(data["move_names"]):
                mask = data["move"] == index
                if mask.sum() < 5 or not str(name).endswith("hover"):
                    continue
                target, joint = data["target_rad"][mask], data["joint_rad"][mask]
                travel = math.degrees(target[-1] - target[0])
                if abs(travel) >= 10 and not np.isnan(joint[-1]):
                    rows.append((when, math.degrees(joint[-1] - target[-1]), int(np.sign(travel))))
    return rows


def svg_scatter(rows, width=860, height=300) -> str:
    t0 = datetime.datetime(2026, 12, 8, 0, 0)
    t1 = datetime.datetime(2026, 12, 9, 15, 0)
    span = (t1 - t0).total_seconds()
    x = lambda t: 50 + (width - 70) * (t - t0).total_seconds() / span  # noqa: E731
    y = lambda e: 20 + (height - 50) * (0.8 - e) / 1.6  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="J1 hover park error over time">']
    bx0 = x(datetime.datetime(2026, 12, 8, 16)); bx1 = x(datetime.datetime(2026, 12, 8, 20))
    parts.append(f'<rect x="{bx0:.1f}" y="20" width="{bx1 - bx0:.1f}" height="{height - 50}" class="bugband"/>')
    parts.append(f'<text x="{(bx0 + bx1) / 2:.1f}" y="34" class="lbl" text-anchor="middle">FF frame bug</text>')
    for line in (-0.25, 0.0, 0.25):
        parts.append(f'<line x1="50" x2="{width - 20}" y1="{y(line):.1f}" y2="{y(line):.1f}" class="{"zero" if line == 0 else "limit"}"/>')
        parts.append(f'<text x="44" y="{y(line) + 4:.1f}" class="tick" text-anchor="end">{line:+.2f}°</text>')
    for hour in range(0, 40, 6):
        t = t0 + datetime.timedelta(hours=hour)
        parts.append(f'<text x="{x(t):.1f}" y="{height - 12}" class="tick" text-anchor="middle">{t:%m-%d %H}Z</text>')
    for when, err, sign in rows:
        if t0 <= when <= t1:
            cls = "plus" if sign > 0 else "minus"
            parts.append(f'<circle cx="{x(when):.1f}" cy="{y(max(-0.8, min(0.8, err))):.1f}" r="2.2" class="{cls}"/>')
    parts.append("</svg>")
    return "".join(parts)


def svg_strip(groups, width=860, height=220) -> str:
    y = lambda e: 20 + (height - 40) * (0.7 - e) / 1.0  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="twin park errors, bug vs fix">']
    for line in (-0.25, 0.0, 0.25):
        parts.append(f'<line x1="60" x2="{width - 20}" y1="{y(line):.1f}" y2="{y(line):.1f}" class="{"zero" if line == 0 else "limit"}"/>')
        parts.append(f'<text x="54" y="{y(line) + 4:.1f}" class="tick" text-anchor="end">{line:+.2f}°</text>')
    slot = (width - 100) / len(groups)
    for i, (label, errs, signs) in enumerate(groups):
        cx = 90 + slot * (i + 0.5)
        parts.append(f'<text x="{cx:.1f}" y="{height - 4}" class="tick" text-anchor="middle">{html.escape(label)}</text>')
        for k, (e, s) in enumerate(zip(errs, signs)):
            parts.append(f'<circle cx="{cx - 40 + 80 * k / max(1, len(errs) - 1):.1f}" cy="{y(e):.1f}" r="3.2" class="{"plus" if s > 0 else "minus"}"/>')
    parts.append("</svg>")
    return "".join(parts)


def svg_w1(window, twin, held, width=860, height=260) -> str:
    t = np.asarray(window["t_s"]) - window["t_s"][0]
    sent = np.degrees(np.asarray(window["sent_pos_rad"]))
    series = [("real", sent - np.degrees(np.asarray(window["measured_rad"]))), ("twin, logged FF", sent - np.degrees(twin)),
              ("twin, FF held", sent - np.degrees(held))]
    y = lambda e: 20 + (height - 50) * (1.2 - e) / 2.4  # noqa: E731
    x = lambda s: 50 + (width - 70) * s / t[-1]  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="W1 tracking error before a trip">']
    for line in (-0.7, 0.0, 0.7):
        parts.append(f'<line x1="50" x2="{width - 20}" y1="{y(line):.1f}" y2="{y(line):.1f}" class="{"zero" if line == 0 else "limit"}"/>')
        parts.append(f'<text x="44" y="{y(line) + 4:.1f}" class="tick" text-anchor="end">{line:+.1f}°</text>')
    for name, values in series:
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(t, values))
        parts.append(f'<polyline points="{points}" class="s-{name.split(",")[0].replace(" ", "")}{"-held" if "held" in name else ""}"/>')
    parts.append(f'<text x="{width - 20}" y="{height - 12}" class="tick" text-anchor="end">last {t[-1]:.2f} s before the trip</text>')
    parts.append("</svg>")
    return "".join(parts)


def main() -> None:
    rows = real_hovers()
    bug = [r for r in rows if BUG[0] <= r[0].strftime("%Y%m%dT%H%M%SZ") < BUG[1]]
    after = [r for r in rows if r[0].strftime("%Y%m%dT%H%M%SZ") >= BUG[1]]
    sig_bug = park_signature(np.radians([r[1] for r in bug]), [r[2] for r in bug], kp_nm_rad=per_rev_to_per_rad(200 * 14.0))
    sig_after = park_signature(np.radians([r[1] for r in after]), [r[2] for r in after], kp_nm_rad=per_rev_to_per_rad(200 * 10.86))
    over = lambda rs: 100.0 * np.mean([abs(r[1]) > 0.25 for r in rs])  # noqa: E731

    board_now = T.j1_board(10.86, 8.93)

    def twin_band(coulomb):
        e, s = T.j1_parks(JointTruth(T.J1_INERTIA, coulomb_nm=coulomb, gravity=T.j1_gravity), board_now, 0, seed=11)
        return park_signature(e, s, kp_nm_rad=board_now.kp_nm_rad).band_rad

    coulomb = fit_coulomb_from_parks(sig_after.band_rad, twin_band, iterations=10)
    truth = JointTruth(T.J1_INERTIA, coulomb_nm=coulomb, gravity=T.j1_gravity)
    groups, twin_sigs = [], {}
    for label, board, turns in (("twin bug · x14", T.j1_board(14, 16.8), 1), ("twin fix · x14", T.j1_board(14, 16.8), 0),
                                ("twin fix · x10.86 (today)", board_now, 0)):
        e, s = T.j1_parks(truth, board, turns, seed=3)
        groups.append((label, np.degrees(e), s))
        twin_sigs[label] = (park_signature(e, s, kp_nm_rad=board.kp_nm_rad), int(np.sum(np.abs(e) > T.LINE)), len(e))

    measured = [np.asarray(w["measured_rad"]) for w in T.W1_DATA["windows"]]
    point, rms = T.w1_fit(measured)
    w1_truth = T.w1_truth(**point)
    w1_rows, w1_svg = [], ""
    for i, window in enumerate(T.W1_DATA["windows"]):
        sent = np.asarray(window["sent_pos_rad"])
        twin, held = T.w1_replay(w1_truth, window), T.w1_replay(w1_truth, window, feedforward="held")
        w1_rows.append((window["trip_row"], np.degrees(np.abs(sent - measured[i]).max()), np.degrees(np.abs(np.diff(sent - measured[i])).max()),
                        np.degrees(np.abs(sent - twin).max()), np.degrees(np.abs(np.diff(sent - twin)).max()), np.degrees(np.abs(sent - held).max())))
        if i == 0:
            w1_svg = svg_w1(window, twin, held)

    def sig_row(name, sig, extra):
        return (f"<tr><td>{name}</td><td>{math.degrees(sig.bias_rad):+.3f}°</td><td>{math.degrees(sig.band_rad):.3f}°</td>"
                f"<td>{sig.bias_nm:+.2f}</td><td>{sig.coulomb_nm:.2f}</td><td>{sig.kind}</td><td>{extra}</td></tr>")

    twin_table = "".join(sig_row(k, v[0], f"{v[1]} of {v[2]} over 0.25°") for k, v in twin_sigs.items())
    w1_table = "".join(f"<tr><td>{r[0]}</td><td>{r[1]:.2f}°</td><td>{r[2]:.2f}°</td><td>{r[3]:.2f}°</td><td>{r[4]:.2f}°</td><td>{r[5]:.2f}°</td></tr>" for r in w1_rows)
    page = TEMPLATE.format(
        built=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%MZ"),
        scatter=svg_scatter(rows), strip=svg_strip(groups), w1=w1_svg,
        real_table=sig_row(f"real 12-08 16-20Z (bug), n {len(bug)}", sig_bug, f"{over(bug):.1f} % over 0.25°")
        + sig_row(f"real 12-08 20Z → 12-09 15Z, n {len(after)}", sig_after, f"{over(after):.1f} % over 0.25°"),
        twin_table=twin_table, coulomb=coulomb, w1_table=w1_table,
        w1_point=html.escape(str(point)), w1_rms=math.degrees(rms),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Joint accuracy J1 W1</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a66;--card:#fff;--line:#e4e1da;--plus:#2f6fd6;--minus:#d0662b;--limit:#b8322a;--bug:#f6e3e1;--ok:#2f8a4c}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#161614;--fg:#ecebe6;--muted:#a3a19a;--card:#1f1f1c;--line:#34332f;--plus:#6ea0f0;--minus:#f0915c;--limit:#ec6a5f;--bug:#3a2422;--ok:#5cc27e}}}}
:root[data-theme="dark"]{{--bg:#161614;--fg:#ecebe6;--muted:#a3a19a;--card:#1f1f1c;--line:#34332f;--plus:#6ea0f0;--minus:#f0915c;--limit:#ec6a5f;--bug:#3a2422;--ok:#5cc27e}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0;padding:24px 16px}}
main{{max-width:920px;margin:0 auto}} h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:18px;margin:28px 0 8px}}
.muted{{color:var(--muted)}} .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}
.verdict{{border-left:4px solid var(--ok)}} table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left}}
.scroll{{overflow-x:auto}} .chart{{width:100%;height:auto;display:block}} code{{font-size:13px}}
.chart .tick,.chart .lbl{{fill:var(--muted);font-size:11px}} .chart .limit{{stroke:var(--limit);stroke-dasharray:4 3}} .chart .zero{{stroke:var(--line)}}
.chart .plus{{fill:var(--plus);opacity:.7}} .chart .minus{{fill:var(--minus);opacity:.7}} .chart .bugband{{fill:var(--bug)}}
.chart polyline{{fill:none;stroke-width:2}} .s-real{{stroke:var(--fg)}} .s-twin{{stroke:var(--plus)}} .s-twin-held{{stroke:var(--ok);stroke-dasharray:5 3}}
.key span{{margin-right:14px}} .dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}}
</style></head><body><main>
<h1>Joint accuracy: J1 and W1 on the pilot arm</h1>
<p class="muted">2026-12-09 · built {built} · recipe <code>/home/bam/robot_controllers/docs/joint-accuracy-recipe.md</code> · test <code>tests/test_joint_accuracy_sim_truth.py</code> (robot_controllers b1c7f85)</p>

<div class="card verdict"><b>J1 meets its line on the real arm already. Its 0.3° park error was a feed-forward frame bias, not friction or an integrator. W1's 12-08 trips were a feed-forward lurch, not stiction.</b>
No config change was needed, and nothing was flown. The integrator hypothesis is rejected for both joints: every arm command sends <code>ilimit_scale 0</code>, and on J1 and W1 <code>ki 0</code> and <code>ilimit 0</code> are flashed too.</div>

<h2>J1: real park error at the hover, every wide pan</h2>
<p class="key"><span><i class="dot" style="background:var(--plus)"></i>+ travel</span><span><i class="dot" style="background:var(--minus)"></i>− travel</span><span class="muted">dashed: the 0.25° line</span></p>
<div class="card">{scatter}</div>
<p>Inside the shaded window, the sessions on box pins next86 and next87 park on the <b>same side</b> (+) from both directions, so this is a bias. Everywhere else, including next88's sessions at 18:30-18:52Z inside the window, they split around zero, which is a friction band. Pin next88 carried the "Robot pick rate optimization" session's fix (bam_ws <code>cdb093fbf</code>, 12-08 18:22Z). After the 14:57Z re-home moved J1's zero by one rotor turn (36°), the gravity feed-forward was being read one turn off.</p>
<div class="card scroll"><table><tr><th></th><th>bias</th><th>band</th><th>bias N·m</th><th>friction N·m</th><th>signature</th><th>done line</th></tr>{real_table}</table></div>
<p class="muted">Hover lateral gate (the refusal), from the session logs: 46 of 106 unmet on 12-08 16-20Z, 0 of 1863 since 12-08 20Z (each session counted once).</p>

<h2>J1 in the twin: reproduce, then fix</h2>
<p>The twin is a 1-DOF J1: inertia 0.13 kg·m², gravity 5.32 sin(q − 21.31°), and a Coulomb friction of <b>{coulomb:.2f} N·m</b> fitted from the real post-fix band. The board runs PD at the real gains with ilimit 0. It flies 12 wide pans each way. Before any of this ran on real data, the sim-truth test checked that the diagnosis recovers a hidden Coulomb level (within 25 %) and a hidden frame error (in rotor turns) from park errors alone.</p>
<div class="card">{strip}</div>
<div class="card scroll"><table><tr><th></th><th>bias</th><th>band</th><th>bias N·m</th><th>friction N·m</th><th>signature</th><th>done line</th></tr>{twin_table}</table></div>

<h2>W1: the 12-08 trips replayed through a fitted twin</h2>
<p>I fitted inertia, Coulomb, breakaway and load from the 31 rows before each of the 3 trips of run 20261208T163016Z (2 A cap). Best fit: <code>{w1_point}</code>, RMS {w1_rms:.2f}° (the inertia sits at the grid's low edge). The best fit has no breakaway, and the 0.84 N·m stiction from STATUS.md fits more than 4× worse. The logged dynamic FF stepped 0.29 → 0.74 N·m mid-move, and that drives the lag-then-overshoot. Held at its pre-move value, the twin stays near 0.2°. This is the box's <code>BAM_PICK_W1_FF_DYNAMIC=off</code>.</p>
<p class="key"><span>━ real</span><span style="color:var(--plus)">━ twin, logged FF</span><span style="color:var(--ok)">╌ twin, FF held</span><span class="muted">dashed red: the 0.7° step line</span></p>
<div class="card">{w1}</div>
<div class="card scroll"><table><tr><th>trip row</th><th>real peak</th><th>real step</th><th>twin peak</th><th>twin step</th><th>twin, FF held</th></tr>{w1_table}</table></div>
<p class="muted">The twin reproduces the lurch only partly: about 0.65° peak against the real 0.69-0.99°, and about half the real one-tick step. Real W1 since next103 on 12-09 (line 1.2°): 14 trips in 1275 cycles. One is of the step kind. The other 13 are absolute-error trips at the first grasp on real items, and the rig owner counts 0 in 235 cycles touching nothing. That is contact, a different failure that the guard owns.</p>

<h2>Config diff</h2>
<div class="card"><p><b>Nothing written by this lane.</b> These are the changes on the box that the evidence credits (all the rig owner's):</p>
<ul><li>bam_ws <code>cdb093fbf</code>: J1 gravity FF read in one board frame, whatever rotor turn J1's counter latched (box pin next88). This fixed J1.</li>
<li>bam_ws <code>d6f503564</code>: J1 per-command kp ×14 / kd ×16.8 → ×10.86 / ×8.93, against the 114 Hz park ring. It raised the friction band from about 0.05° to 0.07°, still inside the line.</li>
<li><code>BAM_PICK_W1_FF_DYNAMIC=off</code>, and wrist boards 2 A → 4 A (RAM only). These removed W1's step trips.</li>
<li>Not proposed: ki or ilimit on any arm joint (Zach, 2026-11-14: PD only), and more J1 kp (capped by the ring).</li></ul></div>
</main></body></html>
"""

if __name__ == "__main__":
    main()
