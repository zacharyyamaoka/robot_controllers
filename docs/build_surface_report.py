"""The force surface-following report: one self-contained HTML (videos inlined) from docs/surface_media.py's media and
the bed-level box's sweep-vs-touch study.

    uv run --extra test python docs/build_surface_report.py
    -> reports/media/force-surface-following-2026-12-01.html   (media page: > 256 KB of data URIs, so gitignored)
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "reports" / "media" / "force-surface-following-2026-12-01"
OUT = ROOT / "reports" / "media" / "force-surface-following-2026-12-01.html"
# WHY several roots: this checkout is a symlink into bam_ws, so the box is a sibling of the link, not of the target
_BOX_ROOTS = [Path(__file__).absolute().parents[2], Path.home(), ROOT.parent]
STUDY = next((r / "bed_level_calibration_agent" / "site" / "analysis" / "sweep-vs-touch.json" for r in _BOX_ROOTS
              if (r / "bed_level_calibration_agent" / "site" / "analysis" / "sweep-vs-touch.json").exists()),
             _BOX_ROOTS[0] / "bed_level_calibration_agent" / "site" / "analysis" / "sweep-vs-touch.json")


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def video(name: str, caption: str, gif: bool = False) -> str:
    """An inlined MP4; `gif=True` also inlines the GIF fallback (hero only: the GIFs are 2-4 MB each; the rest sit
    beside the page in the media folder)."""
    fallback = (f'<img alt="{html.escape(caption)}" src="data:image/gif;base64,{_b64(MEDIA / (name + ".gif"))}">' if gif
                else f'<a href="force-surface-following-2026-12-01/{name}.gif">GIF</a>')
    return (f'<figure><video autoplay muted loop playsinline controls preload="auto">'
            f'<source type="video/mp4" src="data:video/mp4;base64,{_b64(MEDIA / (name + ".mp4"))}">{fallback}</video>'
            f"<figcaption>{caption}</figcaption></figure>")


def img(path: Path, caption: str) -> str:
    return f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{_b64(path)}"><figcaption>{caption}</figcaption></figure>'


def fmt(v, digits=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return html.escape(str(v))


CSS = """:root{--bg:#fff;--ink:#1d2433;--muted:#6b7280;--line:#e5e7eb;--card:#f8fafc;--accent:#2563eb;--good:#15803d;--bad:#b91c1c}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#0f1216;--ink:#e6e8eb;--muted:#9aa3ad;--line:#2a2f36;--card:#161a20}}
:root[data-theme=dark]{--bg:#0f1216;--ink:#e6e8eb;--muted:#9aa3ad;--line:#2a2f36;--card:#161a20}
*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,sans-serif;margin:0}
main{max-width:1100px;margin:0 auto;padding:28px 16px 60px}h1{font-size:26px;margin:0 0 4px}h2{margin-top:40px;border-top:1px solid var(--line);padding-top:20px}
.muted{color:var(--muted)}.verdict{font-size:17px;font-weight:600;border-left:4px solid var(--accent);background:var(--card);padding:10px 14px;margin:16px 0}
figure{margin:12px 0}video,figure img{width:100%;border-radius:6px;border:1px solid var(--line);background:#000}figcaption{color:var(--muted);font-size:13px;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:right;vertical-align:top}
td:first-child,th:first-child{text-align:left}.pass{color:var(--good);font-weight:600}.fail{color:var(--bad);font-weight:600}.wrap{overflow-x:auto}
code{font-size:13px}ul{padding-left:20px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:760px){.grid{grid-template-columns:1fr}}"""


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    
    media = json.loads((MEDIA / "media.json").read_text())
    demos = {d["scene"]: d for d in media["demos"]}
    calib = media["calibration"]["result"]
    study = json.loads(STUDY.read_text())["rows"]  # WHY no fallback: an empty comparison table is worse than an error
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    def metrics_table(scene):
        m = demos[scene]["metrics"]
        keys = (("contact while sliding (%)", "contact_fraction_pct"), ("force RMS error (N)", "force_rms_error_n"),
                ("peak force (N)", "force_peak_n"), ("slide (mm)", "slide_distance_mm"), ("steps named", "steps_named"),
                ("edge error (mm)", "edge_error_mm"), ("first pass edge error (mm)", "first_edge_error_mm"),
                ("drop below the surface (mm)", "drop_below_surface_mm"))
        rows = "".join(f"<tr><td>{label}</td><td>{fmt(m.get(k))}</td></tr>" for label, k in keys if m.get(k) is not None)
        return f"<div class=wrap><table><tr><th>seed 0, the video's run</th><th></th></tr>{rows}</table></div>"

    def step_line(scene):
        m = demos[scene]["metrics"]
        if not m.get("steps_named"):
            return "No step named."
        return (f"Step named ({m['step_kind']}) {m.get('edge_error_mm', 0):.1f} mm from the true edge, "
                f"{m['detect_delay_s'] * 1e3:.0f} ms after the last good contact; the tip went "
                f"{m['drop_below_surface_mm']:.1f} mm below the surface it left (floor at 6 mm), then held 10 mm off it.")

    rc = json.loads((MEDIA / "recheck_study.json").read_text())
    rows = rc["rows"]
    import numpy as np

    def cell(sel, key):
        vals = np.array([r[key] for r in sel if r[key] is not None], float)
        return f"{vals.mean():.2f} ± {vals.std():.2f}" if len(vals) else "—"

    rc_rows = ""
    for scene in ("table_edge", "column_edge", "vertical_wall"):
        for speed in (0.025, 0.05, 0.10):
            off = [r for r in rows if r["scene"] == scene and r["speed_m_s"] == speed and not r["recheck"]]
            on = [r for r in rows if r["scene"] == scene and r["speed_m_s"] == speed and r["recheck"]]
            gain = np.mean([r["edge_error_mm"] for r in off]) - np.mean([r["edge_error_mm"] for r in on])
            extra = np.mean([r["time_to_answer_s"] for r in on]) - np.mean([r["time_to_answer_s"] for r in off])
            rc_rows += (f"<tr><td>{scene}</td><td>{speed * 1e3:.0f}</td><td>{cell(off, 'edge_error_mm')}</td>"
                        f"<td>{cell(on, 'edge_error_mm')}</td><td class={'pass' if gain > 0 else 'fail'}>{gain:+.2f}</td>"
                        f"<td>+{extra:.1f}</td></tr>")
    ang = json.loads((MEDIA / "angles_study.json").read_text())["rows"]
    by = {}
    for r in ang:
        by.setdefault(r["name"], {})[r["edge"]] = r
    ang_rows = ""
    for name, pair in by.items():
        e, ne = pair.get(True), pair.get(False)
        nvec = ", ".join(f"{v:+.2f}" for v in e["normal"])

        def verdict(r, edge):
            if r is None:
                return "—"
            if not r["feasible"]:
                return f"<span class=fail>out of reach</span> <span class=muted>({html.escape(r['why'])})</span>"
            ok = (r["contact_fraction_pct"] or 0) >= 99 and (r["force_peak_n"] or 99) <= 25
            if edge:
                ok = ok and r["steps_named"] == 1 and (r["edge_error_mm"] or 99) <= 5 and (r["drop_below_surface_mm"] or 99) <= 8
                text = f"edge {r['edge_error_mm']:.2f} mm, drop {r['drop_below_surface_mm']:.1f} mm" if r["steps_named"] else "no step"
            else:
                ok = ok and r["steps_named"] == 0
                text = f"{r['steps_named']} steps, {r['force_rms_error_n']:.2f} N rms"
            return f"<span class={'pass' if ok else 'fail'}>{'pass' if ok else 'FAIL'}</span> {text}"

        ang_rows += (f"<tr><td>{name}</td><td>{e['about_x_deg']:+.0f} / {e['about_y_deg']:+.0f}</td><td>({nvec})</td>"
                     f"<td>{verdict(e, True)}</td><td>{verdict(ne, False)}</td></tr>")

    s35, s36, s37 = (study.get(k) for k in ("s35-depth-urdf-seed-keepout-rails", "s36-depth-urdf-seed-sweeps-rails",
                                            "s37-sweeps-drift-corrected"))

    def srow(label, fn):
        return f"<tr><td>{label}</td>" + "".join(f"<td>{fmt(fn(r), 4) if r else '—'}</td>" for r in (s35, s36, s37)) + "</tr>"

    box_table = "".join([
        srow("hover miss p95, dev worlds (mm) — the box's objective", lambda r: r["metrics"]["hover_miss_p95_mm_dev"]),
        srow("hover miss p95, holdout worlds (mm)", lambda r: r["metrics"]["hover_miss_p95_mm_holdout"]),
        srow("Cartesian plane hover p95, dev (mm)", lambda r: r["metrics"]["plane_hover_p95_mm_dev"]),
        srow("runtime per world, dev mean (s)", lambda r: r["metrics"]["runtime_s_dev"]),
        srow("touch points, worst world (gate ≤ 40)", lambda r: r["diagnostics"]["probe_points_max"]),
        srow("rails worst error (mm)", lambda r: r["diagnostics"]["rail_err_max_mm"]),
        srow("every gate passes", lambda r: "yes" if r["admissible"] else "NO"),
    ])
    worlds = list(s35["metrics"]["worlds"]) if s35 else []
    per_world = "".join(
        f"<tr><td>{w}</td>" + "".join(f"<td>{r['metrics']['worlds'][w]['hover_p95_mm']:.4f}</td>" for r in (s35, s36, s37)) + "</tr>"
        for w in worlds)
    t, sw = calib["touch_3x3"], calib["sweep_3_rows"]
    mj_table = "".join(
        f"<tr><td>{label}</td><td>{fmt(t[k], 4)}</td><td>{fmt(sw[k], 4)}</td></tr>" for label, k in (
            ("points measured", "points"), ("height error at centre (mm)", "height_err_mm"),
            ("pitch error (deg)", "pitch_err_deg"), ("plane error p95 over the area (mm)", "plane_err_p95_mm"),
            ("per-sample error RMS (mm)", "sample_err_rms_mm"), ("sim time (s)", "sim_time_s")))

    better = "sweeps" if sw["plane_err_p95_mm"] < t["plane_err_p95_mm"] else "touches"
    mj_read = (f"Plane error p95 over the area: touches {t['plane_err_p95_mm']:.3f} mm, sweeps {sw['plane_err_p95_mm']:.3f} mm "
               f"({better} better); pitch error {t['pitch_err_deg']:+.3f}° vs {sw['pitch_err_deg']:+.3f}°; sim time "
               f"{t['sim_time_s']:.0f} s vs {sw['sim_time_s']:.0f} s. Most of either error is the shared press-in bias "
               "(the height error); on a flat, rigid belt a plane needs few points, so this demo shows the mechanism "
               "more than an accuracy win: the box's worlds (sag, crown, bumps, a bad arm) are where density pays.")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Force surface following</title><style>{CSS}</style></head><body><main>
<h1>Force surface following and the surface step</h1>
<p class=muted>robot_controllers @ {sha} · 2026-12-01 · UR5e + Robotiq 2F-85 in MuJoCo, through the bench's moteus board model at the RTDE rate · sim only</p>
<p class=verdict>The force law and the surface skill are now separate: robot_controllers' <code>force_admittance_controller</code>
holds a set force along any axis, and robot_skills' <code>follow_surface</code> drives it, models the surface and names the
step. Through the skill the UR5e slides at 10 N with {demos['table_slide']['metrics']['contact_fraction_pct']:.0f} % contact and
{demos['table_slide']['metrics']['force_rms_error_n']:.1f} N RMS error, and names the edge of a table ({demos['table_edge']['metrics']['edge_error_mm']:.1f} mm),
a column ({demos['column_edge']['metrics']['edge_error_mm']:.1f} mm) and a vertical wall ({demos['vertical_wall']['metrics']['edge_error_mm']:.1f} mm).
Planes at 15 orientations, from flat through vertical to a ceiling, all pass, with and without an edge. One face is out of
reach: a vertical face looking away from the robot. The ceiling without an edge is also out of reach.
<b>The re-check does not help</b>: re-sliding at a quarter speed moves the named edge further past the true one
(e.g. table edge at 50 mm/s: 1.2 → 3.2 mm) and adds 4–11 s, so it stays off. Sim only.</p>

{video('table_edge', gif=True, caption='Hero: slide toward the table edge at 10 N through the follow_surface skill; the surface ends, the skill names the step and holds above it instead of falling. Right: the force along the normal (the F/T reading the skill uses, and the sim truth) and the height off the plane along the travel.')}

<h2>The controller and the skill, split</h2>
<ul>
<li><b>robot_controllers <code>force_admittance_controller</code></b> (<code>controllers/cartesian_admittance.py</code>, CONTRACT amendment 7): the law only. Along one axis (any unit direction) the commanded coordinate moves at (f − f<sub>set</sub>) / 800 N·s/m plus the reference's own speed there, clipped and optionally floored; every other axis and the orientation are position, through damped-least-squares IK on the joint reference; out go joint position + velocity with a gravity feed-forward (a UR5e runs this as servoj at 500 Hz, the way its own force_mode works). The force comes from the wrist F/T (<code>observe_wrench</code>), tared at the start. It knows no surfaces, edges or approaches. As a registry controller it follows a PoseTrajectory with a fixed force axis; a skill drives it per tick with <code>command(state, dt, AdmittanceSetpoint)</code>.</li>
<li><b>robot_skills <code>follow_surface</code></b> (<code>skills/contact/follow_surface.py</code>): <code>FollowSurfaceSpec</code> (start, end, the plane's normal, force, speeds, re-check) run by <code>FollowSurface</code>. It handles tare, a position-controlled approach until 3 N, then the slide: force along the normal, the path in time, the surface line's slope fed forward, and a floor 6 mm under the line. Every tick feeds the step detector. A <b>step down</b> is force under 3 N <i>and</i> the tip 3 mm under the line for 10 ms; a <b>step up</b> is the mirror. The edge is the last good contact. The normal comes from the plane, or with <code>normal_source="force"</code> from the measured force minus its friction component (unit-tested).</li>
<li>Layering: robot_skills is <code>outer</code> and robot_controllers <code>leaf</code> in robot_sdk's table, so the skill imports the controller and never the reverse; the skill takes robot_controllers through a <code>contact</code> extra.</li>
<li>Controller-alone rungs, robot_controllers: AC1 press-and-slide (SF1's gates) and AC2 wall press-and-slide pass on two seeds. Skill rungs, robot_skills: SF1–SF5 (SF5 is the wall edge) pass on two seeds.</li>
</ul>

<h2>1. Table slide</h2>
{video('table_slide', 'Land on the belt from 20 mm, slide 250 mm at 10 N, lift at the end.')}
{metrics_table('table_slide')}

<h2>2. Table edge</h2>
<p>{step_line('table_edge')}</p>
{metrics_table('table_edge')}

<h2>3. Column edge</h2>
{video('column_edge', 'Land on the middle of an 80 mm column, slide right, name the step at its edge.')}
<p>{step_line('column_edge')}</p>
{metrics_table('column_edge')}

<h2>4. Negative: a gentle 4° ramp</h2>
{video('slope', 'A smooth 4° ramp is followed (the surface line carries the slope) and no step is named.')}
{metrics_table('slope')}

<h2>5. A vertical wall</h2>
{video('vertical_wall', 'Pressing sideways at 10 N against a wall facing the robot, sliding along it, naming its edge.')}
<p>{step_line('vertical_wall')}</p>
{metrics_table('vertical_wall')}

<h2>6. Planes at every angle</h2>
<p>A 120 mm slab whose top face is the plane through (0.45, 0, 0.16) m, normal n = R<sub>y</sub>(b) R<sub>x</sub>(a) ẑ. The slide runs in the plane, 30 mm before the edge to 35 mm past it. Without an edge the slab runs on. Gates as SF2: edge ≤ 5 mm, drop ≤ 8 mm, contact ≥ 99 %, peak ≤ 25 N; without an edge, no step. Reachability is IK at the slide's ends within the joint limits, plus a check that no arm link passes through the slab (the arm's links do not collide in this sim). It is not checked along the path.</p>
<div class=wrap><table><tr><th>plane</th><th>about x / y (°)</th><th>normal</th><th>with an edge</th><th>no edge</th></tr>{ang_rows}</table></div>
{video('plane_x+30_y-30', 'A compound plane, 30° about x and −30° about y: the tool holds the plane\'s normal, the skill names the edge.')}

<h2>7. The re-check (off by default)</h2>
<p>After the first step the skill lifts, goes back 30 mm before the named edge, lands again and slides over it at a quarter of the speed; the second edge is the answer. 5 seeds per cell, error to the true edge along the travel.</p>
{video('recheck_table_edge', 'Re-check: the first pass names the step, the skill backs up 30 mm, re-lands and re-slides at 1/4 speed; the solid red line is the answer.')}
<div class=wrap><table><tr><th>scene</th><th>speed (mm/s)</th><th>edge error, no re-check (mm)</th><th>with re-check (mm)</th><th>gain (mm)</th><th>added time (s)</th></tr>{rc_rows}</table></div>
<p><b>No gain anywhere: the re-check is worse in all 9 cells.</b> The named edge always lies past the true edge, by
more the slower the slide: at 25 mm/s 1.9 mm, at 100 mm/s 0.6 mm on the table. The rounded tip rolls over the corner
while the force loop keeps it pressed, so the last good contact comes later at low speed. A slower re-slide therefore
moves the answer further out. The fix to try is the detector, not the speed: take the edge where the height first
leaves the surface line, not where the force goes. Not done here.</p>

<h2>8. Continuous belt calibration vs point touches (parked)</h2>
<p><b>Zach, 2026-12-01: staying with the 3D-printer-style touch points for the belt.</b> The comparison below is kept as it was; s36/s37 stay in the box, parked, and <code>follow_surface</code> is there if sweeps come back.</p>
<h3>On the bed-level box's own worlds (its ruler v2 planner and gates, plus a sweep verb)</h3>
<p>s35 is the box's champion (depth URDF fit seeds 4 x 4 touches → joint keep-out + residual spline, then rails). s36 changes one thing: the 16 touches become 4 sweeps along the same rows (land at 18 N, slide 0.46 m at 10 N and 50 mm/s), each sliding sample a contact height = commanded tip + force / pooled stiffness − tip radius. The sweep is driven by this controller's own class on the stage's touch physics. s37 adds a drift correction.</p>
<div class=wrap><table><tr><th></th><th>s35 point touches</th><th>s36 sweeps</th><th>s37 sweeps + drift fix</th></tr>{box_table}</table></div>
<div class=wrap><table><tr><th>hover p95 per world (mm)</th><th>s35</th><th>s36</th><th>s37</th></tr>{per_world}</table></div>
<ul>
<li><b>Accuracy:</b> sweeps are as good on dev (0.048 vs 0.053 mm; inside one seed's spread) and clearly better on holdout, driven by the worn belt (0.18 → 0.06 mm), where 16 points miss shape the dense trace sees.</li>
<li><b>Runtime:</b> sweeps are slower, 82 vs 72 s per world (+13 %), both inside the 180 s gate.</li>
<li><b>Rails</b> came out a little worse (worst 0.155 vs 0.105 mm): the rail routine is s35's, started from the swept keep-out; not looked into.</li>
<li><b>Failed ideas, kept:</b> s37's drift correction is worse (0.055). The first scoring run had a rig bug (the sweep lifted to its start height, below a steep belt's end; two holdout collisions, dev 0.121 mm); fixed in the tool and both runs kept. s35 scored through the patched rig equals its ledger row exactly, so the verb changes nothing a touch sees.</li>
<li><b>Caveat:</b> the landing stiffness is the weak point on the noisy joint-current sensor (one debug run read 29.6 kN/m on a 40 kN/m belt: a 0.1 mm bias).</li>
</ul>
<h3>In MuJoCo with the UR5e (a belt 3.7 mm high and pitched 0.8°, hidden)</h3>
{video('belt_sweep_calibration', 'Three swept rows at 10 N (video at 2x), the same controller; each row is its own episode, so the arm jumps between rows.')}
<div class=wrap><table><tr><th></th><th>3 x 3 point touches</th><th>3 swept rows</th></tr>{mj_table}</table></div>
<p>{mj_read}</p>
<p class=muted>Peak force while sweeping {calib['sweep_peak_force_n']} N. Both routines use the same controller and the same estimator: the encoders' fingertip height while pressing at 10 ± 3 N (no stiffness correction, so both carry the same ~0.3 mm press-in bias); the plane is a least-squares fit.</p>
{img(MEDIA / 'belt_samples.png', 'Where each routine measured the belt (colour = height).')}

<h2>Decisions made for you</h2>
<ul>
<li><b>Admittance on a stiff position servo</b>, not torque-mode force control: what a UR5e can run (servoj; UR force_mode is the same idea), and it needs no torque model that 4 N·m of joint friction would spoil.</li>
<li><b>The registry name is <code>force_admittance_controller</code></b>: the planned <code>cartesian_admittance_controller</code> is a different, JointTrajectory-box idea and keeps its name. <code>surface_following_controller</code> is removed (last at 82bc2e6).</li>
<li><b>AC2's scene was fixed at its first run</b>, before any tuning. As first written it ran the controller alone past the wall's end, so the contact gate measured the scene. It now uses a wall slide that stays on the wall; the gates are unchanged.</li>
<li><b>Ceiling without an edge, asserted out of reach</b> after the suite's first run: its 0.24 m slab is crossed by the forearm at the slide's end. With an edge (a 0.12 m slab) it passes. No gate moved.</li>
<li><b>Bench realism</b> (earlier, each with a WHY): a rounded fingertip, encoders at 2^20 counts, plant-side Coulomb friction, admittance damping 800 N·s/m.</li>
<li><b>The re-check stays off</b>, as specified; the numbers above say why.</li>
</ul>

<h2>What is left</h2>
<ul>
<li>An edge estimate from where the height leaves the surface line (the re-check's numbers point there).</li>
<li>Reachability along the whole path, not only its ends; arm–scene collisions are geometric checks, the sim does not collide the arm's links.</li>
<li>Curved paths: the travel coordinate is the path's chord. Step-up is unit-tested, not run in MuJoCo.</li>
<li>Hardware: nothing here touched the arm. On the real UR5e: fly it slow and high first.</li>
</ul>
<p class=muted>Tests: robot_controllers <code>tests/test_cartesian_admittance.py</code>, <code>tests/test_admittance_acceptance.py</code> (AC1–AC2), <code>tests/test_surface_bench.py</code>; robot_skills <code>tests/test_follow_surface.py</code>, <code>tests/test_follow_surface_acceptance.py</code> (SF1–SF5, the angle suite, the re-check). Media and studies: robot_skills <code>docs/follow_surface_media.py</code>, <code>docs/follow_surface_study.py</code>; this page: robot_controllers <code>docs/build_surface_report.py</code>.</p>
</main></body></html>"""
    OUT.write_text(page)
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
