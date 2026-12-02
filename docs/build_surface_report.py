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
    from robot_controllers.bench.surface import SURFACE_RUNGS, judge_rung

    media = json.loads((MEDIA / "media.json").read_text())
    demos = {d["scene"]: d for d in media["demos"]}
    calib = media["calibration"]["result"]
    study = json.loads(STUDY.read_text())["rows"]  # WHY no fallback: an empty comparison table is worse than an error
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    def gates(scene):
        rung = next(r for r in SURFACE_RUNGS if r.scene == scene)
        rows = "".join(
            f"<tr><td><code>{html.escape(r.gate.label)}</code></td><td>{fmt(r.value)}</td>"
            f"<td class={'pass' if r.passed else 'fail'}>{'pass' if r.passed else 'FAIL'}</td></tr>"
            for r in judge_rung(rung, demos[scene]["metrics"]))
        return f"<p class=muted>Rung <code>{rung.id}</code>, seed 0 (the video's run):</p><div class=wrap><table><tr><th>gate</th><th>value</th><th></th></tr>{rows}</table></div>"

    def step_line(scene):
        m = demos[scene]["metrics"]
        if not m.get("steps_named"):
            return "No step named."
        return (f"Step named ({m['step_kind']}) at x = {m['edge_x_mm']:.1f} mm, {m.get('edge_error_mm', 0):.1f} mm from the true "
                f"edge, {m['detect_delay_s'] * 1e3:.0f} ms after the last good contact; the tip went "
                f"{m['drop_below_surface_mm']:.1f} mm below the surface it left (floor at 6 mm) and then held 10 mm above it.")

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
<p class=verdict>The UR5e now slides along a surface at a set 10 N instead of being position-controlled into it: 100 % contact and
{demos['table_slide']['metrics']['force_rms_error_n']:.1f} N RMS force error over a 250 mm slide, and it names a <b>surface step</b> at a table edge
({demos['table_edge']['metrics']['edge_error_mm']:.1f} mm from the true edge) and a column edge ({demos['column_edge']['metrics']['edge_error_mm']:.1f} mm), dropping
only ~3 mm before it stops chasing the surface. A 4° ramp is followed without a false step. On the bed-level box's own worlds,
sweeping the belt matches the touch champion on dev (0.048 vs 0.053 mm) and beats it on holdout (0.052 vs 0.123 mm) for
10 s more per world. Not run on hardware; the box comparison is one seed and tools-scored (the ruler has no sweep verb).</p>

{video('table_edge', gif=True, caption='Hero: slide toward the table edge at 10 N; the surface ends, the controller names the step and holds above it instead of falling. Left: the MuJoCo run as rendered. Right: force (wrist F/T the controller reads, and the sim truth) and the height profile with the controller’s surface line.')}

<h2>How it works</h2>
<ul>
<li><b>Box:</b> <code>PoseTrajectory → ServoCommand</code>, <code>surface_following_controller</code> (CONTRACT amendment 6). The path's height only says where the approach starts.</li>
<li><b>Normal axis = force, not position.</b> Admittance: the commanded height moves at (f − 10 N) / 800 N·s/m, plus the surface line's slope × tangential speed as feed-forward. No spring to any height, so it settles at the set force on whatever surface is there.</li>
<li><b>Tangent axes and orientation = position</b>, by damped-least-squares differential IK on the joint reference; out goes joint position + velocity to the board PD with a gravity feed-forward (a UR5e runs this as servoj at 500 Hz; this is how UR's own force_mode works).</li>
<li><b>Force sensing:</b> the wrist F/T a UR5e e-Series has built in (MuJoCo force/torque sensors between flange and gripper, σ 1 N noise), tared for 0.1 s at the start, 40 Hz low-pass. Not the joint-torque residual: 4 N·m of joint friction would be ~10 N at the tip.</li>
<li><b>Step detector:</b> a running least-squares line of the contact height over the last 30 mm of travel (good-contact samples only; a level until the window spans 15 mm). <b>Step down</b> = force below 3 N <i>and</i> the tip more than 3 mm below the line, for 10 ms. <b>Step up</b> = the mirror (force above 25 N and above the line). The edge is reported at the last good contact.</li>
<li><b>Bounded drop:</b> contact lost → descend at 10 mm/s to look for the surface, but never below the line minus 6 mm (holds even before the step is named); after the step the tangential motion stops and the tip lifts to 10 mm above the last surface. Force above 40 N aborts and lifts.</li>
</ul>

<h2>1. Table slide</h2>
{video('table_slide', 'Land on the belt from 20 mm, slide 250 mm at 10 N, lift at the end.')}
{gates('table_slide')}

<h2>2. Table edge</h2>
<p>{step_line('table_edge')}</p>
{gates('table_edge')}

<h2>3. Column edge</h2>
{video('column_edge', 'Land on the middle of an 80 mm column, slide right, name the step at its edge.')}
<p>{step_line('column_edge')}</p>
{gates('column_edge')}

<h2>4. Negative: a gentle 4° ramp</h2>
{video('slope', 'A smooth 4° ramp is followed (the surface line carries the slope) and no step is named.')}
{gates('slope')}

<h2>5. Continuous belt calibration vs point touches</h2>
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
<li><b>Admittance on a stiff position servo</b>, not explicit torque-mode force control: it is what a UR5e can run (servoj; UR force_mode is the same idea) and it needs no torque model the arm's 4 N·m joint friction would spoil. Undo: a torque-mode variant is a second controller in the same box.</li>
<li><b>The wrist F/T</b>, not a joint-torque estimate. CONTRACT amendment 6 adds an optional <code>observe_wrench(wrench)</code> beside <code>tick</code> (as <code>replace_input</code> is), so the frozen <code>tick(JointState, dt)</code> is unchanged.</li>
<li><b>Bench realism fixes</b> found on the way, each with a WHY comment: the closed 2F-85 has a rounded tip (flat box pads rocked and chattered at 200 Hz), encoders at 2^20 counts (2^14 dithered 40-50 N spikes against the surface), the surface's Coulomb friction applied by the plant with frictionless MuJoCo contacts (as amendment 1.5 did for the planar belt: MuJoCo's soft friction chattered the tool off).</li>
<li><b>Admittance damping 800 N·s/m</b> (slide force RMS 2.4 → 1.0 N; 400 also works, so 2x margin; holds on 3x stiffer and 2x softer contacts).</li>
<li><b>The sweep comparison is tools-scored</b> in the box (not ledgered, ruler untouched) because the v2 ruler, frozen today, has no sweep verb and a peer lane is active there.</li>
</ul>

<h2>What is left</h2>
<ul>
<li>Make the sweep official in the box: ruler v3 (a PEP; the verb in <code>stage.py</code>; every solution re-scored). Next, not blocked.</li>
<li>Several seeds for the box comparison; a longer landing ramp or a dedicated stiffness touch for the joint-current worlds.</li>
<li>Curved paths: the detector's travel coordinate is the path's chord (straight slides). Step-up is implemented and unit-tested but not in a MuJoCo rung.</li>
<li>Hardware: nothing here touched the arm. On the real UR5e: fly it slow and high first.</li>
</ul>
<p class=muted>Acceptance: <code>tests/test_surface_acceptance.py</code> (SF1-SF4 on two seeds, frozen before tuning), <code>tests/test_surface_following.py</code>, <code>tests/test_surface_bench.py</code>. Media: <code>docs/surface_media.py</code>; this page: <code>docs/build_surface_report.py</code>.</p>
</main></body></html>"""
    OUT.write_text(page)
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
