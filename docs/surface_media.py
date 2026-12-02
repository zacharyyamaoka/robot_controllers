"""Media for the force surface-following report: real MuJoCo runs of the UR5e + 2F-85 rendered offscreen, side by side
with the live force and height traces, as MP4 (H.264) + GIF fallback + stills + the metrics JSON.

    MUJOCO_GL=egl uv run --extra test python docs/surface_media.py            # -> reports/media/force-surface-following-2026-12-01/

Every frame is the simulation as it ran (`bench.surface.run_surface(render=...)`); nothing is drawn after the fact
except the plots beside it, which read the same run's log up to that frame's time.

Also the MuJoCo belt-calibration demo: a belt with a hidden height and pitch, measured by 3 x 3 point touches and by
3 swept rows with the same controller, each turned into a plane; errors against the hidden truth and the sim time.
"""

from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robot_controllers.bench import surface as S  # noqa: E402

OUT = ROOT / "reports" / "media" / "force-surface-following-2026-12-01"
SIZE = (960, 540)
PLOT = (640, 540)
FPS = 30

INK, MUTED, ACCENT, TRUTH, STEP = "#1d2433", "#6b7280", "#2563eb", "#16a34a", "#dc2626"


def _plot_frame(log, upto_t, *, edge_true=None, title=""):
    r, t = log.rows, log.t
    m = t <= upto_t
    fig = plt.figure(figsize=(PLOT[0] / 100, PLOT[1] / 100), dpi=100)
    fig.patch.set_facecolor("white")
    ax1 = fig.add_axes([0.12, 0.58, 0.84, 0.33])
    ax2 = fig.add_axes([0.12, 0.10, 0.84, 0.36])
    ax1.axhline(log.scene.force_n, color=MUTED, lw=1, ls="--", label=f"set {log.scene.force_n:.0f} N")
    ax1.plot(t[m], r["contact_truth_n"][m], color=TRUTH, lw=1.0, alpha=0.8, label="contact force (sim truth)")
    ax1.plot(t[m], r["force_n"][m], color=ACCENT, lw=1.4, label="wrist F/T, filtered (controller)")
    ax1.set_xlim(0, t[-1])
    ax1.set_ylim(-2, max(25.0, float(np.nanmax(r["contact_truth_n"])) + 2))
    ax1.set_ylabel("normal force (N)")
    ax1.set_xlabel("time (s)")
    ax1.legend(loc="upper left", fontsize=7, frameon=False, ncol=1)
    x = r["tip_x"] * 1e3
    ax2.plot(x[m], r["true_surface_z"][m] * 1e3, color=TRUTH, lw=2.0, alpha=0.5, label="true surface under the tip")
    ax2.plot(x[m], r["surface_fit_m"][m] * 1e3, color=MUTED, lw=1.0, ls="--", label="controller's surface line")
    ax2.plot(x[m], r["tip_z"][m] * 1e3, color=ACCENT, lw=1.4, label="fingertip (sim truth)")
    surface = r["true_surface_z"][np.isfinite(r["true_surface_z"])] * 1e3
    ax2.set_xlim(np.nanmin(x) - 5, np.nanmax(x) + 5)
    # WHY zoomed on the surface: the approach starts 20 mm up and would flatten the millimetre story
    ax2.set_ylim(float(surface.min()) - 9, float(surface.max()) + 7)
    steps = [e for e in log.events if e.name == "surface_step" and e.time_s <= upto_t]
    if edge_true is not None:
        ax2.axvline(edge_true * 1e3, color=TRUTH, lw=1, ls=":", label="true edge")
    for e in steps:
        ax2.axvline(e.payload["edge_xyz_m"][0] * 1e3, color=STEP, lw=1.5, label="named step (edge)")
        ax1.axvline(e.time_s, color=STEP, lw=1.5)
        ax1.text(e.time_s, ax1.get_ylim()[1] * 0.92, "  SURFACE STEP", color=STEP, fontsize=8, fontweight="bold")
    ax2.set_xlabel("fingertip x (mm)")
    ax2.set_ylabel("height z (mm)")
    ax2.legend(loc="upper right", fontsize=7, frameon=False)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7, colors=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(0.12, 0.955, title, fontsize=10, color=INK, fontweight="bold")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB").resize(PLOT))


def _label(frame, text):
    from PIL import ImageDraw

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 30], fill=(20, 24, 33))
    draw.text((12, 8), text, fill=(240, 240, 240))
    return np.asarray(img)


class _Video:
    """Frames streamed to ffmpeg (H.264, muted) as they come, a 1/3-size GIF from every 3rd frame, the last frame kept:
    nothing but the GIF's small frames is held in memory (a list of full frames was OOM-killed, 2026-12-01)."""

    def __init__(self, name, size):
        OUT.mkdir(parents=True, exist_ok=True)
        self.name, (self.w, self.h) = name, size
        self.mp4 = OUT / f"{name}.mp4"
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(self.mp4)], stdin=subprocess.PIPE)
        self.small, self.count, self.last = [], 0, None

    def add(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        if self.count % 3 == 0:
            self.small.append(Image.fromarray(frame).resize((self.w // 3, self.h // 3)))
        if self.count == 150:
            Image.fromarray(frame).save(OUT / f"{self.name}-mid.png")
        self.count += 1
        self.last = frame

    def close(self, hold_s=1.0):
        for _ in range(int(hold_s * FPS)):
            self.add(self.last)
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        gif = OUT / f"{self.name}.gif"
        self.small[0].save(gif, save_all=True, append_images=self.small[1:], duration=int(3000 / FPS), loop=0,
                           optimize=True)
        Image.fromarray(self.last).save(OUT / f"{self.name}-last.png")
        return self.mp4, gif


def _jpeg(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _unjpeg(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _run_rendered(scene, seed):
    """The run with its frames kept as JPEG bytes (the plots need the whole log, so they are drawn after)."""
    shots = []
    log = S.run_surface(scene, seed=seed, visuals=True, render=SIZE, fps=FPS,
                        on_frame=lambda img, t: shots.append((_jpeg(img), t)))
    return log, shots


def demo(scene_name, title, *, seed=0):
    scene = S.SCENES[scene_name]
    log, shots = _run_rendered(scene, seed)
    video = _Video(scene_name, (SIZE[0] + PLOT[0], SIZE[1]))
    for data, t in shots:
        plot = _plot_frame(log, t, edge_true=scene.true_edge_x, title=title)
        phase = S.PHASES[int(log.rows["phase"][min(np.searchsorted(log.t, t), len(log.t) - 1)])]
        video.add(np.concatenate([_label(_unjpeg(data), f"{title}   t = {t:4.1f} s   phase: {phase}"), plot], axis=1))
    mp4, gif = video.close()
    metrics = S.surface_metrics(log)
    return {"scene": scene_name, "title": scene.title, "mp4": mp4.name, "gif": gif.name, "metrics": metrics,
            "status": log.status, "message": log.message, "duration_s": float(log.t[-1]),
            "events": [{"name": e.name, "t": e.time_s, **{k: v for k, v in e.payload.items()}} for e in log.events]}


# ── the MuJoCo belt calibration: point touches vs sweeps, same controller, same hidden belt ────────────────────────

BELT_TRUTH = {"height_m": 0.1037, "pitch_deg": 0.8}  # hidden from both routines (CAD says 0.100 m, level)


def _belt_scene(name, start_xy, end_xy, speed=0.05):
    pitch = BELT_TRUTH["pitch_deg"]
    cx = 0.47
    top_at_cx = BELT_TRUTH["height_m"]
    tilt = math.radians(pitch)
    half_z = 0.004
    block = S.Block("belt", (cx, 0.0, top_at_cx - half_z / math.cos(tilt)), (0.32, 0.25, half_z), (0.12, 0.12, 0.13, 1.0),
                    tilt_deg=pitch)
    frame = S.Block("frame", (cx, 0.0, top_at_cx - 0.035), (0.32, 0.28, 0.026), (0.62, 0.64, 0.68, 1.0), surface=False)
    base = S.SurfaceScene(name, "", (block, frame), start_xy=start_xy, end_xy=end_xy,
                          surface_z_at_start=0.100,  # WHY the CAD height: the routine does not know the truth
                          speed_m_s=speed, approach_height_m=0.015, hold_after_s=0.3,
                          camera=(0.47, 0.0, 0.12, 1.25, 120.0, -25.0))
    return base


def _true_top(x, y):
    return BELT_TRUTH["height_m"] - (x - 0.47) * math.tan(math.radians(BELT_TRUTH["pitch_deg"]))


def _contact_samples(log, k_hat):
    """Contact heights from the encoders' fingertip (FK of measured joints) + force / stiffness, while following."""
    r = log.rows
    follow = (r["phase"] == S.PHASES.index("follow")) & (r["force_n"] > 5.0)
    return np.column_stack([r["tip_x"][follow], r["tip_y"][follow], r["height_m"][follow] + r["force_n"][follow] / k_hat])


def _stiffness(log):
    """Belt stiffness from the landing: force on height over the first 0.15 s after contact (the press-in ramp)."""
    r = log.rows
    c = [e for e in log.events if e.name == "surface_contact"][0]
    m = (log.t >= c.time_s - 0.02) & (log.t <= c.time_s + 0.15) & (r["force_n"] > 2.0)
    b = np.polyfit(r["height_m"][m], r["force_n"][m], 1)[0]
    return float(-b)


def _plane(points):
    a = np.column_stack([points[:, 0] - 0.47, points[:, 1], np.ones(len(points))])
    sx, sy, z0 = np.linalg.lstsq(a, points[:, 2], rcond=None)[0]
    return {"height_at_centre_mm": z0 * 1e3, "pitch_deg": -math.degrees(math.atan(sx)), "roll_slope": sy}


def calibration_demo():
    rows_y = (-0.12, 0.0, 0.12)
    xs = (0.27, 0.47, 0.67)
    # sweeps: three rows across the belt's length, serpentine
    video = _Video("belt_sweep_calibration", (SIZE[0] + PLOT[0], SIZE[1]))
    sweep_pts, sweep_time, ks, peaks = [], 0.0, [], []
    for j, y in enumerate(rows_y):
        a, b = ((0.27, y), (0.67, y)) if j % 2 == 0 else ((0.67, y), (0.27, y))
        scene = _belt_scene(f"sweep_row_{j}", a, b)
        log, shots = _run_rendered(scene, j)
        k = _stiffness(log)
        ks.append(k)
        sweep_pts.append(_contact_samples(log, k))
        sweep_time += float(log.t[-1])
        peaks.append(float(np.max(log.rows["contact_truth_n"])))
        for data, t in shots[::2]:  # 2x speed in the video
            plot = _plot_frame(log, t, title=f"Sweep row {j + 1}/3 at y = {y * 1e3:+.0f} mm (video 2x)")
            video.add(np.concatenate([_label(_unjpeg(data), f"Calibration sweep: row {j + 1}/3   t = {t:4.1f} s"),
                                      plot], 1))
    sweep_pts = np.concatenate(sweep_pts)
    # point touches: the same controller on a zero-length path (land, settle at 10 N, lift), 3 x 3
    touch_pts, touch_time = [], 0.0
    for y in rows_y:
        for x in xs:
            scene = dataclasses.replace(_belt_scene("touch", (x, y), (x + 1e-4, y), speed=0.0005))
            log = S.run_surface(scene, seed=7)
            k = _stiffness(log)
            c = _contact_samples(log, k)
            touch_pts.append(np.median(c[-50:], axis=0))  # the settled press, before the lift
            touch_time += float(log.t[-1])
    touch_pts = np.array(touch_pts)
    truth = {"height_at_centre_mm": BELT_TRUTH["height_m"] * 1e3, "pitch_deg": BELT_TRUTH["pitch_deg"]}
    result = {}
    for name, pts, sim_t in (("touch_3x3", touch_pts, touch_time), ("sweep_3_rows", sweep_pts, sweep_time)):
        plane = _plane(pts)
        resid = pts[:, 2] - np.array([_true_top(x, y) for x, y, _ in pts])
        grid = np.array([(x, y) for x in np.linspace(0.27, 0.67, 21) for y in np.linspace(-0.12, 0.12, 13)])
        fit = np.column_stack([grid[:, 0] - 0.47, grid[:, 1], np.ones(len(grid))]) @ np.linalg.lstsq(
            np.column_stack([pts[:, 0] - 0.47, pts[:, 1], np.ones(len(pts))]), pts[:, 2], rcond=None)[0]
        err = fit - np.array([_true_top(x, y) for x, y in grid])
        result[name] = {"points": int(len(pts)), "sim_time_s": round(sim_t, 2),
                        "height_err_mm": round(plane["height_at_centre_mm"] - truth["height_at_centre_mm"], 4),
                        "pitch_err_deg": round(plane["pitch_deg"] - truth["pitch_deg"], 5),
                        "plane_err_p95_mm": round(float(np.percentile(np.abs(err), 95)) * 1e3, 4),
                        "sample_err_rms_mm": round(float(np.sqrt(np.mean(resid**2))) * 1e3, 4)}
    result["truth"] = truth
    result["stiffness_n_m"] = [round(k) for k in ks]
    result["sweep_peak_force_n"] = round(max(peaks), 2)
    mp4, gif = video.close()
    # the swept samples and the touches, top view, for the report
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=100)
    ax.scatter(sweep_pts[::5, 0] * 1e3, sweep_pts[::5, 1] * 1e3, s=2, c=(sweep_pts[::5, 2] - 0.1) * 1e3, cmap="viridis",
               label="swept samples (every 5th)")
    ax.scatter(touch_pts[:, 0] * 1e3, touch_pts[:, 1] * 1e3, s=60, facecolors="none", edgecolors=STEP, label="3 x 3 touches")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Where each routine measured the belt", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "belt_samples.png")
    plt.close(fig)
    return {"mp4": mp4.name, "gif": gif.name, "result": result}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    demos = [
        demo("table_slide", "1. Table slide at 10 N"),
        demo("table_edge", "2. Table edge: step named, bounded drop"),
        demo("column_edge", "3. Column edge: step named"),
        demo("slope", "4. Gentle 4 deg slope: no step (negative)"),
    ]
    calibration = calibration_demo()
    (OUT / "media.json").write_text(json.dumps({"demos": demos, "calibration": calibration}, indent=1, default=float) + "\n")
    print(json.dumps({"demos": [{d["scene"]: d["metrics"]} for d in demos], "calibration": calibration["result"]},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
