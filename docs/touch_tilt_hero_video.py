"""Lean vs no lean, side by side: the tilted-hand touch study's hero video (touch_tilt, report touch-tilt-2026-12-03).

    MUJOCO_GL=egl env -u VIRTUAL_ENV uv run --frozen --extra test python docs/touch_tilt_hero_video.py \
        --out /home/bam/robot_controllers/reports/media/touch-tilt-2026-12-04

Four real bench episodes on the belt at 150 mm/s under today's stiff gains and the watch and lift: R2 with no lean
and with the +10° tangential lean, R3 with no lean and with +30°. 150 mm/s is where the lean earns its keep: the
untilted poses fail G2 there (wrist over 0.6 × rated on the first hit), the leaned ones pass (summary.json).

Every frame is a logged sample (`touch_explore.run_explore_episode`): drive angles, contact force and gear torque.
The arm is drawn with the description's meshes by `touch_hero_video` (same renderer as the touch ladder's video),
the camera looking out along each pose's reach so the tangential lean is in the image plane. Rendering never
changes a number.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import touch_hero_video as hero  # noqa: E402
from robot_controllers.bench import fivebar, touch, touch_explore, touch_tilt  # noqa: E402
from robot_controllers.bench.touch_explore import ExploreEpisode  # noqa: E402

RUNS = (("R2", "R2 · no lean"), ("R2~t+10", "R2 · lean +10°"), ("R3", "R3 · no lean"), ("R3~t+30", "R3 · lean +30°"))
COLOURS = ("#f97316", "#22c55e", "#f97316", "#22c55e")
STYLES = ("-", "-", "--", "--")
SPEED_MM_S = 150.0
PANEL_W, PANEL_H, PLOT_H = 400, 400, 260
FPS, SLOWDOWN = 30, 5.0  # WHY slow motion: the first hit lasts ~30 ms; at real speed it is one frame
BEFORE_S, AFTER_S = 0.25, 0.6
WRIST_GATE = 0.6  # G2: every gear ≤ 0.6 × rated on the first hit


def run(pose: str):
    touch_tilt.install_tip_item()
    touch_tilt.register(pose)
    episode = ExploreEpisode("stiff_today", "rigid_body", "cruise", "belt", SPEED_MM_S, pose, "watch_lift")
    log, _plant = touch_explore.run_explore_episode(episode)
    return log


def wrist_load(log) -> np.ndarray:
    ratings = np.array([fivebar.FIVEBAR_GEAR_RATINGS[j].rated_nm for j in fivebar.FIVEBAR_JOINTS])
    wrists = [i for i, j in enumerate(fivebar.FIVEBAR_JOINTS) if j.startswith("w")]
    return np.abs(np.asarray(log.gear_torque)[:, wrists] / ratings[wrists]).max(axis=1)


def frames_for(pose_name: str, log, times: np.ndarray) -> list[np.ndarray]:
    pose = touch.touch_pose(pose_name)
    tip = touch_tilt.tip_centre(pose.grasp_q)
    model = hero.render_model(pose.surface_z_m, None)
    # re-centre the belt under this pose's tip (render_model centres it on a fixed point when no pose is given)
    shift = np.array([tip[0] + 0.28, tip[1] + 0.1, 0.0])
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            model.geom_pos[g] += shift
    # camera along the reach: azimuth of the radial axis, so a tangential lean is drawn side-on
    radial = touch_tilt.horizontal_axes(pose_name.split("~")[0])["r"]
    azimuth = math.degrees(math.atan2(radial[1], radial[0]))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=PANEL_H, width=PANEL_W)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = option.geomgroup[1] = 1
    camera = mujoco.MjvCamera()
    camera.lookat[:] = tip + np.array([0.0, 0.0, 0.09])
    camera.distance = 0.55
    camera.azimuth = azimuth
    camera.elevation = -4.0
    names = [model.joint(i).name for i in range(model.njnt)]
    bare = fivebar._kinematics().model
    out = []
    for t in times:
        q = np.array([np.interp(t, log.t, log.q[:, j]) for j in range(log.q.shape[1])])
        closed = fivebar.closed_qpos(q)
        data.qpos[:] = 0.0
        for index in range(bare.njnt):
            name = bare.joint(index).name
            if name in names:
                data.qpos[model.joint(name).qposadr[0]] = closed[bare.joint(index).qposadr[0]]
        mujoco.mj_kinematics(model, data)
        renderer.update_scene(data, camera, option)
        out.append(renderer.render().copy())
    renderer.close()
    return out


def lower_plot(logs, touch_ts, t_rel: float, span: tuple[float, float]) -> np.ndarray:
    fig, (force_ax, wrist_ax) = plt.subplots(1, 2, figsize=(4 * PANEL_W / 100, PLOT_H / 100), dpi=100)
    fig.patch.set_facecolor("#0b0b0c")
    for (pose, label), log, t0, colour, ls in zip(RUNS, logs, touch_ts, COLOURS, STYLES, strict=True):
        local = 1000 * (log.t - t0)
        force_ax.plot(local, np.linalg.norm(log.contact_force, axis=1), ls, color=colour, lw=1.5, label=label)
        wrist_ax.plot(local, wrist_load(log), ls, color=colour, lw=1.5)
    for ax, label in ((force_ax, "contact force (N)"), (wrist_ax, "worst wrist gear load (× rated)")):
        ax.set_facecolor("#0b0b0c")
        ax.axvline(1000 * t_rel, color="#e4e4e7", lw=1.0)
        ax.set_xlim(1000 * span[0], 1000 * span[1])
        ax.set_xlabel("time from touch (ms)", color="#a1a1aa")
        ax.set_ylabel(label, color="#a1a1aa")
        ax.tick_params(colors="#a1a1aa")
        for spine in ax.spines.values():
            spine.set_color("#3f3f46")
    wrist_ax.axhline(WRIST_GATE, color="#facc15", lw=0.8, ls=":")
    wrist_ax.text(1000 * span[0] + 5, WRIST_GATE + 0.02, "G2 first hit 0.6 × rated", color="#facc15", fontsize=8)
    wrist_ax.axhline(1.0, color="#ef4444", lw=0.8, ls="--")
    wrist_ax.text(1000 * span[0] + 5, 1.02, "rated 1.05 N·m", color="#ef4444", fontsize=8)
    wrist_ax.set_ylim(0.0, 1.15)
    force_ax.legend(loc="upper right", fontsize=8, facecolor="#18181b", edgecolor="#3f3f46", labelcolor="#e4e4e7")
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    logs = [run(pose) for pose, _ in RUNS]
    touch_ts = [float(log.t[np.argmax(log.in_contact)]) for log in logs]
    rel = np.arange(-BEFORE_S, AFTER_S, 1.0 / (FPS * SLOWDOWN))
    panels = [frames_for(pose, log, t0 + rel) for (pose, _), log, t0 in zip(RUNS, logs, touch_ts, strict=True)]
    peaks = {pose: {"wrist_peak": float(wrist_load(log).max()),
                    "force_peak_n": float(np.linalg.norm(log.contact_force, axis=1).max())}
             for (pose, _), log in zip(RUNS, logs, strict=True)}
    (args.out / "peaks.json").write_text(json.dumps({"speed_mm_s": SPEED_MM_S, "peaks": peaks}, indent=1) + "\n")
    print(json.dumps(peaks, indent=1))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = small = ImageFont.load_default()
    mp4, gif, poster = args.out / "lean-vs-no-lean.mp4", args.out / "lean-vs-no-lean.gif", args.out / "lean-vs-no-lean.jpg"
    with tempfile.TemporaryDirectory() as tmp:
        for index, t_rel in enumerate(rel):
            row = np.concatenate([frames[index] for frames in panels], axis=1)
            plot = lower_plot(logs, touch_ts, t_rel, (rel[0], rel[-1]))
            plot = np.asarray(Image.fromarray(plot).resize((row.shape[1], PLOT_H)))
            frame = Image.fromarray(np.concatenate([row, plot], axis=0))
            draw = ImageDraw.Draw(frame)
            for column, ((pose, label), log, t0, colour) in enumerate(zip(RUNS, logs, touch_ts, COLOURS, strict=True)):
                k = min(int(np.searchsorted(log.t, t0 + t_rel)), len(log.t) - 1)
                force = float(np.linalg.norm(log.contact_force[k]))
                wrist = float(wrist_load(log)[: k + 1].max())
                draw.rectangle((column * PANEL_W + 6, 6, column * PANEL_W + 330, 80), fill="#18181b")
                draw.text((column * PANEL_W + 12, 10), label, fill=colour, font=font)
                draw.text((column * PANEL_W + 12, 34), f"{force:5.1f} N", fill="#e4e4e7", font=small)
                draw.text((column * PANEL_W + 12, 55), f"wrist peak so far {wrist:4.2f} × rated",
                          fill="#ef4444" if wrist > WRIST_GATE else "#e4e4e7", font=small)
            draw.text((12, PANEL_H - 24), f"belt touch · {SPEED_MM_S:g} mm/s · stiff_today gains · watch and lift · "
                      f"t − touch = {1000 * t_rel:+.0f} ms · {SLOWDOWN:g}x slow motion · camera looks out along "
                      "the reach", fill="#a1a1aa", font=small)
            frame.save(Path(tmp) / f"f{index:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        "fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                        str(gif)], check=True)
        at_touch = int(np.searchsorted(rel, 0.03))
        Image.open(Path(tmp) / f"f{at_touch:05d}.png").convert("RGB").save(poster, quality=85)
    for path in (mp4, gif, poster):
        print(path, f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
