"""The touch ladder's hero video: one touch under the four round-2 controllers, side by side, with the contact force
and the worst gear's load under them (CONTRACT §9.11.8: a run where every shown controller touches).

    MUJOCO_GL=egl env -u VIRTUAL_ENV uv run --frozen --extra test python docs/touch_hero_video.py \
        --out /home/bam/robot_controllers/reports/media/touch-ladder-2026-12-02 --pick-from results/touch/results.json

The run is picked from the ledger (`pick_hero`): the early item on the 20 N/mm belt at 100 mm/s under the watch and
lift (the scene round 1 found the wrist pinned in), at the pose where every controller touched and their worst gear
loads differ most; `hero-pick.json` beside the video names it and why, for the report.

Every frame comes from a real bench episode (`bench.touch.run_touch_episode`): the drive angles are the plant's
logged samples, the force is the logged contact force and the gear load the logged gear torque over its rating.
The arm is drawn with the bam_fb_v2 description's own meshes (the cad2robot bundle the bare model was reduced from),
posed at the logged drive angles with the loop closed; the belt is drawn at the scene's surface. Rendering never
changes a number.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from robot_controllers.bench import fivebar  # noqa: E402
from robot_controllers.bench import touch as ladder  # noqa: E402

CONTROLLERS = ladder.MAIN_CONTROLLERS
LABELS = {"jtc_deployed": "JTC as deployed", "soft_z_05": "soft z 50 %", "soft_z_07": "soft z 70 %",
          "cap_only": "cap only"}
COLOURS = ("#f97316", "#22c55e", "#60a5fa", "#e879f9")
PANEL_W, PANEL_H, PLOT_H = 400, 360, 250
FPS = 30
SLOWDOWN = 5.0  # WHY slow motion: the first hit lasts ~30 ms; at real speed it is one frame
BEFORE_S, AFTER_S = 0.25, 0.95  # the clip: 0.25 s before the touch to 0.95 s after (the trip, the hold, the lift)
DESCRIPTION = Path.home() / ".cache/cad2robot-build/bundles/09374d7/fixtures/cad2robot/bam_fb_v2/mjcf/scene.xml"


HERO = {"scene": "item_early", "stiffness_n_mm": 20.0, "speed_mm_s": 100.0, "reaction": "watch_lift"}


def pick_hero(ledger_path: Path) -> dict:
    """The hero row: HERO's scene at the pose where every controller touched, the widest spread of worst gear loads
    among them breaking ties (R1 → R3 on equal spread). Raises when no pose has every controller touching."""
    ledger = json.loads(Path(ledger_path).read_text())
    rows = {r["key"]: r for r in ledger["rows"]}
    candidates = []
    for pose in ladder.TOUCH_POSES:
        found = [rows.get(ladder.TouchEpisode(c, HERO["scene"], HERO["speed_mm_s"], HERO["stiffness_n_mm"], pose,
                                              HERO["reaction"]).key) for c in CONTROLLERS]
        if not all(r and r["touched"] for r in found):
            continue
        loads = [r["metrics"].get("gear_load_ratio_max") or 0.0 for r in found]
        candidates.append((max(loads) - min(loads), -ladder.TOUCH_POSES.index(pose), pose, loads))
    if not candidates:
        raise RuntimeError(f"no pose where every controller touches in {HERO}")
    spread, _, pose, loads = max(candidates)
    why = (f"Item 20 mm early on the 20 N/mm belt at 100 mm/s, pose {pose}, under the real watch and lift: every "
           f"controller shown touches the item here (the rule for the hero run), and of the poses where all do, {pose} "
           f"separates their worst gear loads most ({', '.join(f'{LABELS[c]} {v:.2f}' for c, v in zip(CONTROLLERS, loads, strict=True))} "
           "× rated).")
    return {**HERO, "pose": pose, "controllers": list(CONTROLLERS), "spread": spread, "why": why,
            "slowdown": SLOWDOWN, "run_id": ledger["generated"].get("run_id")}


def hero_episodes(pick: dict) -> list[ladder.TouchEpisode]:
    return [ladder.TouchEpisode(c, pick["scene"], pick["speed_mm_s"], pick["stiffness_n_mm"], pick["pose"],
                                pick["reaction"]) for c in CONTROLLERS]


def render_model(surface_z_m: float, pose=None) -> mujoco.MjModel:
    """The description's meshes (claw hinge welded at 0 by holding its qpos), plus the still belt at the scene's
    surface (centred under the pose's grasp), the 60 x 60 x 20 mm item there, and a light. Visual only."""
    spec = mujoco.MjSpec.from_file(str(DESCRIPTION))
    for key in list(spec.keys):
        spec.delete(key)
    for geom in list(spec.worldbody.geoms):
        if geom.name == "floor":  # the description's floor sits above this arm's belt (it hangs from a rack)
            spec.delete(geom)
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200
    half = fivebar.BELT_HALF_SIZE_M
    belt = spec.worldbody.add_geom()
    belt.type = mujoco.mjtGeom.mjGEOM_BOX
    belt.size = [0.25, 0.25, half[2]]
    centre = (-0.28, -0.1) if pose is None else tuple(pose.grasp_position_m[:2])
    belt.pos = [centre[0], centre[1], surface_z_m - half[2]]
    belt.rgba = [0.16, 0.16, 0.18, 1.0]
    belt.contype = belt.conaffinity = 0
    for x in np.arange(centre[0] - 0.24, centre[0] + 0.24, 0.04):
        stripe = spec.worldbody.add_geom()
        stripe.type = mujoco.mjtGeom.mjGEOM_BOX
        stripe.size = [0.004, 0.24, 0.0004]
        stripe.pos = [float(x), centre[1], surface_z_m + 0.0004]
        stripe.rgba = [0.5, 0.5, 0.52, 1.0]
        stripe.contype = stripe.conaffinity = 0
    if pose is not None:  # the item 20 mm early: a 60 x 60 mm box, 20 mm tall, centred under the grasp
        item = spec.worldbody.add_geom()
        item.type = mujoco.mjtGeom.mjGEOM_BOX
        item.size = [0.03, 0.03, ladder.ITEM_HEIGHT_M / 2]
        item.pos = [centre[0], centre[1], surface_z_m + ladder.ITEM_HEIGHT_M / 2]
        item.rgba = [0.85, 0.65, 0.2, 0.9]
        item.contype = item.conaffinity = 0
    light = spec.worldbody.add_light()
    light.pos = [0.2, -1.0, 0.6]
    light.dir = [-0.3, 0.8, -0.5]
    light.diffuse = [0.8, 0.8, 0.8]
    return spec.compile()


def panel_frames(model: mujoco.MjModel, log, times: np.ndarray, tip_xyz: np.ndarray) -> list[np.ndarray]:
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=PANEL_H, width=PANEL_W)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = option.geomgroup[1] = 1  # the meshes and the belt, not the collision primitives
    camera = mujoco.MjvCamera()
    # WHY nearly level: from above, the box hides where the claw tip meets it; level with the item top the gap (or
    # the contact) is visible
    camera.lookat[:] = tip_xyz + np.array([0.0, 0.0, 0.06])
    camera.distance = 0.42
    camera.azimuth = 55.0
    camera.elevation = -3.0
    names = [model.joint(i).name for i in range(model.njnt)]
    frames = []
    for t in times:
        q = np.array([np.interp(t, log.t, log.q[:, j]) for j in range(log.q.shape[1])])
        closed = fivebar.closed_qpos(q)  # the bare model's qpos: drives and the two passive hinges
        bare = fivebar._kinematics().model
        data.qpos[:] = 0.0
        for index in range(bare.njnt):
            name = bare.joint(index).name
            if name in names:
                data.qpos[model.joint(name).qposadr[0]] = closed[bare.joint(index).qposadr[0]]
        mujoco.mj_kinematics(model, data)
        renderer.update_scene(data, camera, option)
        frames.append(renderer.render().copy())
    renderer.close()
    return frames


def lower_plot(logs, rows, times: np.ndarray, t_now: float, touch_t: float) -> np.ndarray:
    fig, (force_ax, gear_ax) = plt.subplots(1, 2, figsize=(len(CONTROLLERS) * PANEL_W / 100, PLOT_H / 100), dpi=100)
    fig.patch.set_facecolor("#0b0b0c")
    ratings = np.array([fivebar.FIVEBAR_GEAR_RATINGS[j].rated_nm for j in fivebar.FIVEBAR_JOINTS])
    for (name, log), colour in zip(logs, COLOURS, strict=True):
        local = log.t - touch_t
        force_ax.plot(1000 * local, np.linalg.norm(log.contact_force, axis=1), color=colour, lw=1.5,
                      label=LABELS[name])
        gear_ax.plot(1000 * local, np.abs(log.gear_torque / ratings).max(axis=1), color=colour, lw=1.5)
    for ax, label in ((force_ax, "contact force (N)"), (gear_ax, "worst gear load (× rated)")):
        ax.set_facecolor("#0b0b0c")
        ax.axvline(1000 * (t_now - touch_t), color="#e4e4e7", lw=1.0)
        ax.set_xlim(1000 * (times[0] - touch_t), 1000 * (times[-1] - touch_t))
        ax.set_xlabel("time from touch (ms)", color="#a1a1aa")
        ax.set_ylabel(label, color="#a1a1aa")
        ax.tick_params(colors="#a1a1aa")
        for spine in ax.spines.values():
            spine.set_color("#3f3f46")
    force_ax.axhline(30.0, color="#facc15", lw=0.8, ls="--")
    force_ax.text(1000 * (times[0] - touch_t) + 5, 31.0, "G3 press 30 N", color="#facc15", fontsize=8)
    gear_ax.axhline(1.0, color="#facc15", lw=0.8, ls="--")
    gear_ax.text(1000 * (times[0] - touch_t) + 5, 1.02, "G3 1.0 × rated", color="#facc15", fontsize=8)
    gear_ax.set_ylim(0.0, 1.25)
    for _, log in logs:
        for event in log.events:
            if event.get("kind") == "watch_stop":
                for ax in (force_ax, gear_ax):
                    ax.axvline(1000 * (float(event["t"]) - touch_t), color="#71717a", lw=0.8, ls=":")
    legend = force_ax.legend(loc="upper right", fontsize=8, title="identical runs draw on top of each other",
                             title_fontsize=7, facecolor="#18181b", edgecolor="#3f3f46", labelcolor="#e4e4e7")
    legend.get_title().set_color("#a1a1aa")
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pick-from", type=Path, required=True, help="the ledger the hero row is picked from")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pick = pick_hero(args.pick_from)
    (args.out / "hero-pick.json").write_text(json.dumps(pick, indent=1) + "\n")
    print("hero:", pick["why"])
    episodes = hero_episodes(pick)
    logs = [(e.controller, ladder.run_touch_episode(e)) for e in episodes]
    touches = [float(log.t[np.argmax(log.in_contact)]) for _, log in logs if log.in_contact.any()]
    touch_t = min(touches)
    times = np.arange(touch_t - BEFORE_S, touch_t + AFTER_S, 1.0 / (FPS * SLOWDOWN))
    pose = ladder.touch_pose(pick["pose"])
    model = render_model(pose.surface_z_m, pose)
    tip = np.asarray(pose.grasp_position_m) - np.array([0.0, 0.0, fivebar.tool_tip_below_site_m(pose.grasp_q)])
    panels = [panel_frames(model, log, times, tip) for _, log in logs]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = small = ImageFont.load_default()
    ratings = np.array([fivebar.FIVEBAR_GEAR_RATINGS[j].rated_nm for j in fivebar.FIVEBAR_JOINTS])
    mp4, gif, poster = args.out / "hero-touch.mp4", args.out / "hero-touch.gif", args.out / "hero-touch.jpg"
    with tempfile.TemporaryDirectory() as tmp:
        for index, t in enumerate(times):
            row = np.concatenate([frames[index] for frames in panels], axis=1)
            plot = lower_plot(logs, None, times, t, touch_t)
            plot = np.asarray(Image.fromarray(plot).resize((row.shape[1], PLOT_H)))
            frame = Image.fromarray(np.concatenate([row, plot], axis=0))
            draw = ImageDraw.Draw(frame)
            for column, ((name, log), colour) in enumerate(zip(logs, COLOURS, strict=True)):
                k = min(int(np.searchsorted(log.t, t)), len(log.t) - 1)
                force = float(np.linalg.norm(log.contact_force[k]))
                gear = float(np.abs(log.gear_torque[k] / ratings).max())
                draw.rectangle((column * PANEL_W + 6, 6, column * PANEL_W + 300, 56), fill="#18181b")
                draw.text((column * PANEL_W + 12, 10), LABELS[name], fill=colour, font=font)
                draw.text((column * PANEL_W + 12, 34), f"{force:5.1f} N   gear {gear:4.2f} × rated", fill="#e4e4e7",
                          font=small)
            draw.text((12, PANEL_H - 24), f"item 20 mm early · belt {pick['stiffness_n_mm']:g} N/mm · "
                      f"{pick['speed_mm_s']:g} mm/s · {pick['pose']} · watch and lift · t − touch = "
                      f"{1000 * (t - touch_t):+.0f} ms · {SLOWDOWN:g}x slow motion", fill="#a1a1aa", font=small)
            frame.save(Path(tmp) / f"f{index:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                        str(gif)], check=True)
        at_touch = int(np.searchsorted(times, touch_t + 0.02))
        Image.open(Path(tmp) / f"f{at_touch:05d}.png").convert("RGB").save(poster, quality=85)
    for path in (mp4, gif, poster):
        print(path, f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
